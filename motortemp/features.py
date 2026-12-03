"""Carga, limpieza e ingeniería de características.

La misma función `build_features` se usa para entrenar (notebook y Streamlit)
y para predecir (servicio BentoML), de forma que las variables que ve el
modelo en producción son exactamente las mismas que vio al entrenar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

# Columnas que se suavizan con EWMA: las 8 entradas + 5 derivadas.
DERIVED = ["i_s", "u_s", "S_el", "P_el", "S_x_w"]


# --------------------------------------------------------------------------
# Carga y limpieza
# --------------------------------------------------------------------------
def load_raw(path=C.RAW_CSV) -> pd.DataFrame:
    """Lee el CSV original con tipos ligeros (float32) para ahorrar memoria."""
    dtypes = {c: "float32" for c in C.INPUTS + C.TARGETS}
    dtypes[C.SESSION] = "int16"
    df = pd.read_csv(path, dtype=dtypes)
    return df


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Resumen de calidad por columna: nulos, mínimo, máximo y nº de valores únicos."""
    rep = pd.DataFrame({
        "tipo": df.dtypes.astype(str),
        "nulos": df.isna().sum(),
        "min": df.min(numeric_only=True),
        "max": df.max(numeric_only=True),
        "unicos": df.nunique(),
    })
    return rep


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Limpieza conservadora.

    - Elimina filas duplicadas exactas.
    - Elimina filas con nulos en entradas u objetivos (el dataset original no
      tiene, pero un CSV subido desde la app sí podría tenerlos).
    - NO elimina valores atípicos: en un motor, un pico de par o de corriente
      es una situación real (una aceleración) y quitarlo sesgaría el modelo.
    Devuelve el dataframe limpio y un registro de lo que se ha hecho.
    """
    log = {"filas_iniciales": len(df)}
    cols = [c for c in C.INPUTS + C.TARGETS + [C.SESSION] if c in df.columns]
    df = df[cols].copy()
    dup = df.duplicated()
    log["duplicados_eliminados"] = int(dup.sum())
    df = df[~dup]
    na = df.isna().any(axis=1)
    log["filas_con_nulos_eliminadas"] = int(na.sum())
    df = df[~na]
    log["filas_finales"] = len(df)
    return df.reset_index(drop=True), log


def session_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Duración y rango de temperaturas de cada sesión de ensayo."""
    g = df.groupby(C.SESSION)
    out = pd.DataFrame({
        "muestras": g.size(),
        "horas": g.size() / C.SAMPLE_RATE_HZ / 3600,
        "pm_min": g["pm"].min(), "pm_max": g["pm"].max(),
        "velocidad_media": g["motor_speed"].mean(),
        "par_medio": g["torque"].mean(),
    })
    return out


# --------------------------------------------------------------------------
# Variables derivadas
# --------------------------------------------------------------------------
def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Añade magnitudes eléctricas con significado físico.

    i_s, u_s : módulo del vector de corriente / tensión (junta los ejes d y q).
    S_el     : potencia aparente  ~ 1,5 · i_s · u_s.
    P_el     : potencia activa aproximada ~ 1,5 · (u_d·i_d + u_q·i_q).
    S_x_w    : potencia aparente × velocidad (las pérdidas en el hierro crecen
               con la frecuencia, que es proporcional a la velocidad).
    """
    df = df.copy()
    df["i_s"] = np.sqrt(df["i_d"] ** 2 + df["i_q"] ** 2).astype("float32")
    df["u_s"] = np.sqrt(df["u_d"] ** 2 + df["u_q"] ** 2).astype("float32")
    df["S_el"] = (1.5 * df["i_s"] * df["u_s"]).astype("float32")
    df["P_el"] = (1.5 * (df["u_d"] * df["i_d"] + df["u_q"] * df["i_q"])).astype("float32")
    df["S_x_w"] = (df["S_el"] * df["motor_speed"] / 1000).astype("float32")
    return df


# --------------------------------------------------------------------------
# Medias móviles exponenciales (memoria térmica)
# --------------------------------------------------------------------------
def ewma_columns(spans=C.EWMA_SPANS) -> list[str]:
    base = C.INPUTS + DERIVED
    return [f"{c}_ewma_{s}" for s in spans for c in base]


def add_ewma(df: pd.DataFrame, spans=C.EWMA_SPANS, session_col=C.SESSION) -> pd.DataFrame:
    """Añade la EWMA de cada entrada y variable derivada para cada ventana.

    Se calcula POR SESIÓN (groupby) para que la memoria de una sesión no se
    "contagie" a la siguiente. Se usa adjust=False, que es la forma recursiva
    m_t = a·x_t + (1-a)·m_{t-1} con a = 2/(span+1): así el servicio en tiempo
    real puede actualizar la media muestra a muestra y obtener exactamente lo
    mismo que en el entrenamiento.
    """
    base = C.INPUTS + DERIVED
    pieces = [df]
    if session_col in df.columns:
        grouped = df.groupby(session_col, sort=False)[base]
    for s in spans:
        if session_col in df.columns:
            ew = grouped.transform(lambda x: x.ewm(span=s, adjust=False).mean())
        else:
            ew = df[base].ewm(span=s, adjust=False).mean()
        ew.columns = [f"{c}_ewma_{s}" for c in base]
        pieces.append(ew.astype("float32"))
    return pd.concat(pieces, axis=1)


def feature_columns(use_raw=True, use_derived=True, spans=C.EWMA_SPANS) -> list[str]:
    """Lista de columnas de entrada según los grupos elegidos."""
    cols = []
    if use_raw:
        cols += C.INPUTS
    if use_derived:
        cols += DERIVED
    for s in spans:
        cols += [f"{c}_ewma_{s}" for c in C.INPUTS + DERIVED]
    return cols


def build_features(df: pd.DataFrame, spans=C.EWMA_SPANS, downsample: int = 1) -> pd.DataFrame:
    """Pipeline completo: derivadas -> EWMA por sesión -> submuestreo.

    El submuestreo se hace DESPUÉS de las EWMA, para que estas se calculen con
    la resolución original de 2 Hz.
    """
    out = add_ewma(add_derived(df), spans=spans)
    if downsample > 1:
        if C.SESSION in out.columns:
            idx = out.groupby(C.SESSION).cumcount() % downsample == 0
            out = out[idx.values]
        else:
            out = out.iloc[::downsample]
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------
# Versión en streaming (una muestra cada vez) para el sensor virtual en vivo
# --------------------------------------------------------------------------
class EWMAState:
    """Mantiene las EWMA de una sesión y las actualiza muestra a muestra.

    Produce las mismas variables que `build_features` (con adjust=False),
    pero sin necesitar el historial completo: solo guarda el último valor de
    cada media. Es lo que haría el ordenador del coche.
    """

    def __init__(self, spans=C.EWMA_SPANS):
        self.spans = list(spans)
        self.alphas = {s: 2.0 / (s + 1.0) for s in self.spans}
        self.state: dict[int, np.ndarray] | None = None
        self.n = 0

    @staticmethod
    def _base_vector(s: dict) -> np.ndarray:
        """Entradas + derivadas de una muestra (mismas fórmulas que add_derived)."""
        i_s = np.sqrt(s["i_d"] ** 2 + s["i_q"] ** 2)
        u_s = np.sqrt(s["u_d"] ** 2 + s["u_q"] ** 2)
        S_el = 1.5 * i_s * u_s
        P_el = 1.5 * (s["u_d"] * s["i_d"] + s["u_q"] * s["i_q"])
        S_x_w = S_el * s["motor_speed"] / 1000
        return np.array([s[c] for c in C.INPUTS] + [i_s, u_s, S_el, P_el, S_x_w], dtype="float64")

    def update(self, sample: dict) -> dict:
        base = self._base_vector(sample)
        if self.state is None:
            self.state = {s: base.copy() for s in self.spans}
        else:
            for s in self.spans:
                a = self.alphas[s]
                self.state[s] = a * base + (1 - a) * self.state[s]
        self.n += 1
        feats = {c: float(v) for c, v in zip(C.INPUTS + DERIVED, base)}
        for s in self.spans:
            for c, v in zip(C.INPUTS + DERIVED, self.state[s]):
                feats[f"{c}_ewma_{s}"] = float(v)
        return feats


# --------------------------------------------------------------------------
# Partición y métricas
# --------------------------------------------------------------------------
def split_by_session(df: pd.DataFrame, test_profiles=C.TEST_PROFILES):
    """Separa sesiones enteras: nunca se mezclan filas de una misma sesión."""
    mask = df[C.SESSION].isin(test_profiles)
    return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)


def regression_metrics(y_true, y_pred, targets=C.TARGETS) -> pd.DataFrame:
    """MSE, RMSE, MAE, error máximo y R² por temperatura y la media de las 4."""
    from sklearn.metrics import r2_score
    yt = np.asarray(y_true, dtype="float64")
    yp = np.asarray(y_pred, dtype="float64")
    if yt.ndim == 1:
        yt, yp = yt[:, None], yp[:, None]
    rows = {}
    for j, t in enumerate(targets[: yt.shape[1]]):
        e = yp[:, j] - yt[:, j]
        rows[t] = {
            "MSE (K²)": float(np.mean(e ** 2)),
            "RMSE (K)": float(np.sqrt(np.mean(e ** 2))),
            "MAE (K)": float(np.mean(np.abs(e))),
            "Error máx. (K)": float(np.max(np.abs(e))),
            "R²": float(r2_score(yt[:, j], yp[:, j])),
        }
    res = pd.DataFrame(rows).T
    res.loc["Media"] = [
        res["MSE (K²)"].mean(), np.sqrt(res["MSE (K²)"].mean()),
        res["MAE (K)"].mean(), res["Error máx. (K)"].max(), res["R²"].mean(),
    ]
    return res
