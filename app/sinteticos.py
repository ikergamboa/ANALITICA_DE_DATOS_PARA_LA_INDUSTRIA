"""Viajes sintéticos para probar la API sin datos reales.

Cómo se generan (barato, sin modelos pesados):
1. Se inventa un perfil de conducción a 2 Hz (velocidad y par) a base de tramos con rampas suaves,
   distinto según el escenario (ciudad, autopista, puerto de montaña).
2. Las tensiones y corrientes (u_d, u_q, i_d, i_q) no se inventan: se toman de una tabla con la mediana
   de los datos REALES para cada combinación de velocidad y par. Así son coherentes con el motor.
3. Refrigerante y ambiente: valores constantes con una deriva lenta.
Por defecto no incluyen temperaturas internas: no se conocen (es justo lo que estima la API).
Con `con_temperaturas=True` se añaden unas temperaturas SINTÉTICAS calculadas con un modelo térmico físico
muy simple (ver `MODELO_TERMICO`), independiente del modelo de ML, para poder comparar.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HZ = 2
ELECTRICAS = ["u_d", "u_q", "i_d", "i_q"]
COLUMNAS = ["u_d", "u_q", "i_d", "i_q", "motor_speed", "torque", "coolant", "ambient", "profile_id"]

# Rejilla de la tabla velocidad × par → mediana de las 4 variables eléctricas
PASO_VEL, PASO_PAR = 250.0, 20.0

# Cada escenario: qué tramos se encadenan (velocidad objetivo en rpm y par objetivo en N·m, con su rango)
ESCENARIOS = {
    "Ciudad": dict(
        id=901, refrigerante=25.0, ambiente=22.0,
        descripcion="Arranca, acelera, frena y para cada poco. Velocidades bajas y par moderado.",
        tramos=[("parado", (0, 0), (0, 0), (10, 40)), ("acelera", (1200, 2600), (40, 110), (8, 20)),
                ("crucero", (1200, 2600), (5, 35), (20, 90)), ("frena", (0, 300), (-80, -20), (8, 20))]),
    "Autopista": dict(
        id=902, refrigerante=25.0, ambiente=24.0,
        descripcion="Sube a velocidad alta y la mantiene mucho rato, con algún adelantamiento.",
        tramos=[("crucero", (4300, 5600), (20, 60), (120, 400)), ("adelanta", (5000, 6000), (90, 160), (15, 40)),
                ("crucero", (4300, 5600), (20, 60), (120, 400))]),
    "Puerto de montaña": dict(
        id=903, refrigerante=25.0, ambiente=18.0,
        descripcion="Subida larga con mucho par (el motor trabaja duro) y bajada recuperando energía.",
        tramos=[("sube", (2000, 3500), (120, 220), (60, 240)), ("curva", (1200, 2000), (60, 140), (10, 40))]),
}


def tabla_electrica(datos_reales: pd.DataFrame) -> pd.DataFrame:
    """Mediana de u_d, u_q, i_d, i_q por celda de velocidad × par, a partir de los datos reales."""
    d = datos_reales[ELECTRICAS + ["motor_speed", "torque"]].copy()
    d["vb"] = np.round(d["motor_speed"] / PASO_VEL).astype(int)
    d["tb"] = np.round(d["torque"] / PASO_PAR).astype(int)
    t = d.groupby(["vb", "tb"])[ELECTRICAS].median()
    t["n"] = d.groupby(["vb", "tb"]).size()
    return t[t["n"] >= 20].drop(columns="n").reset_index()


def cargar_tabla(ruta_tabla: Path, ruta_parquet: Path) -> pd.DataFrame:
    """Lee la tabla guardada; si no existe, la calcula una vez desde los datos reales y la guarda."""
    if ruta_tabla.exists():
        return pd.read_csv(ruta_tabla)
    t = tabla_electrica(pd.read_parquet(ruta_parquet, columns=ELECTRICAS + ["motor_speed", "torque"]))
    ruta_tabla.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(ruta_tabla, index=False)
    return t


def _perfil(escenario: dict, minutos: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Velocidad y par a 2 Hz: tramos encadenados con rampas suaves (filtro de primer orden)."""
    n = int(minutos * 60 * HZ)
    vel_obj, par_obj = np.empty(n), np.empty(n)
    i, k, tramos = 0, 0, escenario["tramos"]
    while i < n:
        _, (v0, v1), (p0, p1), (s0, s1) = tramos[k % len(tramos)]
        dur = int(rng.uniform(s0, s1) * HZ)
        vel_obj[i:i + dur] = rng.uniform(v0, v1)
        par_obj[i:i + dur] = rng.uniform(p0, p1)
        i, k = i + dur, k + 1
    if escenario["id"] == 903:  # puerto: la segunda mitad es la bajada, con par negativo (recupera energía)
        mitad = n // 2
        par_obj[mitad:] = -np.abs(par_obj[mitad:]) * 0.5
    vel, par = np.empty(n), np.empty(n)
    v, p = 0.0, 0.0
    for j in range(n):  # rampas: el coche no cambia de velocidad de golpe
        v += 0.04 * (vel_obj[j] - v)
        p += 0.15 * (par_obj[j] - p)
        vel[j], par[j] = v, p
    vel = np.clip(vel + rng.normal(0, 15, n), 0, 6000)
    par = np.clip(par + rng.normal(0, 3, n), -240, 250)
    par[vel < 50] = np.clip(par[vel < 50], -2, 2)  # parado: casi sin par
    return vel, par


def _electricas(vel: np.ndarray, par: np.ndarray, tabla: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Busca, para cada instante, la celda de la tabla real más cercana en velocidad y par."""
    celdas = tabla[["vb", "tb"]].to_numpy(float)
    valores = tabla[ELECTRICAS].to_numpy(float)
    q = np.c_[vel / PASO_VEL, par / PASO_PAR]
    # vecino más cercano por bloques (pocos miles de celdas: barato en memoria y en tiempo)
    idx = np.empty(len(q), dtype=int)
    for a in range(0, len(q), 2000):
        d = ((q[a:a + 2000, None, :] - celdas[None, :, :]) ** 2).sum(-1)
        idx[a:a + 2000] = d.argmin(1)
    out = valores[idx]
    out = pd.DataFrame(out).ewm(span=6).mean().to_numpy()  # suaviza los saltos entre celdas
    return out + rng.normal(0, 0.5, out.shape)


# --------------------------------------------------------------------------
# Temperaturas sintéticas: modelo térmico físico de primer orden (tipo red térmica simplificada)
# --------------------------------------------------------------------------
# Cada 30 s, cada zona cambia su temperatura según:
#   ΔT = a·(refrigerante − T) + b·(ambiente − T) + c·i² + d·ω + e·ω² + f·i²·ω
# (i² ~ pérdidas en el cobre, ω ~ pérdidas en el hierro y por rozamiento; i en cientos de A, ω en miles de rpm).
# Los coeficientes se ajustaron por mínimos cuadrados con las sesiones de ENTRENAMIENTO del dataset
# (`ajustar_modelo_termico`). Simulado sobre las sesiones de test, se equivoca entre 1,5 y 6 K: suficiente para
# generar temperaturas creíbles, pero es un modelo distinto del de ML desplegado en la API (y más simple).
PASO_TERMICO_S = 30
MODELO_TERMICO = {
    "pm": [
        0.01426,
        0.00716,
        0.05174,
        0.07365,
        0.00189,
        0.06239
    ],
    "stator_yoke": [
        0.08194,
        0.01035,
        0.37161,
        0.22147,
        -0.00978,
        0.02985
    ],
    "stator_tooth": [
        0.08243,
        0.01495,
        0.63834,
        0.27416,
        0.00197,
        0.0814
    ],
    "stator_winding": [
        0.10032,
        0.01783,
        1.21829,
        0.24687,
        0.02988,
        0.13431
    ]
}


def ajustar_modelo_termico(datos: pd.DataFrame, sesiones_excluidas=(60, 62, 74)) -> dict:
    """Ajusta los coeficientes de MODELO_TERMICO (mínimos cuadrados, un paso cada 30 s). Para reproducirlo."""
    paso = PASO_TERMICO_S * HZ
    filas = {t: ([], []) for t in MODELO_TERMICO}
    for pid, g in datos.groupby("profile_id"):
        if pid in sesiones_excluidas:
            continue
        g = g.iloc[::paso]
        i2 = ((g.i_d ** 2 + g.i_q ** 2) / 1e4).to_numpy()
        w = (np.abs(g.motor_speed) / 1e3).to_numpy()
        for t, (X, y) in filas.items():
            T = g[t].to_numpy()
            X.append(np.c_[g.coolant - T, g.ambient - T, i2, w, w ** 2, i2 * w][:-1])
            y.append(np.diff(T))
    return {t: np.linalg.lstsq(np.vstack(X), np.concatenate(y), rcond=None)[0].round(5).tolist()
            for t, (X, y) in filas.items()}


def temperaturas_sinteticas(df: pd.DataFrame) -> pd.DataFrame:
    """Simula las 4 temperaturas internas a 2 Hz con MODELO_TERMICO, partiendo de un motor frío
    (todas las zonas a la temperatura del refrigerante)."""
    i2 = ((df.i_d ** 2 + df.i_q ** 2) / 1e4).to_numpy()
    w = (np.abs(df.motor_speed) / 1e3).to_numpy()
    cool, amb = df.coolant.to_numpy(), df.ambient.to_numpy()
    escala = 1 / (PASO_TERMICO_S * HZ)  # los coeficientes son por paso de 30 s; aquí se avanza de muestra en muestra
    out = {}
    for t, (a, b, c, d, e, f) in MODELO_TERMICO.items():
        T = np.empty(len(df))
        T[0] = cool[0]
        for k in range(len(df) - 1):
            T[k + 1] = T[k] + escala * (a * (cool[k] - T[k]) + b * (amb[k] - T[k]) + c * i2[k] + d * w[k]
                                        + e * w[k] ** 2 + f * i2[k] * w[k])
        out[t] = T
    return pd.DataFrame(out, index=df.index).round(3)


def generar(nombre: str, minutos: float, tabla: pd.DataFrame, semilla: int = 0,
            con_temperaturas: bool = False) -> pd.DataFrame:
    """Un viaje sintético listo para subir a la pestaña «Subir un CSV» (mismas columnas que el dataset).
    Con `con_temperaturas=True` añade las 4 temperaturas sintéticas del modelo térmico físico."""
    esc = ESCENARIOS[nombre]
    rng = np.random.default_rng(semilla)
    vel, par = _perfil(esc, minutos, rng)
    el = _electricas(vel, par, tabla, rng)
    n = len(vel)
    t = np.arange(n) / (HZ * 3600)  # horas
    df = pd.DataFrame(el, columns=ELECTRICAS)
    df["motor_speed"], df["torque"] = vel, par
    df["coolant"] = esc["refrigerante"] + 0.5 * np.sin(2 * np.pi * t) + rng.normal(0, 0.05, n)
    df["ambient"] = esc["ambiente"] + 0.8 * t + rng.normal(0, 0.05, n)
    df["profile_id"] = esc["id"] + (10 if con_temperaturas else 0)  # 901-903 sin temperaturas; 911-913 con ellas
    df = df[COLUMNAS].round(4)
    if con_temperaturas:
        df = pd.concat([df, temperaturas_sinteticas(df)], axis=1)
    return df


def es_sintetico_con_temperaturas(profile_ids) -> bool:
    """Los viajes sintéticos con temperaturas llevan profile_id 911-913."""
    return any(911 <= int(p) <= 913 for p in pd.Series(profile_ids).unique())
