"""Utilidades compartidas por las páginas de la app de Streamlit.

- Carga de datos y resultados con caché (para que la app sea fluida en
  ordenadores modestos).
- Estilo visual común de los gráficos (Plotly).
- Cliente de la API de BentoML.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from motortemp import config as C          # noqa: E402
from motortemp import features as F        # noqa: E402

# --------------------------------------------------------------------------
# Estilo
# --------------------------------------------------------------------------
INK = "#15181C"
PAPER = "#F4F1EA"
COPPER = "#C56A2D"
BLUE = "#2C5F8A"
GREY = "#8F969F"
RED = "#C0392B"
COLORES_T = {"pm": RED, "stator_yoke": "#4A515B", "stator_tooth": GREY, "stator_winding": COPPER}
COLORES_MODELOS = [COPPER, BLUE, "#4A515B", "#7A9E7E", "#B08BBB", "#D4A33B", GREY, RED]

pio.templates["motor"] = go.layout.Template(
    layout=dict(
        font=dict(family="Inter, Arial, sans-serif", size=13, color=INK),
        colorway=COLORES_MODELOS,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="#E3DDD1", zerolinecolor="#D5CDBE"),
        yaxis=dict(gridcolor="#E3DDD1", zerolinecolor="#D5CDBE"),
        margin=dict(l=10, r=10, t=95, b=10),
        title=dict(x=0, xanchor="left", y=0.985, yanchor="top", font=dict(size=16)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(size=12)),
    )
)
pio.templates.default = "plotly_white+motor"

CSS = f"""
<style>
.block-container {{padding-top: 3.6rem;}}
h1, h2, h3 {{letter-spacing: -0.3px;}}
.kicker {{font-family: 'JetBrains Mono', monospace; color: {COPPER}; font-size: 0.85rem;
          letter-spacing: 1px; text-transform: uppercase; margin-bottom: -0.6rem;}}
.nota {{background: #F1E4D6; border-left: 5px solid {COPPER}; padding: 0.8rem 1rem;
        border-radius: 2px; margin: 0.6rem 0 1rem 0;}}
div[data-testid="stMetric"] {{background: #FAF8F4; border: 1px solid #E3DDD1; padding: 0.7rem 0.9rem;}}
</style>
"""


def page_header(kicker: str, title: str, intro: str | None = None) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f'<p class="kicker">{kicker}</p>', unsafe_allow_html=True)
    st.title(title)
    if intro:
        st.markdown(intro)


def nota(texto: str) -> None:
    """Caja destacada para interpretar un resultado."""
    st.markdown(f'<div class="nota">{texto}</div>', unsafe_allow_html=True)


def label(c: str) -> str:
    return C.LABELS.get(c, c)


# --------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Cargando datos procesados…")
def load_features() -> pd.DataFrame:
    """Datos con variables ya calculadas (0,5 Hz). Los genera el notebook;
    si no existen, se calculan aquí a partir del CSV original."""
    if C.FEATURES_PARQUET.exists():
        return pd.read_parquet(C.FEATURES_PARQUET)
    if not C.RAW_CSV.exists():
        st.error(f"No se encuentra {C.RAW_CSV}. Descarga el dataset de Kaggle y cópialo en la carpeta data/.")
        st.stop()
    df, _ = F.clean(F.load_raw(C.RAW_CSV))
    out = F.build_features(df, downsample=C.DOWNSAMPLE)
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(C.FEATURES_PARQUET, index=False)
    return out


@st.cache_data(show_spinner="Cargando la sesión a 2 Hz…")
def load_session_raw(profile_id: int) -> pd.DataFrame:
    """Una sesión completa a la resolución original (2 Hz), leída del CSV.
    Se usa en el modo tiempo real y para recalcular EWMA con otras ventanas."""
    raw_pq = C.PROCESSED_DIR / "raw_2hz.parquet"
    if raw_pq.exists():   # rápido: el notebook guarda los datos limpios en parquet
        return pd.read_parquet(raw_pq, filters=[(C.SESSION, "==", profile_id)]).reset_index(drop=True)
    if not C.RAW_CSV.exists():
        return pd.DataFrame()
    it = pd.read_csv(C.RAW_CSV, chunksize=200_000, dtype={c: "float32" for c in C.INPUTS + C.TARGETS})
    parts = [ch[ch[C.SESSION] == profile_id] for ch in it]
    return pd.concat(parts).reset_index(drop=True)


@st.cache_data
def load_results() -> dict | None:
    if C.RESULTS_JSON.exists():
        return json.loads(C.RESULTS_JSON.read_text(encoding="utf-8"))
    return None


@st.cache_data
def load_test_predictions() -> pd.DataFrame | None:
    p = C.ARTIFACTS_DIR / "predicciones_test.parquet"
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data
def load_csv_artifact(name: str) -> pd.DataFrame | None:
    p = C.ARTIFACTS_DIR / name
    return pd.read_csv(p, index_col=0) if p.exists() else None


def session_minutes(n: int, downsample: int = C.DOWNSAMPLE) -> np.ndarray:
    return np.arange(n) * downsample / C.SAMPLE_RATE_HZ / 60


# --------------------------------------------------------------------------
# Motor animado (simulación de recogida de datos en directo)
# --------------------------------------------------------------------------
# Escala de color fija para las temperaturas (°C): siempre la misma, para que
# los colores se puedan comparar entre instantes y sesiones.
T_MIN, T_MAX = 20.0, 130.0
_STOPS = [(20, (44, 62, 122)), (45, (44, 138, 138)), (65, (232, 197, 71)),
          (85, (232, 144, 79)), (105, (192, 57, 43)), (130, (107, 15, 26))]


def temp_color(t: float | None) -> str:
    """Color de una temperatura según la escala fija (gris si aún no hay dato)."""
    if t is None or np.isnan(t):
        return "#B4BAC2"
    t = float(np.clip(t, T_MIN, T_MAX))
    for (t0, c0), (t1, c1) in zip(_STOPS, _STOPS[1:]):
        if t <= t1:
            a = (t - t0) / (t1 - t0)
            r, g, b = (round(c0[k] + a * (c1[k] - c0[k])) for k in range(3))
            return f"#{r:02X}{g:02X}{b:02X}"
    return "#6B0F1A"


def motor_html(lecturas: dict | None, estimadas: dict | None, medidas: dict | None,
               angulo: float = 0.0, alarma: bool = False, limite: float = 80.0,
               transmitiendo: bool = True) -> str:
    """Dibuja (SVG + CSS) un corte del motor que gira y «emite» telemetría.

    - El rotor gira con una velocidad visual proporcional a la velocidad real.
      `angulo` es el ángulo acumulado, para que el giro continúe sin saltos
      cada vez que la página redibuja el motor.
    - Cada zona se colorea con la temperatura ESTIMADA por la API (4 valores,
      uno por zona: no es un mapa térmico real, cada zona tiene un color uniforme).
    - Los puntos de los sensores parpadean y una línea animada lleva los datos
      hacia la API, para representar la recogida de datos.
    """
    L = lecturas or {}
    E = estimadas or {}
    Mm = medidas or {}
    cx, cy = 372, 300
    R_YUGO, R_DEV, R_DIENTE_IN, R_ROTOR = 207, 169, 105, 99
    vel = float(L.get("motor_speed", 0.0))
    rev_s = min(2.0, max(0.0, vel) / 6000 * 2.0)          # vueltas por segundo visuales
    dur = 1.0 / rev_s if rev_s > 0.02 else 0.0
    giro = (f"animation: giro {dur:.3f}s linear infinite;" if dur else "")
    a0 = angulo % 360

    c_yoke = temp_color(E.get("stator_yoke"))
    c_tooth = temp_color(E.get("stator_tooth"))
    c_wind = temp_color(E.get("stator_winding"))
    c_pm = temp_color(E.get("pm"))

    dientes = "".join(
        f"<rect x='{cx - 14}' y='{cy - R_DEV}' width='28' height='{R_DEV - R_DIENTE_IN + 2}' rx='3' fill='{c_tooth}' "
        f"stroke='#15181C' stroke-opacity='.25' transform='rotate({k * 30} {cx} {cy})'/>" for k in range(12))
    imanes = "".join(
        f"<rect x='{cx - 22}' y='{cy - 94}' width='44' height='17' rx='3' fill='{c_pm}' "
        f"stroke='#15181C' stroke-width='1.5' transform='rotate({k * 45} {cx} {cy})'/>" for k in range(8))
    radios = "".join(
        f"<line x1='{cx}' y1='{cy}' x2='{cx}' y2='{cy - 72}' stroke='#4A515B' stroke-width='3' "
        f"transform='rotate({k * 90 + 22.5} {cx} {cy})'/>" for k in range(4))

    def fmt(v, unidad, dec=0):
        return "—" if v is None else f"{v:,.{dec}f} {unidad}".replace(",", " ")

    i_s = (float(np.hypot(L["i_d"], L["i_q"])) if "i_d" in L else None)
    u_s = (float(np.hypot(L["u_d"], L["u_q"])) if "u_d" in L else None)
    sensores = [("Inversor · corriente", fmt(i_s, "A")), ("Inversor · tensión", fmt(u_s, "V")),
                ("Encoder · velocidad", fmt(L.get("motor_speed"), "rpm")), ("Par", fmt(L.get("torque"), "N·m")),
                ("Refrigerante", fmt(L.get("coolant"), "°C", 1)), ("Ambiente", fmt(L.get("ambient"), "°C", 1))]
    pulso = "animation: pulso 0.9s ease-in-out infinite;" if transmitiendo else ""
    s_svg = "<text x='12' y='70' font-size='12' letter-spacing='1' fill='#2C8A8A'>SENSORES DEL MOTOR · 2 Hz</text>"
    for i, (et, val) in enumerate(sensores):
        y = 112 + i * 78
        by = float(np.clip(y, cy - 175, cy + 175))
        bx = cx - float(np.sqrt(R_YUGO ** 2 - (by - cy) ** 2))
        s_svg += (f"<line x1='150' y1='{y}' x2='{bx:.1f}' y2='{by:.1f}' stroke='#9AA0A8' stroke-dasharray='3 4'/>"
                  f"<circle cx='{bx:.1f}' cy='{by:.1f}' r='6' fill='#2C8A8A' style='{pulso} animation-delay:{i * 0.15:.2f}s'/>"
                  f"<text x='12' y='{y - 10}' font-size='12' fill='#6B727C'>{et}</text>"
                  f"<text x='12' y='{y + 10}' font-size='16' font-weight='600' fill='#15181C'>{val}</text>")

    filas_t = ""
    for j, (t, nombre) in enumerate([("pm", "Imanes (rotor)"), ("stator_winding", "Devanado"),
                                     ("stator_tooth", "Dientes"), ("stator_yoke", "Yugo")]):
        y = 268 + j * 46
        est, med = E.get(t), Mm.get(t)
        filas_t += (f"<rect x='648' y='{y - 16}' width='18' height='18' rx='3' fill='{temp_color(est)}'/>"
                    f"<text x='676' y='{y - 2}' font-size='14' fill='#15181C'>{nombre}</text>"
                    f"<text x='848' y='{y - 2}' font-size='15' font-weight='600' text-anchor='end' fill='#15181C'>"
                    f"{fmt(est, '°C', 1)}</text>"
                    f"<text x='930' y='{y - 2}' font-size='13' text-anchor='end' fill='#6B727C'>{fmt(med, '°C', 1)}</text>")

    grad = "".join(f"<stop offset='{(t - T_MIN) / (T_MAX - T_MIN):.3f}' stop-color='{temp_color(t)}'/>"
                   for t, _ in _STOPS)
    borde = "#C0392B" if alarma else "#15181C"
    estado = (f"<rect x='640' y='470' width='292' height='40' rx='8' fill='{'#C0392B' if alarma else '#2E6B3F'}'/>"
              f"<text x='786' y='496' font-size='15' font-weight='600' text-anchor='middle' fill='#FFFFFF'>"
              f"{'⚠ ALARMA · imanes ≥ ' + format(limite, '.0f') + ' °C' if alarma else '✓ Funcionamiento normal'}</text>")
    flujo = ("<path d='M 588 300 H 632' stroke='#C56A2D' stroke-width='3' stroke-dasharray='8 8' fill='none' "
             f"style='{'animation: flujo 0.6s linear infinite;' if transmitiendo else ''}'/>"
             "<text x='610' y='288' font-size='11' text-anchor='middle' fill='#C56A2D'>→ API</text>")

    return f"""
<div style="width:100%;max-width:1100px;margin:auto">
<style>
@keyframes giro {{ from {{ transform: rotate({a0:.1f}deg); }} to {{ transform: rotate({a0 + 360:.1f}deg); }} }}
@keyframes pulso {{ 0%,100% {{ opacity: .25; }} 50% {{ opacity: 1; }} }}
@keyframes flujo {{ to {{ stroke-dashoffset: -16; }} }}
.rotor {{ transform-box: view-box; transform-origin: {cx}px {cy}px; transform: rotate({a0:.1f}deg); {giro} }}
</style>
<svg viewBox="0 0 960 600" xmlns="http://www.w3.org/2000/svg" role="img"
     aria-label="Motor animado con las temperaturas estimadas por el sensor virtual"
     style="width:100%;height:auto;font-family:Inter,Arial,sans-serif">
  <defs><linearGradient id="escala" x1="0" x2="1">{grad}</linearGradient></defs>
  <!-- estátor: yugo, devanado (cobre entre dientes) y dientes -->
  <circle cx="{cx}" cy="{cy}" r="{R_YUGO}" fill="{c_yoke}" stroke="{borde}" stroke-width="{6 if alarma else 2}"/>
  <circle cx="{cx}" cy="{cy}" r="{R_DEV}" fill="{c_wind}" stroke="#15181C" stroke-opacity=".3"/>
  {dientes}
  <circle cx="{cx}" cy="{cy}" r="{R_DIENTE_IN}" fill="#F4F1EA"/>
  <!-- rotor (gira) -->
  <g class="rotor">
    <circle cx="{cx}" cy="{cy}" r="{R_ROTOR}" fill="#8F969F"/>
    {radios}
    {imanes}
    <circle cx="{cx}" cy="{cy}" r="23" fill="#15181C"/>
    <rect x="{cx - 4}" y="{cy - 23}" width="8" height="15" fill="#F4F1EA"/>
  </g>
  {s_svg}
  {flujo}
  <!-- panel de telemetría -->
  <text x="640" y="200" font-size="12" letter-spacing="1" fill="#C56A2D">SENSOR VIRTUAL · RESPUESTA DE LA API</text>
  <text x="640" y="228" font-size="12" fill="#6B727C">Zona</text>
  <text x="848" y="228" font-size="12" text-anchor="end" fill="#6B727C">Estimada</text>
  <text x="930" y="228" font-size="12" text-anchor="end" fill="#6B727C">Medida*</text>
  {filas_t}
  {estado}
  <rect x="640" y="538" width="292" height="12" rx="3" fill="url(#escala)"/>
  <text x="640" y="568" font-size="11" fill="#6B727C">{T_MIN:.0f} °C</text>
  <text x="932" y="568" font-size="11" text-anchor="end" fill="#6B727C">{T_MAX:.0f} °C</text>
  <text x="786" y="590" font-size="10.5" text-anchor="middle" fill="#6B727C">*medida del banco de pruebas: la API no la ve</text>
</svg></div>"""


# --------------------------------------------------------------------------
# Ciclos de trabajo sintéticos (para el simulador y el mapa de operación segura)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def vecinos_electricos():
    """Modelo de vecinos más cercanos: para un punto (velocidad, par) devuelve las
    tensiones y corrientes típicas MEDIDAS en ese punto (mediana de 50 vecinos)."""
    from sklearn.neighbors import NearestNeighbors
    smp = load_features().sample(80_000, random_state=0)
    Z = np.c_[smp["motor_speed"] / 6000, smp["torque"] / 250]
    return NearestNeighbors(n_neighbors=50).fit(Z), smp[["u_d", "u_q", "i_d", "i_q"]].reset_index(drop=True)


def electrica_tipica(vel: float, par: float) -> pd.Series:
    nn, elec = vecinos_electricos()
    _, idx = nn.kneighbors([[vel / 6000, par / 250]])
    return elec.iloc[idx[0]].median()


def ciclo_trabajo(tramos: list[tuple[float, float, float]], cool: float, amb: float) -> pd.DataFrame:
    """Secuencia a 2 Hz a partir de tramos (minutos, velocidad, par), con el
    refrigerante y el ambiente constantes. Lista para enviar a /predict_profile."""
    partes = []
    for minutos, vel, par in tramos:
        n = int(minutos * 60 * C.SAMPLE_RATE_HZ)
        e = electrica_tipica(vel, par)
        partes.append(pd.DataFrame({"u_d": e["u_d"], "u_q": e["u_q"], "i_d": e["i_d"], "i_q": e["i_q"],
                                    "motor_speed": vel, "torque": par, "coolant": cool, "ambient": amb},
                                   index=range(n)))
    return pd.concat(partes, ignore_index=True)


# --------------------------------------------------------------------------
# Cliente de la API de BentoML
# --------------------------------------------------------------------------
DEFAULT_API = "http://localhost:3000"


def api_url() -> str:
    return st.session_state.get("api_url", DEFAULT_API)


def api_post(endpoint: str, payload: dict, timeout: float = 60):
    """POST a la API. Devuelve (json, None) o (None, mensaje de error)."""
    try:
        r = requests.post(f"{api_url()}/{endpoint}", json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, ("No hay conexión con la API. Arráncala en otra terminal con "
                      "`bentoml serve service:SensorVirtual --port 3000` desde la carpeta del proyecto.")
    except Exception as e:  # noqa: BLE001
        return None, f"Error de la API: {e}"


def api_status():
    data, err = api_post("info", {}, timeout=3)
    return data, err


def to_records(df: pd.DataFrame) -> list[dict]:
    return df[C.INPUTS].astype(float).to_dict(orient="records")
