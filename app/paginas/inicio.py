"""Página de inicio: qué problema resolvemos y cómo está organizada la app."""
import plotly.graph_objects as go
import streamlit as st

import utils as U
from utils import C

U.page_header(
    "Proyecto final · Analítica de Datos para la Industria",
    "Sensor virtual de temperatura para un motor eléctrico",
    "Estimamos en tiempo real la temperatura **interna** de un motor de coche eléctrico "
    "(imanes del rotor y tres zonas del estátor) usando solo las señales que su control ya mide. "
    "Medir dentro del rotor es caro e inviable en serie, así que hoy los motores se **sobredimensionan** por seguridad.",
)

df = U.load_features()
res = U.load_results()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Mediciones (2 Hz)", f"{len(df) * C.DOWNSAMPLE / 1e6:.2f} M")
c2.metric("Sesiones de ensayo", df[C.SESSION].nunique())
c3.metric("Horas registradas", f"{len(df) * C.DOWNSAMPLE / C.SAMPLE_RATE_HZ / 3600:.0f} h")
if res:
    mt = res["metricas_final"]["Media"]
    c4.metric("Error del modelo final (MSE)", f"{mt['MSE (K²)']:.2f} K²",
              delta=f"{mt['MSE (K²)'] - C.OBJETIVO_MINIMO_MSE:+.2f} vs objetivo", delta_color="inverse")
else:
    c4.metric("Modelo final", "sin entrenar", help="Ejecuta el notebook para generar los resultados.")

st.subheader("Cómo funciona")
fig = go.Figure()
pasos = [
    ("8 señales del control", "tensión, corriente,\nvelocidad, par,\nrefrigerante, ambiente", U.BLUE),
    ("Memoria térmica", "medias móviles\nexponenciales (EWMA)\nde 11 a 79 min", U.GREY),
    ("Modelo", "red neuronal\nmultisalida", U.INK),
    ("4 temperaturas", "imanes · yugo ·\ndientes · devanado", U.COPPER),
    ("Decisión", "alarma de\nsobretemperatura", U.RED),
]
for i, (t, d, col) in enumerate(pasos):
    x0 = i * 2.2
    fig.add_shape(type="rect", x0=x0, x1=x0 + 1.8, y0=0, y1=1.4, fillcolor=col, line=dict(width=0))
    fig.add_annotation(x=x0 + 0.9, y=1.05, text=f"<b>{t}</b>", showarrow=False, font=dict(color="white", size=14))
    fig.add_annotation(x=x0 + 0.9, y=0.5, text=d.replace("\n", "<br>"), showarrow=False,
                       font=dict(color="#F4F1EA", size=12))
    if i < len(pasos) - 1:
        fig.add_annotation(x=x0 + 2.15, y=0.7, ax=x0 + 1.85, ay=0.7, xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=2, arrowwidth=2, arrowcolor=U.INK, text="")
fig.update_xaxes(visible=False, range=[-0.1, 10.7]); fig.update_yaxes(visible=False, range=[-0.1, 1.5])
fig.update_layout(height=190, margin=dict(l=0, r=0, t=0, b=0))
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

col_a, col_b = st.columns([3, 2])
with col_a:
    st.subheader("Recorrido por la aplicación")
    st.markdown("""
| Página | Qué puedes hacer |
|---|---|
| **Exploración de datos** | Ver cualquier sesión en el tiempo, distribuciones, correlaciones y puntos de operación |
| **Ingeniería de características** | Mover la ventana de la media móvil y ver cómo «aparece» la inercia térmica; PCA y relevancia |
| **Entrenar y comparar** | Elegir modelos, variables e hiperparámetros, entrenar y comparar en sesiones nunca vistas |
| **Evaluación y benchmark** | Resultados del notebook frente a lo mejor publicado con este dataset |
| **Decisiones: alarma térmica** | Elegir límite y margen de seguridad y ver detecciones y falsas alarmas |
| **Sensor en vivo (BentoML)** | Consultar el modelo desplegado: punto de operación, CSV o simulación en tiempo real |
""")
with col_b:
    st.subheader("Objetivos fijados")
    st.markdown(f"""
* **Mínimo:** MSE medio < **{C.OBJETIVO_MINIMO_MSE} K²** (mejorar la regresión lineal publicada, 4,47 K²).
* **Meta:** acercarse a **{C.OBJETIVO_META_MSE:.0f} K²** (red neuronal térmica, 2,87 K²) con **error máximo < {C.OBJETIVO_MAX_ERR:.0f} K** y un modelo pequeño.
* **Validación honesta:** siempre con **sesiones enteras** que el modelo no ha visto.
""")
    info, err = U.api_status()
    if info:
        st.success(f"API de BentoML conectada · modelo **{info['modelo']}** ({info['version']})")
    else:
        st.info("La API de BentoML no está arrancada. Solo la necesita la página *Sensor en vivo*.")

st.caption("Datos: W. Kirchgässner et al., *Electric Motor Temperature*, Kaggle (Universidad de Paderborn). "
           "Benchmark: Kirchgässner, Wallscheid y Böcker, *Thermal neural networks*, EAAI 117 (2023).")
