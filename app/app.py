"""Aplicación Streamlit: Sensor virtual de temperatura para un motor PMSM.

Arranque (desde la carpeta raíz del proyecto):
    streamlit run app/app.py

Para la página «Sensor en vivo» hace falta la API de BentoML en otra terminal:
    bentoml serve service:SensorVirtual --port 3000
"""
import streamlit as st

st.set_page_config(
    page_title="Sensor virtual · Motor PMSM",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

paginas = {
    "Proyecto": [
        st.Page("paginas/inicio.py", title="Inicio", icon=":material/home:", default=True),
    ],
    "Análisis": [
        st.Page("paginas/exploracion.py", title="Exploración de datos", icon=":material/query_stats:"),
        st.Page("paginas/caracteristicas.py", title="Ingeniería de características", icon=":material/tune:"),
    ],
    "Modelos": [
        st.Page("paginas/entrenamiento.py", title="Entrenar y comparar", icon=":material/model_training:"),
        st.Page("paginas/evaluacion.py", title="Evaluación y benchmark", icon=":material/leaderboard:"),
        st.Page("paginas/decisiones.py", title="Decisiones: alarma térmica", icon=":material/warning:"),
    ],
    "Despliegue": [
        st.Page("paginas/sensor_vivo.py", title="Sensor en vivo (BentoML)", icon=":material/sensors:"),
    ],
    "Cierre": [
        st.Page("paginas/conclusiones.py", title="Conclusiones", icon=":material/flag:"),
    ],
}
nav = st.navigation(paginas)

with st.sidebar:
    st.caption("API de BentoML")
    st.session_state["api_url"] = st.text_input(
        "URL del servicio", value=st.session_state.get("api_url", "http://localhost:3000"),
        label_visibility="collapsed")
    st.caption("Analítica de Datos para la Industria · 2026/27\n\nIñigo Zubiaguirre · Ander Ormazabal · Iker Gamboa")

nav.run()
