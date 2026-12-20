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
    # La dirección de la API solo hace falta en «Sensor en vivo», que es la única página que la usa
    if nav.title == "Sensor en vivo (BentoML)":
        st.session_state["api_url"] = st.text_input(
            "Dirección de la API del modelo", value=st.session_state.get("api_url", "http://localhost:3000"),
            help="El modelo final no se ejecuta dentro de esta app: lo sirve aparte una API hecha con BentoML "
                 "(`service.py`, se arranca con `bentoml serve service:SensorVirtual --port 3000`). Esta es la "
                 "dirección a la que la app le pide las predicciones. `localhost:3000` significa «en este mismo "
                 "ordenador, en el puerto 3000». Cámbiala solo si la API está en otro ordenador o en otro puerto.")
    st.caption("Analítica de Datos para la Industria · 2026/27\n\nIñigo Zubiaguirre · Ander Ormazabal · Iker Gamboa")

nav.run()
