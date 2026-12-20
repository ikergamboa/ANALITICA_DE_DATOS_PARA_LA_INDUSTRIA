"""Mapa de la aplicación: etapas → páginas → apartados.

Es la única fuente de esta información. La usan:
- Inicio, para dibujar el recorrido por la aplicación.
- Cada página, para mostrar al principio su guía visual (`mostrar_guia`).
"""
import streamlit as st

from utils import BLUE, COPPER, INK

ETAPAS = {  # etapa del menú → (color, para qué sirve)
    "Análisis": (BLUE, "Conocer los datos"),
    "Modelos": (COPPER, "Construir y juzgar el modelo"),
    "Despliegue": ("#2C8A8A", "Usar el modelo"),
    "Cierre": (INK, "Sacar conclusiones"),
}

# Cada apartado: (nombre, qué hace, "entra aquí si quieres…"). `tipo` indica cómo se llega a ellos.
PAGINAS = {
    "paginas/exploracion.py": dict(
        etapa="Análisis", titulo="Exploración de datos", icono=":material/query_stats:", tipo="pestañas",
        para="De dónde salen los datos y cómo se comporta el motor.",
        apartados=[
            ("Banco de pruebas", "el ensayo animado, con las medidas reales de cualquier instante",
             "saber de dónde sale cada dato y qué mide cada sensor"),
            ("Sesiones en el tiempo", "cualquier sesión señal a señal, y la duración de todas",
             "ver cómo evoluciona un ensayo concreto"),
            ("Distribuciones y calidad", "cómo se reparten los valores, nulos, atípicos y estadística descriptiva",
             "comprobar que los datos están limpios"),
            ("Correlaciones", "qué variables se mueven juntas: matriz y dispersión",
             "ver qué variables van juntas"),
            ("Puntos de operación", "mapa velocidad–par coloreado por temperatura",
             "ver si la velocidad y el par bastan para saber la temperatura"),
        ]),
    "paginas/caracteristicas.py": dict(
        etapa="Análisis", titulo="Ingeniería de características", icono=":material/tune:", tipo="pestañas",
        para="Cómo convertimos señales instantáneas en memoria térmica.",
        apartados=[
            ("Medias móviles (EWMA)", "mueve la ventana y mira cómo aparece la inercia térmica",
             "entender por qué usamos medias móviles y de qué ventana"),
            ("Relevancia de variables", "qué variables informan más: información mutua y permutación",
             "saber qué variables pesan más en la temperatura"),
            ("PCA", "varianza explicada, proyección y si reducir dimensiones ayuda",
             "ver si se puede reducir el número de variables"),
        ]),
    "paginas/entrenamiento.py": dict(
        etapa="Modelos", titulo="Entrenar y comparar", icono=":material/model_training:", tipo="secciones",
        para="Entrena tus propios modelos y compáralos en sesiones nunca vistas.",
        apartados=[
            ("Configuración", "elige modelos, variables, ventanas y sesiones de test",
             "decidir qué entrenar (formulario de arriba)"),
            ("Hiperparámetros", "ajusta cada modelo antes de entrenar",
             "cambiar los ajustes de cada modelo (desplegable del formulario)"),
            ("Resultados en test", "error por temperatura y precisión frente a tamaño",
             "ver qué modelo gana, tras pulsar «Entrenar y evaluar»"),
            ("Estimación frente a medida", "curvas, histograma del error y dónde falla",
             "ver dónde se equivoca cada modelo"),
            ("Historial", "tus experimentos de la sesión, descargables en CSV",
             "comparar varios entrenamientos seguidos"),
        ]),
    "paginas/evaluacion.py": dict(
        etapa="Modelos", titulo="Evaluación y benchmark", icono=":material/leaderboard:", tipo="secciones",
        para="El modelo final frente a los demás y frente a lo publicado.",
        apartados=[
            ("Modelo final", "error medio, error máximo y tamaño del ensemble de 5 redes",
             "conocer las cifras del modelo elegido"),
            ("Por qué estas métricas", "MSE, error máximo y detección: qué mide cada una",
             "entender por qué medimos así"),
            ("Comparativa con lo publicado", "frente a los mejores modelos de la literatura",
             "saber si estamos al nivel del estado del arte"),
            ("Seis modelos de partida", "del más sencillo al más complejo, zona a zona",
             "comparar todos los modelos"),
            ("Validación por sesiones", "la fuga de datos de mezclar filas al azar",
             "entender por qué validamos con sesiones enteras"),
            ("Estimación frente a medida", "medido frente a estimado y error en el tiempo",
             "ver el modelo funcionando en las sesiones de test"),
        ]),
    "paginas/decisiones.py": dict(
        etapa="Modelos", titulo="Decisiones: alarma térmica", icono=":material/warning:", tipo="pestañas",
        para="Qué decisiones permite tomar el modelo.",
        apartados=[
            ("Alarma", "excesos detectados, falsas alarmas, matriz de confusión y ROC",
             "ver cuándo saltaría la alarma con un límite y un margen"),
            ("Margen por modelo", "cuánto margen necesita cada modelo para ir seguro",
             "saber cuánto margen exige cada modelo"),
            ("Dos coches", "dos coches iguales en el mismo viaje; solo cambia el modelo que adivina la temperatura",
             "ver cuántos minutos de potencia se pierden sin necesidad por usar un modelo peor"),
            ("Mapa de operación segura", "minutos hasta la alarma para cada velocidad y par (usa la API)",
             "saber cuánto aguanta el motor en cada punto de trabajo"),
        ]),
    "paginas/sensor_vivo.py": dict(
        etapa="Despliegue", titulo="Sensor en vivo (BentoML)", icono=":material/sensors:", tipo="pestañas",
        para="Prueba el modelo desplegado como API.", api=True,
        apartados=[
            ("¿Qué pasaría si…?", "elige un punto de trabajo y mira cómo se calentaría",
             "simular un uso concreto del motor"),
            ("Subir un CSV", "manda a la API un viaje entero: uno real, uno sintético (con o sin temperaturas) o uno tuyo",
             "comprobar si acierta (viaje real) o ver qué haría en situaciones nuevas (viajes sintéticos)"),
            ("Tiempo real", "motor, coche y cuadro de mandos alimentados por la API",
             "ver el sensor virtual funcionando en directo"),
            ("Documentación de la API", "el manual de la API: sus 5 funciones, dónde las usa la app y cómo llamarlas",
             "usar el sensor virtual desde otro programa (por ejemplo, el de un coche)"),
        ]),
    "paginas/conclusiones.py": dict(
        etapa="Cierre", titulo="Conclusiones", icono=":material/flag:", tipo="secciones",
        para="¿Hemos resuelto el problema?",
        apartados=[
            ("El problema", "qué resolvemos y si lo hemos conseguido",
             "tener la respuesta corta del proyecto"),
            ("Objetivos", "los 9, uno a uno, con su estado y dónde comprobarlo",
             "saber qué objetivos se cumplen"),
            ("Hipótesis", "H1, H2 y H3 con los gráficos que las contrastan",
             "ver qué hipótesis se confirman"),
            ("Aprendido y recomendaciones", "lo que nos llevamos, qué haría falta para un coche real y los límites",
             "tener la lectura crítica del proyecto"),
        ]),
}


def numero_pagina(fichero: str) -> int:
    return list(PAGINAS).index(fichero) + 1


def mostrar_guia(fichero: str):
    """Guía visual al principio de una página: qué hace y en qué apartado encontrar cada cosa."""
    p = PAGINAS[fichero]
    n = numero_pagina(fichero)
    color = ETAPAS[p["etapa"]][0]
    etapa_n = list(ETAPAS).index(p["etapa"]) + 1
    como = ("Cada apartado es una <b>pestaña</b>: haz clic en su nombre, justo debajo."
            if p["tipo"] == "pestañas" else
            "Los apartados están <b>uno debajo de otro</b>: baja por la página para llegar a ellos.")
    tarjetas = "".join(
        f"<div style='background:#fff;border:1px solid {color}33;border-top:4px solid {color};"
        f"border-radius:10px;padding:10px 12px'>"
        f"<div style='display:flex;align-items:center;gap:8px;margin-bottom:6px'>"
        f"<span style='flex:none;font-size:.72rem;font-weight:700;color:#fff;background:{color};border-radius:6px;"
        f"padding:2px 6px'>{n}.{k}</span><span style='font-weight:700;font-size:.92rem;line-height:1.2'>{nombre}"
        f"</span></div><div style='font-size:.78rem;color:{color};font-weight:600;margin-bottom:2px'>"
        f"Entra aquí para…</div><div style='font-size:.85rem;line-height:1.3'>{pregunta}</div>"
        f"<div style='font-size:.76rem;color:#6B727C;margin-top:4px;line-height:1.3'>{que}</div></div>"
        for k, (nombre, que, pregunta) in enumerate(p["apartados"], 1))
    n_ap = len(p["apartados"])
    cols = n_ap if n_ap <= 5 else 3  # todas en una fila; con 6, dos filas de 3
    api = ("<span style='background:#ffffff33;border-radius:999px;padding:2px 10px;font-size:.75rem;"
           "margin-left:8px'>● necesita la API de BentoML</span>" if p.get("api") else "")
    st.markdown(
        f"<div style='background:linear-gradient(135deg,{color}14,{color}06);border:1px solid {color}30;"
        f"border-radius:16px;padding:14px 16px;margin:4px 0 18px 0'>"
        f"<div style='display:flex;align-items:center;gap:12px;background:{color};color:#fff;border-radius:12px;"
        f"padding:10px 14px'>"
        f"<div style='flex:none;width:38px;height:38px;border-radius:50%;background:#ffffff26;display:flex;"
        f"align-items:center;justify-content:center;font-weight:800;font-size:1.1rem'>{n}</div>"
        f"<div><div style='font-size:.72rem;letter-spacing:.1em;opacity:.85'>ETAPA {etapa_n} · "
        f"{p['etapa'].upper()} · PÁGINA {n} DE {len(PAGINAS)}{api}</div>"
        f"<div style='font-size:1.02rem;font-weight:600'>Qué hace esta página: {p['para']}</div></div></div>"
        f"<div style='font-size:.85rem;color:#4A515B;margin:10px 2px 8px 2px'>"
        f"<b>¿Qué buscas?</b> {como}</div>"
        f"<div style='display:grid;grid-template-columns:repeat({cols},minmax(0,1fr));gap:10px'>{tarjetas}</div></div>",
        unsafe_allow_html=True)


def leer(muestra: str, como: str, dice: str, vertical: bool = False, titulo: str | None = None,
         separar: bool = True):
    """Franja de lectura rápida encima de un gráfico: qué muestra, cómo leerlo y qué te dice.

    `titulo` (opcional) nombra la visualización a la que se refiere, útil cuando hay varias seguidas.
    """
    partes = [("QUÉ MUESTRA", "👁", BLUE, muestra), ("CÓMO LEERLO", "🔎", COPPER, como),
              ("QUÉ TE DICE", "💡", "#2E8B57", dice)]
    celdas = "".join(
        f"<div style='background:{c}0F;border-top:3px solid {c};border-radius:8px;padding:7px 10px'>"
        f"<div style='font-size:.68rem;letter-spacing:.08em;font-weight:700;color:{c};margin-bottom:2px'>"
        f"{ic} {t}</div><div style='font-size:.82rem;line-height:1.35;color:#2B3038'>{txt}</div></div>"
        for t, ic, c, txt in partes)
    cab = (f"<div style='font-size:1rem;font-weight:600;color:{INK};margin-bottom:8px'>{titulo}</div>"
           if titulo else "")
    st.markdown(f"<div style='margin:{22 if separar else 8}px 0 10px 0'>{cab}<div style='display:grid;"
                f"grid-template-columns:repeat({1 if vertical else 3},minmax(0,1fr));gap:8px'>{celdas}</div></div>",
                unsafe_allow_html=True)


def titulo_grafico(texto: str):
    """Título de un gráfico, dibujado fuera de la figura para poder poner debajo su explicación."""
    st.markdown(f"<div style='font-size:1rem;font-weight:600;color:{INK};margin:22px 0 0 0'>{texto}</div>",
                unsafe_allow_html=True)


def grafico(fig, muestra: str, como: str, dice: str, vertical: bool = False, destino=None, **kwargs):
    """Título del gráfico → lectura rápida → gráfico.

    Saca el título de la figura de Plotly y lo pinta encima de la explicación, de modo que la
    explicación queda entre el título y el gráfico. `destino` permite dibujar en un hueco (st.empty).
    """
    titulo = fig.layout.title.text
    if titulo:
        titulo_grafico(titulo)
    # sin título dentro sobra el hueco superior; se respeta un margen mayor si la figura lo pide (p. ej., leyenda arriba)
    fig.update_layout(title_text=None, margin=dict(t=max(55, fig.layout.margin.t or 0)))
    leer(muestra, como, dice, vertical=vertical, separar=not titulo)
    (destino or st).plotly_chart(fig, **{"width": "stretch", **kwargs})
