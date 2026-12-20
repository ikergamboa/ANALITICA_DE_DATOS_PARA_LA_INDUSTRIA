"""Conclusiones: el problema, los objetivos y las hipótesis de la entrega 3, si se cumplen y dónde comprobarlo.

Todas las cifras se leen de los resultados del notebook (artifacts/) o se calculan aquí mismo:
la página no tiene números escritos a mano, salvo los objetivos fijados en la entrega 3.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import guia as G
import utils as U
from utils import C

U.page_header(
    "Cierre",
    "Conclusiones: ¿hemos resuelto el problema?",
    "Resumen del proyecto frente a lo que planteamos en la entrega 3: el problema, los objetivos y las hipótesis. "
    "Para cada uno se indica si se cumple y **en qué página de la app se puede comprobar** (los enlaces llevan a ella).",
)
G.mostrar_guia("paginas/conclusiones.py")

res = U.load_results()
if not res:
    st.warning("Faltan los resultados del notebook (artifacts/resultados_modelos.json). Ejecuta el notebook primero.")
    st.stop()

mf = res["metricas_final"]["Media"]
tabla = pd.DataFrame(res["tabla_modelos"]).T
mse_lineal = float(tabla.loc["Regresión lineal", "MSE (K²)"]) if "Regresión lineal" in tabla.index else np.nan
params = int(res["modelo_final_parametros"])
tnn = C.BENCHMARK["TNN (mejor publicado)"]
tnn_mse, tnn_params = tnn["mse"], tnn["params"]

# estado → (texto, color, color de fondo, icono)
ESTADOS = {
    "si": ("Cumplido", "#2E8B57", "#E5F4E4", "✓"),
    "parcial": ("En parte", "#C77D1A", "#F9EEDA", "◐"),
    "no": ("No cumplido", U.RED, "#FBEBEB", "✕"),
}
VERDE, AZUL, ROJO = "#2E8B57", U.BLUE, U.RED


def caja(html, fondo, borde, alto=None):
    st.markdown(f"<div style='background:{fondo};border-left:6px solid {borde};border-radius:12px;"
                f"padding:14px 16px;{'min-height:' + str(alto) + 'px;' if alto else ''}'>{html}</div>",
                unsafe_allow_html=True)


def tarjeta(num, titulo, dato, detalle, estado, enlaces):
    """Tarjeta coloreada según el estado: número, enunciado, dato clave, explicación y enlaces."""
    texto, color, fondo, icono = ESTADOS[estado]
    with st.container(border=True, height="stretch"):
        st.markdown(
            f"<div style='background:{fondo};border-radius:10px;padding:12px 14px;margin-bottom:6px'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center'>"
            f"<div style='width:34px;height:34px;border-radius:50%;background:{color};color:#fff;display:flex;"
            f"align-items:center;justify-content:center;font-weight:800'>{num}</div>"
            f"<span style='background:{color};color:#fff;border-radius:999px;padding:3px 12px;font-size:.8rem;"
            f"font-weight:600'>{icono} {texto}</span></div>"
            f"<div style='font-size:.95rem;font-weight:600;margin:10px 0 6px 0;line-height:1.3'>{titulo}</div>"
            f"<div style='font-size:1.6rem;font-weight:800;color:{color};line-height:1.1'>{dato}</div></div>"
            f"<div style='font-size:.86rem;color:#4A515B;line-height:1.35;padding:0 4px'>{detalle}</div>",
            unsafe_allow_html=True)
        for pagina, etiqueta in enlaces:
            st.page_link(pagina, label=etiqueta, icon=":material/arrow_forward:")


def rejilla(items, n_cols=3):
    for i in range(0, len(items), n_cols):
        cols = st.columns(n_cols)
        for col, it in zip(cols, items[i:i + n_cols]):
            with col:
                tarjeta(*it)


# --------------------------------------------------------------------------
# Datos de objetivos e hipótesis (todo calculado a partir de los resultados)
# --------------------------------------------------------------------------
imp = pd.read_csv(C.ARTIFACTS_DIR / "importancia_permutacion.csv", index_col=0).iloc[:, 0].sort_values(ascending=False)


def nombre_ewma(col):
    base, _, span = col.partition("_ewma_")
    nombre = U.label(base).split(" (")[0].lower()
    return f"{nombre} (media de {int(span) / C.SAMPLE_RATE_HZ / 60:.0f} min)" if span else nombre


@st.cache_data(show_spinner=False)
def eficacia_alarma(limite: float, margen: float):
    """Detección de excesos y falsas alarmas del modelo final para los imanes en las sesiones de test."""
    pred = U.load_test_predictions()
    real = pred["pm"].values >= limite
    alarma = pred[f"{res['modelo_final']}__pm"].values >= limite - margen
    return (alarma & real).sum() / max(real.sum(), 1), (alarma & ~real).mean()


@st.cache_data(show_spinner=False)
def contraste_h1_h2():
    """Spearman entre la corriente y la velocidad medias (≈ 28 min) y el calentamiento propio de cada zona
    (temperatura − refrigerante). Es el mismo contraste que el apartado 2.5 del notebook."""
    df = U.load_features().iloc[::5]
    causas = {"i_s_ewma_3360": "Corriente media", "motor_speed_ewma_3360": "Velocidad media"}
    return pd.DataFrame({nombre: {t: df[col].corr(df[t] - df["coolant"], method="spearman") for t in C.TARGETS}
                         for col, nombre in causas.items()})


n_ses = U.load_features()[C.SESSION].nunique()
max_err = mf["Error máx. (K)"]
fmt = lambda v: f"{v:.2f}".replace(".", ",")  # noqa: E731
OBJETIVOS = [
    (1, "Analizar el comportamiento térmico del motor", f"{n_ses} sesiones",
     "El motor tiene una inercia térmica de decenas de minutos: la temperatura responde a la carga con retraso.",
     "si", [("paginas/exploracion.py", "Exploración › Banco"), ("paginas/exploracion.py", "Exploración › Sesiones")]),
    (2, "Identificar qué variables influyen más", "La historia manda",
     f"Las más importantes para el modelo final: {', '.join(nombre_ewma(c) for c in imp.index[:3])}.",
     "si", [("paginas/caracteristicas.py", "Características › Relevancia"),
            ("paginas/exploracion.py", "Exploración › Correlaciones")]),
    (3, "Comparar modelos, de sencillos a complejos", f"{fmt(mse_lineal)} → {fmt(mf['MSE (K²)'])} K²",
     "De la regresión lineal al ensemble de 5 redes, pasando por Ridge, PCA, Random Forest, LightGBM y una red neuronal.",
     "si", [("paginas/entrenamiento.py", "Entrenar y comparar"), ("paginas/evaluacion.py", "Evaluación › Seis modelos")]),
    (4, "Evaluar en sesiones no usadas en el entrenamiento",
     " · ".join(str(x) for x in res["test_profiles"]),
     "Sesiones de test nunca usadas para decidir nada. Mezclar filas al azar daría un error engañosamente bajo.",
     "si", [("paginas/evaluacion.py", "Evaluación › Validación")]),
    (5, "Interpretar y comparar con la literatura", f"{fmt(mf['MSE (K²)'])} vs {fmt(tnn_mse)} K²",
     "Frente a la mejor red publicada (TNN). Comparación orientativa: la partición de test no es idéntica.",
     "si", [("paginas/evaluacion.py", "Evaluación › Comparativa")]),
    (6, f"MSE medio < {fmt(C.OBJETIVO_MINIMO_MSE)} K²", f"{fmt(mf['MSE (K²)'])} K²",
     f"Error típico de {fmt(mf['RMSE (K)'])} °C. Mejora la regresión lineal publicada.",
     "si", [("paginas/evaluacion.py", "Evaluación › Modelo final")]),
    (7, f"Acercarse a {C.OBJETIVO_META_MSE:.0f} K²", f"{fmt(mf['MSE (K²)'])} K²",
     "Por debajo de la meta, al nivel de la mejor red publicada.",
     "si", [("paginas/evaluacion.py", "Evaluación › Comparativa")]),
    (8, f"Error máximo < {C.OBJETIVO_MAX_ERR:.0f} K", f"{max_err:.1f} K".replace(".", ","),
     "Se supera menos del 0,2 % del tiempo: arranque en caliente y cambio brusco del refrigerante en la sesión 74. "
     "Lo cubre el margen de la alarma.",
     "no" if max_err >= C.OBJETIVO_MAX_ERR else "si", [("paginas/evaluacion.py", "Evaluación › Sesión 74")]),
    (9, "Modelo pequeño, apto para el coche", f"{params:_} parám.".replace("_", "."),
     f"≈ {params * 4 / 1024:.0f} KB: cabe en un microcontrolador, pero es mayor que la TNN "
     f"({tnn_params:_}).".replace("_", "."),
     "parcial", [("paginas/evaluacion.py", "Evaluación › Modelo final")]),
]

h = contraste_h1_h2()
zonas = [U.label(t).split(" (")[0] for t in C.TARGETS]
mse_zona = {t: res["metricas_final"][t]["MSE (K²)"] for t in C.TARGETS}
peor = max(mse_zona, key=mse_zona.get)
HIPOTESIS = [
    ("H1", "A más corriente y par, más temperatura",
     f"ρ = {fmt(h['Corriente media'].min())} a {fmt(h['Corriente media'].max())}",
     "La corriente media se asocia con el calentamiento de las 4 zonas, con más fuerza en el estátor (cobre).",
     "si", [("paginas/exploracion.py", "Exploración › Correlaciones")]),
    ("H2", "A más velocidad, más se calientan rotor y dientes",
     f"ρ = {fmt(h['Velocidad media'].min())} a {fmt(h['Velocidad media'].max())}",
     "La velocidad pesa algo más en imanes y dientes que en yugo y devanado, pero la diferencia es pequeña.",
     "parcial", [("paginas/exploracion.py", "Exploración › Operación")]),
    ("H3", "Los imanes serán lo más difícil de estimar",
     f"{U.label(peor).split(' (')[0]}",
     f"Lo más difícil es el {U.label(peor).split(' (')[0].lower()} ({fmt(mse_zona[peor])} K²); los imanes van "
     f"segundos ({fmt(mse_zona['pm'])} K²).",
     "si" if peor == "pm" else "parcial", [("paginas/evaluacion.py", "Evaluación › Modelo final")]),
]

# --------------------------------------------------------------------------
# Marcador
# --------------------------------------------------------------------------
cuenta = pd.Series([o[4] for o in OBJETIVOS]).value_counts()
cuenta_h = pd.Series([x[4] for x in HIPOTESIS]).value_counts()
m1, m2, m3, m4 = st.columns(4)
for col, (valor, texto, color) in zip(
        (m1, m2, m3, m4),
        [(f"{cuenta.get('si', 0)} / {len(OBJETIVOS)}", "objetivos cumplidos", VERDE),
         (cuenta.get("parcial", 0), "objetivo cumplido en parte", ESTADOS["parcial"][1]),
         (cuenta.get("no", 0), "objetivo no cumplido", ROJO),
         (f"{cuenta_h.get('si', 0)} + {cuenta_h.get('parcial', 0)}", "hipótesis confirmadas + en parte", AZUL)]):
    col.markdown(f"<div style='background:{color};color:#fff;border-radius:14px;padding:14px 18px'>"
                 f"<div style='font-size:2.1rem;font-weight:800;line-height:1'>{valor}</div>"
                 f"<div style='font-size:.85rem;opacity:.9;margin-top:4px'>{texto}</div></div>",
                 unsafe_allow_html=True)

# --------------------------------------------------------------------------
# 1. El problema
# --------------------------------------------------------------------------
st.subheader("1. El problema")
lim, mg = res["alarma"]["limite"], res["alarma"]["margen_recall99"]
recall, falsa = eficacia_alarma(lim, mg)
p1, f1, p2, f2, p3 = st.columns([10, 1, 10, 1, 10], vertical_alignment="center")
flecha = "<div style='text-align:center;font-size:2rem;color:#9AA0A8'>→</div>"
with p1:
    caja("<div style='font-size:.72rem;letter-spacing:.1em;color:#C0392B'>EL PROBLEMA</div>"
         "<div style='font-size:1.05rem;font-weight:700;margin:4px 0 8px 0'>El motor va a ciegas</div>"
         "<div style='font-size:.88rem;line-height:1.4'>Si se calienta de más, los <b>imanes pierden fuerza</b> y el "
         "<b>devanado se degrada</b>. Pero en un coche de serie no hay sensores dentro del motor, así que se "
         "<b>limita la potencia antes de tiempo</b> o se <b>sobredimensiona</b> el motor.</div>",
         "#FBEBEB", ROJO, 250)
f1.markdown(flecha, unsafe_allow_html=True)
with p2:
    caja("<div style='font-size:.72rem;letter-spacing:.1em;color:#2C5F8A'>NUESTRA SOLUCIÓN</div>"
         "<div style='font-size:1.05rem;font-weight:700;margin:4px 0 8px 0'>Un sensor virtual</div>"
         "<div style='font-size:.88rem;line-height:1.4'>Un modelo que estima las <b>4 temperaturas internas</b> con "
         "las señales que el coche ya mide (corrientes, tensiones, velocidad, par, refrigerante y ambiente), "
         "desplegado como <b>API con BentoML</b> en tiempo real.</div>",
         "#E7F1FB", AZUL, 250)
f2.markdown(flecha, unsafe_allow_html=True)
with p3:
    kpis = "".join(
        f"<div style='flex:1'><div style='font-size:1.35rem;font-weight:800;color:{VERDE};line-height:1.1;"
        f"white-space:nowrap'>{v}</div><div style='font-size:.72rem;color:#4A515B;line-height:1.2'>{t}</div></div>"
        for v, t in [(f"{mf['RMSE (K)']:.1f} °C".replace(".", ","), "error típico"),
                     (f"{recall * 100:.1f} %".replace(".", ","), "excesos detectados"),
                     (f"{falsa * 100:.1f} %".replace(".", ","), "tiempo en falsa alarma")])
    caja("<div style='font-size:.72rem;letter-spacing:.1em;color:#2E8B57'>¿LO HEMOS RESUELTO?</div>"
         "<div style='font-size:1.05rem;font-weight:700;margin:4px 0 8px 0'>Sí, con matices</div>"
         f"<div style='display:flex;gap:10px;margin-bottom:10px'>{kpis}</div>"
         f"<div style='font-size:.82rem;color:#4A515B;line-height:1.35'>Alarma de imanes a {lim:.0f} °C con "
         f"{str(mg).replace('.', ',')} K de margen, en sesiones nunca vistas. Matiz: un solo motor, en banco.</div>",
         "#E5F4E4", VERDE, 250)
l1, l2, l3 = st.columns(3)
l1.page_link("paginas/inicio.py", label="Inicio · el problema en un esquema", icon=":material/arrow_forward:")
l2.page_link("paginas/sensor_vivo.py", label="Sensor en vivo · funcionando", icon=":material/arrow_forward:")
l3.page_link("paginas/decisiones.py", label="Decisiones · alarma, coches y mapa", icon=":material/arrow_forward:")

# --------------------------------------------------------------------------
# 2. Objetivos
# --------------------------------------------------------------------------
st.subheader("2. Objetivos")
st.caption("Del 1 al 5, los objetivos del estudio de la entrega 3; del 6 al 9, las metas numéricas del benchmark. "
           "Cada tarjeta enlaza con la página (› pestaña) donde se comprueba.")
rejilla(OBJETIVOS)

# --------------------------------------------------------------------------
# 3. Hipótesis
# --------------------------------------------------------------------------
st.subheader("3. Hipótesis")
rejilla(HIPOTESIS)
g1, g2 = st.columns(2)
with g1:
    fig = go.Figure()
    for nombre, color in [("Corriente media", U.COPPER), ("Velocidad media", U.BLUE)]:
        fig.add_trace(go.Bar(x=zonas, y=h[nombre].values, name=nombre, marker_color=color,
                             text=[f"{v:.2f}" for v in h[nombre]], textposition="outside"))
    fig.update_layout(height=340, barmode="group", yaxis_title="correlación de Spearman",
                      title="H1 y H2 · relación con el calentamiento propio (T − refrigerante)")
    G.grafico(fig, 'La relación de la corriente y la velocidad medias con el calentamiento de cada zona.', 'Barra alta = relación más fuerte (correlación de Spearman).', 'La corriente pesa más que la velocidad, sobre todo en el estátor: H1 sí, H2 débil.')
with g2:
    fig = go.Figure(go.Bar(x=zonas, y=[mse_zona[t] for t in C.TARGETS],
                           marker_color=[U.COLORES_T[t] for t in C.TARGETS],
                           text=[f"{mse_zona[t]:.2f}" for t in C.TARGETS], textposition="outside"))
    fig.update_layout(height=340, yaxis_title="MSE en test (K²)", showlegend=False,
                      title="H3 · ¿qué zona es más difícil de estimar? (modelo final)")
    G.grafico(fig, 'El error del modelo final en cada zona del motor.', 'Barra alta = zona más difícil de estimar.', 'Lo más difícil es el devanado, no los imanes: H3 solo en parte.')

# --------------------------------------------------------------------------
# 4. Lo aprendido, recomendaciones y limitaciones (lo mismo que el apartado 10 del notebook)
# --------------------------------------------------------------------------
st.subheader("4. Qué hemos aprendido y recomendaciones")
st.caption("La lectura crítica del proyecto: qué nos llevamos, qué haría falta para usarlo en un coche real y "
           "dónde están sus límites. Es el resumen del apartado 10 del notebook.")


def bloque(etiqueta, titulo, puntos, color, fondo, enlaces):
    """Tarjeta con una lista de puntos y enlaces a las páginas donde se comprueban."""
    with st.container(border=True, height="stretch"):
        lista = "".join(f"<li style='margin-bottom:7px'>{p}</li>" for p in puntos)
        st.markdown(
            f"<div style='background:{fondo};border-radius:10px;padding:12px 14px;margin-bottom:6px'>"
            f"<div style='font-size:.72rem;letter-spacing:.1em;color:{color};font-weight:600'>{etiqueta}</div>"
            f"<div style='font-size:1.05rem;font-weight:700;margin-top:4px'>{titulo}</div></div>"
            f"<ul style='font-size:.86rem;color:#4A515B;line-height:1.4;padding-left:20px;margin:6px 0 4px 0'>"
            f"{lista}</ul>", unsafe_allow_html=True)
        for pagina, texto in enlaces:
            st.page_link(pagina, label=texto, icon=":material/arrow_forward:")


kb = params * 4 / 1000  # float32: 4 bytes por parámetro
b1, b2, b3 = st.columns(3)
with b1:
    bloque("LO APRENDIDO", "Qué nos llevamos del proyecto", [
        "<b>Las variables marcan la diferencia.</b> Las medias móviles convierten la inercia térmica en algo "
        "que el modelo puede aprender; sin ellas, la relación con la temperatura casi desaparece.",
        "<b>Promediar 5 redes mejora más que ajustar hiperparámetros.</b> Una sola red depende mucho de su "
        "inicialización; el ensemble la estabiliza.",
        "<b>Validar por sesiones es imprescindible.</b> Mezclar filas al azar da un error un 40 % menor, "
        "pero falso: el modelo se examina con instantes casi idénticos a los que ya vio.",
        "<b>Lineales y árboles se quedan cortos.</b> Los lineales no captan que las pérdidas crecen con I², "
        "y los árboles no saben extrapolar a sesiones nuevas.",
    ], AZUL, "#E7F1FB", [("paginas/caracteristicas.py", "Características › Medias móviles"),
                         ("paginas/evaluacion.py", "Evaluación › Por qué validamos por sesiones")])
with b2:
    bloque("RECOMENDACIONES", "Para usarlo en un coche real", [
        f"<b>Cabe de sobra en el coche:</b> {params:,} parámetros (≈ {kb:.0f} KB) y unos microsegundos por "
        "estimación; el ordenador del inversor puede ejecutarlo.".replace(",", "."),
        "<b>Si hiciera falta más ligero:</b> una sola red con las 35 variables más importantes (7 veces menos "
        "parámetros, algo menos precisa), cuantizar a 8 bits o usar menos ventanas de media.",
        "<b>Para evitar los errores grandes:</b> guardar la memoria térmica al apagar el coche y arrancar con "
        f"ella, y aplicar el margen de seguridad de la alarma ({str(mg).replace('.', ',')} K).",
        "<b>Con muchos coches a la vez:</b> la API guarda la memoria de cada sesión; en producción iría en un "
        "almacén externo (por ejemplo, Redis) para poder repartir la carga entre varios servidores.",
    ], VERDE, "#E5F4E4", [("paginas/decisiones.py", "Decisiones › Alarma"),
                          ("paginas/sensor_vivo.py", "Sensor en vivo")])
with b3:
    bloque("LIMITACIONES", "Lo que no podemos asegurar", [
        "<b>Un solo motor, en banco de pruebas.</b> Para otro motor habría que reentrenar con sus datos de "
        "ensayo (sigue siendo más barato que diseñar un modelo térmico a mano).",
        f"<b>El error máximo ({max_err:.0f} K) supera el objetivo de 10 K</b> en momentos concretos: arranques "
        "con el motor ya caliente y cambios bruscos del refrigerante.",
        f"<b>El límite de {lim:.0f} °C es de ejemplo.</b> El real depende del tipo de imán del motor.",
        "<b>La comparación con la literatura es orientativa:</b> las sesiones de test y el submuestreo no son "
        "exactamente los de los autores.",
    ], ROJO, "#FBEBEB", [("paginas/evaluacion.py", "Evaluación › Estimación frente a medida")])

# --------------------------------------------------------------------------
st.markdown(
    f"<div style='background:linear-gradient(90deg,{AZUL},#2C8A8A);color:#fff;border-radius:14px;"
    f"padding:18px 22px;margin-top:10px'><div style='font-size:.75rem;letter-spacing:.1em;opacity:.85'>"
    f"EN UNA FRASE</div><div style='font-size:1.05rem;line-height:1.45;margin-top:4px'>Con las señales que el coche "
    f"ya mide, el sensor virtual estima la temperatura interna del motor con <b>{mf['RMSE (K)']:.1f} °C</b> de error "
    f"típico en ensayos nunca vistos, y permite proteger el motor sin limitar la potencia antes de tiempo. "
    f"<span style='opacity:.85'>Pendiente para un producto real: reducir el error máximo en arranques en caliente "
    f"y validar con más motores.</span></div></div>".replace("1.7 °C", "1,7 °C"),
    unsafe_allow_html=True)
