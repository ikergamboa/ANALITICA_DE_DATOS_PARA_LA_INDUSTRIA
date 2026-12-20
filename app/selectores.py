"""Selectores de variables y modelos sin opción por defecto, con la explicación de cada opción.

En toda la app, los selectores de variables y de modelos empiezan vacíos: el usuario elige
conscientemente y, debajo, ve qué es cada opción y en qué afecta al análisis.
"""
import streamlit as st

import utils as U

# Qué es cada variable y en qué afecta a la temperatura del motor
VARIABLES = {
    "u_d": "Tensión del eje d, el que controla el campo magnético. Junto con u_q da la tensión total que aplica "
           "el inversor; por sí sola apenas explica la temperatura.",
    "u_q": "Tensión del eje q. Crece con la velocidad (fuerza contraelectromotriz), así que lleva información "
           "indirecta de lo rápido que gira el motor.",
    "i_d": "Corriente del eje d. Es negativa a alta velocidad para «debilitar el campo». También calienta el "
           "cobre del devanado.",
    "i_q": "Corriente del eje q, la que produce el par. Las pérdidas en el cobre crecen con el cuadrado de la "
           "corriente: es una de las causas principales del calentamiento.",
    "motor_speed": "Velocidad de giro. Más velocidad, más pérdidas en el hierro: calienta sobre todo el rotor "
                   "(imanes) y los dientes.",
    "torque": "Par motor, casi proporcional a i_q. Más par significa más corriente y más calor en el devanado.",
    "coolant": "Temperatura del agua de refrigeración. Fija la temperatura «base» del motor: es la variable "
               "que más pesa, sobre todo en el estátor.",
    "ambient": "Temperatura del aire alrededor. Efecto pequeño: el motor se refrigera sobre todo por agua.",
    "pm": "Temperatura de los imanes del rotor (variable a estimar). Es la que hay que proteger: un imán "
          "demasiado caliente pierde magnetismo de forma permanente.",
    "stator_yoke": "Temperatura del yugo, la parte exterior del estátor (variable a estimar). Está pegada al "
                   "refrigerante: es la más estable y la más fácil de estimar.",
    "stator_tooth": "Temperatura de los dientes del estátor (variable a estimar), entre el yugo y el devanado. "
                    "Comportamiento intermedio.",
    "stator_winding": "Temperatura del devanado de cobre (variable a estimar). Es la que más sube y más rápido "
                      "cambia; protege el aislamiento de los cables.",
    "i_s": "Módulo de la corriente, √(i_d² + i_q²): junta los dos ejes. Las pérdidas en el cobre son "
           "proporcionales a i_s², por eso es muy informativa.",
    "u_s": "Módulo de la tensión, √(u_d² + u_q²): la tensión total que aplica el inversor.",
    "S_el": "Potencia aparente (≈ 1,5 · u_s · i_s): cuánta energía eléctrica mueve el motor.",
    "P_el": "Potencia activa aproximada: la parte de la potencia que se convierte en trabajo (y en pérdidas).",
    "S_x_w": "Potencia aparente × velocidad. Recoge que las pérdidas en el hierro crecen con la frecuencia, que "
             "es proporcional a la velocidad.",
}

# Qué es cada modelo y en qué se nota al elegirlo
MODELOS = {
    "Regresión lineal": "Suma ponderada de las variables. Es la referencia del benchmark (OLS + EWMA): rápida y "
                        "fácil de interpretar, pero no capta relaciones no lineales.",
    "Ridge": "Regresión lineal con penalización L2. Más estable cuando hay muchas variables correlacionadas; "
             "resultados muy parecidos a la lineal.",
    "PCA + Ridge": "Comprime las variables en pocos componentes principales y aplica Ridge. Más ligero, pero "
                   "pierde información útil: es el que peor predice.",
    "Random Forest": "Media de muchos árboles de decisión. Capta no linealidades, pero no sabe extrapolar a "
                     "situaciones que no ha visto y ocupa mucho.",
    "LightGBM": "Boosting de árboles: cada árbol corrige los errores del anterior. Muy bueno en datos tabulares, "
                "aunque aquí extrapola peor que las redes.",
    "Red neuronal (MLP)": "Perceptrón multicapa: capas de neuronas que captan relaciones no lineales. Es la "
                          "familia que mejor funciona en este problema.",
    "MLP optimizada": "La red neuronal con los hiperparámetros ajustados con HalvingRandomSearchCV.",
    "Ensemble 5 MLP": "Media de 5 redes optimizadas, cada una con una inicialización distinta, entrenadas solo con los datos de "
                      "entrenamiento. Promediar estabiliza el resultado.",
    "Ensemble 5 MLP (final)": "El modelo final: el ensemble de 5 redes reentrenado con los datos de entrenamiento y de "
                              "validación. Es el que está desplegado en la API.",
}

TEMPERATURAS = {t: VARIABLES[t] for t in ["pm", "stator_yoke", "stator_tooth", "stator_winding"]}

PLACEHOLDER = "Elige una opción…"
PLACEHOLDER_VARIOS = "Elige una o varias opciones…"


def elegir(cont, label, opciones, key=None, fmt=U.label, help=None):
    """selectbox sin opción por defecto. Devuelve None hasta que el usuario elige."""
    return cont.selectbox(label, opciones, index=None, placeholder=PLACEHOLDER, key=key, format_func=fmt,
                          help=help)


def elegir_varios(cont, label, opciones, key=None, fmt=U.label, help=None):
    """multiselect sin opciones por defecto. Devuelve [] hasta que el usuario elige."""
    return cont.multiselect(label, opciones, default=[], placeholder=PLACEHOLDER_VARIOS, key=key,
                            format_func=fmt, help=help)


def grupo(selector, opciones, textos, elegidas=None, fmt=U.label, color=U.BLUE, descripcion=None):
    """Un grupo de la explicación: las opciones de un selector (o de varios que comparten opciones).

    `descripcion`: qué es ese selector y para qué lo elegimos; se muestra bajo su nombre.
    """
    if elegidas is None:
        elegidas = []
    elif not isinstance(elegidas, (list, tuple, set)):
        elegidas = [elegidas]
    return dict(selector=selector, opciones=opciones, textos=textos, fmt=fmt, color=color, descripcion=descripcion,
                elegidas=[e for e in elegidas if e is not None])


def descripcion_html(texto: str, color: str) -> str:
    """Recuadro «Qué es y para qué lo eliges» que va bajo el nombre de cada selector."""
    return (f"<div style='background:{color}0D;border-left:3px solid {color};border-radius:6px;"
            f"padding:6px 10px;margin:0 0 10px 0;font-size:.82rem;line-height:1.4;color:#2B3038'>"
            f"<b>Qué es y para qué lo eliges:</b> {texto}</div>")


ESPACIO_FINAL = "1rem"  # aire bajo el último bloque de «¿Qué significa cada opción?»


def explicar(*grupos, titulo="¿Qué significa cada opción?", columnas=4):
    """Desplegable (cerrado por defecto) con la explicación de cada opción, separada por selector.

    Cada selector tiene su propio bloque con su nombre; dentro, una tarjeta por opción.
    Las opciones elegidas se resaltan con ✓.
    """
    hay_eleccion = any(g["elegidas"] for g in grupos)
    html = ""
    for g in grupos:
        color, fmt = g["color"], g["fmt"]
        n_sel = len(g["elegidas"])
        html += (f"<div style='display:flex;align-items:center;gap:8px;margin:{'14px' if html else '2px'} 0 8px 0'>"
                 f"<span style='background:{color};color:#fff;border-radius:6px;padding:3px 10px;font-size:.8rem;"
                 f"font-weight:700'>{g['selector']}</span>"
                 f"<span style='font-size:.78rem;color:#6B727C'>{len(g['opciones'])} opciones"
                 f"{' · ' + str(n_sel) + ' elegida' + ('s' if n_sel != 1 else '') if n_sel else ''}</span></div>")
        if g.get("descripcion"):  # qué es este selector y para qué lo elegimos
            html += descripcion_html(g["descripcion"], color)
        html += (f"<div style='display:grid;grid-template-columns:repeat({columnas},minmax(0,1fr));gap:8px'>")
        for op in g["opciones"]:
            sel = op in g["elegidas"]
            html += (
                f"<div style='background:{color + '14' if sel else '#fff'};border:1px solid "
                f"{color if sel else color + '33'};border-left:5px solid {color if sel else color + '55'};"
                f"border-radius:10px;padding:8px 10px'>"
                f"<div style='font-weight:700;font-size:.86rem;margin-bottom:3px'>{'✓ ' if sel else ''}{fmt(op)}</div>"
                f"<div style='font-size:.79rem;color:#4A515B;line-height:1.35'>{g['textos'].get(op, '')}</div></div>")
        html += "</div>"
    with st.expander(titulo + ("" if hay_eleccion else " · aún no has elegido nada"), expanded=False,
                     icon=":material/help:"):
        # El mismo aire abajo que arriba: sin este margen, las últimas tarjetas quedan pegadas al borde
        st.markdown(f"<div style='padding-bottom:{ESPACIO_FINAL}'>{html}</div>", unsafe_allow_html=True)


def falta(que: str):
    """Aviso amable cuando todavía no se ha elegido lo necesario para una sección."""
    st.info(f"Elige {que} para ver este apartado. Si dudas, abre «¿Qué significa cada opción?».",
            icon=":material/touch_app:")


def fmt_modelo(m):
    return m
