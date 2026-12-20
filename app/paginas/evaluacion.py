"""Resultados del notebook: comparativa de modelos, benchmark y modelo final."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import guia as G
import selectores as S
import utils as U
from utils import C

U.page_header("Evaluación", "Evaluación y comparativa con la literatura",
              "Resultados del estudio completo del notebook (más datos y búsqueda de hiperparámetros que el panel "
              "interactivo). Salvo las columnas marcadas como «val» (validación), las métricas son sobre las sesiones de "
              "test, que ningún modelo vio al entrenar.")
G.mostrar_guia("paginas/evaluacion.py")

res = U.load_results()
pred = U.load_test_predictions()
if res is None or pred is None:
    st.warning("Aún no hay resultados. Ejecuta el notebook `notebooks/01_documentacion_y_modelado.ipynb`.")
    st.stop()

tabla = pd.DataFrame(res["tabla_modelos"]).T
fin = pd.DataFrame(res["finalistas"]).T
final = res["modelo_final"]
mf = res["metricas_final"]

# --------------------------------------------------------------------------
st.subheader(f"Modelo final: {final}")
k1, k2, k3, k4 = st.columns(4)
k1.metric("MSE medio", f"{mf['Media']['MSE (K²)']:.2f} K²".replace(".", ","),
          delta=f"{mf['Media']['MSE (K²)'] - C.OBJETIVO_MINIMO_MSE:+.2f} vs objetivo mínimo", delta_color="inverse")
k2.metric("Error típico (RMSE)", f"{mf['Media']['RMSE (K)']:.2f} °C".replace(".", ","))
k3.metric("Error máximo", f"{mf['Media']['Error máx. (K)']:.1f} K".replace(".", ","),
          delta=f"{mf['Media']['Error máx. (K)'] - C.OBJETIVO_MAX_ERR:+.1f} vs 10 K", delta_color="inverse")
k4.metric("Parámetros", f"{int(res['modelo_final_parametros']):,}".replace(",", "."))
with st.expander("Métricas por zona del motor"):
    st.dataframe(pd.DataFrame(mf).T.rename(index=U.label).style.format(precision=3), width="stretch")

# --------------------------------------------------------------------------
st.subheader("¿Por qué estas métricas?")
# Los tres recuadros van en una sola fila flexible para que siempre midan lo mismo de alto
cajas = []
for titulo, texto, color in [
    ("MSE y RMSE · la métrica principal",
     "El MSE eleva el error al cuadrado, así que <b>penaliza mucho más los errores grandes</b>, que son los "
     "peligrosos para el motor. Es además la métrica del benchmark publicado, lo que permite compararnos. "
     "El RMSE es su raíz y se lee en °C.", U.COPPER),
    ("Error máximo · el peor caso",
     "Una media puede ser buena y esconder un instante muy malo. Para dañar un motor <b>basta un solo momento de "
     "sobrecalentamiento sin detectar</b>, por eso fijamos también un objetivo de error máximo (< 10 K).", U.RED),
    ("Detección y falsas alarmas · la decisión",
     "En la alarma, no detectar un exceso (falso negativo) puede dañar el motor; una falsa alarma solo quita "
     "potencia un rato. Por eso se exige <b>detectar el 99 % de los excesos</b> y se mide cuánto tiempo se "
     "limita sin necesidad (página <i>Decisiones</i>).", U.BLUE)]:
    cajas.append(f"<div style='flex:1 1 0;min-width:240px;background:{color}12;border-left:5px solid {color};"
                 f"border-radius:10px;padding:12px 14px'><div style='font-weight:700;color:{color};margin-bottom:6px'>"
                 f"{titulo}</div><div style='font-size:.88rem;line-height:1.4'>{texto}</div></div>")
st.markdown(f"<div style='display:flex;gap:16px;align-items:stretch;flex-wrap:wrap'>{''.join(cajas)}</div>",
            unsafe_allow_html=True)

# --------------------------------------------------------------------------
st.subheader("Comparativa con lo publicado para este dataset")
bench = pd.DataFrame(C.BENCHMARK).T.rename(columns={"mse": "MSE (K²)", "max_err": "Error máx. (K)", "params": "Parámetros"})
bench["origen"] = "Publicado (Kirchgässner et al., 2023)"
nos = tabla[["MSE (K²)", "Error máx. (K)", "Parámetros"]].astype(float).copy()
nos.loc[final] = [mf["Media"]["MSE (K²)"], mf["Media"]["Error máx. (K)"], res["modelo_final_parametros"]]
nos["origen"] = "Este proyecto"
comp = pd.concat([bench, nos]).sort_values("MSE (K²)")
metrica = st.radio("Métrica", ["MSE (K²)", "Error máx. (K)"], horizontal=True)
comp = comp.sort_values(metrica)
fig = px.bar(comp, x=metrica, y=comp.index, color="origen", orientation="h",
             color_discrete_map={"Este proyecto": U.COPPER, "Publicado (Kirchgässner et al., 2023)": "#B4BAC2"},
             hover_data=["Parámetros"])
if metrica == "MSE (K²)":
    fig.add_vline(x=C.OBJETIVO_MINIMO_MSE, line_dash="dash", annotation_text="objetivo mínimo")
    fig.add_vline(x=C.OBJETIVO_META_MSE, line_dash="dot", annotation_text="meta")
else:
    fig.add_vline(x=C.OBJETIVO_MAX_ERR, line_dash="dash", annotation_text="objetivo 10 K")
fig.update_layout(height=520, yaxis=dict(categoryorder="total descending", title=""), legend_title="")
G.grafico(fig, 'El error de nuestros modelos (cobre) y de los publicados (gris).', 'Barra corta = mejor; las líneas marcan objetivo y meta. Cambia la métrica arriba.', 'El modelo final está al nivel de la mejor red publicada.')
U.nota("Comparación orientativa: los autores usan otra partición de test y otro submuestreo. "
       "Lo relevante es el orden de magnitud y la relación entre precisión y tamaño del modelo.")

# --------------------------------------------------------------------------
st.subheader("Los seis modelos de partida")
c1, c2 = st.columns([3, 2])
with c1:
    # Mismo esquema que el mapa de calor de al lado (título → lectura rápida → contenido) para que queden alineados
    G.titulo_grafico("Métricas de los seis modelos")
    G.leer('Las métricas de cada modelo de partida en test (la columna «MSE val» es en validación).', 'Una fila por modelo; la celda resaltada es el menor MSE de test.',
           'Compara de un vistazo qué modelo de partida se equivoca menos.', vertical=True, separar=False)
    st.dataframe(tabla.drop(columns=[f"MSE {t}" for t in C.TARGETS]).style.format(precision=3)
                 .highlight_min(subset=["MSE (K²)"], color="#E9C9AE"), width="stretch")
with c2:
    mse_t = tabla[[f"MSE {t}" for t in C.TARGETS]]
    mse_t.columns = [U.label(t) for t in C.TARGETS]
    fig = px.imshow(mse_t, text_auto=".1f", color_continuous_scale="Oranges", aspect="auto",
                    labels={"color": "MSE (K²)"})
    fig.update_layout(height=330, title="MSE por modelo y temperatura")
    G.grafico(fig, 'El error de cada modelo de partida en cada temperatura.', 'Más oscuro = más error.', 'El devanado es la zona más difícil y PCA + Ridge, el peor modelo.', vertical=True)

with st.expander("Cómo se eligió el modelo final (en validación)"):
    st.caption(f"Sesiones de validación: {res.get('val_profiles')}. Las decisiones se toman con ellas; "
               "el test solo se usa una vez, con el modelo elegido.")
    st.dataframe(fin.style.format(precision=3).highlight_min(subset=["MSE val (K²)"], color="#E9C9AE"),
                 width="stretch")

# --------------------------------------------------------------------------
st.subheader("Por qué validamos por sesiones")
fuga = res["fuga_datos"]
d = pd.DataFrame([{"validación": k, "MSE (K²)": np.mean(v), "desv": np.std(v)} for k, v in fuga.items()])
c1, c2 = st.columns([2, 1])  # el gráfico ocupa dos tercios; la explicación, uno
with c1:
    fig = px.bar(d, x="validación", y="MSE (K²)", error_y="desv", color="validación",
                 color_discrete_sequence=[U.GREY, U.COPPER])
    fig.update_layout(height=320, showlegend=False, xaxis_title="", title="Mismo modelo (Ridge), dos validaciones")
    G.grafico(fig, 'El error del mismo modelo validado de dos formas.', 'Gris: filas al azar; cobre: sesiones enteras. La raya es la variación entre pliegues.', 'Mezclar filas da un error engañosamente bajo: hay que validar por sesiones.')
with c2:
    G.titulo_grafico("Qué pasa al mezclar filas")  # alineado con el título del gráfico de la izquierda
    U.nota("Si se mezclan filas al azar, el modelo «aprende» el segundo 100 y se le examina con el segundo 102 de la "
           "misma sesión, casi idéntico: el error parece mucho menor de lo que es. Separando sesiones enteras "
           "medimos lo que pasaría en un coche nuevo. Por eso todo el proyecto valida con <b>GroupKFold</b> y "
           "sesiones de test reservadas.")

# --------------------------------------------------------------------------
st.subheader("Estimación frente a medida en las sesiones de test")
modelos = sorted({c.split("__")[0] for c in pred.columns if "__" in c})
c1, c2, c3 = st.columns(3)
ses = c1.selectbox("Sesión", sorted(pred[C.SESSION].unique()))
mod = S.elegir(c2, "Modelo", modelos, key="eval_mod", fmt=S.fmt_modelo)
tgs = S.elegir_varios(c3, "Temperaturas", C.TARGETS, key="eval_tgs")
S.explicar(S.grupo("Modelo", modelos, S.MODELOS, mod, fmt=S.fmt_modelo, color=U.COPPER,
                   descripcion="El modelo cuya estimación se dibuja sobre la medida real en las sesiones de test, que el modelo no vio al entrenar. Sirve para ver cómo funcionaría en un coche nuevo."),
           S.grupo("Temperaturas", C.TARGETS, S.TEMPERATURAS, tgs,
                   descripcion="Las zonas del motor que quieres ver. Sirve para comprobar en qué zonas acierta el modelo y en cuáles se equivoca más."))
if mod is None or not tgs:
    S.falta(f"un modelo y al menos una temperatura (el modelo desplegado es «{final}»)")
else:
    p = pred[pred[C.SESSION] == ses]
    t = U.session_minutes(len(p))
    fig = go.Figure()
    for tg in tgs:
        fig.add_trace(go.Scatter(x=t, y=p[tg], name=f"{U.label(tg)} medido",
                                 line=dict(color=U.COLORES_T[tg], width=5), opacity=0.35))
        fig.add_trace(go.Scatter(x=t, y=p[f"{mod}__{tg}"], name=f"{U.label(tg)} estimado",
                                 line=dict(color=U.COLORES_T[tg], width=2, dash="dash")))
    fig.update_layout(height=480, xaxis_title="minutos", yaxis_title="°C",
                      title=f"Sesión {ses} · {mod} (trazo ancho: medido · discontinuo: estimado)")
    G.grafico(fig, 'La temperatura medida (trazo ancho) y la estimada (discontinua) en una sesión de test.', 'Mismo color = misma zona; cuanto más encima una de otra, mejor.', 'El modelo sigue a la temperatura real en sesiones que nunca vio.')

    err = pd.DataFrame({U.label(tg): p[f"{mod}__{tg}"] - p[tg] for tg in tgs})
    err["minuto"] = t
    with st.expander("Error a lo largo de la sesión (para comprobar el objetivo de error máximo < 10 K)"):
        fig = px.line(err, x="minuto", y=[c for c in err.columns if c != "minuto"],
                      color_discrete_sequence=[U.COLORES_T[tg] for tg in tgs],
                      labels={"value": "error (K)", "variable": ""})
        fig.add_hrect(y0=-C.OBJETIVO_MAX_ERR, y1=C.OBJETIVO_MAX_ERR, fillcolor="#E9C9AE", opacity=0.15, line_width=0)
        fig.update_layout(height=300, title="Error a lo largo de la sesión (banda: ±10 K)")
        G.grafico(fig, 'El error de cada zona a lo largo de la sesión.', 'La banda sombreada es ±10 K; lo que se sale incumple el objetivo.', 'Los errores grandes son puntuales: en la sesión 74, al arrancar en caliente.')
