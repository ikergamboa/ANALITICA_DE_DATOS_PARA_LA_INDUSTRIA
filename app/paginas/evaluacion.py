"""Resultados del notebook: comparativa de modelos, benchmark y modelo final."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import utils as U
from utils import C

U.page_header("Evaluación", "Evaluación y comparativa con la literatura",
              "Resultados del estudio completo del notebook (más datos y búsqueda de hiperparámetros que el panel "
              "interactivo). Todas las métricas son sobre las sesiones de test, que ningún modelo vio al entrenar.")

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
k1.metric("MSE medio", f"{mf['Media']['MSE (K²)']:.2f} K²",
          delta=f"{mf['Media']['MSE (K²)'] - C.OBJETIVO_MINIMO_MSE:+.2f} vs objetivo mínimo", delta_color="inverse")
k2.metric("Error típico (RMSE)", f"{mf['Media']['RMSE (K)']:.2f} °C")
k3.metric("Error máximo", f"{mf['Media']['Error máx. (K)']:.1f} K",
          delta=f"{mf['Media']['Error máx. (K)'] - C.OBJETIVO_MAX_ERR:+.1f} vs 10 K", delta_color="inverse")
k4.metric("Parámetros", f"{int(res['modelo_final_parametros']):,}".replace(",", "."))
st.dataframe(pd.DataFrame(mf).T.rename(index=U.label).style.format(precision=3), width="stretch")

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
st.plotly_chart(fig, width="stretch")
U.nota("Comparación orientativa: los autores usan otra partición de test y otro submuestreo. "
       "Lo relevante es el orden de magnitud y la relación entre precisión y tamaño del modelo.")

# --------------------------------------------------------------------------
st.subheader("Los seis modelos de partida")
c1, c2 = st.columns([3, 2])
with c1:
    st.dataframe(tabla.drop(columns=[f"MSE {t}" for t in C.TARGETS]).style.format(precision=3)
                 .highlight_min(subset=["MSE (K²)"], color="#E9C9AE"), width="stretch")
with c2:
    mse_t = tabla[[f"MSE {t}" for t in C.TARGETS]]
    mse_t.columns = [U.label(t) for t in C.TARGETS]
    fig = px.imshow(mse_t, text_auto=".1f", color_continuous_scale="Oranges", aspect="auto",
                    labels={"color": "MSE (K²)"})
    fig.update_layout(height=330, title="MSE por modelo y temperatura")
    st.plotly_chart(fig, width="stretch")

st.subheader("Selección del modelo final (en validación)")
st.caption(f"Sesiones de validación: {res.get('val_profiles')}. Las decisiones se toman con ellas; "
           "el test solo se usa una vez, con el modelo elegido.")
st.dataframe(fin.style.format(precision=3).highlight_min(subset=["MSE val (K²)"], color="#E9C9AE"), width="stretch")

# --------------------------------------------------------------------------
st.subheader("Por qué validamos por sesiones")
fuga = res["fuga_datos"]
d = pd.DataFrame([{"validación": k, "MSE (K²)": np.mean(v), "desv": np.std(v)} for k, v in fuga.items()])
c1, c2 = st.columns([2, 3])
with c1:
    fig = px.bar(d, x="validación", y="MSE (K²)", error_y="desv", color="validación",
                 color_discrete_sequence=[U.GREY, U.COPPER])
    fig.update_layout(height=320, showlegend=False, xaxis_title="", title="Mismo modelo (Ridge), dos validaciones")
    st.plotly_chart(fig, width="stretch")
with c2:
    U.nota("Si se mezclan filas al azar, el modelo «aprende» el segundo 100 y se le examina con el segundo 102 de la "
           "misma sesión, casi idéntico: el error parece mucho menor de lo que es. Separando sesiones enteras "
           "medimos lo que pasaría en un coche nuevo. Por eso todo el proyecto valida con <b>GroupKFold</b> y "
           "sesiones de test reservadas.")

# --------------------------------------------------------------------------
st.subheader("Estimación frente a medida en las sesiones de test")
modelos = sorted({c.split("__")[0] for c in pred.columns if "__" in c})
c1, c2, c3 = st.columns(3)
ses = c1.selectbox("Sesión", sorted(pred[C.SESSION].unique()))
mod = c2.selectbox("Modelo", modelos, index=modelos.index(final) if final in modelos else 0)
tgs = c3.multiselect("Temperaturas", C.TARGETS, default=C.TARGETS, format_func=U.label)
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
st.plotly_chart(fig, width="stretch")

err = pd.DataFrame({U.label(tg): p[f"{mod}__{tg}"] - p[tg] for tg in tgs})
err["minuto"] = t
fig = px.line(err, x="minuto", y=[c for c in err.columns if c != "minuto"],
              color_discrete_sequence=[U.COLORES_T[tg] for tg in tgs], labels={"value": "error (K)", "variable": ""})
fig.add_hrect(y0=-C.OBJETIVO_MAX_ERR, y1=C.OBJETIVO_MAX_ERR, fillcolor="#E9C9AE", opacity=0.15, line_width=0)
fig.update_layout(height=300, title="Error a lo largo de la sesión (banda: ±10 K)")
st.plotly_chart(fig, width="stretch")
