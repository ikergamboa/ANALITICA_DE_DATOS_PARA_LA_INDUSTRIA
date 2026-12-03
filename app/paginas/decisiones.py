"""De la estimación a la decisión: alarma de sobretemperatura y margen de seguridad."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import auc, confusion_matrix, precision_score, recall_score, roc_curve

import utils as U
from utils import C

U.page_header("Toma de decisiones", "Alarma de sobretemperatura",
              "El control del motor reduce la potencia (*derating*) cuando una zona se acerca a su límite. "
              "Con el sensor virtual, la alarma salta cuando la temperatura **estimada** supera "
              "*límite − margen*. Aquí eliges el límite y el margen y ves qué consecuencias tiene.")

pred = U.load_test_predictions()
res = U.load_results()
if pred is None:
    st.warning("Ejecuta antes el notebook para generar las predicciones de test.")
    st.stop()

modelos = sorted({c.split("__")[0] for c in pred.columns if "__" in c})
final = res["modelo_final"] if res else modelos[0]

c1, c2, c3, c4 = st.columns(4)
tg = c1.selectbox("Zona a proteger", C.TARGETS, format_func=U.label)
mod = c2.selectbox("Modelo", modelos, index=modelos.index(final) if final in modelos else 0)
lo, hi = float(pred[tg].quantile(0.5)), float(pred[tg].max())
L = c3.slider("Límite de temperatura (°C)", round(lo), round(hi) - 1, int(round(lo + (hi - lo) * 0.6)))
margen = c4.slider("Margen de seguridad (K)", 0.0, 10.0, 2.0, 0.5)

real = pred[tg].values >= L
est = pred[f"{mod}__{tg}"].values
alarma = est >= L - margen
if real.sum() == 0:
    st.warning("Con este límite no hay ningún momento de riesgo en las sesiones de test. Baja el límite.")
    st.stop()

rec = recall_score(real, alarma)
prec = precision_score(real, alarma, zero_division=0)
fa = (alarma & ~real).mean() * 100
perdidos = (real & ~alarma).sum() * C.DOWNSAMPLE / C.SAMPLE_RATE_HZ / 60

k1, k2, k3, k4 = st.columns(4)
k1.metric("Excesos detectados (recall)", f"{rec*100:.1f} %")
k2.metric("Alarmas acertadas (precisión)", f"{prec*100:.1f} %")
k3.metric("Tiempo con falsa alarma", f"{fa:.1f} %", help="% del tiempo en que se reduciría potencia sin necesidad")
k4.metric("Minutos de riesgo sin alarma", f"{perdidos:.1f} min")

col1, col2 = st.columns([3, 2])
with col1:
    ses = st.selectbox("Sesión", sorted(pred[C.SESSION].unique()))
    m = (pred[C.SESSION] == ses).values
    t = U.session_minutes(m.sum())
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=pred[tg].values[m], name="medida real", line=dict(color=U.INK, width=3)))
    fig.add_trace(go.Scatter(x=t, y=est[m], name="estimación", line=dict(color=U.COPPER, width=2, dash="dash")))
    fig.add_hline(y=L, line_color=U.RED, annotation_text=f"límite {L} °C")
    fig.add_hline(y=L - margen, line_color=U.RED, line_dash="dot", annotation_text="umbral de alarma")
    on = alarma[m]
    if on.any():  # sombrear los tramos con alarma
        cambios = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        for a, b in zip(cambios[::2], cambios[1::2]):
            fig.add_vrect(x0=t[a], x1=t[min(b, len(t) - 1)], fillcolor=U.RED, opacity=0.08, line_width=0)
    fig.update_layout(height=430, xaxis_title="minutos", yaxis_title="°C",
                      title=f"Sesión {ses}: tramos sombreados = potencia reducida por la alarma")
    st.plotly_chart(fig, width="stretch")
with col2:
    cm = confusion_matrix(real, alarma, labels=[False, True])
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig = px.imshow(cmn, text_auto=".1%", color_continuous_scale="Oranges", zmin=0, zmax=1,
                    x=["sin alarma", "alarma"], y=["normal", "riesgo real"], labels={"color": "% de la fila"})
    fig.update_layout(height=330, title="Matriz de confusión (normalizada por filas)", coloraxis_showscale=False)
    st.plotly_chart(fig, width="stretch")
    fpr, tpr, _ = roc_curve(real, est)
    fig = go.Figure(go.Scatter(x=fpr, y=tpr, line=dict(color=U.COPPER, width=3), name="ROC"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dot", color=U.GREY), showlegend=False))
    fig.update_layout(height=280, title=f"Curva ROC · AUC = {auc(fpr, tpr):.3f}",
                      xaxis_title="tasa de falsas alarmas", yaxis_title="tasa de detección", showlegend=False)
    st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------
st.subheader("¿Qué margen necesita cada modelo?")
st.caption("Para cada modelo, el margen mínimo que detecta al menos el 99 % de los momentos de riesgo y el "
           "tiempo de falsa alarma que provoca. Un modelo más preciso necesita menos margen → menos potencia perdida.")
filas = []
for n in modelos:
    e = pred[f"{n}__{tg}"].values
    for mg in np.arange(0, 15.5, 0.5):
        if recall_score(real, e >= L - mg) >= 0.99:
            filas.append({"modelo": n, "margen necesario (K)": mg,
                          "falsas alarmas (% del tiempo)": ((e >= L - mg) & ~real).mean() * 100})
            break
    else:
        filas.append({"modelo": n, "margen necesario (K)": np.nan, "falsas alarmas (% del tiempo)": np.nan})
tab = pd.DataFrame(filas).sort_values("margen necesario (K)")
c1, c2 = st.columns([3, 2])
with c1:
    fig = px.bar(tab, x="modelo", y="margen necesario (K)", color="falsas alarmas (% del tiempo)",
                 color_continuous_scale="OrRd", text_auto=".1f")
    fig.update_layout(height=380, xaxis_title="", title=f"Margen para detectar el 99 % de los excesos de {L} °C")
    st.plotly_chart(fig, width="stretch")
with c2:
    st.dataframe(tab.set_index("modelo").style.format(precision=2), width="stretch")
    mejor = tab.iloc[0]
    U.nota(f"<b>Recomendación:</b> con <b>{mejor['modelo']}</b> basta un margen de "
           f"<b>{mejor['margen necesario (K)']:.1f} K</b> por debajo del límite para detectar el 99 % de los excesos, "
           f"con un {mejor['falsas alarmas (% del tiempo)']:.1f} % del tiempo en falsa alarma. "
           "Sin sensor, el fabricante tendría que asumir el peor caso y reservar un margen mucho mayor o "
           "sobredimensionar el motor.")

# --------------------------------------------------------------------------
# Mapa de operación segura
# --------------------------------------------------------------------------
st.divider()
st.subheader("Mapa de operación segura")
st.markdown(
    "La pregunta que el sensor virtual permite contestar a un ingeniero: **¿cuánto tiempo puede trabajar el motor "
    "en cada punto (velocidad, par) antes de que la zona elegida llegue al umbral de alarma?** Para cada celda se "
    "construye un ciclo (reposo y después el punto fijo, con tensiones y corrientes típicas medidas) y se envía a la "
    f"API. El umbral es el de arriba: **{L} °C − {margen:.1f} K** en {U.label(tg).split(" (")[0].lower()}.")
m1, m2, m3, m4 = st.columns(4)
cool_m = m1.slider("Refrigerante (°C)", 10, 90, 40, 5, key="mapa_cool")
amb_m = m2.slider("Ambiente (°C)", 5, 35, 23, key="mapa_amb")
hor_m = m3.slider("Horizonte (min)", 30, 180, 90, 15, key="mapa_hor",
                  help="Más horizonte = secuencias más largas y más tiempo de cálculo.")
resol = m4.select_slider("Resolución de la rejilla", ["5×5", "6×6", "8×8"], "6×6", key="mapa_res")
n_r = int(resol[0])
VELS = np.linspace(1000, 6000, n_r).round(-2)
PARES = np.linspace(20, 230, n_r).round()
P_MAX_KW = 52.0       # potencia de pico del motor (envolvente física)
DIST_MAX = 0.06       # distancia media a los 50 vecinos (escala normalizada) por encima de la cual no hay datos

clave = (tg, L, margen, cool_m, amb_m, hor_m, n_r)
if st.button("Calcular el mapa con la API", type="primary"):
    nn, _ = U.vecinos_electricos()
    umbral = L - margen
    Z = np.full((n_r, n_r), np.nan)
    estado = np.full((n_r, n_r), "", dtype=object)
    barra = st.progress(0.0, text="Consultando a la API…")
    total = n_r * n_r
    for i, par in enumerate(PARES):
        for j, vel in enumerate(VELS):
            barra.progress((i * n_r + j + 1) / total, text=f"{vel:.0f} rpm · {par:.0f} N·m")
            if par * vel * 2 * np.pi / 60 / 1000 > P_MAX_KW:
                estado[i, j] = "> 52 kW"
                continue
            d, _ = nn.kneighbors([[vel / 6000, par / 250]])
            if d.mean() > DIST_MAX:
                estado[i, j] = "sin datos"
                continue
            seq = U.ciclo_trabajo([(10, 0, 0), (hor_m, vel, par)], cool_m, amb_m)
            out, err = U.api_post("predict_profile", {"muestras": U.to_records(seq)}, timeout=120)
            if err:
                barra.empty()
                st.error(err)
                st.stop()
            y = np.asarray(out[tg])[10 * 60 * C.SAMPLE_RATE_HZ:]
            cruza = np.flatnonzero(y >= umbral)
            if len(cruza):
                Z[i, j] = cruza[0] / C.SAMPLE_RATE_HZ / 60
                estado[i, j] = f"{Z[i, j]:.0f} min"
            else:
                Z[i, j] = hor_m
                estado[i, j] = f"> {hor_m} min"
    barra.empty()
    st.session_state["mapa"] = {"clave": clave, "Z": Z, "estado": estado, "vels": VELS, "pares": PARES}

mapa = st.session_state.get("mapa")
if mapa is None:
    st.info("Pulsa el botón: con la rejilla 6×6 y 90 min son unas 25 consultas (pocos segundos).")
else:
    if mapa["clave"] != clave:
        st.caption("⚠ El mapa mostrado se calculó con otros parámetros. Vuelve a pulsar el botón para actualizarlo.")
    Z, estado = mapa["Z"], mapa["estado"]
    hor_c = mapa["clave"][5]
    fig = go.Figure(go.Heatmap(
        z=Z, x=[f"{v:.0f}" for v in mapa["vels"]], y=[f"{p:.0f}" for p in mapa["pares"]],
        text=estado, texttemplate="%{text}", textfont=dict(size=12),
        colorscale=[[0, U.RED], [0.35, "#E8904F"], [0.7, "#F2D27A"], [1, "#4CAF7A"]], zmin=0, zmax=hor_c,
        colorbar=dict(title="min hasta<br>la alarma"), xgap=3, ygap=3,
        hovertemplate="%{x} rpm · %{y} N·m<br>%{text}<extra></extra>"))
    fig.update_layout(height=520, xaxis_title="velocidad (rpm)", yaxis_title="par (N·m)",
                      title=f"Minutos hasta {L} °C − {margen:.1f} K en {U.label(tg).split(" (")[0].lower()} "
                            f"(refrigerante {mapa['clave'][3]} °C, ambiente {mapa['clave'][4]} °C)",
                      plot_bgcolor="#E3DDD1")
    st.plotly_chart(fig, width="stretch")
    seguras = np.sum(Z >= hor_c)
    validas = np.sum(~np.isnan(Z))
    U.nota(f"<b>Lectura:</b> verde = el motor aguanta todo el horizonte en ese punto; rojo = la alarma salta pronto. "
           f"{seguras} de {validas} puntos con datos son seguros durante {hor_c} min. Las celdas vacías están fuera de "
           f"la potencia de pico ({P_MAX_KW:.0f} kW) o lejos de los puntos ensayados: allí el modelo extrapolaría y "
           "no se le pregunta. Es una herramienta de diseño: dice qué ciclos de trabajo admite el motor sin "
           "sobredimensionarlo, y cómo cambia el margen si mejora la refrigeración.")
