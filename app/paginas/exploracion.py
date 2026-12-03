"""Exploración interactiva de los datos (análisis exploratorio del notebook, en dinámico)."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import time

import utils as U
import visuales as V
from utils import C

U.page_header("Análisis exploratorio", "Exploración de los datos",
              "69 sesiones de ensayo de un motor real. Elige qué mirar en cada pestaña.")

df = U.load_features()
raw_cols = C.INPUTS + C.TARGETS

tab_banco, tab_ses, tab_dist, tab_corr, tab_op, tab_cal = st.tabs(
    ["Banco de pruebas", "Sesiones en el tiempo", "Distribuciones", "Correlaciones", "Puntos de operación",
     "Calidad y estadística"])

# --------------------------------------------------------------------------
with tab_banco:
    st.markdown("**De dónde salen los datos.** El motor estudiado está unido por un eje a un motor de carga de "
                "210 kW, que impone la velocidad, mientras un inversor controla el par. Los sensores registran "
                "las 13 columnas del dataset dos veces por segundo. Elige una sesión y un instante, o reprodúcela.")
    sesiones_b = sorted(df[C.SESSION].unique())
    c1, c2, c3 = st.columns([1, 2, 1])
    pid_b = c1.selectbox("Sesión", sesiones_b, index=sesiones_b.index(20) if 20 in sesiones_b else 0, key="banco_ses")
    sb = df[df[C.SESSION] == pid_b].reset_index(drop=True)
    tmin = U.session_minutes(len(sb))
    minuto = c2.slider("Instante (minuto de la sesión)", 0.0, float(tmin[-1]), float(min(30.0, tmin[-1])), 0.5,
                       key="banco_min")
    velocidad_rep = c3.select_slider("Velocidad de reproducción", ["×60", "×120", "×300"], "×120",
                                     help="×120 = cada segundo de pantalla son 2 minutos de ensayo.")
    reproducir = c3.button("▶ Reproducir desde este instante", width="stretch")
    banco_ph = st.empty()
    k = int(np.searchsorted(tmin, minuto))
    k = min(k, len(sb) - 1)
    medidas = {t: float(sb[t].iloc[k]) for t in C.TARGETS}
    banco_ph.markdown(V.banco_html(sb.iloc[k].to_dict(), medidas, angulo=0, minuto=float(tmin[k])),
                      unsafe_allow_html=True)
    if reproducir:
        factor = int(velocidad_rep[1:])
        paso_muestras = max(1, int(factor * 0.25 * C.SAMPLE_RATE_HZ / C.DOWNSAMPLE))  # cada 0,25 s de pantalla
        angulo, t_prev, vel_prev = 0.0, time.perf_counter(), float(sb["motor_speed"].iloc[k])
        for j in range(k, len(sb), paso_muestras):
            ahora = time.perf_counter()
            angulo += 360 * min(2.0, max(0.0, vel_prev) / 6000 * 2.0) * (ahora - t_prev)
            t_prev, vel_prev = ahora, float(sb["motor_speed"].iloc[j])
            banco_ph.markdown(V.banco_html(sb.iloc[j].to_dict(), {t: float(sb[t].iloc[j]) for t in C.TARGETS},
                                           angulo=angulo, minuto=float(tmin[j])), unsafe_allow_html=True)
            time.sleep(0.25)
    fig = go.Figure()
    for v in C.TARGETS:
        fig.add_trace(go.Scatter(x=tmin, y=sb[v], name=U.label(v), line=dict(color=U.COLORES_T[v], width=2)))
    fig.add_trace(go.Scatter(x=tmin, y=sb["motor_speed"] / 60, name="velocidad / 60", line=dict(color=U.BLUE, width=1),
                             opacity=0.6))
    fig.add_vline(x=float(tmin[k]), line_color=U.INK, line_dash="dot")
    fig.update_layout(height=300, title=f"Sesión {pid_b} completa (línea punteada: instante mostrado)",
                      xaxis_title="minutos", yaxis_title="°C")
    st.plotly_chart(fig, width="stretch")
    U.nota("En el banco <b>sí</b> hay sensores de temperatura dentro del motor (en el rotor, con instrumentación especial sin contacto). "
           "Gracias a ellos existe este dataset. En un coche de serie no los hay: eso es lo que sustituye el sensor virtual.")

# --------------------------------------------------------------------------
with tab_ses:
    ses = df.groupby(C.SESSION).agg(muestras=("pm", "size"), pm_max=("pm", "max"),
                                    vel=("motor_speed", "mean")).reset_index()
    ses["horas"] = ses["muestras"] * C.DOWNSAMPLE / C.SAMPLE_RATE_HZ / 3600
    c1, c2 = st.columns([1, 3])
    with c1:
        pid = st.selectbox("Sesión (profile_id)", ses[C.SESSION],
                           index=int(np.where(ses[C.SESSION] == 20)[0][0]) if 20 in ses[C.SESSION].values else 0,
                           format_func=lambda p: f"{p} · {ses.set_index(C.SESSION).loc[p, 'horas']:.1f} h")
        arriba = st.multiselect("Panel superior (entradas)", C.INPUTS, default=["motor_speed", "torque"],
                                format_func=U.label)
        abajo = st.multiselect("Panel inferior (temperaturas)", C.TARGETS + ["coolant", "ambient"],
                               default=C.TARGETS + ["coolant"], format_func=U.label)
        if C.SESSION in df.columns and pid in C.TEST_PROFILES:
            st.info("Esta sesión está reservada como **test**: ningún modelo la ve al entrenar.")
    with c2:
        s = df[df[C.SESSION] == pid]
        t = U.session_minutes(len(s))
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                            specs=[[{"secondary_y": True}], [{}]])
        for i, v in enumerate(arriba):
            fig.add_trace(go.Scatter(x=t, y=s[v], name=U.label(v), line=dict(width=1)),
                          row=1, col=1, secondary_y=(i % 2 == 1))
        for v in abajo:
            fig.add_trace(go.Scatter(x=t, y=s[v], name=U.label(v),
                                     line=dict(width=2, color=U.COLORES_T.get(v, U.BLUE),
                                               dash="dot" if v in ("coolant", "ambient") else None)), row=2, col=1)
        fig.update_layout(height=560, title=f"Sesión {pid}")
        fig.update_xaxes(title_text="minutos", row=2, col=1, rangeslider=dict(visible=True, thickness=0.05))
        fig.update_yaxes(title_text="°C", row=2, col=1)
        st.plotly_chart(fig, width="stretch")
    U.nota("Fíjate en la diferencia de escalas de tiempo: la velocidad y el par cambian en segundos, "
           "mientras que las temperaturas tardan decenas de minutos en subir y aún más en bajar. "
           "Esa <b>inercia térmica</b> es la razón de la ingeniería de características.")
    fig = px.bar(ses.sort_values("horas"), x=ses.sort_values("horas")[C.SESSION].astype(str), y="horas",
                 color="pm_max", color_continuous_scale="OrRd", labels={"x": "sesión", "pm_max": "pm máx. (°C)"},
                 title="Duración de cada sesión (color: temperatura máxima de los imanes)")
    fig.update_layout(height=320)
    st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------
with tab_dist:
    c1, c2, c3 = st.columns(3)
    var = c1.selectbox("Variable", raw_cols, index=raw_cols.index("pm"), format_func=U.label)
    grupo = c2.radio("Comparar", ["Todo el dataset", "Entrenamiento vs test", "Por rango de refrigerante"],
                     horizontal=False)
    bins = c3.slider("Nº de intervalos", 20, 150, 60)
    d = df[[var, C.SESSION, "coolant"]].copy()
    if grupo == "Entrenamiento vs test":
        d["grupo"] = np.where(d[C.SESSION].isin(C.TEST_PROFILES), "test", "entrenamiento")
    elif grupo == "Por rango de refrigerante":
        d["grupo"] = pd.cut(d["coolant"], [0, 30, 50, 70, 120], labels=["< 30 °C", "30–50 °C", "50–70 °C", "> 70 °C"]).astype(str)
    else:
        d["grupo"] = "todas"
    fig = px.histogram(d, x=var, color="grupo", nbins=bins, histnorm="probability density", barmode="overlay",
                       opacity=0.65, marginal="box", labels={var: U.label(var)})
    fig.update_layout(height=470, title=f"Distribución de {U.label(var)}")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(d.groupby("grupo")[var].describe().round(2), width="stretch")

# --------------------------------------------------------------------------
with tab_corr:
    c1, c2 = st.columns([1, 3])
    with c1:
        metodo = st.radio("Método", ["pearson", "spearman"],
                          format_func=lambda m: {"pearson": "Pearson (lineal)", "spearman": "Spearman (monótona)"}[m])
        incluir = st.multiselect("Variables", raw_cols + ["i_s", "u_s", "S_el", "P_el", "S_x_w"],
                                 default=raw_cols, format_func=U.label)
        n = st.slider("Muestras usadas", 5_000, 100_000, 40_000, 5_000,
                      help="Una submuestra aleatoria basta para estimar la correlación y mantiene la app rápida.")
    with c2:
        if len(incluir) >= 2:
            corr = df[incluir].sample(n, random_state=0).corr(method=metodo)
            fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
            fig.update_layout(height=600, title=f"Matriz de correlación ({metodo})")
            st.plotly_chart(fig, width="stretch")
    st.markdown("##### Diagrama de dispersión")
    c1, c2, c3 = st.columns(3)
    x = c1.selectbox("Eje X", raw_cols, index=raw_cols.index("coolant"), format_func=U.label)
    y = c2.selectbox("Eje Y", raw_cols, index=raw_cols.index("stator_yoke"), format_func=U.label)
    col = c3.selectbox("Color", raw_cols, index=raw_cols.index("motor_speed"), format_func=U.label)
    smp = df.sample(min(n, 30_000), random_state=1)
    fig = px.scatter(smp, x=x, y=y, color=col, opacity=0.5, color_continuous_scale="Viridis",
                     labels={x: U.label(x), y: U.label(y), col: U.label(col)})
    fig.update_traces(marker=dict(size=3))
    fig.update_layout(height=450)
    st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------
with tab_op:
    c1, c2 = st.columns([1, 3])
    with c1:
        color_t = st.selectbox("Colorear por", C.TARGETS + ["coolant"], format_func=U.label)
        estad = st.radio("Estadístico por celda", ["media", "máximo", "nº de muestras"])
        ngrid = st.slider("Resolución de la rejilla", 15, 60, 35)
    with c2:
        d = df[["motor_speed", "torque", color_t]]
        if estad == "nº de muestras":
            fig = px.density_heatmap(d, x="motor_speed", y="torque", nbinsx=ngrid, nbinsy=ngrid,
                                     color_continuous_scale="Greys", labels=U.C.LABELS)
        else:
            fig = px.density_heatmap(d, x="motor_speed", y="torque", z=color_t, nbinsx=ngrid, nbinsy=ngrid,
                                     histfunc="avg" if estad == "media" else "max",
                                     color_continuous_scale="Inferno", labels=U.C.LABELS)
        fig.update_layout(height=520, title=f"Mapa velocidad–par · {estad} de {U.label(color_t) if estad != 'nº de muestras' else ''}")
        st.plotly_chart(fig, width="stretch")
    U.nota("En una misma combinación de velocidad y par conviven temperaturas muy distintas: "
           "el punto de operación instantáneo no basta para saber lo caliente que está el motor.")

# --------------------------------------------------------------------------
with tab_cal:
    st.markdown("##### Calidad de los datos")
    st.dataframe(U.F.quality_report(df[raw_cols]).round(2), width="stretch")
    st.markdown("##### Valores atípicos (criterio de Tukey)")
    k = st.slider("Factor k del rango intercuartílico", 1.0, 4.0, 1.5, 0.5,
                  help="Un valor es atípico si queda fuera de [Q1 − k·IQR, Q3 + k·IQR].")
    q1, q3 = df[raw_cols].quantile(.25), df[raw_cols].quantile(.75)
    iqr = q3 - q1
    pct = ((df[raw_cols] < q1 - k * iqr) | (df[raw_cols] > q3 + k * iqr)).mean().mul(100).sort_values()
    fig = px.bar(pct, orientation="h", labels={"value": "% de filas", "index": ""},
                 title=f"Porcentaje de valores fuera de Q1 − {k}·IQR … Q3 + {k}·IQR")
    fig.update_layout(height=380, showlegend=False)
    fig.update_traces(marker_color=U.COPPER)
    st.plotly_chart(fig, width="stretch")
    U.nota("Decisión del proyecto: <b>no se eliminan</b>. Los extremos de par y corriente son aceleraciones reales, "
           "justo cuando más se calienta el motor; quitarlos sesgaría el modelo hacia la conducción tranquila.")
    st.markdown("##### Estadística descriptiva")
    st.dataframe(df[raw_cols].describe().T.round(2), width="stretch")
