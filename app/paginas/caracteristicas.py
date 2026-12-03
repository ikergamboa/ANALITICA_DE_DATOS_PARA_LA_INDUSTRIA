"""Ingeniería de características: medias móviles (memoria térmica), relevancia y PCA."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler

import utils as U
from utils import C, F

U.page_header("Ingeniería de características", "De señales instantáneas a memoria térmica",
              "El modelo solo ve una fila cada vez. Para que «recuerde» lo que ha pasado en los últimos minutos "
              "le damos **medias móviles exponenciales (EWMA)** de cada señal.")

df = U.load_features()
BASE = C.INPUTS + F.DERIVED

tab_ewma, tab_rel, tab_pca = st.tabs(["Medias móviles (EWMA)", "Relevancia de variables", "PCA"])

# --------------------------------------------------------------------------
with tab_ewma:
    st.latex(r"m_t = \alpha\,x_t + (1-\alpha)\,m_{t-1}, \qquad \alpha = \frac{2}{\text{span}+1}")
    c1, c2 = st.columns([1, 3])
    with c1:
        sesiones = sorted(df[C.SESSION].unique())
        pid = st.selectbox("Sesión", sesiones, index=sesiones.index(10) if 10 in sesiones else 0)
        var = st.selectbox("Señal", BASE, index=BASE.index("i_s"), format_func=U.label)
        obj = st.selectbox("Temperatura a comparar", C.TARGETS, index=0, format_func=U.label)
        minutos = st.slider("Ventana (span) en minutos", 1, 120, 28,
                            help="span en muestras = minutos × 60 × 2 Hz")
    with c2:
        s = df[df[C.SESSION] == pid].reset_index(drop=True)
        span_ds = max(1, minutos * 60 * C.SAMPLE_RATE_HZ / C.DOWNSAMPLE)  # misma ventana a 0,5 Hz
        ew = s[var].ewm(span=span_ds, adjust=False).mean()
        t = U.session_minutes(len(s))
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=t, y=s[var], name=f"{U.label(var)} instantánea",
                                 line=dict(color="#C9C1B3", width=1)))
        fig.add_trace(go.Scatter(x=t, y=ew, name=f"EWMA {minutos} min", line=dict(color=U.BLUE, width=3)))
        fig.add_trace(go.Scatter(x=t, y=s[obj], name=U.label(obj), line=dict(color=U.COPPER, width=3)),
                      secondary_y=True)
        r_inst, r_ew = s[var].corr(s[obj]), ew.corr(s[obj])
        fig.update_layout(height=430, title=f"Correlación con {U.label(obj)}: instantánea {r_inst:.2f} → EWMA {r_ew:.2f}")
        fig.update_xaxes(title_text="minutos"); fig.update_yaxes(title_text="°C", secondary_y=True)
        st.plotly_chart(fig, width="stretch")

    st.markdown("##### ¿Qué ventana explica mejor cada temperatura?")
    st.caption("Correlación entre la EWMA de la señal elegida y cada temperatura, para ventanas de 1 a 120 min "
               "(todas las sesiones, calculada por sesión). El máximo indica la escala de tiempo térmica de cada zona.")

    @st.cache_data(show_spinner="Calculando correlaciones para cada ventana…")
    def corr_por_ventana(var: str) -> pd.DataFrame:
        d = df[[C.SESSION, var] + C.TARGETS].iloc[::2]
        rows = []
        for m in [1, 3, 6, 10, 15, 20, 28, 35, 45, 53, 65, 79, 95, 120]:
            span = m * 60 * C.SAMPLE_RATE_HZ / (C.DOWNSAMPLE * 2)
            e = d.groupby(C.SESSION)[var].transform(lambda x: x.ewm(span=span, adjust=False).mean())
            rows.append({"minutos": m, **{t: abs(e.corr(d[t])) for t in C.TARGETS}})
        return pd.DataFrame(rows)

    cv = corr_por_ventana(var)
    fig = go.Figure()
    for tg in C.TARGETS:
        fig.add_trace(go.Scatter(x=cv["minutos"], y=cv[tg], name=U.label(tg), mode="lines+markers",
                                 line=dict(color=U.COLORES_T[tg], width=3)))
    for sp in C.EWMA_SPANS:
        fig.add_vline(x=sp / C.SAMPLE_RATE_HZ / 60, line_dash="dot", line_color="#B4BAC2")
    fig.update_layout(height=380, xaxis_title="ventana de la EWMA (min) · líneas punteadas: ventanas del modelo",
                      yaxis_title="|correlación|")
    st.plotly_chart(fig, width="stretch")
    U.nota("Ninguna ventana sirve para todo: cada zona del motor tiene su propia «velocidad térmica». "
           f"Por eso el modelo usa a la vez cuatro ventanas ({', '.join(f'{s/120:.0f}' for s in C.EWMA_SPANS)} min) "
           "y deja que el algoritmo combine la memoria corta y la larga.")

# --------------------------------------------------------------------------
with tab_rel:
    c1, c2 = st.columns([1, 3])
    with c1:
        obj = st.selectbox("Temperatura", C.TARGETS, format_func=U.label, key="rel_obj")
        topk = st.slider("Mostrar las k más relevantes", 5, 40, 20)
        n = st.select_slider("Muestras para la información mutua", [5_000, 10_000, 20_000, 40_000], 10_000)

    @st.cache_data(show_spinner="Calculando información mutua…")
    def relevancia(obj: str, n: int) -> pd.DataFrame:
        cols = F.feature_columns()
        smp = df.sample(n, random_state=0)
        mi = mutual_info_regression(smp[cols], smp[obj], random_state=0)
        corr = smp[cols].corrwith(smp[obj]).abs()
        return pd.DataFrame({"Información mutua": mi, "|Pearson|": corr.values}, index=cols)

    rel = relevancia(obj, n).sort_values("Información mutua", ascending=False).head(topk)
    rel["tipo"] = np.where(rel.index.str.contains("ewma"), "media móvil (EWMA)", "instantánea / derivada")
    with c2:
        fig = px.bar(rel.iloc[::-1], x="Información mutua", y=rel.index[::-1], color="tipo", orientation="h",
                     color_discrete_map={"media móvil (EWMA)": U.COPPER, "instantánea / derivada": U.BLUE},
                     hover_data=["|Pearson|"])
        fig.update_layout(height=max(380, topk * 22), yaxis_title="", title=f"Variables más informativas para {U.label(obj)}")
        st.plotly_chart(fig, width="stretch")
    imp = U.load_csv_artifact("importancia_permutacion.csv")
    if imp is not None:
        st.markdown("##### Importancia por permutación del modelo final (calculada en el notebook)")
        s = imp.iloc[:, 0].sort_values(ascending=False).head(topk)
        fig = px.bar(x=s.values[::-1], y=s.index[::-1], orientation="h",
                     labels={"x": "aumento del MSE al desordenar la variable (K²)", "y": ""})
        fig.update_traces(marker_color=U.INK); fig.update_layout(height=max(380, topk * 22))
        st.plotly_chart(fig, width="stretch")
    U.nota("La información mutua mide cuánto dice una variable sobre la temperatura, aunque la relación no sea lineal. "
           "Las primeras posiciones son casi siempre medias móviles: confirman que la memoria térmica es la clave.")

# --------------------------------------------------------------------------
with tab_pca:
    c1, c2 = st.columns([1, 3])
    with c1:
        ncomp = st.slider("Componentes principales", 2, 40, 10)
        color = st.selectbox("Colorear la proyección por", C.TARGETS + ["motor_speed", "coolant"], format_func=U.label)

    @st.cache_data(show_spinner="Ajustando PCA…")
    def ajustar_pca():
        cols = F.feature_columns()
        smp = df.sample(40_000, random_state=0)
        Z = StandardScaler().fit_transform(smp[cols])
        p = PCA().fit(Z)
        return p, p.transform(Z)[:, :2], smp, cols

    pca, proj, smp, cols = ajustar_pca()
    cum = np.cumsum(pca.explained_variance_ratio_)
    with c1:
        st.metric(f"Varianza explicada con {ncomp} componentes", f"{cum[ncomp-1]*100:.2f} %")
        st.metric("Componentes para el 99 %", int(np.argmax(cum >= 0.99) + 1))
    with c2:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        k = np.arange(1, 41)
        fig.add_trace(go.Bar(x=k, y=pca.explained_variance_ratio_[:40], name="por componente",
                             marker_color=[U.COPPER if i < ncomp else "#D5CDBE" for i in range(40)]))
        fig.add_trace(go.Scatter(x=k, y=cum[:40], name="acumulada", line=dict(color=U.INK, width=2)), secondary_y=True)
        fig.update_layout(height=340, title="Varianza explicada", xaxis_title="componente")
        st.plotly_chart(fig, width="stretch")
    c3, c4 = st.columns(2)
    with c3:
        fig = px.scatter(x=proj[:, 0], y=proj[:, 1], color=smp[color].values, opacity=0.5,
                         color_continuous_scale="Inferno", labels={"x": "PC1", "y": "PC2", "color": U.label(color)})
        fig.update_traces(marker=dict(size=3)); fig.update_layout(height=420, title="Proyección en las dos primeras componentes")
        st.plotly_chart(fig, width="stretch")
    with c4:
        pc = st.radio("Cargas de la componente", ["PC1", "PC2", "PC3"], horizontal=True)
        j = int(pc[-1]) - 1
        load = pd.Series(pca.components_[j], index=cols)
        top = load.reindex(load.abs().sort_values(ascending=False).index).head(12)
        fig = px.bar(x=top.values[::-1], y=top.index[::-1], orientation="h", labels={"x": "carga", "y": ""})
        fig.update_traces(marker_color=U.BLUE); fig.update_layout(height=420, title=f"Variables que más pesan en {pc}")
        st.plotly_chart(fig, width="stretch")
    res = U.load_results()
    if res and res.get("reduccion"):
        red = pd.DataFrame(res["reduccion"])
        st.markdown("##### ¿Y para predecir? Resultado del notebook")
        fig = px.line(red[red["Método"] != "Sin par (torque)"], x="Nº variables / componentes", y="MSE val (K²)",
                      color="Método", markers=True, color_discrete_sequence=[U.COPPER, U.BLUE], log_y=True)
        fig.add_hline(y=C.OBJETIVO_MINIMO_MSE, line_dash="dash", annotation_text="objetivo mínimo")
        fig.update_layout(height=350, yaxis_title="MSE en validación (K², log)")
        st.plotly_chart(fig, width="stretch")
        U.nota("Pocas componentes explican casi toda la varianza de las <b>entradas</b>, pero no necesariamente la "
               "información que importa para las <b>temperaturas</b>: compara esta curva con la de varianza explicada.")
