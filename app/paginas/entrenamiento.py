"""Panel interactivo para entrenar, evaluar y comparar modelos en tiempo real."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import GroupKFold, cross_val_score

import guia as G
import selectores as S
import utils as U
from utils import C, F
from motortemp import models as M

U.page_header("Modelos", "Entrenar y comparar modelos",
              "Elige modelos, variables e hiperparámetros. Cada modelo se entrena con las sesiones de entrenamiento "
              "y se evalúa con **sesiones completas que nunca ha visto**.")
G.mostrar_guia("paginas/entrenamiento.py")

df = U.load_features()
if "historial" not in st.session_state:
    st.session_state["historial"] = []

sesiones = sorted(df[C.SESSION].unique())
min_por_span = {s: f"{s / C.SAMPLE_RATE_HZ / 60:.0f} min" for s in C.EWMA_SPANS}

# --------------------------------------------------------------------------
# Configuración del experimento
# --------------------------------------------------------------------------
with st.form("config"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**1 · Modelos**")
        elegidos = S.elegir_varios(st, "Modelos a comparar", M.available_models(), key="ent_modelos",
                                   fmt=S.fmt_modelo)
    with c2:
        st.markdown("**2 · Variables y salidas**")
        use_raw = st.checkbox("Señales instantáneas (8)", False)
        use_der = st.checkbox("Derivadas físicas (i_s, u_s, potencias)", False)
        spans = S.elegir_varios(st, "Ventanas de memoria (EWMA)", C.EWMA_SPANS, key="ent_spans",
                                fmt=lambda s: min_por_span[s])
        sin_par = st.checkbox("Excluir el par (torque)", False,
                              help="En un coche el par no se mide directamente: se estima.")
        targets = S.elegir_varios(st, "Temperaturas a estimar", C.TARGETS, key="ent_targets")
    with c3:
        st.markdown("**3 · Datos y validación**")
        test_prof = st.multiselect("Sesiones de test", sesiones, default=C.TEST_PROFILES)
        paso = st.slider("Usar 1 de cada N filas de entrenamiento", 2, 30, 6,
                         help="Menos filas = entrenamiento más rápido. Todas las sesiones siguen representadas.")
        cv = st.checkbox("Añadir validación cruzada por sesiones (GroupKFold, 3 pliegues)", False,
                         help="Más fiable pero tarda unas 3 veces más.")

    with st.expander("¿Qué significa cada opción? · modelos, variables y temperaturas", expanded=False,
                     icon=":material/help:"):
        e1, e2, e3 = st.columns(3)
        with e1:
            st.markdown("**Modelos**")
            st.markdown(S.descripcion_html("Los algoritmos que se van a entrenar como sensor virtual. Eliges varios para comparar cuál estima mejor la temperatura y cuánto tarda cada uno.", U.COPPER), unsafe_allow_html=True)
            for n in M.available_models():
                st.markdown(f"<div style='font-size:.82rem;margin-bottom:6px'><b style='color:{U.COPPER}'>{n}</b> · "
                            f"{S.MODELOS[n]}</div>", unsafe_allow_html=True)
        with e2:
            st.markdown("**Variables de entrada**")
            st.markdown(S.descripcion_html("Qué información recibe el modelo para estimar la temperatura. Las eliges para ver cuánto aporta cada grupo, sobre todo las medias móviles (la memoria térmica).", U.BLUE), unsafe_allow_html=True)
            for n, txt in [
                ("Señales instantáneas (8)", "los valores medidos en ese instante (tensiones, corrientes, velocidad, "
                 "par, refrigerante y ambiente). No tienen memoria: por sí solas explican mal la temperatura."),
                ("Derivadas físicas", "magnitudes con significado físico calculadas a partir de las señales: módulo "
                 "de corriente y de tensión y potencias. Las pérdidas en el cobre son ∝ i_s²."),
                ("Ventanas EWMA", "medias móviles de todas las anteriores: la <b>memoria térmica</b>. 11 min recoge "
                 "calentamientos rápidos (devanado); 79 min, la inercia lenta (yugo e imanes). Sin ninguna ventana "
                 "el error se multiplica."),
                ("Excluir el par", "en un coche de serie el par no se mide, se estima. Sirve para comprobar si el "
                 "modelo funciona sin él.")]:
                st.markdown(f"<div style='font-size:.82rem;margin-bottom:6px'><b style='color:{U.BLUE}'>{n}</b> · "
                            f"{txt}</div>", unsafe_allow_html=True)
        with e3:
            st.markdown("**Temperaturas a estimar**")
            st.markdown(S.descripcion_html("Las zonas del motor que el modelo tiene que aprender a estimar. Eliges cuáles entrenar; menos zonas = entrenamiento más rápido.", U.INK), unsafe_allow_html=True)
            for t in C.TARGETS:
                st.markdown(f"<div style='font-size:.82rem;margin-bottom:6px'><b style='color:{U.COLORES_T[t]}'>"
                            f"{U.label(t)}</b> · {S.TEMPERATURAS[t]}</div>", unsafe_allow_html=True)
        # El mismo aire abajo que arriba
        st.markdown(f"<div style='height:{S.ESPACIO_FINAL}'></div>", unsafe_allow_html=True)

    with st.expander("Hiperparámetros", expanded=False):
        h1, h2, h3 = st.columns(3)
        hp = {}
        with h1:
            st.markdown("*Ridge / PCA + Ridge*")
            a = st.select_slider("alpha (regularización)", [0.01, 0.1, 1.0, 10.0, 100.0], 1.0)
            ncomp = st.slider("Componentes PCA", 2, 60, 15)
            hp["Ridge"] = {"alpha": a}
            hp["PCA + Ridge"] = {"alpha": a, "n_components": ncomp}
            hp["Regresión lineal"] = {}
        with h2:
            st.markdown("*Random Forest / LightGBM*")
            n_est = st.slider("Nº de árboles", 20, 400, 100, 20)
            depth = st.slider("Profundidad máx. (RF)", 4, 30, 14)
            lr = st.select_slider("learning_rate (LightGBM)", [0.01, 0.03, 0.05, 0.1, 0.2], 0.05)
            leaves = st.slider("num_leaves (LightGBM)", 8, 128, 31)
            hp["Random Forest"] = {"n_estimators": n_est, "max_depth": depth}
            hp["LightGBM"] = {"n_estimators": n_est, "learning_rate": lr, "num_leaves": leaves}
        with h3:
            st.markdown("*Red neuronal (MLP)*")
            opciones_capas = {"16": (16,), "32": (32,), "32-16": (32, 16), "64-32": (64, 32), "32-32-16": (32, 32, 16)}
            capas = st.selectbox("Neuronas por capa oculta", list(opciones_capas), index=2)
            alpha_mlp = st.select_slider("alpha (L2)", [1e-5, 1e-4, 1e-3, 1e-2], 1e-3)
            lr_mlp = st.select_slider("learning_rate_init", [5e-4, 1e-3, 3e-3], 1e-3)
            it = st.slider("Épocas máximas", 20, 300, 150, 10)
            hp["Red neuronal (MLP)"] = {"hidden_layer_sizes": opciones_capas[capas], "alpha": alpha_mlp,
                                        "learning_rate_init": lr_mlp, "max_iter": it}
    lanzar = st.form_submit_button("Entrenar y evaluar", type="primary", width="stretch")

cols = [c for c in F.feature_columns(use_raw, use_der, sorted(spans))
        if not (sin_par and c.startswith("torque"))]
train = df[~df[C.SESSION].isin(test_prof)]
test = df[df[C.SESSION].isin(test_prof)]
st.caption(f"{len(cols)} variables de entrada · {len(train.iloc[::paso]):,} filas de entrenamiento "
           f"({train[C.SESSION].nunique()} sesiones) · {len(test):,} filas de test ({len(test_prof)} sesiones)")

# --------------------------------------------------------------------------
# Entrenamiento
# --------------------------------------------------------------------------
if lanzar:
    if not elegidos or not cols or not targets or not test_prof:
        st.warning("Elige al menos un modelo, un grupo de variables, una temperatura y una sesión de test.")
        st.stop()
    resultados, preds = {}, {}
    barra = st.progress(0.0, text="Entrenando…")
    Xtr, Ytr = train[cols].iloc[::paso], train[targets].iloc[::paso]
    for i, nombre in enumerate(elegidos):
        barra.progress(i / len(elegidos), text=f"Entrenando {nombre}…")
        try:
            m = M.make_model(nombre, **hp.get(nombre, {}))
            if nombre == "PCA + Ridge":
                m.set_params(pca__n_components=min(hp[nombre]["n_components"], len(cols)))
            m, t_fit = M.fit_and_time(m, Xtr, Ytr)
            p, us = M.predict_and_time(m, test[cols])
            p = p.reshape(len(test), -1)
            met = F.regression_metrics(test[targets], p, targets=targets)
            fila = {"MSE (K²)": met.loc["Media", "MSE (K²)"], "MAE (K)": met.loc["Media", "MAE (K)"],
                    "Error máx. (K)": met.loc["Media", "Error máx. (K)"], "R²": met.loc["Media", "R²"],
                    "Parámetros": M.count_parameters(m), "Entrenamiento (s)": t_fit, "µs / muestra": us}
            for t in targets:
                fila[f"MSE {t}"] = met.loc[t, "MSE (K²)"]
            if cv:
                sub = train.iloc[::paso * 2]
                s = -cross_val_score(M.make_model(nombre, **hp.get(nombre, {})), sub[cols], sub[targets],
                                     groups=sub[C.SESSION], cv=GroupKFold(3), scoring="neg_mean_squared_error")
                fila["MSE CV (K²)"] = s.mean()
                fila["± CV"] = s.std()
            resultados[nombre], preds[nombre] = fila, p
        except Exception as e:  # noqa: BLE001
            st.error(f"{nombre}: {e}")
    barra.progress(1.0, text="Listo")
    st.session_state["ultimo"] = {"resultados": resultados, "preds": preds, "targets": targets,
                                  "test_prof": test_prof, "test_idx": test.index.values}
    etiqueta = f"#{len(st.session_state['historial']) + 1}"
    for n, r in resultados.items():
        st.session_state["historial"].append({
            "experimento": etiqueta, "modelo": n, "variables": len(cols),
            "ventanas": ", ".join(min_por_span[s] for s in sorted(spans)) or "ninguna",
            "sin par": sin_par, "1 de cada": paso, **{k: r[k] for k in ["MSE (K²)", "Error máx. (K)", "Parámetros",
                                                                        "Entrenamiento (s)"]}})

# --------------------------------------------------------------------------
# Resultados
# --------------------------------------------------------------------------
ult = st.session_state.get("ultimo")
if not ult or not ult["resultados"]:
    st.info("Elige al menos un modelo, un grupo de variables y una temperatura, y pulsa **Entrenar y evaluar**. "
            "Con dos modelos y todas las variables tarda menos de un minuto.", icon=":material/touch_app:")
    st.stop()

res = pd.DataFrame(ult["resultados"]).T
mejor = res["MSE (K²)"].idxmin()
st.subheader("Resultados en las sesiones de test")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Mejor modelo", mejor)
k2.metric("MSE medio", f"{res.loc[mejor, 'MSE (K²)']:.2f} K²".replace(".", ","),
          delta=f"{res.loc[mejor, 'MSE (K²)'] - C.OBJETIVO_MINIMO_MSE:+.2f} vs objetivo 4,5", delta_color="inverse")
k3.metric("Error típico", f"{np.sqrt(res.loc[mejor, 'MSE (K²)']):.2f} °C".replace(".", ","))
k4.metric("Error máximo", f"{res.loc[mejor, 'Error máx. (K)']:.1f} K".replace(".", ","),
          delta=f"{res.loc[mejor, 'Error máx. (K)'] - C.OBJETIVO_MAX_ERR:+.1f} vs 10 K", delta_color="inverse")

st.dataframe(res.style.format(precision=3).highlight_min(subset=["MSE (K²)", "Error máx. (K)"], color="#E9C9AE"),
             width="stretch")

c1, c2 = st.columns(2)
with c1:
    mse_t = res[[f"MSE {t}" for t in ult["targets"]]].copy()
    mse_t.columns = [U.label(t) for t in ult["targets"]]
    fig = px.bar(mse_t, barmode="group", labels={"value": "MSE (K²)", "index": "", "variable": ""},
                 color_discrete_sequence=[U.COLORES_T[t] for t in ult["targets"]])
    fig.add_hline(y=C.OBJETIVO_MINIMO_MSE, line_dash="dash", annotation_text="objetivo mínimo 4,5")
    fig.add_hline(y=C.OBJETIVO_META_MSE, line_dash="dot", annotation_text="meta 3,0")
    fig.update_layout(height=420, title="MSE por temperatura")
    G.grafico(fig, 'El error de cada modelo entrenado, separado por temperatura.', 'Barra baja = mejor; las líneas marcan el objetivo (4,5) y la meta (3).', 'Qué modelo gana y qué zona del motor le cuesta más.')
with c2:
    bench = pd.DataFrame(C.BENCHMARK).T
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bench["params"], y=bench["mse"], mode="markers+text", text=bench.index,
                             textposition="top center", name="publicado", marker=dict(size=11, color=U.GREY)))
    fig.add_trace(go.Scatter(x=res["Parámetros"].clip(lower=1), y=res["MSE (K²)"], mode="markers+text",
                             text=res.index, textposition="bottom center", name="este experimento",
                             marker=dict(size=14, color=U.COPPER, symbol="diamond")))
    fig.update_layout(height=420, title="Precisión frente a tamaño (y frente a la literatura)",
                      xaxis=dict(type="log", title="nº de parámetros (log)"), yaxis_title="MSE medio (K²)")
    G.grafico(fig, 'Precisión (vertical) frente a tamaño (horizontal) de tus modelos y de los publicados.', 'Abajo a la izquierda es lo ideal: preciso y pequeño.', 'Si un modelo grande compensa su tamaño frente a otros más simples.')

st.subheader("Estimación frente a medida")
c1, c2, c3 = st.columns(3)
sp = c1.selectbox("Sesión de test", ult["test_prof"])
tg = S.elegir(c2, "Temperatura", ult["targets"], key="ent_res_tg")
mods = S.elegir_varios(c3, "Modelos", list(ult["preds"]), key="ent_res_mods", fmt=S.fmt_modelo)
S.explicar(S.grupo("Temperatura", ult["targets"], S.TEMPERATURAS, tg,
                   descripcion="La zona del motor de la que quieres ver los resultados del entrenamiento que acabas de lanzar."),
           S.grupo("Modelos", list(ult["preds"]), S.MODELOS, mods, fmt=S.fmt_modelo, color=U.COPPER,
                   descripcion="Los modelos recién entrenados que quieres dibujar. Elige varios para comparar cuál sigue mejor a la temperatura real."))
if tg is None or not mods:
    S.falta(f"una temperatura y al menos un modelo (el mejor de este experimento es {mejor})")
    tg = None
if tg is not None:
    test_now = df.loc[ult["test_idx"]]
    mask = (test_now[C.SESSION] == sp).values
    j = ult["targets"].index(tg)
    t = U.session_minutes(mask.sum())
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=test_now[tg].values[mask], name="medido", line=dict(color=U.INK, width=4)))
    for i, n in enumerate(mods):
        fig.add_trace(go.Scatter(x=t, y=ult["preds"][n][mask, j], name=n,
                                 line=dict(width=2, dash="dash", color=U.COLORES_MODELOS[i % 8])))
    fig.update_layout(height=420, xaxis_title="minutos", yaxis_title="°C", title=f"Sesión {sp} · {U.label(tg)}")
    G.grafico(fig, 'La temperatura medida (negro) y la que estima cada modelo (discontinuas) en una sesión de test.', 'Cuanto más pegada a la línea negra, mejor.', 'En qué momentos de la sesión falla cada modelo.')

    c1, c2 = st.columns(2)
    with c1:
        errs = pd.DataFrame({n: ult["preds"][n][:, j] - test_now[tg].values for n in mods})
        fig = px.histogram(errs.melt(var_name="modelo", value_name="error"), x="error", color="modelo", nbins=80,
                           barmode="overlay", opacity=0.6, labels={"error": "estimado − medido (K)"})
        fig.update_layout(height=350, title="Distribución del error (todas las sesiones de test)")
        G.grafico(fig, 'Cómo se reparten los errores (estimado − medido) de cada modelo.', 'Lo ideal es una campana estrecha y centrada en 0.', 'Si un modelo se equivoca siempre hacia arriba o hacia abajo (sesgo).')
    with c2:
        if mods:
            e = np.abs(ult["preds"][mods[0]][:, j] - test_now[tg].values)
            d = pd.DataFrame({"velocidad": test_now["motor_speed"].values, "par": test_now["torque"].values, "error": e})
            fig = px.density_heatmap(d, x="velocidad", y="par", z="error", histfunc="avg", nbinsx=12, nbinsy=10,
                                     color_continuous_scale="Reds", labels={"error": "error abs. medio (K)"})
            fig.update_layout(height=350, title=f"{mods[0]}: dónde se equivoca más")
            G.grafico(fig, 'El error medio del primer modelo elegido en cada zona de velocidad y par.', 'Más rojo = más error en ese punto de trabajo.', 'En qué condiciones de uso es menos fiable.')

# --------------------------------------------------------------------------
st.subheader("Historial de experimentos de esta sesión")
hist = pd.DataFrame(st.session_state["historial"])
if not hist.empty:
    fig = px.scatter(hist, x="Parámetros", y="MSE (K²)", color="modelo", symbol="experimento", log_x=True,
                     hover_data=["variables", "ventanas", "sin par", "1 de cada"], size_max=14)
    fig.update_traces(marker=dict(size=12))
    fig.add_hline(y=C.OBJETIVO_MINIMO_MSE, line_dash="dash")
    fig.update_layout(height=360)
    G.grafico(fig, 'Todos tus experimentos de esta sesión: tamaño frente a error.', 'Cada símbolo es un experimento; pasa el ratón para ver su configuración.', 'Qué cambios de configuración mejoran de verdad el resultado.')
    st.dataframe(hist.style.format(precision=3), width="stretch")
    c1, c2 = st.columns([1, 4])
    c1.download_button("Descargar CSV", hist.to_csv(index=False).encode(), "experimentos.csv", "text/csv")
    if c2.button("Borrar historial"):
        st.session_state["historial"] = []
        st.rerun()
