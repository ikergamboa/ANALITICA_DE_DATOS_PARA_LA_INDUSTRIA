"""De la estimación a la decisión: alarma de sobretemperatura y margen de seguridad."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import auc, confusion_matrix, precision_score, recall_score, roc_curve

import time

import guia as G
import selectores as S
import utils as U
import visuales as V
from utils import C

U.page_header("Toma de decisiones", "Alarma de sobretemperatura",
              "El control del motor reduce la potencia (*derating*) cuando una zona se acerca a su límite. "
              "Con el sensor virtual, la alarma salta cuando la temperatura **estimada** supera "
              "*límite − margen*. Aquí eliges el límite y el margen y ves qué consecuencias tiene.")
G.mostrar_guia("paginas/decisiones.py")

pred = U.load_test_predictions()
res = U.load_results()
if pred is None:
    st.warning("Ejecuta antes el notebook para generar las predicciones de test.")
    st.stop()

modelos = sorted({c.split("__")[0] for c in pred.columns if "__" in c})
final = res["modelo_final"] if res else modelos[0]

c1, c2, c3, c4 = st.columns(4)
tg = S.elegir(c1, "Zona a proteger", C.TARGETS, key="dec_tg")
mod = S.elegir(c2, "Modelo", modelos, key="dec_mod", fmt=S.fmt_modelo)
S.explicar(S.grupo("Zona a proteger", C.TARGETS, S.TEMPERATURAS, tg),
           S.grupo("Modelo", modelos, S.MODELOS, mod, fmt=S.fmt_modelo, color=U.COPPER))
if tg is None or mod is None:
    S.falta(f"la zona a proteger y el modelo; después podrás ajustar el límite y el margen "
            f"(el modelo desplegado es «{final}»)")
    st.stop()
lo, hi = float(pred[tg].quantile(0.5)), float(pred[tg].max())
L_nb = int(res["alarma"]["limite"]) if res else 80  # mismos valores por defecto que el notebook (apartado 8)
L_def = L_nb if round(lo) <= L_nb <= round(hi) - 1 else int(round(lo + (hi - lo) * 0.6))
L = c3.slider("Límite de temperatura (°C)", round(lo), round(hi) - 1, L_def)
margen = c4.slider("Margen de seguridad (K)", 0.0, 10.0, float(res["alarma"]["margen_recall99"]) if res else 2.5, 0.5)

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

tab_al, tab_mg, tab_co, tab_ma = st.tabs(["Alarma", "Margen por modelo", "Dos coches", "Mapa de operación segura"])

with tab_al:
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
        G.grafico(fig, 'La temperatura medida y la estimada en una sesión, con el límite y el umbral de alarma.', 'Las franjas rojas son los momentos en que se limitaría la potencia.', 'Si la alarma salta a tiempo cuando de verdad hay riesgo.')
    with col2:
        cm = confusion_matrix(real, alarma, labels=[False, True])
        cmn = cm / cm.sum(axis=1, keepdims=True)
        fig = px.imshow(cmn, text_auto=".1%", color_continuous_scale="Oranges", zmin=0, zmax=1,
                        x=["sin alarma", "alarma"], y=["normal", "riesgo real"], labels={"color": "% de la fila"})
        fig.update_layout(height=330, title="Matriz de confusión (normalizada por filas)", coloraxis_showscale=False)
        G.grafico(fig, 'Aciertos y fallos de la alarma en todas las sesiones de test.', 'Fila «riesgo real» → excesos detectados o no; fila «normal» → falsas alarmas.', 'Qué parte de los excesos se detecta y cuántas veces se limita sin necesidad.', vertical=True)
        fpr, tpr, _ = roc_curve(real, est)
        fig = go.Figure(go.Scatter(x=fpr, y=tpr, line=dict(color=U.COPPER, width=3), name="ROC"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dot", color=U.GREY), showlegend=False))
        fig.update_layout(height=280, title=f"Curva ROC · AUC = {auc(fpr, tpr):.3f}",
                          xaxis_title="tasa de falsas alarmas", yaxis_title="tasa de detección", showlegend=False)
        G.grafico(fig, 'Detección frente a falsas alarmas para todos los márgenes posibles.', 'Cuanto más pegada a la esquina de arriba a la izquierda, mejor (AUC cerca de 1).', 'El modelo separa casi perfectamente los momentos de riesgo de los normales.', vertical=True)


with tab_mg:
    # --------------------------------------------------------------------------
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
    c1, c2 = st.columns([3, 2], vertical_alignment="center")
    with c1:
        fig = px.bar(tab, x="modelo", y="margen necesario (K)", color="falsas alarmas (% del tiempo)",
                     color_continuous_scale="OrRd", text_auto=".1f")
        fig.update_layout(height=400, xaxis_title="", title=f"Margen para detectar el 99 % de los excesos de {L} °C "
                                                             "(color: % del tiempo en falsa alarma)")
        G.grafico(fig, 'El margen que necesita cada modelo para detectar el 99 % de los excesos.', 'Barra baja = menos margen; más rojo = más tiempo en falsa alarma.', 'Un modelo más preciso necesita menos margen y pierde menos potencia.')
    with c2:
        mejor = tab.iloc[0]
        U.nota(f"<b>Recomendación:</b> con <b>{mejor['modelo']}</b> basta un margen de "
               f"<b>{mejor['margen necesario (K)']:.1f} K</b> por debajo del límite para detectar el 99 % de los excesos, "
               f"con un {mejor['falsas alarmas (% del tiempo)']:.1f} % del tiempo en falsa alarma. "
               "Sin sensor, el fabricante tendría que asumir el peor caso y reservar un margen mucho mayor o "
               "sobredimensionar el motor.")


with tab_co:
    # --------------------------------------------------------------------------
    # Dos coches, mismo recorrido
    # --------------------------------------------------------------------------
    st.markdown(
        "Dos coches hacen **el mismo recorrido** (una sesión de test real). Cada uno limita la potencia cuando la "
        "temperatura que estima su sensor virtual supera *límite − margen*, y cada uno usa **el margen que necesita su "
        "modelo para detectar el 99 % de los excesos** (pestaña «Margen por modelo»). Los dos son igual de seguros; la diferencia "
        "es cuánto tiempo pierden potencia **sin necesidad** por la imprecisión de su modelo.")
    margenes = tab.dropna().set_index("modelo")["margen necesario (K)"]
    if final not in margenes.index or len(margenes) < 2:
        st.info("Con este límite no se puede calcular el margen de los modelos. Prueba con otro límite.")
    else:
        otros = [n for n in margenes.index if n != final]
        d1, d2, d3 = st.columns([1, 2, 1])
        ses_c = d1.selectbox("Recorrido (sesión de test)", sorted(pred[C.SESSION].unique()), key="carrera_ses")
        rival = S.elegir(d2, "Sensor virtual del segundo coche", otros, key="carrera_rival", fmt=S.fmt_modelo)
        vel_rep = d3.select_slider("Velocidad de reproducción", ["×300", "×600", "×1200"], "×600", key="carrera_vel")
        jugar = d3.button("▶ Reproducir el recorrido", width="stretch")
        S.explicar(S.grupo("Sensor virtual del segundo coche", otros, S.MODELOS, rival, fmt=S.fmt_modelo,
                           color=U.COPPER))
        if rival is None:
            S.falta("el modelo del segundo coche (para empezar, prueba con la regresión lineal)")
        else:

            m = (pred[C.SESSION] == ses_c).values
            pc = pred[m].reset_index(drop=True)
            t_c = U.session_minutes(len(pc))
            dt_min = C.DOWNSAMPLE / C.SAMPLE_RATE_HZ / 60
            riesgo = pc[tg].values >= L
            coches = []
            for titulo, n in [("Coche A · modelo final", final), ("Coche B · modelo alternativo", rival)]:
                e = pc[f"{n}__{tg}"].values
                umbral = L - margenes[n]
                lim = e >= umbral
                coches.append({"titulo": titulo, "modelo": n, "margen": margenes[n], "umbral": umbral, "e": e, "lim": lim,
                               "acum": np.cumsum(lim) * dt_min, "acum_innec": np.cumsum(lim & ~riesgo) * dt_min})

            def estado(j):
                return [{"titulo": c["titulo"], "modelo": c["modelo"].replace(" (final)", ""), "margen": c["margen"],
                         "umbral": c["umbral"], "est": float(c["e"][j]), "limitado": bool(c["lim"][j]),
                         "min_lim": float(c["acum"][j]), "min_innec": float(c["acum_innec"][j])} for c in coches]

            G.leer('Dos coches haciendo la misma sesión real, cada uno con su sensor virtual.', 'Rojo y «potencia limitada» = su modelo pide limitar; los contadores suman minutos.', 'Cuántos minutos de potencia se pierden sin necesidad con un modelo peor.', titulo='Mismo recorrido, dos sensores virtuales')
            carrera_ph = st.empty()
            fin = len(pc) - 1
            carrera_ph.markdown(V.carrera_html(pc.iloc[fin].to_dict(), estado(fin), float(t_c[fin]), float(t_c[-1])),
                                unsafe_allow_html=True)
            if jugar:
                paso = max(1, int(int(vel_rep[1:]) * 0.25 / 60 / dt_min))   # filas por cada 0,25 s de pantalla
                angulo, t_prev, v_prev = 0.0, time.perf_counter(), 0.0
                for j in list(range(0, len(pc), paso)) + [fin]:
                    ahora = time.perf_counter()
                    angulo += 360 * min(2.0, max(0.0, v_prev) / 6000 * 2.0) * (ahora - t_prev)
                    t_prev, v_prev = ahora, float(pc["motor_speed"].iloc[j])
                    carrera_ph.markdown(V.carrera_html(pc.iloc[j].to_dict(), estado(j), float(t_c[j]), float(t_c[-1]),
                                                       angulo=angulo), unsafe_allow_html=True)
                    time.sleep(0.25)

            a, b = coches
            ganancia = round(b["acum_innec"][-1]) - round(a["acum_innec"][-1])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=t_c, y=pc[tg], name="temperatura real", line=dict(color=U.INK, width=3)))
            for c, col in [(a, U.BLUE), (b, U.GREY)]:
                fig.add_trace(go.Scatter(x=t_c, y=c["e"], name=f"estimación {c['modelo']}", line=dict(color=col, width=1.5)))
            fig.add_hline(y=L, line_color=U.RED, annotation_text=f"límite {L} °C")
            y_min = float(pc[tg].min()) - 6
            for k, (c, col) in enumerate([(a, U.BLUE), (b, U.GREY)]):  # franjas con potencia limitada
                cambios = np.flatnonzero(np.diff(np.r_[0, c["lim"].astype(int), 0]))
                for i0, i1 in zip(cambios[::2], cambios[1::2]):
                    fig.add_shape(type="rect", x0=t_c[i0], x1=t_c[min(i1, fin)], y0=y_min - 3 * (k + 1), y1=y_min - 3 * k,
                                  fillcolor=col, line_width=0, opacity=0.8)
            fig.update_layout(height=360, xaxis_title="minutos", yaxis_title="°C",
                              title="Franjas inferiores: tiempo con potencia limitada (azul = coche A, gris = coche B)")
            G.grafico(fig, 'La temperatura real, las dos estimaciones y cuándo limita cada coche.', 'Las franjas de abajo marcan la potencia limitada (azul = coche A, gris = coche B).', 'Dónde limita el coche B sin que haga falta.')
            U.nota(f"<b>Resultado en la sesión {ses_c}:</b> el coche B limita la potencia sin necesidad "
                   f"<b>{b['acum_innec'][-1]:.0f} min</b> y el coche A <b>{a['acum_innec'][-1]:.0f} min</b> "
                   f"({ganancia:+.0f} min de plena potencia a favor del modelo final). "
                   "Supuesto: la trayectoria térmica es la real (el ensayo no limitó la potencia); con limitación real el "
                   "motor se enfriaría antes, así que es una comparación del tiempo en que cada coche <i>pediría</i> limitar.")

with tab_ma:
    # --------------------------------------------------------------------------
    # Mapa de operación segura
    # --------------------------------------------------------------------------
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
        G.grafico(fig, 'Cuántos minutos aguanta el motor en cada velocidad y par antes de la alarma.', 'Verde = aguanta todo el horizonte; rojo = la alarma salta pronto; vacías = sin datos o > 52 kW.', 'Qué ciclos de trabajo admite el motor y cuánto gana con mejor refrigeración.')
        seguras = np.sum(Z >= hor_c)
        validas = np.sum(~np.isnan(Z))
        U.nota(f"<b>Lectura:</b> verde = el motor aguanta todo el horizonte en ese punto; rojo = la alarma salta pronto. "
               f"{seguras} de {validas} puntos con datos son seguros durante {hor_c} min. Las celdas vacías están fuera de "
               f"la potencia de pico ({P_MAX_KW:.0f} kW) o lejos de los puntos ensayados: allí el modelo extrapolaría y "
               "no se le pregunta. Es una herramienta de diseño: dice qué ciclos de trabajo admite el motor sin "
               "sobredimensionarlo, y cómo cambia el margen si mejora la refrigeración.")
