"""Consumo del modelo desplegado con BentoML: simulador, subida de CSV y tiempo real."""
import time
import uuid

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import guia as G
import utils as U
import visuales as V
from utils import C, F

U.page_header("Despliegue con BentoML", "Sensor virtual en vivo",
              "Esta página **no usa el modelo directamente**: envía los datos a la API de BentoML "
              "(`service.py`) y muestra lo que responde, igual que lo haría el sistema de un vehículo.")
G.mostrar_guia("paginas/sensor_vivo.py")

info, err = U.api_status()
if err:
    st.error(err)
    st.code("bentoml serve service:SensorVirtual --port 3000", language="bash")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Modelo desplegado", info["modelo"].replace(" (final)", ""))
c2.metric("Versión", info["version"].split(":")[-1][:10])
tm = info.get("metricas_test") or {}
c3.metric("MSE en test", f"{tm.get('mse_medio', float('nan')):.2f} K²")
c4.metric("Parámetros", f"{info.get('parametros', 0):,}".replace(",", "."))

tab_sim, tab_csv, tab_rt, tab_doc = st.tabs(
    ["¿Qué pasaría si…? (punto de operación)", "Subir un CSV", "Simulación en tiempo real", "Documentación de la API"])


def plot_temps(t, preds: dict, real: pd.DataFrame | None = None, title="", height=430):
    fig = go.Figure()
    for tg in C.TARGETS:
        if real is not None and tg in real:
            fig.add_trace(go.Scatter(x=t[: len(real)], y=real[tg], name=f"{U.label(tg)} medido",
                                     line=dict(color=U.COLORES_T[tg], width=5), opacity=0.3))
        fig.add_trace(go.Scatter(x=t[: len(preds[tg])], y=preds[tg], name=f"{U.label(tg)}",
                                 line=dict(color=U.COLORES_T[tg], width=2, dash="dash" if real is not None else None)))
    fig.update_layout(height=height, xaxis_title="minutos", yaxis_title="°C", title=title)
    return fig


# --------------------------------------------------------------------------
# 1) Simulador de punto de operación
# --------------------------------------------------------------------------
with tab_sim:
    df = U.load_features()

    st.markdown("Define un ciclo de trabajo: el motor parte en reposo, trabaja en un punto de operación y vuelve "
                "a reposo. Las tensiones y corrientes se rellenan con los valores **típicos medidos** en ese punto "
                "(50 vecinos más cercanos del dataset).")
    with st.form("sim"):
        a, b, c = st.columns(3)
        vel = a.slider("Velocidad (rpm)", 0, 6000, 4000, 100)
        par = a.slider("Par (N·m)", -200, 250, 120, 5)
        cool = b.slider("Refrigerante (°C)", 10, 100, 40)
        amb = b.slider("Ambiente (°C)", 5, 35, 22)
        t_pre = c.slider("Reposo inicial (min)", 0, 60, 20)
        t_on = c.slider("Tiempo en el punto (min)", 5, 180, 60, 5)
        t_post = c.slider("Reposo final (min)", 0, 120, 30, 5)
        limite = a.number_input("Límite de los imanes (°C) para la alarma", 40, 150, 80)
        ok = st.form_submit_button("Consultar a la API", type="primary")
    if ok:
        e_on = U.electrica_tipica(vel, par)
        e_off = U.electrica_tipica(0, 0)
        n_pre, n_on, n_post = (int(x * 60 * C.SAMPLE_RATE_HZ) for x in (t_pre, t_on, t_post))
        seq = U.ciclo_trabajo([(t_pre, 0, 0), (t_on, vel, par), (t_post, 0, 0)], cool, amb)
        with st.spinner(f"Enviando {len(seq):,} muestras a la API…"):
            out, err = U.api_post("predict_profile", {"muestras": U.to_records(seq)}, timeout=120)
        if err:
            st.error(err)
        else:
            t = np.arange(len(seq)) / C.SAMPLE_RATE_HZ / 60
            fig = plot_temps(t, out, title=f"Respuesta estimada a {vel} rpm y {par} N·m (refrigerante {cool} °C)")
            fig.add_vrect(x0=t_pre, x1=t_pre + t_on, fillcolor=U.COPPER, opacity=0.07, line_width=0,
                          annotation_text="motor trabajando", annotation_position="top left")
            fig.add_hline(y=limite, line_color=U.RED, line_dash="dot", annotation_text=f"límite {limite} °C")
            G.grafico(fig, 'Cómo se calentaría el motor en el ciclo elegido: reposo, trabajo y reposo.', 'La franja marca cuándo trabaja; la línea roja punteada es el límite.', 'Cuánto tarda en calentarse y en enfriarse cada zona en ese punto de trabajo.')
            pm = np.array(out["pm"])
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("pm máximo estimado", f"{pm.max():.1f} °C")
            k2.metric("Devanado máximo", f"{max(out['stator_winding']):.1f} °C")
            sobre = np.flatnonzero(pm >= limite)
            k3.metric("Minutos hasta el límite", f"{(sobre[0] - n_pre) / 120:.0f} min" if len(sobre) else "no se alcanza")
            k4.metric("Respuesta de la API", f"{out['tiempo_ms']:.0f} ms")
            with st.expander("Valores eléctricos usados en el punto de operación"):
                st.dataframe(pd.DataFrame({"reposo": e_off, "punto": e_on}).round(2))

# --------------------------------------------------------------------------
# 2) Subida de CSV
# --------------------------------------------------------------------------
with tab_csv:
    st.markdown("Sube un CSV con las 8 entradas a **2 Hz** (mismas columnas que `measures_v2.csv`). "
                "Si incluye `profile_id`, se predice cada sesión por separado; si incluye las temperaturas reales, "
                "se calcula el error.")
    ejemplo = U.load_session_raw(C.TEST_PROFILES[0])
    if not ejemplo.empty:
        st.download_button("Descargar CSV de ejemplo (30 primeros min de la sesión de test "
                           f"{C.TEST_PROFILES[0]})", ejemplo.head(3600).to_csv(index=False).encode(),
                           "ejemplo_sesion.csv", "text/csv")
    up = st.file_uploader("CSV de entrada", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        faltan = [c for c in C.INPUTS if c not in data.columns]
        if faltan:
            st.error(f"Faltan columnas: {faltan}")
        else:
            tiene_real = all(t in data.columns for t in C.TARGETS)
            data, log = F.clean(data.assign(**{t: data[t] if t in data else 0.0 for t in C.TARGETS}))
            st.caption(f"{log['filas_finales']:,} filas válidas · {log['filas_con_nulos_eliminadas']} con nulos eliminadas")
            grupos = data.groupby(C.SESSION) if C.SESSION in data else [(0, data)]
            salida = []
            for pid, g in grupos:
                out, err = U.api_post("predict_profile", {"muestras": U.to_records(g)}, timeout=300)
                if err:
                    st.error(err); break
                r = g.copy()
                for tg in C.TARGETS:
                    r[f"{tg}_estimado"] = out[tg]
                salida.append(r)
            if salida:
                res = pd.concat(salida)
                pid0 = res[C.SESSION].iloc[0] if C.SESSION in res else 0
                g0 = res[res[C.SESSION] == pid0] if C.SESSION in res else res
                t = np.arange(len(g0)) / C.SAMPLE_RATE_HZ / 60
                G.grafico(plot_temps(t, {tg: g0[f"{tg}_estimado"] for tg in C.TARGETS},
                                     g0[C.TARGETS] if tiene_real else None, title=f"Sesión {pid0}"),
                          "Las 4 temperaturas que estima la API para la primera sesión del fichero.",
                          "Si el CSV trae las temperaturas reales, salen en trazo ancho para comparar.",
                          "Si el modelo funciona con datos que tú le das.")
                if tiene_real:
                    st.dataframe(F.regression_metrics(res[C.TARGETS], res[[f"{t}_estimado" for t in C.TARGETS]])
                                 .rename(index=U.label).style.format(precision=3), width="stretch")
                st.download_button("Descargar predicciones", res.to_csv(index=False).encode(),
                                   "predicciones.csv", "text/csv")

# --------------------------------------------------------------------------
# 3) Tiempo real
# --------------------------------------------------------------------------
with tab_rt:
    st.markdown("Reproduce una sesión de test **como si llegara del motor**: los sensores del motor (corriente, "
                "tensión, velocidad, par y temperaturas del refrigerante y del ambiente) se leen a 2 Hz y cada pocos "
                "segundos se envía el último bloque a `/predict_chunk`. La API mantiene la memoria térmica de la "
                "sesión y devuelve las 4 temperaturas internas, que colorean el motor. La temperatura medida en el "
                "banco de pruebas solo se usa para comparar: la API no la ve.")
    a, b, c, d = st.columns(4)
    pid = a.selectbox("Sesión de test", C.TEST_PROFILES)
    minutos = b.slider("Minutos a reproducir", 10, 200, 90, 10)
    bloque_s = c.select_slider("Segundos de datos por envío", [15, 30, 60, 120], 30,
                               help="Cada envío contiene este tiempo de lecturas (a 2 Hz).")
    pausa = d.slider("Pausa entre envíos (s)", 0.0, 1.0, 0.25, 0.05,
                     help="Más pausa = la reproducción va más lenta y se ve mejor el motor girar.")
    lim_rt = a.number_input("Límite de alarma de los imanes (°C)", 40, 150, 80, key="lim_rt")
    vistas = st.multiselect("Vistas", ["Motor", "Coche", "Cuadro de mandos", "Gráfica de temperaturas"],
                            default=["Motor", "Coche", "Cuadro de mandos", "Gráfica de temperaturas"])
    ver_graf = "Gráfica de temperaturas" in vistas
    iniciar = st.button("Iniciar simulación", type="primary")

    if "Motor" in vistas:
        G.leer("El motor en corte, con cada zona coloreada según la temperatura que estima la API.",
               "Azul = frío, rojo = caliente; el rotor gira a la velocidad real. A la derecha, estimado frente a medido.",
               "Con señales baratas, la API reconstruye lo que pasa dentro del motor.",
               titulo="Motor · sensores reales y sensor virtual")
    motor_ph = st.empty()
    if "Coche" in vistas:
        G.leer("Un coche eléctrico con el motor, el inversor, la batería y la refrigeración a la vista.",
               "El motor se colorea con sus temperaturas; un halo más grande = imanes más calientes. Los km/h son "
               "ilustrativos.",
               "Dónde se usa el modelo: el coche no tiene sensores dentro del motor.",
               titulo="Dónde se usa el modelo · coche eléctrico")
    coche_ph = st.empty()
    if "Cuadro de mandos" in vistas:
        G.leer("Lo que vería el conductor: velocidad, potencia, temperaturas y testigos.",
               "Potencia verde y negativa = frenada regenerativa; la línea roja de las barras es el límite.",
               "Cuándo limitaría el coche la potencia gracias al sensor virtual.",
               titulo="Cuadro de mandos")
    cuadro_ph = st.empty()
    k1, k2, k3, k4 = st.columns(4)
    m_t, m_err, m_lat, m_env = k1.empty(), k2.empty(), k3.empty(), k4.empty()
    graf_info = st.empty()  # la explicación de la gráfica solo aparece cuando hay gráfica
    graf = st.empty()
    barra = st.empty()
    if not iniciar:  # motor en reposo, sin datos todavía
        if "Motor" in vistas:
            motor_ph.markdown(U.motor_html(None, None, None, transmitiendo=False, limite=lim_rt), unsafe_allow_html=True)
        if "Coche" in vistas:
            coche_ph.markdown(V.coche_html({}, {}, limite=lim_rt), unsafe_allow_html=True)
        if "Cuadro de mandos" in vistas:
            cuadro_ph.markdown(V.cuadro_html({}, {}, limite=lim_rt), unsafe_allow_html=True)
    else:
        ses = U.load_session_raw(pid)
        if ses.empty:
            st.error("No se encuentran los datos a 2 Hz (data/processed/raw_2hz.parquet o data/measures_v2.csv).")
            st.stop()
        ses = ses.head(int(minutos * 60 * C.SAMPLE_RATE_HZ))
        if ver_graf:
            with graf_info.container():
                G.leer("Las temperaturas que estima la API (discontinuas) y las medidas (trazo ancho), según llegan "
                       "los datos.",
                       "Mismo color = misma zona; cuanto más juntas, mejor. La línea roja punteada es el límite.",
                       "El modelo acierta en tiempo real con una sesión que nunca vio.",
                       titulo=f"Gráfica de temperaturas · sesión {pid}")
        sid = f"vehiculo-{uuid.uuid4().hex[:6]}"
        U.api_post("reset_session", {"session_id": sid})
        paso = int(bloque_s * C.SAMPLE_RATE_HZ)
        acum = {t: [] for t in C.TARGETS}
        lat = []
        angulo, t_prev, vel_prev = 0.0, time.perf_counter(), 0.0
        ang_rueda, d_carretera = 0.0, 0.0
        for i in range(0, len(ses), paso):
            blk = ses.iloc[i:i + paso]
            t0 = time.perf_counter()
            out, err = U.api_post("predict_chunk", {"session_id": sid, "muestras": U.to_records(blk)})
            lat.append((time.perf_counter() - t0) * 1000)
            if err:
                st.error(err); break
            for tg in C.TARGETS:
                acum[tg] += out[tg]
            n = len(acum["pm"])
            t = np.arange(n) / C.SAMPLE_RATE_HZ / 60
            ultima = blk.iloc[-1]
            est = {tg: acum[tg][-1] for tg in C.TARGETS}
            med = {tg: float(ultima[tg]) for tg in C.TARGETS}
            # ángulo acumulado del rotor, para que el giro continúe sin saltos entre redibujos
            ahora = time.perf_counter()
            dt = ahora - t_prev
            angulo += 360 * min(2.0, max(0.0, vel_prev) / 6000 * 2.0) * dt
            kmh_prev = max(0.0, vel_prev) * V.KMH_POR_RPM
            ang_rueda += 360 * min(3.0, kmh_prev / 150 * 3.0) * dt
            if kmh_prev > 1:
                d_carretera += 140 / max(0.15, 2.4 - kmh_prev / 150 * 2.2) * dt
            t_prev, vel_prev = ahora, float(ultima["motor_speed"])
            alarma = est["pm"] >= lim_rt
            lect = ultima.to_dict()
            if "Motor" in vistas:
                motor_ph.markdown(U.motor_html(lect, est, med, angulo=angulo, alarma=alarma, limite=lim_rt),
                                  unsafe_allow_html=True)
            if "Coche" in vistas:
                coche_ph.markdown(V.coche_html(lect, est, angulo_rueda=ang_rueda, d0=d_carretera, alarma=alarma,
                                               limite=lim_rt), unsafe_allow_html=True)
            if "Cuadro de mandos" in vistas:
                cuadro_ph.markdown(V.cuadro_html(lect, est, alarma=alarma, limite=lim_rt), unsafe_allow_html=True)
            m_t.metric("Tiempo de ensayo", f"{t[-1]:.1f} min")
            m_err.metric("Error de los imanes", f"{est['pm'] - med['pm']:+.1f} K")
            m_lat.metric("Latencia por envío", f"{np.mean(lat):.0f} ms")
            m_env.metric("Envíos a la API", f"{len(lat)}")
            if ver_graf:
                sub = slice(None, None, 4)  # 1 de cada 4 puntos para que el gráfico vaya fluido
                fig = plot_temps(t[sub], {k: v[sub] for k, v in acum.items()},
                                 ses[C.TARGETS].iloc[:n].iloc[sub], height=420)
                fig.update_layout(margin=dict(t=55))
                fig.add_hline(y=lim_rt, line_color=U.RED, line_dash="dot")
                graf.plotly_chart(fig, width="stretch", key=f"rt_{i}")
            barra.progress(min(1.0, n / len(ses)), text=f"{t[-1]:.0f} de {minutos} min")
            if pausa:
                time.sleep(pausa)
        if acum["pm"]:
            met = F.regression_metrics(ses[C.TARGETS].iloc[:len(acum["pm"])],
                                       np.column_stack([acum[t] for t in C.TARGETS]))
            st.success(f"Simulación terminada · MSE medio {met.loc['Media', 'MSE (K²)']:.2f} K² · "
                       f"{len(lat)} llamadas a la API · latencia media {np.mean(lat):.0f} ms")
    st.caption("Cada zona del motor se pinta con un único color según su temperatura estimada (el modelo da 4 "
               "valores, no un mapa térmico). La velocidad de giro del dibujo es proporcional a la del motor real. "
               "La velocidad del coche en km/h es ilustrativa: el dataset no da la relación de transmisión, así que se "
               "supone que 6000 rpm equivalen a 150 km/h. La potencia sí es real: par × velocidad angular.")

# --------------------------------------------------------------------------
# 4) Documentación
# --------------------------------------------------------------------------
with tab_doc:
    st.markdown(f"""
La API la genera BentoML a partir de `service.py`. Documentación interactiva (Swagger): [{U.api_url()}]({U.api_url()}).

| Endpoint | Entrada | Salida | Uso |
|---|---|---|---|
| `POST /info` | `{{}}` | metadatos del modelo | comprobar qué versión está desplegada |
| `POST /predict_profile` | `{{"muestras": [...]}}` | 4 listas de temperaturas | sesión completa (lote) |
| `POST /predict_step` | `{{"session_id", "muestra"}}` | 4 temperaturas | una muestra, con memoria en el servidor |
| `POST /predict_chunk` | `{{"session_id", "muestras": [...]}}` | 4 listas | bloque de muestras, con memoria |
| `POST /reset_session` | `{{"session_id"}}` | confirmación | borrar la memoria de una sesión |

Cada muestra lleva las 8 entradas: `{", ".join(C.INPUTS)}`.
""")
    st.code(f"""curl -X POST {U.api_url()}/predict_step -H "Content-Type: application/json" -d '{{
  "session_id": "coche-1",
  "muestra": {{"u_d": -50, "u_q": 100, "i_d": -120, "i_q": 150, "motor_speed": 4000,
              "torque": 120, "coolant": 40, "ambient": 22}}}}'""", language="bash")
    st.code(f"""import requests
r = requests.post("{U.api_url()}/predict_profile", json={{"muestras": lista_de_muestras}})
temperaturas = r.json()   # {{"pm": [...], "stator_yoke": [...], ...}}""", language="python")
    st.markdown("**Respuesta actual de `/info`:**")
    st.json(info)
