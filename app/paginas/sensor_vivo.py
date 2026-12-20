"""Consumo del modelo desplegado con BentoML: simulador, subida de CSV y tiempo real."""
import time
import uuid

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import guia as G
import utils as U
import sinteticos as SINT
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

c1, c3, c4 = st.columns(3)
# La versión (etiqueta interna de BentoML) va en la ayuda del modelo: no aporta nada a simple vista
c1.metric("Modelo desplegado", info["modelo"].replace(" (final)", ""),
          help=f"Versión guardada en BentoML: {info['version']}")
tm = info.get("metricas_test") or {}
c3.metric("MSE en test", f"{tm.get('mse_medio', float('nan')):.2f} K²".replace(".", ","))
c4.metric("Parámetros", f"{info.get('parametros', 0):,}".replace(",", "."))

tab_sim, tab_csv, tab_rt, tab_doc = st.tabs(
    ["¿Qué pasaría si…? (punto de operación)", "Subir un CSV", "Simulación en tiempo real", "Documentación de la API"])


def plot_temps(t, preds: dict, real: pd.DataFrame | None = None, title="", height=430,
               etiqueta_real="temperatura real (medida)"):
    """Temperaturas estimadas (y reales, si las hay). Leyenda en 2 columnas, encima del gráfico:
    con temperaturas reales, cada fila es una zona (izquierda: real medida · derecha: estimada por la API)."""
    fig = go.Figure()
    con_real = real is not None
    for tg in C.TARGETS:
        if con_real and tg in real:
            fig.add_trace(go.Scatter(x=t[: len(real)], y=real[tg],
                                     name=f"{U.label(tg)} · {etiqueta_real}",
                                     line=dict(color=U.COLORES_T[tg], width=5), opacity=0.3))
        fig.add_trace(go.Scatter(x=t[: len(preds[tg])], y=preds[tg],
                                 name=f"{U.label(tg)} · estimada por la API" if con_real else U.label(tg),
                                 line=dict(color=U.COLORES_T[tg], width=2, dash="dash" if con_real else None)))
    filas = 4 if con_real else 2  # 2 columnas: 8 entradas → 4 filas; 4 entradas → 2 filas
    fig.update_layout(height=height + 22 * filas, xaxis_title="minutos", yaxis_title="°C", title=title,
                      # leyenda encima del gráfico, en 2 columnas juntas: cada entrada ocupa el 36 % del ancho
                      # (con más de un tercio caben solo 2 por fila; con menos de la mitad quedan juntas)
                      legend=dict(orientation="h", entrywidth=0.36, entrywidthmode="fraction",
                                  yanchor="bottom", y=1.02, x=0, xanchor="left", traceorder="normal"),
                      margin=dict(t=30 + 24 * filas))
    return fig


# --------------------------------------------------------------------------
# 1) Simulador de punto de operación
# --------------------------------------------------------------------------
with tab_sim:
    df = U.load_features()

    # Qué pregunta responde esta pestaña y cómo, en tres pasos
    pasos_sim = [
        ("1", "Eliges cómo trabaja el motor", U.BLUE,
         "Una <b>velocidad</b> y un <b>par</b> (la fuerza que hace), como si el coche fuera a ritmo constante, "
         "más la temperatura del refrigerante y del ambiente."),
        ("2", "La app monta un viaje de prueba", U.COPPER,
         "Motor <b>parado</b> un rato → <b>trabajando</b> en ese punto el tiempo que digas → <b>parado</b> otra vez "
         "para ver cómo se enfría. Las tensiones y corrientes no las pones tú: se copian de momentos "
         "<b>reales</b> del dataset con esa misma velocidad y par."),
        ("3", "La API estima las temperaturas", "#2E8B57",
         "Se envía el viaje entero a la API de BentoML, que devuelve la temperatura de las 4 zonas del motor "
         "<b>minuto a minuto</b>. Verás si alguna pasa del límite y cuánto tarda en llegar."),
    ]
    st.markdown(
        "<div style='font-size:1.02rem;font-weight:600;margin:2px 0 4px 0'>¿Qué pasaría si el motor trabajara "
        "así durante un rato? ¿Se calentaría demasiado?</div>"
        "<div style='font-size:.9rem;color:#4A515B;margin-bottom:10px'>Un simulador: tú decides el esfuerzo y la API "
        "te dice cómo se calentaría el motor por dentro, sin tener que hacer el ensayo de verdad.</div>"
        "<div style='display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-bottom:12px'>"
        + "".join(
            f"<div style='background:{c}0F;border-top:4px solid {c};border-radius:10px;padding:10px 12px'>"
            f"<div style='display:flex;align-items:center;gap:8px;margin-bottom:4px'><span style='background:{c};"
            f"color:#fff;border-radius:50%;width:22px;height:22px;display:inline-flex;align-items:center;"
            f"justify-content:center;font-size:.8rem;font-weight:700'>{n}</span><b style='font-size:.92rem'>{t}</b>"
            f"</div><div style='font-size:.84rem;line-height:1.4;color:#2B3038'>{txt}</div></div>"
            for n, t, c, txt in pasos_sim)
        + "</div>", unsafe_allow_html=True)
    with st.form("sim"):
        a, b, c = st.columns(3)
        a.markdown("**① Cómo trabaja el motor**")
        vel = a.slider("Velocidad (rpm)", 0, 6000, 4000, 100,
                       help="Revoluciones por minuto del motor. 6000 rpm es el máximo del banco de ensayos.")
        par = a.slider("Par (N·m)", -200, 250, 120, 5,
                       help="La fuerza que hace el motor. Alto = acelerar o subir una cuesta; negativo = frenar "
                            "recuperando energía. Más par = más corriente = más calor.")
        b.markdown("**② Condiciones del entorno**")
        cool = b.slider("Refrigerante (°C)", 10, 100, 40,
                        help="Temperatura del líquido que enfría el motor. Cuanto más caliente, peor refrigera.")
        amb = b.slider("Ambiente (°C)", 5, 35, 22, help="Temperatura del aire alrededor del motor.")
        limite = b.number_input("Límite de los imanes (°C) para la alarma", 40, 150, 80,
                                help="Temperatura a partir de la cual se dibuja la alarma y se cuenta el tiempo "
                                     "hasta alcanzarla.")
        c.markdown("**③ Duración de cada fase del viaje**")
        t_pre = c.slider("Parado al principio (min)", 0, 60, 20,
                         help="Minutos con el motor parado antes de empezar, para partir de un motor frío.")
        t_on = c.slider("Trabajando (min)", 5, 180, 60, 5,
                        help="Minutos en los que el motor trabaja a la velocidad y el par elegidos.")
        t_post = c.slider("Parado al final (min)", 0, 120, 30, 5,
                          help="Minutos con el motor parado al terminar, para ver cómo se enfría.")
        ok = st.form_submit_button("▶ Calcular con la API", type="primary")
    if not ok:
        st.caption("Ajusta los controles y pulsa «▶ Calcular con la API». Saldrá un gráfico con la temperatura de "
                   "cada zona durante el viaje y cuatro cifras resumen.")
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
            G.grafico(fig, 'La temperatura que estima la API en las 4 zonas del motor durante el viaje de prueba: parado, trabajando y parado otra vez.', 'La franja de color marca cuándo trabaja el motor; la línea roja punteada es el límite de los imanes. Fíjate en lo que sube cada línea dentro de la franja y en lo que tarda en bajar después.', 'Si ese esfuerzo es seguro, cuánto tiempo aguanta el motor antes de llegar al límite y qué zona se calienta antes (el devanado suele ser la más rápida).')
            pm = np.array(out["pm"])
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("pm máximo estimado", f"{pm.max():.1f} °C".replace(".", ","))
            k2.metric("Devanado máximo", f"{max(out['stator_winding']):.1f} °C".replace(".", ","))
            sobre = np.flatnonzero(pm >= limite)
            k3.metric("Minutos hasta el límite", f"{(sobre[0] - n_pre) / 120:.0f} min" if len(sobre) else "no se alcanza")
            k4.metric("Respuesta de la API", f"{out['tiempo_ms']:.0f} ms")
            with st.expander("Tensiones y corrientes que se han usado (copiadas de momentos reales parecidos)"):
                st.dataframe(pd.DataFrame({"reposo": e_off, "punto": e_on}).round(2))

# --------------------------------------------------------------------------
# 2) Subida de CSV
# --------------------------------------------------------------------------
with tab_csv:
    # --- Qué hace esta pestaña, en una frase ---
    st.markdown(
        "<div style='font-size:1.02rem;font-weight:600;margin:2px 0 4px 0'>Manda a la API un viaje entero "
        "y recibe las temperaturas del motor en cada momento</div>"
        "<div style='font-size:.9rem;color:#4A515B;margin-bottom:12px'>En la pestaña anterior le mandas un ciclo "
        "que <b>generas tú con unos pocos controles</b>. Aquí le das un fichero con <b>muchos instantes seguidos</b> (por "
        "ejemplo, la grabación de un viaje) y te devuelve las 4 temperaturas internas en cada uno.</div>",
        unsafe_allow_html=True)

    def _caja(num, titulo, texto, color):
        return (f"<div style='background:{color}0F;border-top:4px solid {color};border-radius:10px;"
                f"padding:10px 12px;margin-bottom:8px'><div style='display:flex;align-items:center;gap:8px;"
                f"margin-bottom:4px'><span style='background:{color};color:#fff;border-radius:50%;width:22px;"
                f"height:22px;display:inline-flex;align-items:center;justify-content:center;font-size:.8rem;"
                f"font-weight:700'>{num}</span><b style='font-size:.92rem'>{titulo}</b></div>"
                f"<div style='font-size:.84rem;line-height:1.4;color:#2B3038'>{texto}</div></div>")

    def _detalle(que_es, usalo, veras):
        """Texto de una tarjeta en tres partes, para que se entienda cuándo usar cada opción."""
        return (f"{que_es}<div style='margin-top:6px'><b>Úsalo si…</b> {usalo}</div>"
                f"<div style='margin-top:4px'><b>Qué verás:</b> {veras}</div>")

    # --- Tres fuentes de datos (A real, B sintético sin temperaturas, C sintético con temperaturas) ---
    # --- y debajo, D: subir el fichero ---
    op1, op2, op3 = st.columns(3)
    with op1:
        st.markdown(_caja("A", "Un viaje real de ejemplo", _detalle(
                          "Los primeros 30 minutos de la sesión 60 del dataset: un ensayo <b>real</b> en el banco de "
                          "pruebas, que el modelo <b>no vio al entrenar</b> (es de test). Incluye las temperaturas que "
                          "se midieron de verdad dentro del motor.",
                          "quieres comprobar <b>si la API acierta</b>: es la única opción en la que se puede comparar "
                          "la estimación con la temperatura real.",
                          "la temperatura estimada y la medida, una sobre otra, y una tabla con el error."), U.BLUE),
                    unsafe_allow_html=True)
        ejemplo = U.load_session_raw(C.TEST_PROFILES[0])
        if not ejemplo.empty:
            st.download_button("⬇ Descargar viaje real", ejemplo.head(3600).to_csv(index=False).encode(),
                               "ejemplo_sesion_real.csv", "text/csv", width="stretch")
    @st.cache_data(show_spinner="Generando el viaje sintético…")
    def viaje_sintetico(nombre, mins, con_temperaturas):
        tabla = SINT.cargar_tabla(C.ARTIFACTS_DIR / "tabla_electrica_sintetico.csv",
                                  C.PROCESSED_DIR / "raw_2hz.parquet")
        return SINT.generar(nombre, mins, tabla, semilla=1, con_temperaturas=con_temperaturas)

    def bloque_sintetico(clave, con_temperaturas):
        """Controles comunes de B y C: escenario, duración, descarga y vista previa del viaje."""
        escenario = st.selectbox("Escenario", list(SINT.ESCENARIOS), key=f"{clave}_esc")
        st.caption(SINT.ESCENARIOS[escenario]["descripcion"])
        minutos = st.slider("Duración (min)", 10, 60, 30, 5, key=f"{clave}_min")
        sint = viaje_sintetico(escenario, minutos, con_temperaturas)
        sufijo = "_con_temperaturas" if con_temperaturas else ""
        st.download_button(f"⬇ Descargar viaje sintético ({escenario.lower()}{', con temperaturas' if con_temperaturas else ''})", sint.to_csv(index=False).encode(),
                           f"viaje_{escenario.lower().replace(' ', '_')}_sintetico{sufijo}.csv", "text/csv",
                           width="stretch", key=f"{clave}_desc")
        with st.expander("Ver cómo es el viaje"):
            tt = np.arange(len(sint)) / C.SAMPLE_RATE_HZ / 60
            fv = go.Figure()
            fv.add_trace(go.Scatter(x=tt, y=sint["motor_speed"], name="velocidad (rpm)", line=dict(color=U.BLUE)))
            fv.add_trace(go.Scatter(x=tt, y=sint["torque"], name="par (N·m)", yaxis="y2", line=dict(color=U.COPPER)))
            fv.update_layout(height=300, xaxis_title="minutos", yaxis=dict(title="velocidad (rpm)"),
                             yaxis2=dict(title="par (N·m)", overlaying="y", side="right"),
                             legend=dict(orientation="h", y=1.12), title=f"Cómo se conduce en el viaje «{escenario}»")
            G.grafico(fv, 'La conducción que se ha inventado: la velocidad del motor (azul, eje izquierdo) y el par, '
                          'es decir, la fuerza que hace (cobre, eje derecho), minuto a minuto.',
                      'Velocidad alta = el coche va rápido. Par alto = el motor empuja fuerte (acelerar, subir una '
                      'cuesta). Par por debajo de 0 = está frenando y recuperando energía.',
                      'Te adelanta cuánto va a sufrir el motor en este viaje. Si la línea cobre (el par) pasa mucho '
                      'rato arriba, el motor se calentará mucho; si casi siempre está abajo, apenas se calentará. '
                      'Al subir el fichero, la API te dirá exactamente cuánto.',
                      vertical=True, key=f"{clave}_graf_viaje")  # B y C pueden dibujar el mismo gráfico: clave única
            if con_temperaturas:
                ft = go.Figure()
                for tg in C.TARGETS:
                    ft.add_trace(go.Scatter(x=tt, y=sint[tg], name=U.label(tg), line=dict(color=U.COLORES_T[tg])))
                ft.update_layout(height=300, xaxis_title="minutos", yaxis_title="°C",
                                 legend=dict(orientation="h", y=1.12), title="Temperaturas sintéticas del viaje")
                G.grafico(ft, 'Las temperaturas que ha calculado el modelo físico simple para este viaje.',
                          'Una línea por zona del motor; todas parten del refrigerante (motor frío).',
                          'Son la «respuesta correcta» con la que se comparará lo que estime la API.', vertical=True,
                          key=f"{clave}_graf_temps")

    with op2:
        st.markdown(_caja("B", "Viaje sintético sin temperaturas", _detalle(
                          "Un recorrido que <b>no existe en el dataset</b>: la app inventa cómo se conduce (velocidad "
                          "y par) según el escenario, y toma las tensiones y corrientes de momentos reales parecidos "
                          "para que los datos sean coherentes con el motor.",
                          "quieres ver <b>qué haría el sensor virtual en situaciones nuevas</b>: un atasco, una "
                          "autopista larga o una subida de puerto.",
                          "solo la temperatura estimada (no hay temperatura con la que comparar, porque este viaje "
                          "nunca ocurrió)."), "#2C8A8A"),
                    unsafe_allow_html=True)
        bloque_sintetico("sintB", con_temperaturas=False)
    with op3:
        st.markdown(_caja("C", "Viaje sintético con temperaturas", _detalle(
                          "El mismo viaje inventado que en B, pero con <b>temperaturas también sintéticas</b>, "
                          "calculadas con un <b>modelo físico sencillo</b>, distinto del de la API. Cómo funciona: "
                          "en el desplegable de abajo.",
                          "quieres <b>comparar la predicción en un viaje nuevo</b>: ver si la API y un modelo físico "
                          "independiente coinciden en situaciones que no están en el dataset.",
                          "la temperatura estimada por la API sobre la sintética y la tabla de diferencias. Ojo: la "
                          "sintética no es una medida real, así que mide cuánto se <b>parecen</b> los dos modelos."),
                          "#7A5AA6"),
                    unsafe_allow_html=True)
        with st.expander("¿De dónde salen estas temperaturas sintéticas?", icon=":material/thermostat:"):
            st.markdown(
                "- **Qué es:** una fórmula que hemos hecho nosotros para esta opción. Está en `app/sinteticos.py`. "
                "No es el modelo de la API.\n"
                "- **Qué hace:** calcula la temperatura del motor cada 30 segundos:\n"
                "    - si el motor trabaja fuerte (mucha corriente o velocidad), **sube**;\n"
                "    - si no, **baja** hacia la temperatura del refrigerante.\n"
                "- **De dónde salen sus números:** los ajustamos con el dataset para que se parezca a las "
                "temperaturas reales. Falla entre **1,5 y 6 °C**.\n"
                "- **Para qué sirve:** para tener una temperatura con la que comparar en viajes inventados. Si la "
                "API da algo parecido, los dos cálculos coinciden. Para saber si la API acierta de verdad, usa el "
                "viaje real (A).")
        bloque_sintetico("sintC", con_temperaturas=True)

    st.markdown(_caja("D", "Sube el fichero", _detalle(
                      "El paso final de A, B o C: arrastra aquí el CSV que hayas descargado. También vale "
                      "<b>uno tuyo</b>, si tiene las columnas del desplegable de abajo.",
                      "ya tienes un fichero. En cuanto lo subes, la app se lo manda a la API de BentoML.",
                      "los resultados aparecen justo debajo."), U.COPPER), unsafe_allow_html=True)
    up = st.file_uploader("CSV de entrada", type="csv", label_visibility="collapsed")

    st.caption("En la carpeta del proyecto, `data/ejemplos/`, tienes además tres viajes sintéticos ya generados "
               "(30 min cada uno): ciudad y autopista sin temperaturas (como B) y puerto de montaña con "
               "temperaturas (como C), por si quieres subirlos directamente.")

    with st.expander("¿Qué tiene que llevar el CSV si usas uno tuyo?", icon=":material/help:"):
        st.markdown(
            "Una fila por instante, tomadas **2 veces por segundo** (2 Hz), con estas columnas:\n\n"
            "| Columnas | ¿Obligatorias? | Para qué |\n|---|---|---|\n"
            "| `u_d`, `u_q`, `i_d`, `i_q`, `motor_speed`, `torque`, `coolant`, `ambient` | **Sí** | "
            "Las 8 medidas del coche con las que la API estima la temperatura |\n"
            "| `pm`, `stator_yoke`, `stator_tooth`, `stator_winding` | No | Si están (temperaturas reales), la app "
            "las dibuja junto a las estimadas y calcula el error |\n"
            "| `profile_id` | No | Si el fichero trae varios viajes, cada uno se estima por separado |\n\n"
            "Son las mismas columnas que el dataset original (`measures_v2.csv`); el viaje real de ejemplo (opción A) ya las trae todas.")

    if up is None:
        st.markdown(_caja("→", "Qué obtendrás",
                          "Un gráfico con las 4 temperaturas que estima la API a lo largo del viaje y un botón para "
                          "descargar las predicciones. Con el viaje real (A) verás también las temperaturas medidas y "
                          "la tabla de errores; con el sintético con temperaturas (C), la comparación con las "
                          "sintéticas; con el sintético sin temperaturas (B), solo la estimación.",
                          "#2E8B57"), unsafe_allow_html=True)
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
                sintetica = C.SESSION in res and SINT.es_sintetico_con_temperaturas(res[C.SESSION])
                etiqueta = "temperatura sintética (modelo físico)" if sintetica else "temperatura real (medida)"
                ancho = "sintética" if sintetica else "real"
                G.grafico(plot_temps(t, {tg: g0[f"{tg}_estimado"] for tg in C.TARGETS},
                                     g0[C.TARGETS] if tiene_real else None, etiqueta_real=etiqueta,
                                     title=f"Sesión {pid0}" + (f" (trazo ancho: {ancho} · discontinuo: estimado)"
                                                               if tiene_real else "")),
                          "Las 4 temperaturas que estima la API para la primera sesión del fichero.",
                          "Si el CSV trae temperaturas (reales o sintéticas), salen en trazo ancho para comparar.",
                          "Si el modelo funciona con datos que tú le das.")
                if tiene_real:
                    if sintetica:
                        st.caption("Diferencia entre lo que estima la API y las temperaturas sintéticas del modelo "
                                   "físico. No es un error frente a una medida real: indica cuánto coinciden dos "
                                   "modelos distintos en un viaje que no está en el dataset.")
                    st.dataframe(F.regression_metrics(res[C.TARGETS], res[[f"{t}_estimado" for t in C.TARGETS]])
                                 .rename(index=U.label).style.format(precision=3), width="stretch")
                # Lo que se descarga: el mismo fichero subido + 4 columnas nuevas con lo que estima la API
                if not tiene_real:  # sin temperaturas reales, se quitan las columnas de relleno (a 0) que usa la limpieza
                    res = res.drop(columns=[t for t in C.TARGETS if t in res])
                estimadas = ", ".join(f"`{t}_estimado`" for t in C.TARGETS)
                st.markdown("##### Descargar las predicciones")
                st.markdown(
                    "Un CSV con **una fila por instante** (2 por segundo), igual que el fichero que has subido, "
                    f"**más 4 columnas nuevas** con la temperatura que estima la API en cada zona: {estimadas}.")
                if tiene_real and sintetica:
                    st.markdown(
                        "- **Tu fichero trae temperaturas sintéticas** (opción C): el CSV incluye, en cada fila, la "
                        "temperatura del **modelo físico** (`pm`, `stator_yoke`…) y al lado la **estimada por la API** "
                        "(`pm_estimado`…). Sirve para comparar los dos modelos con tus propios gráficos.")
                elif tiene_real:
                    st.markdown(
                        "- **Tu fichero trae temperaturas reales** (como el viaje real de ejemplo, opción A): el CSV "
                        "incluye, en cada fila, la temperatura **medida** (`pm`, `stator_yoke`…) y al lado la "
                        "**estimada** (`pm_estimado`…). Sirve para calcular tú el error o hacer tus propios gráficos.")
                else:
                    st.markdown(
                        "- **Tu fichero no trae temperaturas** (como los viajes sintéticos de la opción B): el CSV "
                        "incluye las 8 medidas del coche y las 4 temperaturas **estimadas**. Es el resultado del "
                        "sensor virtual para ese viaje: lo que el coche «diría» que pasa dentro del motor.")
                st.download_button("⬇ Descargar predicciones (CSV)", res.to_csv(index=False).encode(),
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
    pid = a.selectbox("Sesión de test", C.TEST_PROFILES,
                      help="El ensayo real que se reproduce. Las tres son de test: el modelo no las vio al entrenar.")
    minutos = b.slider("Minutos a reproducir", 10, 200, 90, 10,
                       help="Cuánto del ensayo se reproduce. El motor tarda decenas de minutos en calentarse: con "
                            "pocos minutos apenas verás cambios.")
    bloque_s = c.select_slider("Segundos de datos por envío", [15, 30, 60, 120], 30,
                               help="Cada envío a la API lleva este tiempo de lecturas (a 2 por segundo). No cambia "
                                    "el resultado, solo cada cuánto se actualizan los dibujos.")
    pausa = d.slider("Pausa entre envíos (s)", 0.0, 1.0, 0.25, 0.05,
                     help="Solo cambia la velocidad de la animación. Más pausa = más lenta y se ve mejor girar el motor.")
    lim_rt = a.number_input("Límite de alarma de los imanes (°C)", 40, 150, 80, key="lim_rt",
                            help="A partir de esta temperatura estimada de los imanes salta la alarma. No cambia la "
                                 "estimación.")
    vistas = st.multiselect("Vistas", ["Motor", "Coche", "Cuadro de mandos", "Gráfica de temperaturas"],
                            default=["Motor", "Coche", "Cuadro de mandos", "Gráfica de temperaturas"],
                            help="Qué dibujos se muestran. Con menos vistas la simulación va más fluida.")
    with st.expander("¿Qué hace cada control y qué cambia al moverlo?", icon=":material/tune:"):
        st.markdown(
            "| Control | Qué es | Qué cambia al elegir más o menos |\n|---|---|---|\n"
            "| **Sesión de test** | El ensayo real del banco de pruebas que se reproduce (60, 62 o 74). Ninguna "
            "se usó para entrenar. | Cada sesión es una forma distinta de conducir: unas calientan más el motor "
            "que otras. Prueba varias para ver si el modelo acierta en todas. |\n"
            "| **Minutos a reproducir** | Cuánto de la sesión se envía a la API, desde el principio. | **Más "
            "minutos** = verás el motor calentarse y enfriarse (tarda decenas de minutos), pero la simulación dura "
            "más. **Menos minutos** = acaba antes, pero las temperaturas apenas cambian. Si la sesión es más corta, "
            "se para al acabar. |\n"
            "| **Segundos de datos por envío** | Cuántas lecturas van en cada paquete a la API (30 s = 60 lecturas). "
            "Imita a un coche que manda sus datos cada cierto tiempo. | **No cambia las temperaturas estimadas**: la "
            "API guarda la memoria del motor entre envíos. **Más segundos** = menos envíos, termina antes, pero los "
            "dibujos avanzan a saltos. **Menos segundos** = animación más suave, pero más envíos y más lenta. |\n"
            "| **Pausa entre envíos** | Tiempo de espera entre un envío y el siguiente. | Solo afecta a **cómo se "
            "ve**: más pausa = más despacio y se aprecia mejor el giro del motor; 0 = lo más rápido posible. |\n"
            "| **Límite de alarma de los imanes** | La temperatura de los imanes a partir de la cual salta la alarma "
            "y el coche limitaría la potencia. | **Más bajo** = la alarma salta antes y más a menudo. **Más alto** = "
            "salta menos. No cambia lo que estima la API, solo cuándo se avisa. |\n"
            "| **Vistas** | Los dibujos que se muestran: motor, coche, cuadro de mandos y gráfica. | **Más vistas** = "
            "más información a la vez, pero el ordenador trabaja más y la animación puede ir a tirones. **Menos "
            "vistas** = más fluido. No cambia los resultados. |")
    ver_graf = "Gráfica de temperaturas" in vistas
    iniciar = st.button("Iniciar simulación", type="primary")

    def detalle(puntos):
        """Explicación más a fondo de una visualización, elemento a elemento (desplegable, cerrado)."""
        with st.expander("Cómo leerlo, elemento a elemento", icon=":material/search:"):
            st.markdown("\n".join(f"- {p}" for p in puntos))

    if "Motor" in vistas:
        G.leer("El motor en corte, con cada zona coloreada según la temperatura que estima la API.",
               "Azul = frío, rojo = caliente; el rotor gira a la velocidad real. A la derecha, estimado frente a medido.",
               "Con señales baratas, la API reconstruye lo que pasa dentro del motor.",
               titulo="Motor · sensores reales y sensor virtual")
        detalle([
            "**El dibujo es un corte del motor visto de frente.** De fuera hacia dentro: el **yugo** (el anillo "
            "exterior de hierro), los **dientes** y el **devanado** (el cobre por el que pasa la corriente) y, en el "
            "centro, el **rotor con los imanes**, que es lo que gira.",
            "**Cada zona tiene un solo color**, el de la temperatura que estima la API para ella: azul oscuro = frío, "
            "verde azulado y amarillo = templado, naranja y rojo = caliente. No es una cámara térmica: el modelo da 4 temperaturas, una por zona.",
            "**El rotor gira más rápido cuanto más rápido va el motor de verdad** en ese momento del ensayo.",
            "**Los puntos que parpadean y la línea animada** representan los sensores baratos del coche (corriente, "
            "tensión, velocidad, par, refrigerante y ambiente) enviando sus datos a la API.",
            "**El panel de la derecha** compara, zona por zona, la temperatura **estimada** por la API con la "
            "**medida** en el banco de pruebas. La medida solo está para comparar: la API no la ve.",
            "**Recuadro de estado (abajo a la derecha):** «✓ Funcionamiento normal» o, si los imanes pasan del límite "
            "que has puesto, «⚠ ALARMA» en rojo; el borde del motor también se vuelve rojo.",
        ])
    motor_ph = st.empty()
    if "Coche" in vistas:
        G.leer("Un coche eléctrico con el motor, el inversor, la batería y la refrigeración a la vista.",
               "El motor se colorea con sus temperaturas; un halo más grande = imanes más calientes. Los km/h son "
               "ilustrativos.",
               "Dónde se usa el modelo: el coche no tiene sensores dentro del motor.",
               titulo="Dónde se usa el modelo · coche eléctrico")
        detalle([
            "**El coche se ve de lado, «en rayos X»:** se ven por dentro el **motor** (en el eje trasero), el "
            "**inversor** (convierte la corriente de la batería para el motor), la **batería** y el **circuito de "
            "refrigeración**.",
            "**El motor se colorea con las temperaturas que estima la API**, igual que en el dibujo anterior. El "
            "**halo** alrededor crece cuanto más calientes están los imanes: es la zona que más interesa vigilar.",
            "**El circuito de refrigeración** se colorea con la temperatura real del refrigerante, y el líquido se "
            "ve circular.",
            "**Las ruedas y la carretera se mueven** según la velocidad del motor. Los **km/h son ilustrativos**: "
            "el dataset no dice la relación de marchas, así que suponemos que 6000 rpm son 150 km/h.",
            "**Para qué está:** recordar que en un coche de serie **no hay sensores dentro del motor**; ese hueco "
            "lo cubre el sensor virtual.",
        ])
    coche_ph = st.empty()
    if "Cuadro de mandos" in vistas:
        G.leer("Lo que vería el conductor: velocidad, potencia, temperaturas y testigos.",
               "Potencia verde y negativa = frenada regenerativa; la línea roja de las barras es el límite.",
               "Cuándo limitaría el coche la potencia gracias al sensor virtual.",
               titulo="Cuadro de mandos")
        detalle([
            "**Velocímetro (izquierda):** la velocidad del coche en km/h (ilustrativa, como en el dibujo del coche).",
            "**Potencia del motor:** la potencia real, calculada como par × velocidad. **En verde y negativa** = "
            "el coche está frenando y **recuperando energía** para la batería (frenada regenerativa).",
            "**Cuatro barras de temperatura:** imanes, devanado, dientes y yugo, con el valor que estima la API. "
            "Suben y cambian de color al calentarse. **La línea roja** de las barras es el límite que has puesto.",
            "**Testigos:** «⚠ Motor caliente · potencia limitada» se enciende cuando los imanes pasan del límite (es lo "
            "que haría el coche para proteger el motor); «↺ Frenada regenerativa», cuando recupera energía.",
            "**Para qué está:** ver la utilidad práctica del sensor virtual, que es decidir cuándo limitar la "
            "potencia sin tener un sensor dentro del motor.",
        ])
    cuadro_ph = st.empty()
    k1, k2, k3, k4 = st.columns(4)
    m_t, m_err, m_lat, m_env = k1.empty(), k2.empty(), k3.empty(), k4.empty()
    with st.expander("Qué significan las 4 cifras de la simulación", icon=":material/info:"):
        st.markdown(
            "- **Tiempo de ensayo:** cuántos minutos de la sesión se han reproducido ya.\n"
            "- **Error de los imanes:** temperatura estimada − medida en ese instante. Cerca de 0 = acierta; "
            "positivo = la API cree que están más calientes de lo que están.\n"
            "- **Latencia por envío:** lo que tarda la API, de media, en responder a cada bloque de datos. Si es "
            "mucho menor que los segundos de datos por envío, el sistema da abasto en tiempo real.\n"
            "- **Envíos a la API:** cuántos bloques de datos se han mandado ya.")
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
                detalle([
                    "**Eje horizontal:** minutos del ensayo; la gráfica crece hacia la derecha según llegan los datos.",
                    "**Trazo ancho y claro:** la temperatura **medida** en el banco de pruebas en cada zona.",
                    "**Línea discontinua del mismo color:** lo que **estima la API** para esa zona con los datos "
                    "recibidos hasta ese momento.",
                    "**Cuanto más encima una de otra, mejor acierta** el modelo. Las diferencias suelen ser mayores "
                    "en los cambios bruscos (al acelerar o frenar fuerte).",
                    "**Línea roja punteada:** el límite de alarma de los imanes.",
                    "**Por qué la API acierta aunque solo recibe bloques sueltos:** guarda la «memoria térmica» de la "
                    "sesión (las medias móviles) entre envío y envío, así sabe cuánto lleva trabajando el motor.",
                ])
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
            m_t.metric("Tiempo de ensayo", f"{t[-1]:.1f} min".replace(".", ","))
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
    # Introducción sencilla: qué es esta pestaña y para qué sirve
    st.markdown(
        "<div style='font-size:1.02rem;font-weight:600;margin:2px 0 4px 0'>El manual de instrucciones de la API</div>"
        "<div style='font-size:.9rem;color:#2B3038;margin-bottom:10px;line-height:1.45'>Explica cómo puede usar el "
        "sensor virtual <b>cualquier otro programa</b> (el sistema de un coche, otra aplicación o un script) sin "
        "tener que leer nuestro código: qué funciones ofrece la API, qué hay que enviarle y qué devuelve. "
        "El enunciado pide que el servicio esté <b>documentado</b>; las otras tres pestañas demuestran que "
        "funciona y esta explica cómo usarlo.</div>", unsafe_allow_html=True)
    st.markdown(f"""
##### Las 5 funciones de la API y dónde las usa esta app

| Función (*endpoint*) | Qué hace, en sencillo | Dónde se usa en la app |
|---|---|---|
| `/info` | Dice qué modelo está desplegado, su versión y su error en test | Los recuadros de arriba de esta página |
| `/predict_profile` | Recibe un viaje entero y devuelve las 4 temperaturas en cada instante | «¿Qué pasaría si…?» y «Subir un CSV» |
| `/predict_chunk` | Recibe un bloque de lecturas de un coche y **recuerda** lo anterior de ese coche | «Simulación en tiempo real» |
| `/predict_step` | Igual que la anterior, pero con una sola lectura cada vez | No se usa en la app: está para un coche que mande dato a dato |
| `/reset_session` | Borra la memoria de un coche para empezar de cero | Al empezar cada simulación en tiempo real |

Cada lectura lleva las **8 medidas del coche**: `{", ".join(C.INPUTS)}` (tensiones, corrientes, velocidad, par,
refrigerante y ambiente).

BentoML genera además una **documentación interactiva (Swagger)** donde puedes probar cada función desde el
navegador: [{U.api_url()}]({U.api_url()}).

##### Detalle técnico: qué se envía y qué se recibe

| Endpoint | Entrada | Salida |
|---|---|---|
| `POST /info` | `{{}}` | metadatos del modelo |
| `POST /predict_profile` | `{{"muestras": [...]}}` | 4 listas de temperaturas |
| `POST /predict_step` | `{{"session_id", "muestra"}}` | 4 temperaturas |
| `POST /predict_chunk` | `{{"session_id", "muestras": [...]}}` | 4 listas |
| `POST /reset_session` | `{{"session_id"}}` | confirmación |

##### Ejemplos para copiar y pegar
Desde la terminal (`curl`) y desde Python (`requests`):
""")
    st.code(f"""curl -X POST {U.api_url()}/predict_step -H "Content-Type: application/json" -d '{{
  "session_id": "coche-1",
  "muestra": {{"u_d": -50, "u_q": 100, "i_d": -120, "i_q": 150, "motor_speed": 4000,
              "torque": 120, "coolant": 40, "ambient": 22}}}}'""", language="bash")
    st.code(f"""import requests
r = requests.post("{U.api_url()}/predict_profile", json={{"muestras": lista_de_muestras}})
temperaturas = r.json()   # {{"pm": [...], "stator_yoke": [...], ...}}""", language="python")
    st.markdown("##### Respuesta actual de `/info`\nLo que contesta la API ahora mismo: demuestra que está en marcha "
                "y qué modelo tiene cargado.")
    st.json(info)
