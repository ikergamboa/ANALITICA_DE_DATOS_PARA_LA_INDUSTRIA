"""Exploración interactiva de los datos (análisis exploratorio del notebook, en dinámico)."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import time

import guia as G
import selectores as S
import utils as U
import visuales as V
from utils import C

U.page_header("Análisis exploratorio", "Exploración de los datos",
              "69 sesiones de ensayo de un motor real. Elige qué mirar en cada pestaña.")
G.mostrar_guia("paginas/exploracion.py")

df = U.load_features()
raw_cols = C.INPUTS + C.TARGETS

tab_banco, tab_ses, tab_dist, tab_corr, tab_op = st.tabs(
    ["Banco de pruebas", "Sesiones en el tiempo", "Distribuciones y calidad", "Correlaciones", "Puntos de operación"])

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
    G.leer('El ensayo real: inversor, motor estudiado, eje con medidor de par, motor de carga y refrigeración.', 'Cada cifra es la medida real del instante elegido; los colores van de azul (frío) a rojo (caliente).', 'De dónde sale cada columna del dataset, y que en el banco sí hay sensores dentro del motor.', titulo='Banco de pruebas · Universidad de Paderborn')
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
    G.grafico(fig, 'La sesión entera: las 4 temperaturas y la velocidad (dividida entre 60).', 'La línea punteada marca el instante que enseña el dibujo de arriba.', 'Las temperaturas cambian mucho más despacio que la velocidad.')
    U.nota("En el banco <b>sí</b> hay sensores de temperatura dentro del motor (en el rotor, con instrumentación especial sin contacto). "
           "Gracias a ellos existe este dataset. En un coche de serie no los hay: eso es lo que sustituye el sensor virtual.")

# --------------------------------------------------------------------------
with tab_ses:
    ses = df.groupby(C.SESSION).agg(muestras=("pm", "size"), pm_max=("pm", "max"),
                                    vel=("motor_speed", "mean")).reset_index()
    ses["horas"] = ses["muestras"] * C.DOWNSAMPLE / C.SAMPLE_RATE_HZ / 3600
    # Controles en una fila y, debajo, el gráfico a todo el ancho de la página
    c1, c2, c3 = st.columns([1, 2, 2])
    pid = c1.selectbox("Sesión (profile_id)", ses[C.SESSION],
                       index=int(np.where(ses[C.SESSION] == 20)[0][0]) if 20 in ses[C.SESSION].values else 0,
                       format_func=lambda p: f"{p} · {ses.set_index(C.SESSION).loc[p, 'horas']:.1f} h")
    with c2:
        arriba = S.elegir_varios(st, "Panel superior (entradas)", C.INPUTS, key="ses_arriba")
    with c3:
        abajo = S.elegir_varios(st, "Panel inferior (temperaturas)", C.TARGETS + ["coolant", "ambient"],
                                key="ses_abajo")
    if pid in C.TEST_PROFILES:
        st.info("Esta sesión está reservada como **test**: ningún modelo la ve al entrenar.")
    if not arriba and not abajo:
        S.falta("al menos una variable para el panel superior o el inferior")
    else:
        s = df[df[C.SESSION] == pid]
        t = U.session_minutes(len(s))
        # Solo se dibujan los paneles que tienen alguna variable elegida
        paneles = [("arriba", arriba), ("abajo", abajo)]
        paneles = [(n, vs) for n, vs in paneles if vs]
        titulos = {"arriba": "Panel superior · entradas (lo que mide el coche)",
                   "abajo": "Panel inferior · temperaturas (lo que se quiere estimar), refrigerante y ambiente"}
        fig = make_subplots(rows=len(paneles), cols=1, shared_xaxes=True, vertical_spacing=0.12,
                            subplot_titles=[titulos[n] for n, _ in paneles],
                            specs=[[{"secondary_y": n == "arriba"}] for n, _ in paneles])
        for fila, (n, vs) in enumerate(paneles, 1):
            if n == "arriba":
                # Las entradas tienen unidades muy distintas (rpm, A, V…): las impares van al eje izquierdo y
                # las pares al derecho, y cada eje dice qué variables lleva
                izq, der = vs[0::2], vs[1::2]
                for v in vs:
                    fig.add_trace(go.Scatter(x=t, y=s[v], name=U.label(v) + (" · eje dcho." if v in der else ""),
                                             line=dict(width=1), legendgroup="arriba",
                                             legendgrouptitle_text="Panel superior (entradas)"),
                                  row=fila, col=1, secondary_y=v in der)
                def titulo_eje(lista, lado):  # con muchas variables el título no cabe: se remite a la leyenda
                    return " / ".join(U.label(v) for v in lista) if len(lista) <= 2 else f"eje {lado} (ver leyenda)"
                fig.update_yaxes(title_text=titulo_eje(izq, "izquierdo"), row=fila, col=1, secondary_y=False)
                if der:
                    fig.update_yaxes(title_text=titulo_eje(der, "derecho"), row=fila, col=1,
                                     secondary_y=True, showgrid=False)
            else:
                for v in vs:
                    fig.add_trace(go.Scatter(x=t, y=s[v], name=U.label(v), legendgroup="abajo",
                                             legendgrouptitle_text="Panel inferior (temperaturas)",
                                             line=dict(width=2, color=U.COLORES_T.get(v, {"coolant": U.BLUE, "ambient": "#8F969F"}.get(v)),
                                                       dash="dot" if v in ("coolant", "ambient") else None)),
                                  row=fila, col=1)
                fig.update_yaxes(title_text="°C", row=fila, col=1)
        # La leyenda va arriba, por encima del título del panel superior (sin taparlo): se reserva margen y se
        # coloca a una distancia fija en píxeles del borde de la zona de dibujo
        filas_leyenda = max(len(arriba), len(abajo)) + 1  # +1 por el título de cada grupo
        m_sup, m_inf = 56 + 20 * filas_leyenda, 60
        alto = 330 * len(paneles) + 80 + m_sup
        fig.update_layout(height=alto, title=f"Sesión {pid} a lo largo del tiempo",
                          margin=dict(t=m_sup, b=m_inf),
                          legend=dict(orientation="h", x=0, xanchor="left", yanchor="bottom",
                                      y=1 + 36 / (alto - m_sup - m_inf), tracegroupgap=24, groupclick="toggleitem"))
        fig.update_annotations(font_size=13, xanchor="left", x=0)
        fig.update_xaxes(title_text="minutos desde el inicio de la sesión", row=len(paneles), col=1,
                         rangeslider=dict(visible=True, thickness=0.05))
        G.grafico(fig, 'Arriba, las entradas que eliges (lo que mide el coche); abajo, las temperaturas internas, el '
                       'refrigerante y el ambiente. Los dos paneles comparten el eje de tiempo.',
                  'Cada panel lleva su título y la leyenda los separa en dos grupos. En el panel superior, si eliges '
                  'varias entradas, se reparten entre el eje izquierdo y el derecho (indicado en la leyenda) porque '
                  'tienen unidades distintas. Arrastra la barra de abajo para hacer zoom en un tramo.',
                  'La temperatura sube y baja con retraso respecto a la carga: es la inercia térmica.')
    S.explicar(S.grupo("Panel superior (entradas)", C.INPUTS, S.VARIABLES, arriba,
                       descripcion="Las medidas que llegan del coche (tensiones, corrientes, velocidad, par…): las "
                       "entradas del modelo. Las eliges para ver cómo cambian a lo largo de la sesión."),
               S.grupo("Panel inferior (temperaturas)", C.TARGETS + ["coolant", "ambient"], S.VARIABLES, abajo,
                       color=U.COPPER, descripcion="Las temperaturas medidas en el banco, más el refrigerante y el "
                       "ambiente. Las eliges para compararlas con las entradas y ver que reaccionan mucho más despacio."))
    U.nota("Fíjate en la diferencia de escalas de tiempo: la velocidad y el par cambian en segundos, "
           "mientras que las temperaturas tardan decenas de minutos en subir y aún más en bajar. "
           "Esa <b>inercia térmica</b> es la razón de la ingeniería de características.")
    fig = px.bar(ses.sort_values("horas"), x=ses.sort_values("horas")[C.SESSION].astype(str), y="horas",
                 color="pm_max", color_continuous_scale="OrRd", labels={"x": "sesión", "pm_max": "pm máx. (°C)"},
                 title="Duración de cada sesión (color: temperatura máxima de los imanes)")
    fig.update_layout(height=320)
    G.grafico(fig, 'Cuántas horas dura cada sesión de ensayo.', 'Cada barra es una sesión; cuanto más roja, más se calentaron los imanes.', 'Hay sesiones muy distintas: el modelo aprende de situaciones variadas.')

# --------------------------------------------------------------------------
with tab_dist:
    vista = st.segmented_control("Ver", ["Distribuciones", "Calidad y atípicos", "Estadística descriptiva"],
                                 default="Distribuciones", key="vista_dist")
    if vista in (None, "Distribuciones"):
        c1, c2, c3 = st.columns(3)
        var = S.elegir(c1, "Variable", raw_cols, key="dist_var")
        grupo = c2.radio("Comparar", ["Todo el dataset", "Entrenamiento vs test", "Por rango de refrigerante"],
                         horizontal=False)
        bins = c3.slider("Nº de intervalos", 20, 150, 60)
        S.explicar(S.grupo("Variable", raw_cols, S.VARIABLES, var,
                   descripcion="La medida cuyo reparto de valores quieres ver en el histograma. Sirve para ver sus valores habituales, los raros y si cambia entre entrenamiento y test."))
    if vista in (None, "Distribuciones") and var is None:
        S.falta("una variable")
    elif vista in (None, "Distribuciones"):
        d = df[list(dict.fromkeys([var, C.SESSION, "coolant"]))].copy()  # sin repetir columnas si var es el refrigerante
        if grupo == "Entrenamiento vs test":
            d["grupo"] = np.where(d[C.SESSION].isin(C.TEST_PROFILES), "test", "entrenamiento")
        elif grupo == "Por rango de refrigerante":
            d["grupo"] = pd.cut(d["coolant"], [0, 30, 50, 70, 120], labels=["< 30 °C", "30–50 °C", "50–70 °C", "> 70 °C"]).astype(str)
        else:
            d["grupo"] = "todas"
        fig = px.histogram(d, x=var, color="grupo", nbins=bins, histnorm="probability density", barmode="overlay",
                           opacity=0.65, marginal="box", labels={var: U.label(var)})
        fig.update_layout(height=470, title=f"Distribución de {U.label(var)}")
        G.grafico(fig, 'Cómo se reparten los valores de la variable elegida.', 'Barras altas = valores frecuentes; arriba, la caja con la mediana y los extremos.', 'Si entrenamiento y test se parecen, el test es representativo.')
        st.dataframe(d.groupby("grupo")[var].describe().round(2), width="stretch")

    elif vista == "Calidad y atípicos":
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
        G.grafico(fig, 'Qué % de filas de cada variable cae fuera del rango normal (criterio de Tukey).', 'Mueve k: cuanto más pequeño, más estricto es el criterio.', 'Los atípicos son pocos y reales (aceleraciones fuertes): por eso no se eliminan.')
        U.nota("Decisión del proyecto: <b>no se eliminan</b>. Los extremos de par y corriente son aceleraciones reales, "
               "justo cuando más se calienta el motor; quitarlos sesgaría el modelo hacia la conducción tranquila.")
    else:
        st.markdown("##### Estadística descriptiva")
        st.dataframe(df[raw_cols].describe().T.round(2), width="stretch")

# --------------------------------------------------------------------------
with tab_corr:
    c1, c2 = st.columns([1, 3])
    with c1:
        metodo = st.radio("Método", ["pearson", "spearman"],
                          format_func=lambda m: {"pearson": "Pearson (lineal)", "spearman": "Spearman (monótona)"}[m])
        incluir = S.elegir_varios(st, "Variables", raw_cols + ["i_s", "u_s", "S_el", "P_el", "S_x_w"],
                                  key="corr_vars")
        n = st.slider("Muestras usadas", 5_000, 100_000, 40_000, 5_000,
                      help="Una submuestra aleatoria basta para estimar la correlación y mantiene la app rápida.")
    with c2:
        if len(incluir) >= 2:
            corr = df[incluir].sample(n, random_state=0).corr(method=metodo)
            fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
            fig.update_layout(height=600, title=f"Matriz de correlación ({metodo})")
            G.grafico(fig, 'La correlación entre cada par de variables elegidas.', 'Rojo = suben juntas; azul = una sube y otra baja; cerca de 0 = sin relación.', 'Las temperaturas se parecen entre sí; con los valores instantáneos la relación es más débil.')
        else:
            S.falta("al menos dos variables")
    S.explicar(S.grupo("Variables", raw_cols + ["i_s", "u_s", "S_el", "P_el", "S_x_w"], S.VARIABLES, incluir,
                   descripcion="Las medidas que entran en la matriz de correlación. Sirve para ver qué variables se mueven juntas y cuáles dan información repetida."))
    st.markdown("##### Diagrama de dispersión")
    c1, c2, c3 = st.columns(3)
    x = S.elegir(c1, "Eje X", raw_cols, key="disp_x")
    y = S.elegir(c2, "Eje Y", raw_cols, key="disp_y")
    col = S.elegir(c3, "Color", raw_cols, key="disp_col")
    if x is None or y is None:
        S.falta("la variable del eje X y la del eje Y (el color es opcional)")
    else:
        smp = df.sample(min(n, 30_000), random_state=1)
        fig = px.scatter(smp, x=x, y=y, color=col, opacity=0.5, color_continuous_scale="Viridis",
                         labels={x: U.label(x), y: U.label(y), **({col: U.label(col)} if col else {})})
        fig.update_traces(marker=dict(size=3))
        fig.update_layout(height=450)
        G.grafico(fig, 'Cada punto es un instante: su valor en el eje X frente al del eje Y.', 'Una nube alargada indica relación; el color añade una tercera variable.', 'Relaciones no lineales que la correlación no capta.')
    S.explicar(S.grupo("Eje X", raw_cols, S.VARIABLES, x,
                   descripcion="La variable del eje horizontal del diagrama de dispersión."),
               S.grupo("Eje Y", raw_cols, S.VARIABLES, y, color=U.COPPER,
                   descripcion="La variable del eje vertical. Junto con el eje X, sirve para ver si dos variables están relacionadas."),
               S.grupo("Color", raw_cols, S.VARIABLES, col, color="#2C8A8A",
                   descripcion="Una tercera variable para pintar los puntos. Añade información al diagrama sin tener que hacer otro gráfico."))

# --------------------------------------------------------------------------
with tab_op:
    c1, c2 = st.columns([1, 3])
    with c1:
        color_t = S.elegir(st, "Colorear por", C.TARGETS + ["coolant"], key="op_color")
        estad = st.radio("Estadístico por celda", ["media", "máximo", "nº de muestras"])
        ngrid = st.slider("Resolución de la rejilla", 15, 60, 35)
    with c2:
      if color_t is None:
        S.falta("la temperatura con la que colorear el mapa")
      else:
        d = df[["motor_speed", "torque", color_t]]
        if estad == "nº de muestras":
            fig = px.density_heatmap(d, x="motor_speed", y="torque", nbinsx=ngrid, nbinsy=ngrid,
                                     color_continuous_scale="Greys", labels=U.C.LABELS)
        else:
            fig = px.density_heatmap(d, x="motor_speed", y="torque", z=color_t, nbinsx=ngrid, nbinsy=ngrid,
                                     histfunc="avg" if estad == "media" else "max",
                                     color_continuous_scale="Inferno", labels=U.C.LABELS)
        fig.update_layout(height=520, title=f"Mapa velocidad–par · {estad} de {U.label(color_t) if estad != 'nº de muestras' else ''}")
        G.grafico(fig, 'Todos los instantes colocados según su velocidad (X) y su par (Y).', 'Cada celda se colorea con la temperatura media o máxima, o con el nº de muestras.', 'En el mismo punto hay temperaturas muy distintas: el modelo necesita memoria.')
    S.explicar(S.grupo("Colorear por", C.TARGETS + ["coolant"], S.VARIABLES, color_t,
                   descripcion="La temperatura con la que se pinta cada celda del mapa velocidad–par. Sirve para ver que, en un mismo punto de funcionamiento, el motor puede estar frío o caliente."), columnas=5)
    U.nota("En una misma combinación de velocidad y par conviven temperaturas muy distintas: "
           "el punto de operación instantáneo no basta para saber lo caliente que está el motor.")
