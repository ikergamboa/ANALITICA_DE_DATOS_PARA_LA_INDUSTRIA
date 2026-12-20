"""Página de inicio: qué problema resolvemos y cómo está organizada la app."""
import streamlit as st

import guia as G
import utils as U
import visuales as V
from utils import C

U.page_header(
    "Proyecto final · Analítica de Datos para la Industria",
    "Sensor virtual de temperatura para un motor eléctrico",
    "Estimamos en tiempo real la temperatura **interna** de un motor de coche eléctrico "
    "(imanes del rotor y tres zonas del estátor) usando solo las señales que su control ya mide. "
    "Medir dentro del rotor es caro e inviable en serie, así que hoy los motores se **sobredimensionan** por seguridad.",
)

df = U.load_features()
res = U.load_results()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Mediciones (2 Hz)", f"{len(df) * C.DOWNSAMPLE / 1e6:.2f} M".replace(".", ","))
c2.metric("Sesiones de ensayo", df[C.SESSION].nunique())
c3.metric("Horas registradas", f"{len(df) * C.DOWNSAMPLE / C.SAMPLE_RATE_HZ / 3600:.0f} h")
if res:
    mt = res["metricas_final"]["Media"]
    c4.metric("Error del modelo final (MSE)", f"{mt['MSE (K²)']:.2f} K²".replace(".", ","),
              delta=f"{mt['MSE (K²)'] - C.OBJETIVO_MINIMO_MSE:+.2f} vs objetivo", delta_color="inverse")
else:
    c4.metric("Modelo final", "sin entrenar", help="Ejecuta el notebook para generar los resultados.")

st.subheader("El problema y cómo lo resolvemos")
rmse = {t: v["RMSE (K)"] for t, v in res["metricas_final"].items()} if res else None
G.leer('El problema y la solución en un esquema.', 'De izquierda a derecha: lo que mide el coche, el motor sin sensores, el sensor virtual y lo que estima.', 'Con señales que ya existen se conocen las temperaturas que no se pueden medir.')
st.markdown(V.portada_html(rmse), unsafe_allow_html=True)
U.nota("El control del coche ya conoce las corrientes, tensiones, velocidad, par y temperaturas del refrigerante y "
       "del ambiente. A partir de ellas, el sensor virtual estima las 4 temperaturas internas que no se pueden medir "
       "en un coche de serie, y con esa estimación se decide cuándo limitar la potencia.")

# --------------------------------------------------------------------------
# Recorrido por la aplicación: etapa → página → apartados
# --------------------------------------------------------------------------
GRUPOS = G.ETAPAS
# (etapa, fichero, título, icono, para qué sirve, [(apartado, qué hace)], necesita la API) · datos en app/guia.py
PAGINAS = [(d["etapa"], f, d["titulo"], d["icono"], d["para"], [(n, q) for n, q, _ in d["apartados"]],
            d.get("api", False)) for f, d in G.PAGINAS.items()]


def banda(i, grupo):
    color, txt = GRUPOS[grupo]
    return (f"<div style='display:flex;align-items:center;gap:12px;background:{color};color:#fff;"
            f"padding:9px 16px;border-radius:10px;margin:6px 0 10px 0'>"
            f"<div style='font-size:1.4rem;font-weight:800;opacity:.9'>{i}</div>"
            f"<div><div style='font-size:.72rem;letter-spacing:.1em;opacity:.8'>ETAPA {i} · {grupo.upper()}</div>"
            f"<div style='font-size:1rem;font-weight:600'>{txt}</div></div></div>")


def boton_ir(fichero, etiqueta, icono, color, clave):
    """Acceso directo con aspecto de botón que lleva a otra página. Se pinta del mismo color que el número y
    la banda de su etapa (Análisis, Modelos, Despliegue, Cierre) para que se vea a qué grupo pertenece."""
    with st.container(key=f"ir_{clave}"):
        st.markdown(f"<style>.st-key-ir_{clave} button{{background:{color};border-color:{color};color:#fff}}"
                    f".st-key-ir_{clave} button:hover{{filter:brightness(1.12);border-color:{color};color:#fff}}"
                    f"</style>", unsafe_allow_html=True)
        if st.button(etiqueta, icon=icono, type="primary", width="stretch", key=f"boton_{clave}"):
            st.switch_page(fichero)


def tarjeta(n, grupo, fichero, titulo, icono, para, apartados, api):
    color = GRUPOS[grupo][0]
    filas = "".join(
        f"<div style='display:flex;gap:8px;align-items:flex-start;padding:5px 0;border-top:1px solid #EFEBE3'>"
        f"<span style='flex:none;min-width:30px;text-align:center;font-size:.72rem;font-weight:700;color:{color};"
        f"background:{color}18;border-radius:6px;padding:2px 4px'>{n}.{k}</span>"
        f"<div style='font-size:.85rem;line-height:1.3'><b>{nombre}</b>"
        f"<span style='color:#6B727C'> · {que}</span></div></div>"
        for k, (nombre, que) in enumerate(apartados, 1))
    with st.container(border=True, height="stretch"):
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:10px;margin-bottom:4px'>"
            f"<div style='flex:none;width:32px;height:32px;border-radius:50%;background:{color};color:#fff;"
            f"display:flex;align-items:center;justify-content:center;font-weight:700'>{n}</div>"
            f"<div style='font-size:1.08rem;font-weight:700;line-height:1.2'>{titulo}</div></div>"
            f"<div style='color:#4A515B;font-size:.9rem;margin:0 0 8px 42px'>{para}</div>{filas}"
            + ("<div style='font-size:.75rem;color:#2C8A8A;margin-top:6px'>● necesita la API de BentoML</div>"
               if api else ""),
            unsafe_allow_html=True)
    # El acceso directo va fuera del recuadro: como los recuadros de una fila miden lo mismo, quedan alineados
    boton_ir(fichero, f"Ir a {titulo.split(' (')[0].split(':')[0]}", icono, color, f"pag{n}")


st.subheader("Recorrido por la aplicación")
st.caption("Cuatro etapas (los grupos del menú) → siete páginas → sus apartados (pestañas o secciones). "
           "La numeración 1.1, 1.2… sigue el orden en que aparecen dentro de cada página.")
numeradas = list(enumerate(PAGINAS, 1))
por_grupo = {g: [p for p in numeradas if p[1][0] == g] for g in GRUPOS}
etapa = {g: i for i, g in enumerate(GRUPOS, 1)}

for g in ("Análisis", "Modelos"):
    st.markdown(banda(etapa[g], g), unsafe_allow_html=True)
    cols = st.columns(3)
    for col, (n, pag) in zip(cols, por_grupo[g]):
        with col:
            tarjeta(n, *pag)
    if len(por_grupo[g]) < 3:  # hueco libre de la etapa de análisis: los objetivos y el estado de la API
        with cols[2].container(border=True, height="stretch"):
            st.markdown(f"<div style='font-size:.72rem;letter-spacing:.08em;font-weight:700;color:{GRUPOS['Cierre'][0]}'>"
                        "OBJETIVOS FIJADOS</div>", unsafe_allow_html=True)
            st.markdown(f"- MSE medio < **{C.OBJETIVO_MINIMO_MSE} K²**\n- Acercarse a **{C.OBJETIVO_META_MSE:.0f} K²**"
                        f"\n- Error máximo < **{C.OBJETIVO_MAX_ERR:.0f} K**\n- Validar con **sesiones no vistas**")
            info, err = U.api_status()
            if info:
                st.success(f"API conectada · **{info['modelo']}**")
            else:
                st.info("API de BentoML no arrancada: `bentoml serve service:SensorVirtual --port 3000`")
        with cols[2]:
            boton_ir("paginas/conclusiones.py", "Ver si se cumplen, uno a uno", ":material/flag:",
                     GRUPOS["Cierre"][0], "objetivos")

cols = st.columns(2)
for col, g in zip(cols, ("Despliegue", "Cierre")):
    with col:
        st.markdown(banda(etapa[g], g), unsafe_allow_html=True)
        n, pag = por_grupo[g][0]
        tarjeta(n, *pag)

st.caption("Datos: W. Kirchgässner et al., *Electric Motor Temperature*, Kaggle (Universidad de Paderborn). "
           "Benchmark: Kirchgässner, Wallscheid y Böcker, *Thermal neural networks*, EAAI 117 (2023).")
