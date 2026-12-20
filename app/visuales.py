"""Visualizaciones de los elementos físicos del proyecto (SVG + CSS generados en Python).

- banco_html  : el banco de pruebas de la Universidad de Paderborn (de dónde salen los datos).
- coche_html  : un coche eléctrico con el motor, el inversor y la refrigeración a la vista.
- cuadro_html : el cuadro de mandos que vería el conductor.
- carrera_html: dos coches con distinto sensor virtual recorriendo la misma sesión.
- portada_html: esquema del problema y la solución (página de inicio).

Todas se dibujan con los datos de un instante (velocidad, par, corrientes, temperaturas)
y se muestran con st.markdown(..., unsafe_allow_html=True). Las animaciones (giro, flujo,
parpadeo) son CSS: no recargan la página y apenas consumen recursos.
"""
from __future__ import annotations

import math

import numpy as np

from utils import temp_color

FONT = "font-family:Inter,Arial,sans-serif"

# Conversión ILUSTRATIVA de rpm del motor a km/h del coche. El dataset no da la relación
# de transmisión: suponemos una reducción fija en la que 6000 rpm equivalen a 150 km/h.
KMH_POR_RPM = 150 / 6000


def _fmt(v, unidad, dec=0):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v:,.{dec}f} {unidad}".replace(",", " ")


def potencia_kw(lect: dict) -> float:
    """Potencia mecánica P = par · velocidad angular (kW). Negativa = frenada regenerativa."""
    return float(lect.get("torque", 0.0)) * float(lect.get("motor_speed", 0.0)) * 2 * math.pi / 60 / 1000


def _una_linea(html: str) -> str:
    """Quita comentarios y saltos de línea: st.markdown interpreta algunas líneas sangradas
    o comentarios HTML como markdown y rompería el SVG."""
    import re
    html = re.sub(r"<!--.*?-->", "", html, flags=re.S)
    return " ".join(l.strip() for l in html.splitlines() if l.strip())


def _estilos() -> str:
    return """
<style>
@keyframes vgiro { from { transform: rotate(var(--a0)); } to { transform: rotate(calc(var(--a0) + 360deg)); } }
@keyframes vflujo { to { stroke-dashoffset: -24; } }
@keyframes vpulso { 0%,100% { opacity: .25; } 50% { opacity: 1; } }
@keyframes vcarretera { from { stroke-dashoffset: var(--d0); } to { stroke-dashoffset: calc(var(--d0) - 140px); } }
.vgira { transform-box: fill-box; transform-origin: center; transform: rotate(var(--a0)); }
</style>"""


def _giro(rev_s: float, a0: float) -> str:
    """Estilo CSS de un elemento que gira rev_s vueltas por segundo empezando en a0 grados."""
    est = f"--a0:{a0 % 360:.1f}deg;"
    if rev_s > 0.02:
        est += f"animation: vgiro {1 / rev_s:.3f}s linear infinite;"
    return est


# --------------------------------------------------------------------------
# 1) Banco de pruebas
# --------------------------------------------------------------------------
def banco_html(lect: dict, medidas: dict, angulo: float = 0.0, minuto: float | None = None) -> str:
    """Esquema del ensayo: inversor → motor bajo ensayo → eje con medidor de par → motor de carga.

    Todas las cifras son las medidas reales de la sesión en ese instante (en el banco
    sí hay sensores de temperatura dentro del motor; en un coche no).
    """
    vel = float(lect.get("motor_speed", 0.0))
    rev_s = min(2.0, max(0.0, abs(vel)) / 6000 * 2.0)
    i_s = float(np.hypot(lect.get("i_d", 0.0), lect.get("i_q", 0.0)))
    u_s = float(np.hypot(lect.get("u_d", 0.0), lect.get("u_q", 0.0)))
    cool = lect.get("coolant")
    c_cool = temp_color(cool)
    c_yoke = temp_color(medidas.get("stator_yoke"))
    pulso = "animation: vpulso 1s ease-in-out infinite;"
    flujo = "animation: vflujo 0.8s linear infinite;"  # el refrigerante circula siempre

    aletas = "".join(f"<line x1='{x}' y1='150' x2='{x}' y2='290' stroke='#15181C' stroke-opacity='.18' stroke-width='3'/>"
                     for x in range(262, 440, 14))
    radios = "".join(f"<line x1='0' y1='0' x2='0' y2='-34' stroke='#F4F1EA' stroke-width='5' "
                     f"transform='rotate({k * 72})'/>" for k in range(5))
    sensores_t = [
        ("pm", "Imanes", 300, 182), ("stator_winding", "Devanado", 300, 214),
        ("stator_tooth", "Dientes", 300, 246), ("stator_yoke", "Yugo", 300, 278),
    ]
    st_svg = ""
    for i, (k, nombre, x, y) in enumerate(sensores_t):
        st_svg += (f"<circle cx='{x - 18}' cy='{y - 5}' r='5' fill='{temp_color(medidas.get(k))}' stroke='#15181C' "
                   f"style='{pulso} animation-delay:{i * .2:.1f}s'/>"
                   f"<text x='{x - 6}' y='{y}' font-size='12.5' fill='#15181C'>{nombre}: "
                   f"<tspan font-weight='600'>{_fmt(medidas.get(k), '°C', 1)}</tspan></text>")

    return _una_linea(f"""
<div style="width:100%;max-width:1150px;margin:auto">{_estilos()}
<svg viewBox="0 0 1000 470" xmlns="http://www.w3.org/2000/svg" role="img" style="width:100%;height:auto;{FONT}"
     aria-label="Banco de pruebas del motor con las medidas del instante elegido">
  <text x="20" y="52" font-size="12.5" fill="#6B727C">{'Minuto ' + format(minuto, '.1f') + ' de la sesión · ' if minuto is not None else ''}todas las cifras son medidas reales a 2 Hz</text>

  <!-- bancada -->
  <rect x="20" y="318" width="960" height="14" rx="4" fill="#4A515B"/>

  <!-- inversor -->
  <rect x="30" y="150" width="150" height="140" rx="10" fill="#23282F"/>
  <text x="105" y="176" font-size="13" font-weight="600" text-anchor="middle" fill="#F4F1EA">Inversor (IGBT)</text>
  <text x="105" y="196" font-size="11" text-anchor="middle" fill="#B4BAC2">controla el par</text>
  <text x="48" y="228" font-size="12" fill="#B4BAC2">corriente</text>
  <text x="162" y="228" font-size="14" font-weight="600" text-anchor="end" fill="#F4F1EA">{_fmt(i_s, 'A')}</text>
  <text x="48" y="256" font-size="12" fill="#B4BAC2">tensión</text>
  <text x="162" y="256" font-size="14" font-weight="600" text-anchor="end" fill="#F4F1EA">{_fmt(u_s, 'V')}</text>
  <circle cx="48" cy="276" r="5" fill="#2C8A8A" style="{pulso}"/>
  <!-- cables trifásicos -->
  <path d="M180 190 H240" stroke="#C56A2D" stroke-width="3"/><path d="M180 210 H240" stroke="#C56A2D" stroke-width="3"/>
  <path d="M180 230 H240" stroke="#C56A2D" stroke-width="3"/>

  <!-- motor bajo ensayo -->
  <rect x="240" y="140" width="210" height="160" rx="14" fill="{c_yoke}" stroke="#15181C" stroke-width="2"/>
  {aletas}
  <rect x="256" y="158" width="184" height="134" rx="8" fill="#FFFFFF" fill-opacity=".86"/>
  <text x="345" y="128" font-size="13" font-weight="600" text-anchor="middle" fill="#15181C">Motor PMSM bajo ensayo</text>
  <text x="345" y="112" font-size="11" text-anchor="middle" fill="#6B727C">22 kW nominales · 52 kW de pico</text>
  {st_svg}

  <!-- eje, acoplamiento y medidor de par -->
  <rect x="450" y="208" width="270" height="14" fill="#8F969F"/>
  <g transform="translate(520 215)"><g class="vgira" style="{_giro(rev_s, angulo)}">
    <circle r="40" fill="#4A515B"/>{radios}<circle r="9" fill="#15181C"/>
  </g></g>
  <rect x="585" y="178" width="70" height="74" rx="8" fill="#F4F1EA" stroke="#15181C" stroke-width="1.5"/>
  <text x="620" y="204" font-size="11" text-anchor="middle" fill="#6B727C">par</text>
  <text x="620" y="226" font-size="14" font-weight="600" text-anchor="middle" fill="#15181C">{_fmt(lect.get('torque'), 'N·m')}</text>
  <circle cx="645" cy="242" r="4" fill="#2C8A8A" style="{pulso} animation-delay:.3s"/>
  <text x="520" y="285" font-size="11" text-anchor="middle" fill="#6B727C">eje · {_fmt(vel, 'rpm')}</text>

  <!-- motor de carga -->
  <rect x="720" y="130" width="250" height="180" rx="14" fill="#8F969F" stroke="#15181C" stroke-width="2"/>
  <text x="845" y="176" font-size="13" font-weight="600" text-anchor="middle" fill="#15181C">Motor de carga · 210 kW</text>
  <text x="845" y="196" font-size="11" text-anchor="middle" fill="#23282F">impone la velocidad</text>
  <text x="845" y="246" font-size="24" font-weight="700" text-anchor="middle" fill="#15181C">{_fmt(vel, 'rpm')}</text>
  <text x="845" y="270" font-size="11" text-anchor="middle" fill="#23282F">encoder de velocidad</text>
  <circle cx="742" cy="290" r="5" fill="#2C8A8A" style="{pulso} animation-delay:.5s"/>

  <!-- refrigeración -->
  <rect x="250" y="370" width="190" height="62" rx="10" fill="#F4F1EA" stroke="{c_cool}" stroke-width="3"/>
  <text x="345" y="394" font-size="12.5" font-weight="600" text-anchor="middle" fill="#15181C">Circuito agua-glicol</text>
  <text x="345" y="418" font-size="14" font-weight="600" text-anchor="middle" fill="#15181C">{_fmt(cool, '°C', 1)}</text>
  <path d="M280 370 V300" stroke="{c_cool}" stroke-width="6" stroke-dasharray="10 14" style="{flujo}"/>
  <path d="M410 300 V370" stroke="{c_cool}" stroke-width="6" stroke-dasharray="10 14" style="{flujo}"/>

  <!-- ambiente -->
  <text x="30" y="352" font-size="12" fill="#6B727C">Ambiente</text>
  <text x="30" y="372" font-size="14" font-weight="600" fill="#15181C">{_fmt(lect.get('ambient'), '°C', 1)}</text>

  <!-- registro de datos -->
  <rect x="720" y="360" width="250" height="78" rx="10" fill="#23282F"/>
  <text x="845" y="386" font-size="12.5" font-weight="600" text-anchor="middle" fill="#F4F1EA">Registro de datos · 2 Hz</text>
  <text x="845" y="408" font-size="11.5" text-anchor="middle" fill="#B4BAC2">13 columnas por muestra</text>
  <text x="845" y="426" font-size="11.5" text-anchor="middle" fill="#E8904F">→ measures_v2.csv</text>
  <path d="M440 400 H720" stroke="#9AA0A8" stroke-dasharray="3 5"/>
  <circle cx="712" cy="400" r="4" fill="#2C8A8A" style="{pulso}"/>
</svg></div>""")


# --------------------------------------------------------------------------
# 2) Coche eléctrico
# --------------------------------------------------------------------------
def coche_html(lect: dict, est: dict, angulo_rueda: float = 0.0, d0: float = 0.0,
               alarma: bool = False, limite: float = 80.0) -> str:
    """Coche visto de lado, «en rayos X»: motor en el eje trasero, inversor, batería y
    circuito de refrigeración, coloreados con las temperaturas estimadas por la API."""
    rpm = float(lect.get("motor_speed", 0.0))
    kmh = max(0.0, rpm) * KMH_POR_RPM
    rev_rueda = min(3.0, kmh / 150 * 3.0)
    carretera = (f"--d0:{-(d0 % 140):.1f}px; animation: vcarretera {max(0.15, 2.4 - kmh / 150 * 2.2):.2f}s "
                 f"linear infinite;" if kmh > 1 else f"--d0:{-(d0 % 140):.1f}px; stroke-dashoffset:{-(d0 % 140):.1f};")
    c_pm, c_wind = temp_color(est.get("pm")), temp_color(est.get("stator_winding"))
    cool = lect.get("coolant")
    c_cool = temp_color(cool)
    pm = est.get("pm")
    brillo = 0.0 if pm is None else float(np.clip((pm - 30) / 90, 0, 0.75))
    flujo = "animation: vflujo 0.7s linear infinite;"

    def rueda(cx):
        radios = "".join(f"<line x1='0' y1='0' x2='0' y2='-24' stroke='#B4BAC2' stroke-width='4' "
                         f"transform='rotate({k * 72})'/>" for k in range(5))
        return (f"<g transform='translate({cx} 300)'><circle r='46' fill='#15181C'/>"
                f"<g class='vgira' style='{_giro(rev_rueda, angulo_rueda)}'><circle r='28' fill='#4A515B'/>{radios}"
                f"<circle r='7' fill='#B4BAC2'/></g></g>")

    return _una_linea(f"""
<div style="width:100%;max-width:1150px;margin:auto">{_estilos()}
<svg viewBox="0 0 960 420" xmlns="http://www.w3.org/2000/svg" role="img" style="width:100%;height:auto;{FONT}"
     aria-label="Coche eléctrico con las temperaturas del motor estimadas por el sensor virtual">
  <defs><radialGradient id="calor"><stop offset="0" stop-color="{c_pm}" stop-opacity="1"/><stop offset="1" stop-color="{c_pm}" stop-opacity="0"/></radialGradient></defs>
  <text x="20" y="52" font-size="12.5" fill="#6B727C">El coche no tiene sensores dentro del motor: las temperaturas son las del sensor virtual (API).</text>

  <!-- carretera -->
  <rect x="0" y="346" width="960" height="60" fill="#4A515B"/>
  <line x1="0" y1="376" x2="960" y2="376" stroke="#F4F1EA" stroke-width="5" stroke-dasharray="60 80" style="{carretera}"/>

  <!-- carrocería (vista en rayos X) -->
  <path d="M120 300 V256 Q124 236 160 230 L290 220 Q345 162 425 154 L575 154 Q640 160 700 214 L800 226
           Q838 232 842 262 V300 Z" fill="#E3DDD1" fill-opacity=".72" stroke="{'#C0392B' if alarma else '#15181C'}"
        stroke-width="{4 if alarma else 2}"/>
  <path d="M320 220 Q365 176 428 170 L478 170 L478 220 Z" fill="#BFD8E6" fill-opacity=".8"/>
  <path d="M492 170 L572 170 Q620 176 662 216 L492 220 Z" fill="#BFD8E6" fill-opacity=".8"/>

  <!-- radiador y refrigeración -->
  <rect x="132" y="246" width="20" height="44" rx="3" fill="{c_cool}" stroke="#15181C"/>
  <path d="M152 258 C 300 238, 520 238, 600 260" fill="none" stroke="{c_cool}" stroke-width="5" stroke-dasharray="12 12" style="{flujo}"/>
  <path d="M600 288 C 520 300, 300 300, 152 282" fill="none" stroke="{c_cool}" stroke-width="5" stroke-dasharray="12 12" style="{flujo}"/>

  <!-- batería e inversor -->
  <rect x="250" y="288" width="300" height="14" rx="3" fill="#6B727C"/>
  <text x="400" y="299" font-size="10.5" text-anchor="middle" fill="#F4F1EA">batería</text>
  <rect x="540" y="236" width="44" height="30" rx="4" fill="#23282F"/>
  <text x="562" y="255" font-size="10" text-anchor="middle" fill="#F4F1EA">inversor</text>

  <!-- motor en el eje trasero -->
  <circle cx="650" cy="276" r="70" fill="url(#calor)" opacity="{brillo:.2f}"/>
  <rect x="610" y="248" width="80" height="56" rx="10" fill="{c_wind}" stroke="#15181C" stroke-width="2"/>
  <rect x="628" y="262" width="44" height="28" rx="6" fill="{c_pm}" stroke="#15181C"/>
  {rueda(250)}{rueda(718)}

  <!-- etiquetas -->
  <line x1="650" y1="248" x2="650" y2="110" stroke="#9AA0A8" stroke-dasharray="3 4"/>
  <text x="660" y="74" font-size="12" fill="#6B727C">Motor (sensor virtual)</text>
  <text x="660" y="94" font-size="14" font-weight="600" fill="#15181C">imanes {_fmt(pm, '°C', 1)}</text>
  <text x="660" y="112" font-size="14" font-weight="600" fill="#15181C">devanado {_fmt(est.get('stator_winding'), '°C', 1)}</text>
  <line x1="142" y1="246" x2="142" y2="120" stroke="#9AA0A8" stroke-dasharray="3 4"/>
  <text x="152" y="106" font-size="12" fill="#6B727C">Refrigerante</text>
  <text x="152" y="126" font-size="14" font-weight="600" fill="#15181C">{_fmt(cool, '°C', 1)}</text>
  <text x="940" y="186" font-size="30" font-weight="700" text-anchor="end" fill="#15181C">{kmh:.0f} km/h</text>
  <text x="940" y="206" font-size="11" text-anchor="end" fill="#6B727C">conversión ilustrativa de {_fmt(rpm, 'rpm')}</text>
</svg></div>""")


# --------------------------------------------------------------------------
# 3) Cuadro de mandos
# --------------------------------------------------------------------------
def _arco(cx, cy, r, a_ini, a_fin):
    """Arco SVG entre dos ángulos (grados, 0 = arriba, sentido horario)."""
    def p(a):
        rad = math.radians(a - 90)
        return cx + r * math.cos(rad), cy + r * math.sin(rad)
    x1, y1 = p(a_ini)
    x2, y2 = p(a_fin)
    grande = 1 if abs(a_fin - a_ini) > 180 else 0
    barrido = 1 if a_fin > a_ini else 0
    return f"M{x1:.1f} {y1:.1f} A{r} {r} 0 {grande} {barrido} {x2:.1f} {y2:.1f}"


def _reloj(cx, cy, valor, vmin, vmax, titulo, unidad, marcas, color, cero=None):
    """Reloj analógico de 240° (de −120° a +120°)."""
    def ang(v):
        return -120 + 240 * (float(np.clip(v, vmin, vmax)) - vmin) / (vmax - vmin)
    a = ang(valor)
    base = ang(cero) if cero is not None else -120
    lo, hi = sorted([base, a])
    s = f"<path d='{_arco(cx, cy, 86, -120, 120)}' stroke='#3A4048' stroke-width='12' fill='none'/>"
    if hi - lo > 0.5:
        s += f"<path d='{_arco(cx, cy, 86, lo, hi)}' stroke='{color}' stroke-width='12' fill='none'/>"
    for m in marcas:
        am = math.radians(ang(m) - 90)
        s += (f"<text x='{cx + 64 * math.cos(am):.1f}' y='{cy + 64 * math.sin(am) + 4:.1f}' font-size='10.5' "
              f"text-anchor='middle' fill='#9AA0A8'>{m}</text>")
    s += (f"<line x1='{cx}' y1='{cy}' x2='{cx}' y2='{cy - 78}' stroke='#E8904F' stroke-width='4' stroke-linecap='round' "
          f"transform='rotate({a:.1f} {cx} {cy})'/><circle cx='{cx}' cy='{cy}' r='8' fill='#F4F1EA'/>"
          f"<text x='{cx}' y='{cy + 42}' font-size='24' font-weight='700' text-anchor='middle' fill='#F4F1EA'>{valor:.0f}</text>"
          f"<text x='{cx}' y='{cy + 60}' font-size='11' text-anchor='middle' fill='#9AA0A8'>{unidad}</text>"
          f"<text x='{cx}' y='{cy - 104}' font-size='12' text-anchor='middle' fill='#B4BAC2'>{titulo}</text>")
    return s


def cuadro_html(lect: dict, est: dict, alarma: bool = False, limite: float = 80.0) -> str:
    """Cuadro de mandos: velocidad, potencia (con regeneración), temperaturas y testigos."""
    kmh = max(0.0, float(lect.get("motor_speed", 0.0))) * KMH_POR_RPM
    p = potencia_kw(lect)
    regen = p < -0.5
    barras = ""
    for j, (k, nombre) in enumerate([("pm", "Imanes"), ("stator_winding", "Devanado"),
                                     ("stator_tooth", "Dientes"), ("stator_yoke", "Yugo")]):
        x = 560 + j * 92
        v = est.get(k)
        h = 0 if v is None else 150 * float(np.clip((v - 20) / 110, 0, 1))
        barras += (f"<rect x='{x}' y='60' width='34' height='150' rx='6' fill='#3A4048'/>"
                   f"<rect x='{x}' y='{210 - h:.1f}' width='34' height='{h:.1f}' rx='6' fill='{temp_color(v)}'/>"
                   f"<text x='{x + 17}' y='48' font-size='13' font-weight='600' text-anchor='middle' fill='#F4F1EA'>"
                   f"{'—' if v is None else format(v, '.0f') + '°'}</text>"
                   f"<text x='{x + 17}' y='232' font-size='11' text-anchor='middle' fill='#B4BAC2'>{nombre}</text>")
    y_lim = 210 - 150 * float(np.clip((limite - 20) / 110, 0, 1))
    barras += (f"<line x1='554' y1='{y_lim:.1f}' x2='600' y2='{y_lim:.1f}' stroke='#C0392B' stroke-width='3'/>"
               f"<text x='548' y='{y_lim + 4:.1f}' font-size='10' text-anchor='end' fill='#E8904F'>límite</text>")

    def testigo(x, texto, activo, color):
        return (f"<rect x='{x}' y='252' width='250' height='34' rx='17' fill='{color if activo else '#23282F'}' "
                f"stroke='{color}' stroke-width='1.5' style='{'animation: vpulso 1s ease-in-out infinite;' if activo and color == '#C0392B' else ''}'/>"
                f"<text x='{x + 125}' y='274' font-size='12.5' font-weight='600' text-anchor='middle' "
                f"fill='{'#FFFFFF' if activo else '#6B727C'}'>{texto}</text>")

    return _una_linea(f"""
<div style="width:100%;max-width:1150px;margin:auto">{_estilos()}
<svg viewBox="0 0 960 300" xmlns="http://www.w3.org/2000/svg" role="img" style="width:100%;height:auto;{FONT}"
     aria-label="Cuadro de mandos del coche">
  <rect x="0" y="0" width="960" height="300" rx="22" fill="#15181C"/>
  {_reloj(140, 150, kmh, 0, 160, 'VELOCIDAD', 'km/h (ilustrativa)', [0, 40, 80, 120, 160], '#5A9BD5')}
  {_reloj(370, 150, p, -60, 60, 'POTENCIA DEL MOTOR', 'kW · par × velocidad', [-60, -30, 0, 30, 60],
          '#4CAF7A' if p < 0 else '#E8904F', cero=0)}
  <text x="745" y="24" font-size="12" text-anchor="middle" fill="#B4BAC2">TEMPERATURAS DEL MOTOR (SENSOR VIRTUAL)</text>
  {barras}
  {testigo(40, '⚠ Motor caliente · potencia limitada', alarma, '#C0392B')}
  {testigo(310, '↺ Frenada regenerativa', regen, '#4CAF7A')}
  {testigo(580, '● Sensor virtual conectado', True, '#2C5F8A')}
</svg></div>""")


# --------------------------------------------------------------------------
# 4) Dos coches, mismo recorrido
# --------------------------------------------------------------------------
def _coche_mini(x, y, limitado, angulo, rev_s):
    """Coche pequeño de perfil (para los carriles de la comparación)."""
    color = "#C0392B" if limitado else "#2C5F8A"
    rueda = lambda cx: (f"<g transform='translate({cx} {y + 30})'><circle r='12' fill='#15181C'/>"
                        f"<g class='vgira' style='{_giro(rev_s, angulo)}'><line x1='0' y1='-8' x2='0' y2='8' "
                        f"stroke='#B4BAC2' stroke-width='3'/><line x1='-8' y1='0' x2='8' y2='0' stroke='#B4BAC2' "
                        f"stroke-width='3'/></g></g>")
    return (f"<g transform='translate({2 * x:.1f} 0) scale(-1 1)'><path d='M{x - 46} {y + 30} V{y + 16} Q{x - 44} {y + 8} {x - 30} {y + 6} L{x - 14} {y + 4} "
            f"Q{x - 2} {y - 10} {x + 14} {y - 10} L{x + 26} {y - 10} Q{x + 36} {y - 8} {x + 44} {y + 6} "
            f"Q{x + 52} {y + 10} {x + 52} {y + 22} V{y + 30} Z' fill='{color}' stroke='#15181C' stroke-width='1.5'/></g>"
            + rueda(x - 30) + rueda(x + 26))


def carrera_html(lect: dict, carriles: list[dict], minuto: float, total: float, angulo: float = 0.0) -> str:
    """Dos coches recorren la MISMA sesión real. Cada uno limita la potencia cuando la temperatura que estima
    su sensor virtual supera límite − margen. Se cuentan los minutos con potencia limitada y cuántos de
    ellos eran innecesarios (la temperatura real estaba por debajo del límite)."""
    vel = float(lect.get("motor_speed", 0.0))
    rev_s = min(2.0, max(0.0, vel) / 6000 * 2.0)
    frac = 0 if total <= 0 else min(1.0, minuto / total)
    x_car = 150 + frac * 560
    s = (f"<text x='20' y='48' font-size='12.5' fill='#6B727C'>Minuto {minuto:.0f} de {total:.0f} · "
         f"{_fmt(vel, 'rpm')} · {round(potencia_kw(lect)) + 0.0:.0f} kW pedidos por el conductor</text>")
    for k, c in enumerate(carriles):
        y0 = 78 + k * 150
        lim = c["limitado"]
        s += (f"<rect x='10' y='{y0}' width='940' height='134' rx='14' fill='{'#FBEBEB' if lim else '#F4F1EA'}'/>"
              f"<text x='28' y='{y0 + 26}' font-size='14' font-weight='700' fill='#15181C'>{c['titulo']}</text>"
              f"<text x='28' y='{y0 + 46}' font-size='12' fill='#6B727C'>{c['modelo']} · margen {c['margen']:.1f} K "
              f"→ limita a partir de {c['umbral']:.1f} °C estimados</text>"
              # carretera y coche
              f"<line x1='100' y1='{y0 + 112}' x2='760' y2='{y0 + 112}' stroke='#4A515B' stroke-width='6'/>"
              f"<line x1='100' y1='{y0 + 112}' x2='{x_car:.0f}' y2='{y0 + 112}' stroke='#C56A2D' stroke-width='6'/>"
              + _coche_mini(x_car, y0 + 70, lim, angulo, rev_s) +
              # testigo
              f"<rect x='790' y='{y0 + 16}' width='146' height='30' rx='15' fill='{'#C0392B' if lim else '#E3DDD1'}' "
              f"style='{'animation: vpulso 1s ease-in-out infinite;' if lim else ''}'/>"
              f"<text x='863' y='{y0 + 36}' font-size='12' font-weight='600' text-anchor='middle' "
              f"fill='{'#FFFFFF' if lim else '#6B727C'}'>{'⚠ potencia limitada' if lim else 'plena potencia'}</text>"
              f"<text x='790' y='{y0 + 72}' font-size='12' fill='#6B727C'>estimado ahora</text>"
              f"<text x='936' y='{y0 + 72}' font-size='14' font-weight='600' text-anchor='end' "
              f"fill='{temp_color(c['est'])}'>{_fmt(c['est'], '°C', 1)}</text>"
              f"<text x='790' y='{y0 + 94}' font-size='12' fill='#6B727C'>min limitado</text>"
              f"<text x='936' y='{y0 + 94}' font-size='14' font-weight='600' text-anchor='end' fill='#15181C'>"
              f"{c['min_lim']:.0f}</text>"
              f"<text x='790' y='{y0 + 116}' font-size='12' fill='#6B727C'>…sin necesidad</text>"
              f"<text x='936' y='{y0 + 116}' font-size='14' font-weight='700' text-anchor='end' fill='#C0392B'>"
              f"{c['min_innec']:.0f}</text>")
    return _una_linea(f"""<div style="width:100%;max-width:1150px;margin:auto">{_estilos()}
<svg viewBox="0 0 960 390" xmlns="http://www.w3.org/2000/svg" role="img" style="width:100%;height:auto;{FONT}"
     aria-label="Dos coches con distinto sensor virtual recorriendo la misma sesión">{s}</svg></div>""")


# --------------------------------------------------------------------------
# 5) Portada: qué mide el coche y qué estima el sensor virtual
# --------------------------------------------------------------------------
def portada_html(rmse: dict | None = None) -> str:
    """Esquema estático del problema y de la solución. rmse: error típico por zona (K) del modelo final."""
    rmse = rmse or {}
    senales = [("Corrientes", "inversor"), ("Tensiones", "inversor"),
               ("Velocidad", "encoder"), ("Par", "control"), ("Refrigerante", "sensor"), ("Ambiente", "sensor")]
    s = ""
    for k, (nombre, origen) in enumerate(senales):
        y = 92 + k * 42
        s += (f"<rect x='20' y='{y - 17}' width='190' height='32' rx='16' fill='#E2EFEF' stroke='#2C8A8A'/>"
              f"<circle cx='38' cy='{y - 1}' r='5' fill='#2C8A8A'/>"
              f"<text x='52' y='{y + 3}' font-size='12.5' fill='#15181C'>{nombre}</text>"
              f"<text x='202' y='{y + 3}' font-size='10.5' text-anchor='end' fill='#6B727C'>{origen}</text>"
              f"<path d='M210 {y - 1} C 240 {y - 1}, 245 228, 268 228' fill='none' stroke='#2C8A8A' "
              f"stroke-opacity='.45'/>")
    zonas = [("Imanes (rotor)", "pm", 60), ("Devanado", "stator_winding", 0), ("Dientes", "stator_tooth", 0),
             ("Yugo", "stator_yoke", 0)]
    # motor en corte, con interrogantes
    dientes = "".join(f"<rect x='-7' y='-92' width='14' height='30' fill='#D3CEC4' transform='rotate({k * 30})'/>"
                      for k in range(12))
    imanes = "".join(f"<rect x='-11' y='-46' width='22' height='9' rx='2' fill='#C9C3B8' transform='rotate({k * 45})'/>"
                     for k in range(8))
    motor = (f"<g transform='translate(355 228)'><circle r='118' fill='#E3DDD1' stroke='#15181C' stroke-width='2'/>"
             f"<circle r='96' fill='#ECE7DD'/>{dientes}<circle r='58' fill='#B4BAC2' stroke='#15181C'/>{imanes}"
             f"<circle r='10' fill='#15181C'/>"
             f"<text y='-100' font-size='22' font-weight='700' text-anchor='middle' fill='#C56A2D'>?</text>"
             f"<text x='-78' y='8' font-size='22' font-weight='700' text-anchor='middle' fill='#C56A2D'>?</text>"
             f"<text x='0' y='-18' font-size='22' font-weight='700' text-anchor='middle' fill='#C56A2D'>?</text>"
             f"<text x='78' y='8' font-size='22' font-weight='700' text-anchor='middle' fill='#C56A2D'>?</text></g>"
             f"<text x='355' y='372' font-size='12' text-anchor='middle' fill='#6B727C'>dentro del motor no hay sensores</text>")
    pasos = ""
    for k, (titulo, sub) in enumerate([("Memoria térmica", "EWMA de 11 a 79 min"),
                                       ("Red neuronal", "ensemble de 5 MLP"),
                                       ("4 temperaturas", "cada 0,5 s")]):
        x = 520 + k * 0
        y = 96 + k * 74
        pasos += (f"<rect x='{x}' y='{y}' width='170' height='54' rx='10' fill='#23282F'/>"
                  f"<text x='{x + 85}' y='{y + 23}' font-size='13' font-weight='600' text-anchor='middle' "
                  f"fill='#F4F1EA'>{titulo}</text><text x='{x + 85}' y='{y + 41}' font-size='11' "
                  f"text-anchor='middle' fill='#B4BAC2'>{sub}</text>")
        if k < 2:
            pasos += f"<path d='M{x + 85} {y + 54} V{y + 72}' stroke='#9AA0A8' stroke-width='2'/>"
    salidas = ""
    for k, (nombre, t, _) in enumerate(zonas):
        y = 104 + k * 50
        err = rmse.get(t)
        salidas += (f"<rect x='740' y='{y}' width='200' height='38' rx='8' fill='#F8E9DE' stroke='#C56A2D'/>"
                    f"<text x='754' y='{y + 24}' font-size='13' font-weight='600' fill='#15181C'>{nombre}</text>"
                    f"<text x='928' y='{y + 24}' font-size='11.5' text-anchor='end' fill='#6B727C'>"
                    f"{'± ' + format(err, '.1f') + ' K' if err is not None else ''}</text>")
    return _una_linea(f"""<div style="width:100%;max-width:1150px;margin:auto">{_estilos()}
<svg viewBox="0 0 960 390" xmlns="http://www.w3.org/2000/svg" role="img" style="width:100%;height:auto;{FONT}"
     aria-label="Qué mide el coche, qué no mide y cómo lo estima el sensor virtual">
  <text x="20" y="40" font-size="12" letter-spacing="1" fill="#2C8A8A">LO QUE EL COCHE YA MIDE</text>
  <text x="355" y="40" font-size="12" letter-spacing="1" text-anchor="middle" fill="#C56A2D">LO QUE NO SE PUEDE MEDIR</text>
  <text x="605" y="40" font-size="12" letter-spacing="1" text-anchor="middle" fill="#15181C">SENSOR VIRTUAL (API)</text>
  <text x="840" y="40" font-size="12" letter-spacing="1" text-anchor="middle" fill="#C56A2D">LO QUE ESTIMA</text>
  <text x="840" y="58" font-size="10.5" text-anchor="middle" fill="#6B727C">error típico en sesiones no vistas</text>
  {s}{motor}
  <path d="M475 228 H515" stroke="#15181C" stroke-width="2.5"/><path d="M509 222 L517 228 L509 234" fill="none" stroke="#15181C" stroke-width="2.5"/>
  <text x="497" y="248" font-size="10.5" text-anchor="middle" fill="#6B727C">8 señales</text>
  {pasos}
  <path d="M690 268 C 715 268, 712 190, 738 190" fill="none" stroke="#C56A2D" stroke-width="2"/>
  {salidas}
  <rect x="740" y="312" width="200" height="42" rx="10" fill="#C0392B"/>
  <text x="840" y="331" font-size="13" font-weight="600" text-anchor="middle" fill="#FFFFFF">Decisión</text>
  <text x="840" y="347" font-size="11" text-anchor="middle" fill="#FBEBEB">alarma y limitación de potencia</text>
  <path d="M840 300 V312" stroke="#C0392B" stroke-width="2"/>
</svg></div>""")
