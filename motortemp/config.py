"""Configuración común del proyecto.

Todas las piezas (notebook, app de Streamlit y servicio de BentoML) importan
estas constantes, así que las decisiones sobre variables, ventanas y
partición de los datos están en un único sitio.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Rutas
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "measures_v2.csv"            # fichero original de Kaggle
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_PARQUET = PROCESSED_DIR / "features.parquet"  # salida del notebook
ARTIFACTS_DIR = ROOT / "artifacts"                # modelos y resultados guardados
RESULTS_JSON = ARTIFACTS_DIR / "resultados_modelos.json"
BEST_MODEL_PATH = ARTIFACTS_DIR / "mejor_modelo.joblib"

# --------------------------------------------------------------------------
# Variables
# --------------------------------------------------------------------------
# Entradas: magnitudes que el control del motor ya conoce en un vehículo.
INPUTS = ["u_d", "u_q", "i_d", "i_q", "motor_speed", "torque", "coolant", "ambient"]

# Salidas: las cuatro temperaturas internas que queremos estimar.
TARGETS = ["pm", "stator_yoke", "stator_tooth", "stator_winding"]

SESSION = "profile_id"

# Nombres legibles para la interfaz
LABELS = {
    "u_d": "Tensión eje d (V)",
    "u_q": "Tensión eje q (V)",
    "i_d": "Corriente eje d (A)",
    "i_q": "Corriente eje q (A)",
    "motor_speed": "Velocidad (rpm)",
    "torque": "Par (N·m)",
    "coolant": "Refrigerante (°C)",
    "ambient": "Ambiente (°C)",
    "pm": "Imanes del rotor (°C)",
    "stator_yoke": "Yugo del estátor (°C)",
    "stator_tooth": "Dientes del estátor (°C)",
    "stator_winding": "Devanado del estátor (°C)",
    "i_s": "Módulo de corriente (A)",
    "u_s": "Módulo de tensión (V)",
    "S_el": "Potencia aparente (VA)",
    "P_el": "Potencia activa aprox. (W)",
    "S_x_w": "Potencia aparente × velocidad",
}

# --------------------------------------------------------------------------
# Ingeniería de características
# --------------------------------------------------------------------------
# Frecuencia de muestreo original: 2 Hz (una fila cada 0,5 s).
SAMPLE_RATE_HZ = 2

# Ventanas de las medias móviles exponenciales (EWMA), en muestras.
# A 2 Hz equivalen a ~11, ~28, ~53 y ~79 minutos. Son los valores que usan
# Kirchgässner et al. para el modelo lineal de referencia del dataset.
EWMA_SPANS = [1320, 3360, 6360, 9480]

# Tras calcular las EWMA a 2 Hz nos quedamos con una de cada N filas.
# Las temperaturas cambian en minutos, así que perder resolución de 0,5 s no
# afecta al modelado y reduce memoria y tiempo de cálculo (equipos modestos).
DOWNSAMPLE = 4  # -> 0,5 Hz, una fila cada 2 s

# --------------------------------------------------------------------------
# Partición de los datos (por sesiones, nunca por filas)
# --------------------------------------------------------------------------
# Sesiones reservadas como conjunto de test final. Se eligen en el notebook
# (apartado de partición) para cubrir rangos de temperatura variados; si se
# cambian aquí, todo el proyecto usa la nueva partición.
TEST_PROFILES = [60, 62, 74]

RANDOM_STATE = 42

# --------------------------------------------------------------------------
# Referencias de la literatura (Kirchgässner, Wallscheid y Böcker, 2023)
# MSE medio de las 4 temperaturas (K²) en sesiones no vistas.
# --------------------------------------------------------------------------
BENCHMARK = {
    "TNN (mejor publicado)": {"mse": 2.87, "max_err": 6.02, "params": 1525},
    "TNN reducida": {"mse": 3.18, "max_err": 5.84, "params": 64},
    "LPTN (modelo físico)": {"mse": 3.64, "max_err": 7.37, "params": 34},
    "CNN": {"mse": 4.43, "max_err": 15.54, "params": 4916},
    "OLS + EWMA": {"mse": 4.47, "max_err": 9.85, "params": 328},
    "MLP": {"mse": 5.58, "max_err": 14.29, "params": 1444},
}
OBJETIVO_MINIMO_MSE = 4.5   # mejorar la regresión lineal con EWMA
OBJETIVO_META_MSE = 3.0     # acercarse a la TNN
OBJETIVO_MAX_ERR = 10.0     # error máximo absoluto (K)
