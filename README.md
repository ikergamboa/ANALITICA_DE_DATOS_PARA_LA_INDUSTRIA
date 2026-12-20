# Sensor virtual de temperatura para un motor PMSM

**Proyecto final · Analítica de Datos para la Industria · Curso 2026/2027**
Grupo: Iñigo Zubiaguirre · Ander Ormazabal · Iker Gamboa

Aplicación de analítica industrial que estima en tiempo real la temperatura interna de un motor de coche eléctrico (imanes del rotor y tres zonas del estátor) a partir de las 8 señales que su control ya mide. Integra:

1. **Notebook de documentación** (`notebooks/01_documentacion_y_modelado.ipynb`): preparación de datos, análisis exploratorio, ingeniería de características, modelos, optimización, evaluación, toma de decisiones y despliegue.
2. **Aplicación Streamlit** (`app/`): 7 páginas interactivas para explorar los datos, entrenar y comparar modelos, evaluar resultados, decidir umbrales de alarma y consultar el modelo desplegado.
3. **Servicio BentoML** (`service.py`): API local con el modelo final, en modo lote y en modo tiempo real con memoria por sesión.

---

## Estructura

```
proyecto_motor/
├── README.md                      ← este fichero
├── requirements.txt               ← dependencias
├── data/
│   ├── measures_v2.csv            ← dataset original (descargar de Kaggle, ver abajo)
│   ├── processed/                 ← lo genera el notebook (parquet para que la app cargue rápido)
│   └── ejemplos/                  ← viajes sintéticos de ejemplo para subir en «Sensor en vivo»
├── motortemp/                     ← código común (lo usan notebook, Streamlit y BentoML)
│   ├── config.py                  ← variables, ventanas, partición, objetivos y benchmark
│   ├── features.py                ← limpieza, variables derivadas, EWMA (lote y streaming), métricas
│   └── models.py                  ← catálogo de modelos, ensemble, tamaño del modelo
├── notebooks/
│   └── 01_documentacion_y_modelado.ipynb   ← documentación técnica (ejecutado, con resultados)
├── artifacts/                     ← modelo final, resultados y predicciones (los genera el notebook)
├── preparar_datos.py              ← genera data/processed/ sin reejecutar el notebook
├── service.py                     ← servicio BentoML
├── guardar_modelo_bentoml.py      ← registra el modelo en el almacén de BentoML
├── bentofile.yaml                 ← para empaquetar el servicio con `bentoml build` (opcional)
├── .streamlit/config.toml         ← tema visual de la app
└── app/
    ├── app.py                     ← punto de entrada de Streamlit (navegación)
    ├── utils.py                   ← carga de datos con caché, estilo y cliente de la API
    ├── guia.py                    ← guías de cada página y explicaciones de los gráficos
    ├── selectores.py              ← selectores y desplegables «¿Qué significa cada opción?»
    ├── visuales.py                ← dibujos animados: coche, cuadro de mandos, carrera de dos coches
    ├── sinteticos.py              ← viajes sintéticos y modelo térmico físico simple (para comparar)
    └── paginas/                   ← una página por fichero
```

## Datos

* **Dataset:** *Electric Motor Temperature* (Universidad de Paderborn), en Kaggle:
  <https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature>
* Descargar `measures_v2.csv` y copiarlo en `data/measures_v2.csv`.
* 1,33 M filas a 2 Hz, 69 sesiones, 185 h. Detalle de variables en el notebook (apartado 1.1).

## Instalación

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Probado con Python 3.13, scikit-learn 1.9.1, Streamlit 1.68 y BentoML 1.4.40. **La versión de scikit-learn debe coincidir** con la que generó el modelo guardado; si se cambia, basta con volver a ejecutar el notebook.

## Ejecución (en este orden)

**1. Notebook** (solo la primera vez, ~15 min en un portátil de 2 núcleos). Genera los datos procesados, los resultados, el modelo final y lo registra en BentoML:

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_documentacion_y_modelado.ipynb
# o abrirlo con Jupyter / VS Code y ejecutar todas las celdas
cd ..
```

> **Atajo sin reentrenar.** El zip ya incluye el notebook ejecutado y la carpeta `artifacts/` (modelo y resultados). Para arrancar la app sin ejecutar el notebook basta con:
> ```bash
> python preparar_datos.py          # crea data/processed/ (unos segundos)
> python guardar_modelo_bentoml.py  # registra el modelo en el almacén local de BentoML
> ```

**2. API de BentoML** (terminal 1, desde la carpeta raíz):

```bash
bentoml serve service:SensorVirtual --port 3000
```

Documentación interactiva (Swagger) en <http://localhost:3000>.

**3. Aplicación Streamlit** (terminal 2, desde la carpeta raíz):

```bash
streamlit run app/app.py
```

## Resultados principales

Evaluación en 3 sesiones de test (60, 62 y 74) que no se usaron para ninguna decisión. Detalle completo en el notebook.

| | MSE medio (K²) | Error típico (K) | Error máx. (K) | Parámetros |
|---|---|---|---|---|
| **Modelo final: ensemble de 5 redes neuronales** | **2,76** | **1,66** | 13,0 | 18 820 |
| Red neuronal sola (sin optimizar) | 3,76 | 1,94 | 14,7 | 2 708 |
| Regresión lineal con EWMA (nuestra) | 6,04 | 2,46 | 16,4 | 264 |
| *Publicado: red neuronal térmica (TNN)* | *2,87* | – | *6,0* | *1 525* |
| *Publicado: regresión lineal con EWMA* | *4,47* | – | *9,9* | *328* |

* Objetivo mínimo (MSE < 4,5 K²) y meta (≈ 3 K²) **cumplidos**. Error máximo < 10 K **no cumplido** por poco (13 K), solo en los primeros minutos de una sesión que empieza en caliente y en un cambio brusco del refrigerante (< 0,2 % del tiempo).
* Alarma de sobretemperatura (imanes ≥ 80 °C): con un margen de 2,5 K se detecta el 99,5 % de los excesos con un 1,3 % del tiempo en falsa alarma.

## Páginas de la aplicación

| Página | Contenido |
|---|---|
| Inicio | Problema, flujo del sistema, objetivos y estado de la API |
| Exploración de datos | Sesiones en el tiempo, distribuciones (por grupo), correlaciones (Pearson/Spearman), mapa velocidad–par, atípicos y estadística |
| Ingeniería de características | Efecto de la ventana EWMA, ventana óptima por temperatura, información mutua, importancia por permutación, PCA interactivo |
| Entrenar y comparar | Selección de modelos, variables, ventanas, hiperparámetros y sesiones de test; métricas, comparación con el benchmark, gráficos de predicción y error, historial de experimentos |
| Evaluación y benchmark | Resultados del notebook, comparativa con la literatura, demostración de la fuga de datos, predicción frente a medida |
| Decisiones: alarma térmica | Límite y margen de seguridad, matriz de confusión, ROC, margen necesario por modelo, dos coches con distinto modelo en el mismo viaje y mapa de operación segura |
| Sensor en vivo (BentoML) | Simulador de punto de operación; subida de CSV con un viaje real, viajes sintéticos (con o sin temperaturas) o un fichero propio; reproducción de una sesión en tiempo real contra la API; documentación de la API |

## API (BentoML)

| Endpoint | Descripción |
|---|---|
| `POST /info` | Metadatos del modelo desplegado |
| `POST /predict_profile` | Sesión completa (muestras a 2 Hz) → 4 temperaturas por muestra |
| `POST /predict_step` | Una muestra, con memoria térmica por sesión en el servidor (tiempo real) |
| `POST /predict_chunk` | Un bloque de muestras con memoria (p. ej. el último minuto) |
| `POST /reset_session` | Borra la memoria de una sesión |

Ejemplo:

```bash
curl -X POST http://localhost:3000/predict_step -H "Content-Type: application/json" \
  -d '{"session_id":"coche-1","muestra":{"u_d":-50,"u_q":100,"i_d":-120,"i_q":150,"motor_speed":4000,"torque":120,"coolant":40,"ambient":22}}'
```

## Recursos no vistos en los laboratorios

El proyecto se apoya sobre todo en los laboratorios 1–10 (pandas, seaborn, PCA, statsmodels, Random Forest, LightGBM, MLP, `HalvingRandomSearchCV`, matrices de confusión, umbrales de decisión, Streamlit con Plotly). Además usa:

* **BentoML**: despliegue del modelo como API (lo pide el enunciado; no aparece en los laboratorios).
* **`GroupKFold`**: validación cruzada por sesiones (en clase se usó `StratifiedKFold`).
* **`permutation_importance`** y **`mutual_info_regression`**: relevancia de variables independiente del modelo.
* **Medias móviles exponenciales recursivas** con un estado en streaming (`EWMAState`) para el modo tiempo real.
* **`st.navigation`** de Streamlit para la aplicación multipágina.
* **Viajes sintéticos** (`app/sinteticos.py`): conducción inventada por escenarios, con tensiones y corrientes tomadas de los datos reales, y temperaturas opcionales calculadas con un **modelo térmico físico sencillo** (enfriamiento de Newton con fuentes de calor, ajustado por mínimos cuadrados) creado para comparar con la API en viajes que no están en el dataset.

## Ordenadores modestos

* Los datos se leen como `float32` y, tras calcular las medias móviles, se usa una de cada 4 filas (0,5 Hz).
* La app trabaja con los parquet que genera el notebook y cachea todo (`st.cache_data`).
* En *Entrenar y comparar*, el deslizador «Usar 1 de cada N filas» controla el tiempo de entrenamiento.
