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
├── data/                          ← ver data/LEEME.md (qué hay en cada fichero)
│   ├── LEEME.md                   ← explicación de la carpeta de datos
│   ├── measures_v2.csv            ← dataset original (no está en GitHub: descargar de Kaggle, ver abajo)
│   ├── processed/                 ← lo genera el notebook o preparar_datos.py (parquet para que la app cargue rápido)
│   └── ejemplos/                  ← viajes sintéticos de ejemplo para subir en «Sensor en vivo»
├── motortemp/                     ← código común (lo usan notebook, Streamlit y BentoML)
│   ├── config.py                  ← variables, ventanas, partición, objetivos y benchmark
│   ├── features.py                ← limpieza, variables derivadas, EWMA (lote y streaming), métricas
│   └── models.py                  ← catálogo de modelos, ensemble, tamaño del modelo
├── notebooks/
│   ├── 01_documentacion_y_modelado.ipynb   ← documentación técnica (ejecutado, con resultados)
│   └── 01_documentacion_y_modelado.html    ← el mismo notebook en HTML, para leerlo en el navegador sin Jupyter
├── artifacts/                     ← modelo final, resultados y predicciones (los genera el notebook)
│                                     y la tabla de tensiones/corrientes de los viajes sintéticos (la crea la app)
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

* **Dataset:** *Electric Motor Temperature*, registrado por el departamento LEA de la Universidad de Paderborn en un banco de pruebas, publicado en Kaggle:
  <https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature>
* **Referencia:** W. Kirchgässner, O. Wallscheid y J. Böcker, *Thermal neural networks: Lumped-parameter thermal modeling with state-space machine learning*, Engineering Applications of Artificial Intelligence 117 (2023) 105537. De ahí salen los resultados publicados con los que nos comparamos.
* 1,33 M filas a 2 Hz, 69 sesiones, 185 h. Detalle de variables en el notebook (apartado 1.1).
* **Qué hay en la carpeta `data/`** (dataset, viajes de ejemplo y datos procesados): ver [`data/LEEME.md`](data/LEEME.md).

### Por qué el dataset no está en el repositorio y cómo obtenerlo

El fichero original, `measures_v2.csv`, **no se sube al repositorio de GitHub** (está excluido en `.gitignore`). Pesa unos **300 MB**: GitHub no admite ficheros de más de 100 MB y, además, no tiene sentido guardar en el control de versiones un fichero tan grande que no cambia y que ya está publicado. Por lo mismo tampoco se sube `data/processed/`, que se genera a partir de él.

Si la carpeta que tienes no trae `data/measures_v2.csv`, hay que descargarlo **antes de ejecutar nada**:

1. Entrar en la página del dataset en Kaggle: <https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature> (*Electric Motor Temperature*, Universidad de Paderborn). Hace falta iniciar sesión en Kaggle para descargar.
2. Pulsar **Download**. Se descarga un `.zip`; descomprimirlo.
3. Copiar el fichero **`measures_v2.csv`** dentro de la carpeta **`data/`** del proyecto, sin cambiarle el nombre. Debe quedar así:

```
proyecto_motor/
└── data/
    ├── LEEME.md
    ├── ejemplos/
    └── measures_v2.csv   ← aquí
```

El `.zip` de Kaggle puede traer otros ficheros (por ejemplo, una versión antigua del dataset): solo hace falta `measures_v2.csv`.

## Leer la documentación sin instalar nada

El notebook (`notebooks/01_documentacion_y_modelado.ipynb`) se entrega **ya ejecutado**, con todos sus resultados y gráficos. Además, en la misma carpeta está **`notebooks/01_documentacion_y_modelado.html`**: es una copia exacta del notebook exportada a HTML, que se abre con doble clic en cualquier navegador **sin necesidad de Python ni Jupyter**. Sirve para leer toda la documentación técnica de inmediato, sin montar el entorno. Su contenido es el mismo que el del `.ipynb`; si se modifica el notebook, hay que volver a generarlo (ver la opción B del paso 1).

## Cómo ejecutar el proyecto (paso a paso)

Todos los comandos se escriben en una **terminal** (en Windows: *PowerShell* o *Símbolo del sistema*) y **desde la carpeta raíz del proyecto** (`proyecto_motor/`, la que contiene este README), salvo que se indique otra cosa.

Resumen de lo que hay que ejecutar:

| Paso | Qué se ejecuta | Tipo de fichero | ¿Cuándo? |
|---|---|---|---|
| 0 | `requirements.txt` con `pip install` | Lista de librerías | Una sola vez |
| 1 | `preparar_datos.py` y `guardar_modelo_bentoml.py` **(opción rápida)** o el notebook `notebooks/01_documentacion_y_modelado.ipynb` **(opción completa)** | Scripts de Python / notebook de Jupyter | Una sola vez |
| 2 | `service.py` con `bentoml serve` | Servicio BentoML (API) | Cada vez que se use la app · terminal 1 |
| 3 | `app/app.py` con `streamlit run` | Aplicación Streamlit | Cada vez que se use la app · terminal 2 |

### Paso 0 · Instalar las librerías (una sola vez)

Hace falta **Python 3.13** (probado con scikit-learn 1.9.1, Streamlit 1.68 y BentoML 1.4.40). Se crea un entorno virtual para no mezclar estas librerías con las del ordenador:

```bash
python -m venv .venv
```

Activar el entorno (en la terminal aparecerá `(.venv)` al principio de la línea):

```bash
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Windows (Símbolo del sistema):
.venv\Scripts\activate.bat
# macOS / Linux:
source .venv/bin/activate
```

Instalar todo lo necesario:

```bash
pip install -r requirements.txt
```

> **Importante:** la versión de scikit-learn está fijada (`1.9.1`) porque el modelo guardado depende de ella. No hay que actualizarla.

### Paso 1 · Preparar los datos y el modelo (una sola vez)

Hay dos opciones. **Basta con una de las dos:** las dos dejan el proyecto exactamente igual de listo para los pasos 2 y 3.

**¿Por qué hay dos?** La app y la API necesitan tres cosas: los datos procesados (`data/processed/`), el modelo entrenado con sus resultados (`artifacts/`) y el modelo registrado en BentoML. El notebook es el que lo genera todo, porque es donde se hace y se documenta el trabajo completo (limpieza, entrenamiento de todos los modelos, evaluación…), pero tarda unos 15 minutos. Como el modelo y los resultados ya van entrenados y guardados en `artifacts/`, los dos scripts de la opción A son un **atajo**: hacen solo lo que falta (preparar los datos y registrar el modelo) sin repetir el entrenamiento.

| | Opción A · dos scripts | Opción B · notebook |
|---|---|---|
| Para qué sirve | Usar la app y la API cuanto antes | Comprobar que todo el proyecto se reproduce desde cero |
| `data/processed/` | La crea `preparar_datos.py` | La crea el notebook |
| `artifacts/` (modelo y resultados) | Usa la que ya va en la entrega | La vuelve a generar entrenando todos los modelos |
| Registro del modelo en BentoML | `guardar_modelo_bentoml.py` | La última celda del notebook (llama a ese mismo script) |
| Tiempo | Un par de minutos | ~15 minutos |

Si se usa la opción B, alguna cifra puede variar en los últimos decimales respecto a la entrega: las redes neuronales no dan exactamente el mismo resultado en ordenadores distintos, aunque las semillas sean fijas. Las conclusiones no cambian.

**Opción A · rápida (recomendada, unos minutos).** La entrega ya incluye el notebook ejecutado y el modelo final entrenado en `artifacts/`, así que no hace falta reentrenar nada. Solo hay que ejecutar dos scripts:

```bash
python preparar_datos.py
python guardar_modelo_bentoml.py
```

* `preparar_datos.py` lee `data/measures_v2.csv` y crea la carpeta `data/processed/` con los datos que usa la app (puede tardar un par de minutos).
* `guardar_modelo_bentoml.py` registra el modelo de `artifacts/mejor_modelo.joblib` en el almacén local de BentoML, que es de donde lo carga la API. Al terminar muestra `Modelo registrado en BentoML: sensor_virtual_motor:...`.

**Opción B · completa (~15 min en un portátil de 2 núcleos).** Reejecuta el notebook entero: limpia los datos, entrena y compara todos los modelos, guarda los resultados y el modelo final, y lo registra en BentoML (hace lo mismo que la opción A y además reentrena). Desde la carpeta `notebooks/`:

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 01_documentacion_y_modelado.ipynb
cd ..
```

También se puede abrir `notebooks/01_documentacion_y_modelado.ipynb` con Jupyter o VS Code (eligiendo el Python del entorno `.venv`) y pulsar *Ejecutar todo*.

Si se reejecuta o se cambia el notebook, conviene regenerar también su copia en HTML para que coincidan (desde la carpeta raíz):

```bash
jupyter nbconvert --to html notebooks/01_documentacion_y_modelado.ipynb
```

### Paso 2 · Arrancar la API del modelo (terminal 1)

```bash
bentoml serve service:SensorVirtual --port 3000
```

* Ejecuta el servicio definido en `service.py`. Cuando aparece un mensaje de que el servidor está escuchando en `http://localhost:3000`, ya está lista.
* En <http://localhost:3000> se puede ver la documentación interactiva de la API (Swagger).
* **Hay que dejar esta terminal abierta** mientras se use la app. Para pararla: `Ctrl + C`.

### Paso 3 · Arrancar la aplicación Streamlit (terminal 2)

Abrir **otra terminal**, ir a la carpeta raíz del proyecto y **volver a activar el entorno virtual** (cada terminal nueva empieza sin él, ver paso 0). Después:

```bash
streamlit run app/app.py
```

* Se abre sola en el navegador, en <http://localhost:8501>.
* Hay que lanzarlo desde la carpeta raíz para que cargue también el tema visual (`.streamlit/config.toml`).
* Si la API del paso 2 no está arrancada, todas las páginas funcionan salvo *Sensor en vivo*, que es la única que la usa.
* Para pararla: `Ctrl + C` en esa terminal.

**La próxima vez** solo hacen falta los pasos 2 y 3 (con el entorno activado en cada terminal).

### Problemas frecuentes

| Síntoma | Causa | Solución |
|---|---|---|
| `bentoml`, `streamlit` o `jupyter` «no se reconoce como comando» | El entorno virtual no está activado en esa terminal | Activarlo (paso 0) en **cada** terminal |
| PowerShell no deja activar el entorno («la ejecución de scripts está deshabilitada») | Política de seguridad de Windows | Ejecutar una vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, o usar el *Símbolo del sistema* con `activate.bat` |
| `bentoml serve` dice que no encuentra el modelo `sensor_virtual_motor` | No se ha registrado el modelo | Ejecutar `python guardar_modelo_bentoml.py` (paso 1) |
| Error al cargar el modelo o aviso de versiones de scikit-learn | Versión de scikit-learn distinta de 1.9.1 | `pip install scikit-learn==1.9.1`, o reentrenar con la opción B |
| `No se encuentra data/measures_v2.csv` | Falta el dataset | Descargarlo de Kaggle (ver *Datos*) y copiarlo en `data/` |
| *Sensor en vivo* dice que la API no responde | La API del paso 2 no está arrancada o se cerró su terminal | Arrancarla (paso 2) y recargar la página |
| `bentoml serve` dice que el puerto 3000 está ocupado | Otro programa usa ese puerto | Usar `--port 3001` y escribir `http://localhost:3001` en la barra lateral de *Sensor en vivo* («Dirección de la API del modelo») |
| La primera vez una página tarda en abrir | La app carga y guarda en caché los datos | Esperar unos segundos; las siguientes veces es inmediato |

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
