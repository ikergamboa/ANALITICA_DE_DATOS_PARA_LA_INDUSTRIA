# Carpeta `data/`

Aquí están los datos que usa el proyecto. Para la estructura general y cómo ejecutarlo, ver el `README.md` de la carpeta raíz.

```
data/
├── measures_v2.csv     ← dataset original (≈ 300 MB)
├── ejemplos/           ← tres viajes sintéticos listos para subir en la app
└── processed/          ← datos ya preparados para que la app cargue rápido (se generan)
```

## `measures_v2.csv`: el dataset original

* **Origen:** *Electric Motor Temperature*, registrado por el departamento LEA de la Universidad de Paderborn en un banco de pruebas y publicado en Kaggle: <https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature>
* **No está en el repositorio de GitHub** (pesa ≈ 300 MB, más que el límite de 100 MB por fichero de GitHub). Si no está en esta carpeta, se descarga del enlace anterior y se copia aquí con este mismo nombre: `data/measures_v2.csv`. Los pasos están en el README, apartado *Por qué el dataset no está en el repositorio y cómo obtenerlo*.
* **Contenido:** 1,33 millones de filas medidas a 2 Hz (una cada 0,5 s), en 69 sesiones de ensayo (185 h en total).
* **Columnas:**

| Tipo | Columnas | Qué son |
|---|---|---|
| Entradas (8) | `u_d`, `u_q`, `i_d`, `i_q`, `motor_speed`, `torque`, `coolant`, `ambient` | Tensiones y corrientes, velocidad, par y temperaturas del refrigerante y del aire: lo que el coche ya mide |
| Salidas (4) | `pm`, `stator_yoke`, `stator_tooth`, `stator_winding` | Temperaturas internas (imanes, yugo, dientes y devanado): lo que el modelo estima |
| Sesión | `profile_id` | Número de la sesión de ensayo a la que pertenece cada fila |

El detalle de cada variable y la limpieza están en el notebook (apartados 1.1–1.5).

## `ejemplos/`: viajes sintéticos para probar la API

Tres viajes **inventados** (no están en el dataset), de 30 minutos cada uno a 2 Hz (3 600 filas). Sirven para subirlos en la app, en *Sensor en vivo › Subir un CSV* (recuadro D, «Sube el fichero»), y ver cómo responde el modelo a una conducción que nunca ha visto. Los genera `app/sinteticos.py`: la velocidad y el par siguen un escenario de conducción, y las tensiones y corrientes se toman de instantes reales del dataset con una velocidad y un par parecidos.

| Fichero | Escenario | ¿Trae temperaturas? |
|---|---|---|
| `viaje_ciudad_sintetico.csv` | Ciudad: arranques y paradas, velocidades bajas | No: solo las 8 entradas. La API estima las temperaturas. |
| `viaje_autopista_sintetico.csv` | Autopista: velocidad alta y bastante constante | No: solo las 8 entradas. |
| `viaje_puerto_sintetico_con_temperaturas.csv` | Puerto de montaña: subida con mucho par y bajada recuperando energía | Sí: las 4 temperaturas, **calculadas con un modelo térmico físico sencillo** (no medidas), para comparar con lo que estima la API. |

Tienen las mismas columnas que `measures_v2.csv` (el tercero con las 4 temperaturas). Su `profile_id` es 901, 902 y 913 para que no se confundan con las sesiones reales. La app también puede generar estos viajes en el momento (opciones B y C de la misma pestaña).

## `processed/`: datos preparados (se generan)

No hace falta entregarla: la crea el notebook o, más rápido, `python preparar_datos.py` (desde la carpeta raíz).

| Fichero | Contenido | Quién lo usa |
|---|---|---|
| `raw_2hz.parquet` | Datos limpios a la resolución original (2 Hz) | La simulación en tiempo real y el viaje real de ejemplo de *Sensor en vivo* |
| `features.parquet` | Datos con las 65 variables de entrada (8 originales + 5 derivadas + medias móviles) a 0,5 Hz | Casi todas las páginas de la app |
