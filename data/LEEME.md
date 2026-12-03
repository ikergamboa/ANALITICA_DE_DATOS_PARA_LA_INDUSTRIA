# Datos

Coloca aquí el fichero **`measures_v2.csv`** (≈ 287 MB).

* Origen: *Electric Motor Temperature*, Universidad de Paderborn, publicado en Kaggle:
  <https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature>
* También se entrega aparte, comprimido, en `datos_measures_v2.zip`.

La carpeta `processed/` la crea el notebook (o `python preparar_datos.py`):

| Fichero | Contenido |
|---|---|
| `raw_2hz.parquet` | Datos limpios a la resolución original (2 Hz). Lo usa la simulación en tiempo real. |
| `features.parquet` | Datos con las 65 variables de entrada (derivadas + medias móviles) a 0,5 Hz. Lo usan casi todas las páginas de la app. |
