"""Genera los ficheros procesados que usa la app a partir de data/measures_v2.csv.

Uso (desde la carpeta raíz del proyecto):
    python preparar_datos.py

Hace lo mismo que el apartado 9 del notebook, pero en unos segundos y sin
entrenar modelos. Útil si se descarga el proyecto sin la carpeta data/processed.
"""
import time

from motortemp import config as C
from motortemp import features as F


def main() -> None:
    t0 = time.time()
    if not C.RAW_CSV.exists():
        raise SystemExit(f"No se encuentra {C.RAW_CSV}. Descárgalo de Kaggle (ver README).")
    df, log = F.clean(F.load_raw(C.RAW_CSV))
    print("Limpieza:", log)
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(C.PROCESSED_DIR / "raw_2hz.parquet", index=False)
    feats = F.build_features(df, downsample=C.DOWNSAMPLE)
    feats.to_parquet(C.FEATURES_PARQUET, index=False)
    print(f"Guardado en {C.PROCESSED_DIR} ({len(feats):,} filas con variables) en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
