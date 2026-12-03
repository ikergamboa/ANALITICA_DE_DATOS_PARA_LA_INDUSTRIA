"""Registra el mejor modelo (guardado por el notebook) en el almacén de BentoML.

Uso (desde la carpeta raíz del proyecto):
    python guardar_modelo_bentoml.py

El notebook ya hace este paso al final; el script existe para poder volver a
registrar el modelo en otro ordenador sin reejecutar todo el notebook.
"""
import json

import bentoml
import joblib

from motortemp import config as C


def main() -> None:
    model = joblib.load(C.BEST_MODEL_PATH)
    meta = json.loads((C.ARTIFACTS_DIR / "mejor_modelo_meta.json").read_text(encoding="utf-8"))
    saved = bentoml.sklearn.save_model(
        "sensor_virtual_motor",
        model,
        signatures={"predict": {"batchable": True, "batch_dim": 0}},
        metadata=meta,
        labels={"proyecto": "adi-entrega-final", "tarea": "regresion-multisalida"},
    )
    print(f"Modelo registrado en BentoML: {saved.tag}")


if __name__ == "__main__":
    main()
