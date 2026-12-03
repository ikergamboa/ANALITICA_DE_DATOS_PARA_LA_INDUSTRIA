"""Servicio BentoML: sensor virtual de temperatura del motor PMSM.

Arranque (desde la carpeta raíz del proyecto):
    bentoml serve service:SensorVirtual --port 3000

Documentación interactiva (Swagger) en http://localhost:3000

Endpoints
---------
POST /info             -> metadatos del modelo desplegado (variables, métricas, versión).
POST /predict_profile  -> recibe una secuencia de muestras (2 Hz) de una sesión y
                          devuelve las 4 temperaturas estimadas para cada muestra.
POST /predict_step     -> modo tiempo real: recibe UNA muestra de una sesión,
                          actualiza la memoria térmica (EWMA) de esa sesión en el
                          servidor y devuelve la estimación en ese instante.
POST /predict_chunk    -> igual que predict_step pero con un bloque de muestras
                          (p. ej. el último minuto), para reducir llamadas.
POST /reset_session    -> borra la memoria de una sesión.

Nota: BentoML no se vio en los laboratorios de la asignatura; es un recurso
nuevo incorporado porque lo exige el enunciado del proyecto.
"""
from __future__ import annotations

import time

import bentoml
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from motortemp import config as C
from motortemp import features as F

MODEL_TAG = "sensor_virtual_motor:latest"


class Muestra(BaseModel):
    """Una lectura del motor (lo que mide el control en un instante)."""
    u_d: float = Field(..., description="Tensión eje d (V)")
    u_q: float = Field(..., description="Tensión eje q (V)")
    i_d: float = Field(..., description="Corriente eje d (A)")
    i_q: float = Field(..., description="Corriente eje q (A)")
    motor_speed: float = Field(..., description="Velocidad (rpm)")
    torque: float = Field(..., description="Par (N·m)")
    coolant: float = Field(..., description="Temperatura del refrigerante (°C)")
    ambient: float = Field(..., description="Temperatura ambiente (°C)")


@bentoml.service(name="sensor_virtual_motor", traffic={"timeout": 120})
class SensorVirtual:
    # Referencia al modelo guardado en el almacén local de BentoML
    # (lo registra el notebook o el script guardar_modelo_bentoml.py).
    model_ref = bentoml.models.BentoModel(MODEL_TAG)

    def __init__(self) -> None:
        self.model = bentoml.sklearn.load_model(self.model_ref)
        meta = self.model_ref.info.metadata
        self.features: list[str] = meta["features"]
        self.spans: list[int] = meta["ewma_spans"]
        self.meta = meta
        # Memoria térmica por sesión para el modo tiempo real
        self.sessions: dict[str, F.EWMAState] = {}

    # ------------------------------------------------------------------
    @bentoml.api
    def info(self) -> dict:
        """Describe el modelo desplegado."""
        return {
            "modelo": self.meta.get("model_name"),
            "version": str(self.model_ref.tag),
            "entradas": C.INPUTS,
            "salidas": C.TARGETS,
            "n_variables_modelo": len(self.features),
            "ventanas_ewma": self.spans,
            "metricas_test": self.meta.get("test_metrics"),
            "parametros": self.meta.get("n_params"),
            "sesiones_activas": len(self.sessions),
        }

    # ------------------------------------------------------------------
    @bentoml.api
    def predict_profile(self, muestras: list[Muestra]) -> dict:
        """Estima las temperaturas de toda una secuencia (una sesión, a 2 Hz).

        Las EWMA se calculan desde la primera muestra recibida, igual que en el
        entrenamiento; por eso conviene enviar la sesión desde su inicio.
        """
        t0 = time.perf_counter()
        df = pd.DataFrame([m.model_dump() for m in muestras])
        feats = F.build_features(df, spans=self.spans)
        pred = self.model.predict(feats[self.features])
        out = {t: np.round(pred[:, j], 3).tolist() for j, t in enumerate(C.TARGETS)}
        out["n_muestras"] = len(df)
        out["tiempo_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return out

    # ------------------------------------------------------------------
    @bentoml.api
    def predict_step(self, session_id: str, muestra: Muestra) -> dict:
        """Modo tiempo real: una muestra cada vez, con memoria por sesión."""
        state = self.sessions.setdefault(session_id, F.EWMAState(self.spans))
        feats = state.update(muestra.model_dump())
        x = pd.DataFrame([feats])[self.features]
        pred = self.model.predict(x)[0]
        out = {t: round(float(pred[j]), 3) for j, t in enumerate(C.TARGETS)}
        out["muestra"] = state.n
        return out

    # ------------------------------------------------------------------
    @bentoml.api
    def predict_chunk(self, session_id: str, muestras: list[Muestra]) -> dict:
        """Tiempo real por bloques: el vehículo envía, por ejemplo, el último
        minuto de muestras (120 a 2 Hz). Se actualiza la memoria de la sesión
        muestra a muestra y se devuelven las estimaciones de cada una."""
        state = self.sessions.setdefault(session_id, F.EWMAState(self.spans))
        rows = [state.update(m.model_dump()) for m in muestras]
        pred = self.model.predict(pd.DataFrame(rows)[self.features])
        out = {t: np.round(pred[:, j], 3).tolist() for j, t in enumerate(C.TARGETS)}
        out["muestras_acumuladas"] = state.n
        return out

    # ------------------------------------------------------------------
    @bentoml.api
    def reset_session(self, session_id: str) -> dict:
        """Olvida la memoria térmica de una sesión."""
        existed = self.sessions.pop(session_id, None) is not None
        return {"session_id": session_id, "borrada": existed}
