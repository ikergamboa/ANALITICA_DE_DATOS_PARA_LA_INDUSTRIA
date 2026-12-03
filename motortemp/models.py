"""Catálogo de modelos y utilidades de entrenamiento.

Todos son regresores multisalida: predicen a la vez las 4 temperaturas.
Se usan en el notebook y en el panel de entrenamiento de Streamlit.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C

try:  # LightGBM se vio en el laboratorio 6; si no está instalado se omite
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except ImportError:  # pragma: no cover
    HAS_LGBM = False


# Descripción corta de cada modelo, para la interfaz y el notebook
DESCRIPTIONS = {
    "Regresión lineal": "Suma ponderada de las variables. Referencia del benchmark (OLS + EWMA).",
    "Ridge": "Regresión lineal con penalización L2: más estable con variables correlacionadas.",
    "PCA + Ridge": "Reduce las variables a unas pocas componentes principales y aplica Ridge.",
    "Random Forest": "Media de muchos árboles de decisión entrenados con muestras distintas.",
    "LightGBM": "Boosting de árboles: cada árbol corrige los errores de los anteriores.",
    "Red neuronal (MLP)": "Perceptrón multicapa: capas de neuronas que captan relaciones no lineales.",
}


def make_model(name: str, **p):
    """Crea un modelo por nombre con sus hiperparámetros.

    Los modelos sensibles a la escala (lineales, PCA, MLP) llevan un
    StandardScaler dentro del Pipeline, para que el escalado viaje con el
    modelo al guardarlo y al desplegarlo con BentoML.
    """
    rs = C.RANDOM_STATE
    if name == "Regresión lineal":
        return Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    if name == "Ridge":
        return Pipeline([("scaler", StandardScaler()),
                         ("model", Ridge(alpha=p.get("alpha", 1.0)))])
    if name == "PCA + Ridge":
        return Pipeline([("scaler", StandardScaler()),
                         ("pca", PCA(n_components=p.get("n_components", 10), random_state=rs)),
                         ("model", Ridge(alpha=p.get("alpha", 1.0)))])
    if name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=p.get("n_estimators", 60), max_depth=p.get("max_depth", 14),
            min_samples_leaf=p.get("min_samples_leaf", 20), max_features=p.get("max_features", 0.5),
            n_jobs=-1, random_state=rs)
    if name == "LightGBM":
        if not HAS_LGBM:
            raise ImportError("lightgbm no está instalado")
        base = LGBMRegressor(
            n_estimators=p.get("n_estimators", 300), learning_rate=p.get("learning_rate", 0.05),
            num_leaves=p.get("num_leaves", 31), min_child_samples=p.get("min_child_samples", 50),
            subsample=p.get("subsample", 0.8), subsample_freq=1,
            colsample_bytree=p.get("colsample_bytree", 0.8),
            random_state=rs, n_jobs=-1, verbose=-1)
        return MultiOutputRegressor(base)
    if name == "Red neuronal (MLP)":
        hidden = p.get("hidden_layer_sizes", (32, 16))
        return Pipeline([("scaler", StandardScaler()),
                         ("model", MLPRegressor(
                             hidden_layer_sizes=hidden, alpha=p.get("alpha", 1e-3),
                             learning_rate_init=p.get("learning_rate_init", 1e-3),
                             max_iter=p.get("max_iter", 60), early_stopping=True,
                             random_state=rs))])
    raise ValueError(f"Modelo desconocido: {name}")


class PromedioModelos(BaseEstimator, RegressorMixin):
    """Ensemble: entrena varias copias de un modelo con semillas distintas y
    promedia sus predicciones. Reduce la variabilidad debida a la
    inicialización aleatoria de las redes neuronales.

    Se define aquí (y no en el notebook) para poder guardarlo con joblib y
    cargarlo después desde BentoML o Streamlit.
    """

    def __init__(self, base=None, semillas=(0, 1, 2)):
        self.base = base
        self.semillas = semillas

    def fit(self, X, y):
        self.modelos_ = []
        for s in self.semillas:
            m = clone(self.base)
            m.set_params(model__random_state=s)
            self.modelos_.append(m.fit(X, y))
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.modelos_], axis=0)


def available_models() -> list[str]:
    names = list(DESCRIPTIONS)
    if not HAS_LGBM:
        names.remove("LightGBM")
    return names


def count_parameters(model) -> int:
    """Número aproximado de parámetros aprendidos (tamaño del modelo).

    Sirve para comparar con el benchmark, donde el tamaño importa porque el
    modelo debe caber en el ordenador embebido del vehículo.
    - Lineales: coeficientes + términos independientes.
    - MLP: pesos + sesgos.
    - Árboles: nº total de nodos (cada nodo guarda un umbral o un valor).
    """
    if isinstance(model, PromedioModelos):
        return sum(count_parameters(m) for m in model.modelos_)
    est = model
    n = 0
    if isinstance(model, Pipeline):
        for _, step in model.steps:
            if isinstance(step, PCA):
                n += step.components_.size
        est = model.steps[-1][1]
    if hasattr(est, "coefs_"):
        return n + sum(w.size for w in est.coefs_) + sum(b.size for b in est.intercepts_)
    if hasattr(est, "coef_"):
        return n + int(np.size(est.coef_) + np.size(est.intercept_))
    if isinstance(est, RandomForestRegressor):
        return n + int(sum(t.tree_.node_count for t in est.estimators_))
    if isinstance(est, MultiOutputRegressor):
        total = 0
        for e in est.estimators_:
            if hasattr(e, "booster_"):
                d = e.booster_.dump_model()
                total += sum(2 * ti["num_leaves"] - 1 for ti in d["tree_info"])
        return n + total
    return n


def fit_and_time(model, X, y):
    t0 = time.perf_counter()
    model.fit(X, y)
    return model, time.perf_counter() - t0


def predict_and_time(model, X):
    """Predice y devuelve también el tiempo medio por muestra (µs)."""
    t0 = time.perf_counter()
    pred = model.predict(X)
    dt = time.perf_counter() - t0
    return pred, dt / max(len(X), 1) * 1e6
