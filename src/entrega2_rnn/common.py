"""Utilidades compartidas por los scripts de la Entrega 2 (RNN y GRU).

Centraliza rutas, carga de datos y el entrenamiento de un modelo para que
experiments.py, train.py, evaluate.py y predict.py usen
exactamente los mismos datos y la misma configuración de entrenamiento.
"""

import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # menos mensajes de TensorFlow

import numpy as np
import tensorflow as tf
from tensorflow import keras

from model import DEFAULTS, cargar_config, construir_modelo

SEED = 42
ROOT = Path(__file__).resolve().parent.parent.parent  # raíz del proyecto
PREPROCESSED = ROOT / "preprocessed"
ARTIFACTS = ROOT / "artifacts" / "entrega2"     # modelos e historiales (ignorado por git)
FIGURAS = ROOT / "figuras" / "entrega2"        # figuras para el reporte (sí se suben)
RESULTADOS = ROOT / "data" / "entrega2"        # tablas para el reporte (sí se suben)
BEST_CONFIG = RESULTADOS / "mejor_config_rnn.json"

# Permite importar el código de la Entrega 1 (src/entrega1_mlp) como paquete,
# p. ej. ``from entrega1_mlp.model import construir_mlp``.
sys.path.append(str(ROOT / "src"))

NOMBRES = {"rnn": "SimpleRNN", "gru": "GRU", "mlp": "MLP (TF-IDF)"}

# Entrenamiento común a todos los experimentos y modelos finales.
EPOCHS = 30
BATCH_SIZE = 64
PATIENCE = 3


def fijar_semilla(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def cargar_datos_rnn():
    """Devuelve (datos, metadata, class_weight, cfg) desde preprocessed/."""
    datos = dict(np.load(PREPROCESSED / "rnn_data.npz"))
    meta = json.loads((PREPROCESSED / "metadata.json").read_text(encoding="utf-8"))
    class_weight = {int(k): v for k, v in meta["class_weight"].items()}
    return datos, meta, class_weight, cargar_config(PREPROCESSED)


def etiquetas(meta):
    """Nombres de las clases ordenados por id: ['negative', 'neutral', 'positive']."""
    return [n for n, _ in sorted(meta["label_map"].items(), key=lambda x: x[1])]


def preparar_params(params):
    """Convierte la config guardada en JSON en argumentos para construir_modelo.

    En los JSON los embeddings preentrenados se indican como
    ``"embeddings": "glove"``; aquí se reemplaza por la matriz real.
    """
    params = dict(params)
    if params.get("embeddings") == "glove":
        from glove import cargar_glove
        params["embeddings"] = cargar_glove()
    return params


def entrenar(tipo, params, datos, class_weight, cfg, callbacks_extra=(), verbose=0,
             seed=SEED):
    """Construye y entrena un modelo 'rnn' o 'gru'. Devuelve (modelo, history).

    Usa EarlyStopping sobre val_loss y recupera los pesos de la mejor época.
    """
    fijar_semilla(seed)
    model = construir_modelo(tipo, **cfg, **preparar_params(params))
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                      restore_best_weights=True),
        *callbacks_extra,
    ]
    history = model.fit(
        datos["X_train"], datos["y_train"],
        validation_data=(datos["X_val"], datos["y_val"]),
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        class_weight=class_weight, callbacks=callbacks, verbose=verbose,
    )
    return model, history


def cargar_mejor_config():
    """Mejores hiperparámetros por modelo elegidos en experiments.py.

    Si todavía no se han corrido los experimentos, usa los valores por defecto.
    """
    if BEST_CONFIG.exists():
        return json.loads(BEST_CONFIG.read_text(encoding="utf-8"))
    print("Aviso: no existe", BEST_CONFIG.name, "- se usan los valores por defecto.")
    return {"rnn": {}, "gru": {}}


def nombre_final(tipo):
    """Nombre del modelo final de train.py, p. ej. 'GRU + GloVe'."""
    if tipo == "mlp":
        return NOMBRES[tipo]
    glove = cargar_mejor_config().get(tipo, {}).get("embeddings") == "glove"
    return NOMBRES[tipo] + (" + GloVe" if glove else "")


def describir(params):
    """Texto corto con los hiperparámetros que difieren de los por defecto."""
    completo = {**DEFAULTS, **params}
    if completo.get("embeddings") == "glove":
        emb = "glove-" + ("ajustable" if completo.get("entrenar_embedding", True) else "fijo")
    else:
        emb = completo["embedding_dim"]
    return (f"emb={emb} units={completo['units']} "
            f"capas={completo['num_capas']} bi={completo['bidireccional']} "
            f"drop={completo['dropout']} lr={completo['learning_rate']}")
