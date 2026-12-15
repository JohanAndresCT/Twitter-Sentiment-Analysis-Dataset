"""Modelos recurrentes para la Entrega 2 (clasificación de sentimiento de tweets).

La entrega pide dos modelos sobre el mismo dataset:

1. RNN sin memoria  -> ``construir_rnn_simple`` (capa ``SimpleRNN``).
2. RNN con memoria  -> ``construir_gru`` (capa ``GRU``, con compuertas de
   actualización y reinicio que le permiten conservar información en
   secuencias largas).

Las dos redes tienen la misma estructura para que la comparación sea justa;
solo cambia la capa recurrente:

    tokens (max_len) -> Embedding -> SpatialDropout1D
                     -> [capa recurrente] x num_capas
                     -> Dropout -> Dense(3, softmax)

Entrada: secuencias de enteros de largo ``max_len`` generadas por
``src/entrega2_rnn/preprocess.py`` (carpeta ``preprocessed/``). El id 0 es padding; el
Embedding usa ``mask_zero=True`` para que la red ignore esas posiciones.

Uso típico (en train.py o en un notebook):

    from model import cargar_config, construir_modelo
    cfg = cargar_config("preprocessed")
    model = construir_modelo("gru", **cfg, units=64)

Para ver la arquitectura y el número de parámetros de ambos modelos (útil
para el reporte):

    python src/entrega2_rnn/model.py
"""

import json
import warnings
from pathlib import Path

from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parent.parent.parent  # raíz del proyecto

# Keras 3 avisa que SimpleRNN/GRU "no soportan masking". Es una falsa alarma:
# las capas recurrentes sí usan la máscara del Embedding (se comprobó que
# cambiar el vector del padding no altera la predicción); el aviso solo
# indica que la máscara no sigue hacia las capas Dense posteriores, que no
# la necesitan.
warnings.filterwarnings("ignore", message=r".*does not support masking.*")

# Hiperparámetros por defecto. Son un punto de partida razonable para ~10 000
# tweets cortos (media de 19 tokens); se espera ajustarlos en los experimentos.
DEFAULTS = {
    "embedding_dim": 100,
    "units": 64,
    "num_capas": 1,
    "bidireccional": False,
    "dropout_embedding": 0.2,
    "dropout": 0.3,
    "learning_rate": 1e-3,
    "clipnorm": 1.0,
}

# Espacio sugerido para el ajuste de parámetros (sección del reporte).
# Comparar siempre con F1 macro en validación, nunca en test.
ESPACIO_BUSQUEDA = {
    "embedding_dim": [50, 100, 128],
    "units": [32, 64, 128],
    "num_capas": [1, 2],
    "bidireccional": [False, True],
    "dropout": [0.2, 0.3, 0.5],
    "learning_rate": [1e-3, 5e-4],
}


def cargar_config(carpeta="preprocessed"):
    """Lee ``metadata.json`` y devuelve los datos que el modelo necesita.

    Así ``vocab_size``, ``max_len`` y el número de clases nunca quedan
    escritos a mano: si se regenera el preprocesamiento (por ejemplo una
    versión para la GRU), basta cambiar la carpeta.
    """
    carpeta = Path(carpeta)
    if not carpeta.is_absolute():
        carpeta = ROOT / carpeta
    meta = json.loads((carpeta / "metadata.json").read_text(encoding="utf-8"))
    return {
        "vocab_size": meta["vocab_size"],
        "max_len": meta["max_len"],
        "num_classes": len(meta["label_map"]),
    }


def _construir(capa_recurrente, nombre, vocab_size, max_len, num_classes=3,
               embedding_dim=DEFAULTS["embedding_dim"],
               units=DEFAULTS["units"],
               num_capas=DEFAULTS["num_capas"],
               bidireccional=DEFAULTS["bidireccional"],
               dropout_embedding=DEFAULTS["dropout_embedding"],
               dropout=DEFAULTS["dropout"],
               learning_rate=DEFAULTS["learning_rate"],
               clipnorm=DEFAULTS["clipnorm"],
               embeddings=None,
               entrenar_embedding=True):
    """Arma y compila la red común a ambos modelos.

    ``embeddings``: matriz (vocab_size, dim) de vectores preentrenados (por
    ejemplo GloVe Twitter, ver glove.py). Si se pasa, el Embedding arranca con
    esos vectores en vez de aleatorios, y ``embedding_dim`` se toma de la
    matriz. ``entrenar_embedding=False`` los deja fijos durante el
    entrenamiento; ``True`` los ajusta (fine-tuning).
    """
    if embeddings is not None:
        embedding_dim = embeddings.shape[1]
    inputs = keras.Input(shape=(max_len,), dtype="int32", name="tokens")
    embedding = layers.Embedding(vocab_size, embedding_dim, mask_zero=True,
                                 trainable=entrenar_embedding, name="embedding")
    x = embedding(inputs)
    x = layers.SpatialDropout1D(dropout_embedding, name="dropout_embedding")(x)

    for i in range(num_capas):
        ultima = i == num_capas - 1
        # Las capas intermedias devuelven toda la secuencia para alimentar a
        # la siguiente; la última solo su estado final.
        capa = capa_recurrente(units, return_sequences=not ultima,
                               name=f"{nombre}_{i + 1}")
        if bidireccional:
            capa = layers.Bidirectional(capa, name=f"bi_{nombre}_{i + 1}")
        x = capa(x)

    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="salida")(x)

    model = keras.Model(inputs, outputs, name=f"twitter_sentiment_{nombre}")
    if embeddings is not None:
        # Se copian los pesos después de construir la capa (y no con un
        # inicializador) para no guardar la matriz dentro de la config del modelo.
        embedding.set_weights([embeddings])
    model.compile(
        # clipnorm limita la norma del gradiente: evita la explosión de
        # gradientes típica de las RNN al propagar en el tiempo (BPTT).
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate,
                                        clipnorm=clipnorm),
        loss="sparse_categorical_crossentropy",  # etiquetas 0, 1, 2
        metrics=["accuracy"],
    )
    return model


def construir_rnn_simple(vocab_size, max_len, num_classes=3, **kwargs):
    """RNN sin memoria (Elman): h_t = tanh(W x_t + U h_{t-1} + b).

    No tiene compuertas, por lo que sufre desvanecimiento del gradiente y
    le cuesta recordar palabras lejanas del final del tweet. Por eso el
    preprocesamiento usa padding "pre": las palabras reales quedan al final,
    cerca del estado que se usa para clasificar.
    """
    return _construir(layers.SimpleRNN, "simple_rnn", vocab_size, max_len,
                      num_classes, **kwargs)


def construir_gru(vocab_size, max_len, num_classes=3, **kwargs):
    """RNN con memoria (GRU).

    La compuerta de actualización decide cuánto del estado anterior se
    conserva y la de reinicio cuánto se usa para calcular el candidato. Esto
    permite mantener información a lo largo de toda la secuencia.

    Nota: en GPU, Keras usa el kernel rápido de cuDNN solo si el padding está
    al final ("post") y no hay recurrent_dropout. Con padding "pre" la red
    funciona igual, solo entrena más lento en GPU (en CPU no hay diferencia).
    """
    return _construir(layers.GRU, "gru", vocab_size, max_len,
                      num_classes, **kwargs)


MODELOS = {"rnn": construir_rnn_simple, "gru": construir_gru}


def construir_modelo(tipo, vocab_size, max_len, num_classes=3, **kwargs):
    """Atajo para elegir el modelo por nombre: ``"rnn"`` o ``"gru"``."""
    if tipo not in MODELOS:
        raise ValueError(f"tipo debe ser uno de {list(MODELOS)}, no {tipo!r}")
    return MODELOS[tipo](vocab_size, max_len, num_classes, **kwargs)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Muestra la arquitectura de los modelos.")
    p.add_argument("--data", default="preprocessed",
                   help="carpeta con metadata.json (por defecto: preprocessed)")
    args = p.parse_args()

    cfg = cargar_config(args.data)
    print(f"Configuración leída de {args.data}: {cfg}\n")
    for tipo in MODELOS:
        construir_modelo(tipo, **cfg).summary()
        print()
