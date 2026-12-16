"""Entrena los modelos finales de la Entrega 2 con la mejor configuración.

Entrena:
  - SimpleRNN y GRU con los hiperparámetros elegidos en experiments.py
    (data/entrega2/mejor_config_rnn.json; si no existe, usa los valores por defecto).
  - El MLP de la Entrega 1 (misma arquitectura y TF-IDF) pero sobre la MISMA
    división train/val/test que las RNN. Así la comparación de los tres
    modelos en test es justa: el MLP original usó otra división y algunos
    tweets de su train quedaron en el test nuevo.

Ejecutar desde la raíz del proyecto:
    python src/entrega2_rnn/train.py
    python src/entrega2_rnn/train.py --modelos gru      # solo algunos

Genera en artifacts/entrega2/:
    {rnn,gru,mlp}.keras, history_{rnn,gru,mlp}.csv, tfidf_mlp.pkl
"""

import argparse
import pickle

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from common import (ARTIFACTS, BATCH_SIZE, NOMBRES, PATIENCE, PREPROCESSED,
                        ROOT, SEED, cargar_datos_rnn, cargar_mejor_config, describir,
                        entrenar, fijar_semilla)
from tensorflow import keras  # después de common: menos logs de TF
from entrega1_mlp.model import construir_mlp      # MLP de la Entrega 1
from entrega1_mlp.preprocess import limpiar       # su limpieza de texto


def textos_originales(split):
    """Texto original (sin la normalización de las RNN) de un split nuevo.

    El MLP tiene su propia limpieza (preprocess.limpiar), así que se toma el
    tweet original de data/Tweets.csv a partir del tweet_id.
    """
    tweets = pd.read_csv(ROOT / "data" / "Tweets.csv", usecols=["tweet_id", "text"])
    originales = tweets.drop_duplicates("tweet_id").set_index("tweet_id")["text"]
    ids = pd.read_csv(PREPROCESSED / "clean_splits" / f"{split}.csv",
                      usecols=["tweet_id", "label"])
    return ids["tweet_id"].map(originales).apply(limpiar), ids["label"].to_numpy()


def entrenar_mlp(class_weight, seed=SEED, guardar=True):
    """Reentrena el MLP de la Entrega 1 sobre la división de las RNN.

    Devuelve (modelo, history, tfidf). Con ``guardar=False`` no escribe el
    TF-IDF en artifacts/ (lo usa semillas.py para no pisar el modelo final).
    """
    (x_tr, y_tr), (x_va, y_va) = textos_originales("train"), textos_originales("val")
    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, dtype=np.float32)
    x_tr = tfidf.fit_transform(x_tr).toarray()      # TF-IDF ajustado solo con train
    x_va = tfidf.transform(x_va).toarray()

    fijar_semilla(seed)
    model = construir_mlp(input_dim=x_tr.shape[1])  # configuración final de la Entrega 1
    history = model.fit(
        x_tr, y_tr, validation_data=(x_va, y_va), epochs=20, batch_size=BATCH_SIZE,
        class_weight=class_weight, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                                 restore_best_weights=True)],
    )
    if guardar:
        with open(ARTIFACTS / "tfidf_mlp.pkl", "wb") as f:
            pickle.dump(tfidf, f)
    return model, history, tfidf


def main():
    p = argparse.ArgumentParser(description="Entrena los modelos finales.")
    p.add_argument("--modelos", nargs="+", choices=["rnn", "gru", "mlp"],
                   default=["rnn", "gru", "mlp"])
    args = p.parse_args()

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    datos, _, class_weight, cfg = cargar_datos_rnn()
    mejores = cargar_mejor_config()

    for tipo in args.modelos:
        if tipo == "mlp":
            print(f"\n== {NOMBRES[tipo]}: misma configuración que la Entrega 1")
            model, history, _ = entrenar_mlp(class_weight)
        else:
            params = mejores.get(tipo, {})
            print(f"\n== {NOMBRES[tipo]}: {describir(params)}")
            model, history = entrenar(tipo, params, datos, class_weight, cfg, verbose=2)
        model.save(ARTIFACTS / f"{tipo}.keras")
        pd.DataFrame(history.history).to_csv(ARTIFACTS / f"history_{tipo}.csv", index=False)
        mejor = min(range(len(history.history["val_loss"])),
                    key=history.history["val_loss"].__getitem__)
        print(f"   épocas: {len(history.history['loss'])}, mejor época: {mejor + 1}, "
              f"val_loss: {history.history['val_loss'][mejor]:.4f}, "
              f"val_accuracy: {history.history['val_accuracy'][mejor]:.4f}")

    print(f"\nModelos guardados en {ARTIFACTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
