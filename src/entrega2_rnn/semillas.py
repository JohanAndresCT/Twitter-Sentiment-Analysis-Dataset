"""Estudio de robustez: entrena cada modelo con varias semillas.

Con una sola ejecución no se sabe si una diferencia de 0.005 en F1 entre dos
modelos es real o es azar (inicialización de pesos, orden de los lotes,
dropout). Aquí cada variante se entrena con N semillas distintas y se
reporta la media ± desviación estándar en TEST.

Las configuraciones ya están fijadas de antemano (experiments.py, elegidas en
validación), así que evaluar en test varias veces no es "ajustar con test".

Variantes comparadas:
    MLP (TF-IDF)          configuración final de la Entrega 1
    SimpleRNN / GRU       mejor configuración con embedding desde cero
    SimpleRNN / GRU + GloVe   mejor configuración con GloVe Twitter

Ejecutar desde la raíz del proyecto (≈ 10 min en CPU con 5 semillas):
    python src/entrega2_rnn/semillas.py
    python src/entrega2_rnn/semillas.py --semillas 3

Genera:
    data/entrega2/semillas.csv            una fila por (variante, semilla)
    data/entrega2/semillas_resumen.csv    media, desviación, mínimo y máximo
    figuras/entrega2/semillas.png         F1 macro de cada ejecución
"""

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from common import (FIGURAS, RESULTADOS, ROOT, cargar_datos_rnn,
                    cargar_mejor_config, describir, entrenar)
from train import entrenar_mlp, textos_originales

SEMILLAS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def variantes(mejores):
    """(nombre, tipo, params) de cada variante a comparar."""
    v = [("MLP (TF-IDF)", "mlp", None)]
    for tipo, nombre in [("rnn", "SimpleRNN"), ("gru", "GRU")]:
        v.append((nombre, tipo, mejores.get(f"{tipo}_desde_cero", mejores.get(tipo, {}))))
        if f"{tipo}_glove" in mejores:
            v.append((f"{nombre} + GloVe", tipo, mejores[f"{tipo}_glove"]))
    return v


def ejecutar(nombre, tipo, params, semilla, datos, class_weight, cfg, x_test_mlp):
    inicio = time.time()
    if tipo == "mlp":
        model, history, tfidf = entrenar_mlp(class_weight, seed=semilla, guardar=False)
        x_test = tfidf.transform(x_test_mlp).toarray()
    else:
        model, history = entrenar(tipo, params, datos, class_weight, cfg, seed=semilla)
        x_test = datos["X_test"]
    y_pred = model.predict(x_test, verbose=0).argmax(axis=1)
    y = datos["y_test"]
    fila = {
        "variante": nombre,
        "configuracion": "TF-IDF + MLP (Entrega 1)" if tipo == "mlp" else describir(params),
        "semilla": semilla,
        "epocas": len(history.history["loss"]),
        "test_accuracy": round(accuracy_score(y, y_pred), 4),
        "test_f1_macro": round(f1_score(y, y_pred, average="macro"), 4),
        "segundos": round(time.time() - inicio, 1),
    }
    print(f"  {nombre:17s} semilla {semilla:3d}: F1 macro {fila['test_f1_macro']:.4f}  "
          f"acc {fila['test_accuracy']:.4f}  ({fila['segundos']}s)")
    return fila


def grafica(df, orden):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, nombre in enumerate(orden):
        valores = df.loc[df["variante"] == nombre, "test_f1_macro"]
        ax.scatter([i] * len(valores), valores, alpha=0.6, zorder=3)
        media, desv = valores.mean(), valores.std()
        ax.errorbar(i, media, yerr=desv, fmt="_", color="black", markersize=25,
                    capsize=8, zorder=4)
        ax.annotate(f"{media:.3f}\n± {desv:.3f}", (i, valores.max()),
                    textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xticks(range(len(orden)), orden, rotation=15)
    ax.set_ylabel("F1 macro en test")
    ax.set_title(f"Variación entre semillas ({df['semilla'].nunique()} por modelo): "
                 "puntos = ejecuciones, barra = media ± desviación")
    ax.margins(y=0.25)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURAS / "semillas.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Estudio de robustez con varias semillas.")
    p.add_argument("--semillas", type=int, default=5, help="cuántas semillas (máx. 10)")
    args = p.parse_args()
    semillas = SEMILLAS[:args.semillas]

    datos, _, class_weight, cfg = cargar_datos_rnn()
    x_test_mlp, _ = textos_originales("test")
    lista = variantes(cargar_mejor_config())
    filas = []
    for nombre, tipo, params in lista:
        print(f"\n== {nombre}")
        filas += [ejecutar(nombre, tipo, params, s, datos, class_weight, cfg, x_test_mlp)
                  for s in semillas]

    df = pd.DataFrame(filas)
    orden = [n for n, _, _ in lista]
    resumen = (df.groupby("variante", sort=False)
                 .agg(configuracion=("configuracion", "first"),
                      ejecuciones=("semilla", "count"),
                      f1_macro_media=("test_f1_macro", "mean"),
                      f1_macro_desv=("test_f1_macro", "std"),
                      f1_macro_min=("test_f1_macro", "min"),
                      f1_macro_max=("test_f1_macro", "max"),
                      accuracy_media=("test_accuracy", "mean"),
                      accuracy_desv=("test_accuracy", "std"),
                      epocas_media=("epocas", "mean"))
                 .round(4).reset_index())

    RESULTADOS.mkdir(parents=True, exist_ok=True)
    FIGURAS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTADOS / "semillas.csv", index=False)
    resumen.to_csv(RESULTADOS / "semillas_resumen.csv", index=False)
    grafica(df, orden)

    print("\nResumen en test (media ± desviación):\n")
    print(resumen.drop(columns="configuracion").to_string(index=False))
    print(f"\nGuardado en {RESULTADOS.relative_to(ROOT)} y "
          f"{(FIGURAS / 'semillas.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
