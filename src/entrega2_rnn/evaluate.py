"""Evalúa en TEST los modelos finales y los compara (Entrega 2).

Ejecutar después de ``python src/entrega2_rnn/train.py``:
    python src/entrega2_rnn/evaluate.py

Genera:
    data/entrega2/comparacion_modelos.csv            tabla MLP vs SimpleRNN vs GRU (modelos finales)
    artifacts/entrega2/reporte_{modelo}.txt      classification report por modelo
    figuras/entrega2/matriz_confusion_{rnn,gru}.png
    figuras/entrega2/curvas_{rnn,gru}.png            pérdida y accuracy, train vs val
    figuras/entrega2/comparacion_modelos.png         F1 por clase de los tres modelos
    figuras/entrega2/experimentos_rnn.png            F1 macro val de cada experimento
"""

import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_fscore_support)
from common import (ARTIFACTS, FIGURAS, RESULTADOS, ROOT, nombre_final, cargar_datos_rnn,
                        etiquetas)
from tensorflow import keras  # después de common: menos logs de TF
from train import textos_originales


def entradas_test(tipo, datos):
    if tipo == "mlp":
        with open(ARTIFACTS / "tfidf_mlp.pkl", "rb") as f:
            tfidf = pickle.load(f)
        textos, _ = textos_originales("test")
        return tfidf.transform(textos).toarray()
    return datos["X_test"]


def matriz_confusion(y, y_pred, clases, tipo):
    m = confusion_matrix(y, y_pred)
    porcentaje = m / m.sum(axis=1, keepdims=True)
    anot = np.array([[f"{m[i, j]}\n{porcentaje[i, j]:.0%}" for j in range(len(clases))]
                     for i in range(len(clases))])
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(porcentaje, annot=anot, fmt="", cmap="Blues", cbar=False,
                xticklabels=clases, yticklabels=clases, vmin=0, vmax=1)
    plt.xlabel("Predicción")
    plt.ylabel("Real")
    plt.title(f"Matriz de confusión - {nombre_final(tipo)} (test)")
    plt.tight_layout()
    plt.savefig(FIGURAS / f"matriz_confusion_{tipo}.png", dpi=150)
    plt.close()


def curvas(tipo):
    h = pd.read_csv(ARTIFACTS / f"history_{tipo}.csv")
    epocas = range(1, len(h) + 1)
    mejor = int(h["val_loss"].idxmin()) + 1
    fig, ejes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metrica, titulo in [(ejes[0], "loss", "Pérdida"),
                                (ejes[1], "accuracy", "Accuracy")]:
        ax.plot(epocas, h[metrica], marker="o", label="train")
        ax.plot(epocas, h[f"val_{metrica}"], marker="o", label="validación")
        ax.axvline(mejor, color="gray", linestyle="--", linewidth=1,
                   label=f"mejor época ({mejor})")
        ax.set_xticks(list(epocas))
        ax.set_xlabel("Época")
        ax.set_title(titulo)
        ax.legend()
    fig.suptitle(f"Curvas de entrenamiento - {nombre_final(tipo)}")
    fig.tight_layout()
    fig.savefig(FIGURAS / f"curvas_{tipo}.png", dpi=150)
    plt.close(fig)


def grafica_comparacion(f1_clase, clases):
    df = pd.DataFrame(f1_clase, index=clases).T
    ax = df.plot(kind="bar", figsize=(8, 4.5), rot=0, width=0.8)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8)
    ax.set_ylabel("F1 en test")
    ax.set_ylim(0, 1)
    ax.set_title("F1 por clase: MLP vs SimpleRNN vs GRU (modelos finales)")
    ax.legend(title="Clase", loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURAS / "comparacion_modelos.png", dpi=150)
    plt.close()


def grafica_experimentos():
    ruta = RESULTADOS / "experimentos_rnn.csv"
    if not ruta.exists():
        return
    df = pd.read_csv(ruta).pivot(index="experimento", columns="modelo", values="val_f1_macro")
    df = df.sort_values(df.columns[-1])
    ax = df.plot(kind="barh", figsize=(8, 5), width=0.8)
    ax.set_xlabel("F1 macro en validación")
    ax.set_xlim(df.min().min() - 0.05, min(1, df.max().max() + 0.03))
    ax.set_title("Ajuste de hiperparámetros (un cambio a la vez sobre la base)")
    plt.tight_layout()
    plt.savefig(FIGURAS / "experimentos_rnn.png", dpi=150)
    plt.close()


def main():
    datos, meta, _, _ = cargar_datos_rnn()
    clases = etiquetas(meta)
    y = datos["y_test"]
    FIGURAS.mkdir(exist_ok=True)

    filas, f1_clase = [], {}
    for tipo in ["mlp", "rnn", "gru"]:
        ruta = ARTIFACTS / f"{tipo}.keras"
        if not ruta.exists():
            print(f"Falta {ruta.relative_to(ROOT)}: ejecuta python src/entrega2_rnn/train.py")
            continue
        model = keras.models.load_model(ruta)
        y_pred = model.predict(entradas_test(tipo, datos), verbose=0).argmax(axis=1)

        _, _, f1s, _ = precision_recall_fscore_support(y, y_pred, average=None)
        f1_clase[nombre_final(tipo)] = f1s
        filas.append({
            "modelo": nombre_final(tipo),
            "parametros": model.count_params(),
            "epocas": len(pd.read_csv(ARTIFACTS / f"history_{tipo}.csv")),
            "test_accuracy": round(accuracy_score(y, y_pred), 4),
            "test_f1_macro": round(f1_score(y, y_pred, average="macro"), 4),
            "test_f1_weighted": round(f1_score(y, y_pred, average="weighted"), 4),
            **{f"f1_{c}": round(v, 4) for c, v in zip(clases, f1s)},
        })
        reporte = classification_report(y, y_pred, target_names=clases, digits=4)
        (ARTIFACTS / f"reporte_{tipo}.txt").write_text(reporte, encoding="utf-8")
        print(f"\n== {nombre_final(tipo)}\n{reporte}")

        if tipo != "mlp":   # las figuras del MLP ya están en la Entrega 1
            matriz_confusion(y, y_pred, clases, tipo)
            curvas(tipo)

    tabla = pd.DataFrame(filas)
    tabla.to_csv(RESULTADOS / "comparacion_modelos.csv", index=False)
    print("Comparación en test (n = %d):\n" % len(y))
    print(tabla.to_string(index=False))
    grafica_comparacion(f1_clase, clases)
    grafica_experimentos()
    print(f"\nTabla en {RESULTADOS.relative_to(ROOT)} y figuras en {FIGURAS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
