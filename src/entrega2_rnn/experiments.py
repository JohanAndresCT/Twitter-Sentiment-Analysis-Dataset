"""Ajuste de hiperparámetros de la SimpleRNN y la GRU (Entrega 2).

Prueba las mismas configuraciones en los dos modelos, para que la comparación
sea justa, y elige la mejor de cada uno por F1 macro en VALIDACIÓN. El
conjunto de test no se usa aquí: se reserva para evaluate.py.

Cada configuración cambia un solo hiperparámetro respecto a la base, así se
puede ver el efecto de cada uno por separado.

Ejecutar desde la raíz del proyecto:
    python src/entrega2_rnn/experiments.py              # ambos modelos
    python src/entrega2_rnn/experiments.py --modelo gru # solo uno

Genera:
    data/entrega2/experimentos_rnn.csv     tabla con todos los resultados (para el reporte)
    data/entrega2/mejor_config_rnn.json    mejor configuración de cada modelo
                                           (en general, sin GloVe y con GloVe)
"""

import argparse
import json
import time

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from common import (BEST_CONFIG, NOMBRES, RESULTADOS, ROOT, cargar_datos_rnn,
                        describir, entrenar)

# Base = valores por defecto de model.py (embedding 100, 64 unidades,
# 1 capa, unidireccional, dropout 0.3, lr 0.001).
CONFIGURACIONES = [
    ("base", {}),
    ("menos_unidades", {"units": 32}),
    ("mas_unidades", {"units": 128}),
    ("mas_dropout", {"dropout": 0.5}),
    ("dos_capas", {"num_capas": 2}),
    ("bidireccional", {"bidireccional": True}),
    ("embedding_50", {"embedding_dim": 50}),
    ("lr_bajo", {"learning_rate": 5e-4}),
    # Embeddings preentrenados GloVe Twitter de 100 dimensiones (ver glove.py)
    ("glove_fijo", {"embeddings": "glove", "entrenar_embedding": False}),
    ("glove_ajustable", {"embeddings": "glove", "entrenar_embedding": True}),
]


def ejecutar(tipo, nombre, params, datos, class_weight, cfg):
    inicio = time.time()
    model, history = entrenar(tipo, params, datos, class_weight, cfg)
    y_pred = model.predict(datos["X_val"], verbose=0).argmax(axis=1)
    y_val = datos["y_val"]
    fila = {
        "modelo": NOMBRES[tipo],
        "experimento": nombre,
        "configuracion": describir(params),
        "parametros": model.count_params(),
        "epocas": len(history.history["loss"]),
        "val_accuracy": round(accuracy_score(y_val, y_pred), 4),
        "val_f1_macro": round(f1_score(y_val, y_pred, average="macro"), 4),
        "val_f1_weighted": round(f1_score(y_val, y_pred, average="weighted"), 4),
        "mejor_val_loss": round(min(history.history["val_loss"]), 4),
        "segundos": round(time.time() - inicio, 1),
    }
    print(f"  {NOMBRES[tipo]:9s} {nombre:15s} F1 macro val={fila['val_f1_macro']:.4f} "
          f"acc={fila['val_accuracy']:.4f} épocas={fila['epocas']} ({fila['segundos']}s)")
    return fila, params


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--modelo", choices=["rnn", "gru", "ambos"], default="ambos")
    args = p.parse_args()
    tipos = ["rnn", "gru"] if args.modelo == "ambos" else [args.modelo]

    datos, _, class_weight, cfg = cargar_datos_rnn()
    mejores = json.loads(BEST_CONFIG.read_text(encoding="utf-8")) if BEST_CONFIG.exists() else {}
    filas = []
    for tipo in tipos:
        print(f"\n== {NOMBRES[tipo]} ({len(CONFIGURACIONES)} configuraciones)")
        resultados = [ejecutar(tipo, n, prm, datos, class_weight, cfg)
                      for n, prm in CONFIGURACIONES]
        filas += [f for f, _ in resultados]
        mejor_fila, mejor_params = max(resultados, key=lambda r: r[0]["val_f1_macro"])
        mejores[tipo] = mejor_params
        # Mejor de cada grupo, para comparar embeddings en semillas.py
        con_glove = [r for r in resultados if r[1].get("embeddings") == "glove"]
        sin_glove = [r for r in resultados if r[1].get("embeddings") != "glove"]
        mejores[f"{tipo}_desde_cero"] = max(sin_glove, key=lambda r: r[0]["val_f1_macro"])[1]
        mejores[f"{tipo}_glove"] = max(con_glove, key=lambda r: r[0]["val_f1_macro"])[1]
        print(f"  -> mejor: {mejor_fila['experimento']} "
              f"(F1 macro val {mejor_fila['val_f1_macro']:.4f})")

    salida = RESULTADOS / "experimentos_rnn.csv"
    nueva = pd.DataFrame(filas)
    if salida.exists() and args.modelo != "ambos":   # conservar el otro modelo
        previa = pd.read_csv(salida)
        nueva = pd.concat([previa[previa["modelo"] != NOMBRES[tipos[0]]], nueva])
    nueva = nueva.sort_values(["modelo", "val_f1_macro"], ascending=[True, False])
    nueva.to_csv(salida, index=False)
    BEST_CONFIG.write_text(json.dumps(mejores, indent=2), encoding="utf-8")

    print("\n" + nueva.to_string(index=False))
    print(f"\nTabla guardada en {salida.relative_to(ROOT)}")
    print(f"Mejores configuraciones en {BEST_CONFIG.relative_to(ROOT)}: {mejores}")


if __name__ == "__main__":
    main()
