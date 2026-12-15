"""Demo: predice el sentimiento de un tweet con la GRU y/o la SimpleRNN.

Uso:
    python src/entrega2_rnn/predict.py "I love this airline!"          # GRU
    python src/entrega2_rnn/predict.py --modelo rnn "Flight delayed again"
    python src/entrega2_rnn/predict.py --modelo ambos "not bad at all"  # compara los dos
    python src/entrega2_rnn/predict.py                                  # modo interactivo

El tweet pasa por exactamente el mismo preprocesamiento que los datos de
entrenamiento (preprocess.py): normalización, tokenización y conversión
a ids con el vocabulario guardado en preprocessed/vocab.json.
"""

import argparse
import json

from common import ARTIFACTS, PREPROCESSED, ROOT, cargar_datos_rnn, etiquetas, nombre_final
from tensorflow import keras  # después de common: menos logs de TF
from preprocess import encode, normalize_shared, tokenize_rnn


def cargar():
    _, meta, _, _ = cargar_datos_rnn()
    vocab = json.loads((PREPROCESSED / "vocab.json").read_text(encoding="utf-8"))
    return vocab, meta


def preparar(texto, vocab, max_len):
    tokens = tokenize_rnn(normalize_shared(texto))
    vistos = [t if t in vocab else "<oov>" for t in tokens]
    return encode([tokens], vocab, max_len), vistos


def predecir(texto, modelos, vocab, meta, nombres):
    clases = etiquetas(meta)
    x, tokens = preparar(texto, vocab, meta["max_len"])
    print(f"\nTweet:  {texto}")
    print(f"Tokens: {' '.join(tokens) if tokens else '(vacío)'}")
    for tipo, model in modelos.items():
        prob = model.predict(x, verbose=0)[0]
        i = prob.argmax()
        detalle = "  ".join(f"{c}={p:.1%}" for c, p in zip(clases, prob))
        print(f"{nombres[tipo]:17s} -> {clases[i].upper():8s} ({prob[i]:.1%})   [{detalle}]")


def main():
    p = argparse.ArgumentParser(description="Clasificador de sentimiento con RNN")
    p.add_argument("text", nargs="*", help="texto del tweet (vacío = modo interactivo)")
    p.add_argument("--modelo", choices=["gru", "rnn", "ambos"], default="gru")
    args = p.parse_args()

    tipos = ["rnn", "gru"] if args.modelo == "ambos" else [args.modelo]
    for t in tipos:
        if not (ARTIFACTS / f"{t}.keras").exists():
            raise FileNotFoundError(
                f"Falta {(ARTIFACTS / f'{t}.keras').relative_to(ROOT)}. "
                "Ejecuta primero: python src/entrega2_rnn/train.py")
    modelos = {t: keras.models.load_model(ARTIFACTS / f"{t}.keras") for t in tipos}
    vocab, meta = cargar()
    nombres = {t: nombre_final(t) for t in tipos}

    if args.text:
        predecir(" ".join(args.text), modelos, vocab, meta, nombres)
        return
    print("Escribe un tweet y presiona Enter (línea vacía para salir).")
    while True:
        try:
            texto = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not texto:
            break
        predecir(texto, modelos, vocab, meta, nombres)


if __name__ == "__main__":
    main()
