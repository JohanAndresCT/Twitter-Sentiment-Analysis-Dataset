"""Construye la matriz de embeddings preentrenados GloVe Twitter para el vocabulario.

GloVe Twitter (Pennington, Socher y Manning, 2014) fue entrenado con 2 000
millones de tweets; aquí se usa la versión de 100 dimensiones, la misma
dimensión que el Embedding por defecto de model.py.

Solo hace falta ejecutarlo una vez. Lee los vectores directamente del zip (sin
descomprimirlo) y guarda solo las ~5 000 palabras del vocabulario:

    # 1. Descargar (1,4 GB) en data/raw/glove/:
    #    https://nlp.stanford.edu/data/glove.twitter.27B.zip
    # 2. Construir la matriz:
    python src/entrega2_rnn/glove.py

Genera (se sube a Git, pesa ~2 MB, así nadie más necesita descargar GloVe):
    preprocessed/glove_twitter_100d.npy   matriz (vocab_size, 100)
    preprocessed/glove_cobertura.json     cuántas palabras se encontraron
"""

import argparse
import json
import re
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
ZIP_POR_DEFECTO = ROOT / "data" / "raw" / "glove" / "glove.twitter.27B.zip"
MIEMBRO = "glove.twitter.27B.100d.txt"
SALIDA = ROOT / "preprocessed" / "glove_twitter_100d.npy"
COBERTURA = ROOT / "preprocessed" / "glove_cobertura.json"
SEED = 42

# Nuestro tokenizador y el de GloVe Twitter marcan algunas cosas distinto.
ESPECIALES = {
    "@user": "<user>", "http": "<url>", "<3": "<heart>",
    ":)": "<smile>", ":-)": "<smile>", ";)": "<smile>", ";-)": "<smile>",
    "=)": "<smile>", ":d": "<smile>", ";d": "<smile>", ":-d": "<smile>",
    ":(": "<sadface>", ":-(": "<sadface>", ";(": "<sadface>", "=(": "<sadface>",
    ":p": "<lolface>", ":-p": "<lolface>", ";p": "<lolface>",
    ":/": "<neutralface>", ":|": "<neutralface>", ":-/": "<neutralface>",
}


def candidatos(token):
    """Formas en que el token puede aparecer en GloVe Twitter, en orden."""
    if token in ESPECIALES:
        return [ESPECIALES[token]]
    if re.fullmatch(r"\d+", token):
        return ["<number>", token]
    return [token, token.replace("'", "")]


def construir(zip_path):
    vocab = json.loads((ROOT / "preprocessed" / "vocab.json").read_text(encoding="utf-8"))
    buscadas = {c for t in vocab for c in candidatos(t)}

    vectores = {}
    with zipfile.ZipFile(zip_path) as z, z.open(MIEMBRO) as f:
        for linea in f:
            palabra, _, resto = linea.decode("utf-8", errors="ignore").rstrip().partition(" ")
            if palabra in buscadas:
                vectores[palabra] = np.asarray(resto.split(), dtype=np.float32)
    dim = len(next(iter(vectores.values())))

    # Palabras sin vector: aleatorias con la misma escala que los vectores de
    # GloVe; <pad> = ceros (la máscara del Embedding lo ignora de todas formas).
    todos = np.stack(list(vectores.values()))
    rng = np.random.default_rng(SEED)
    matriz = rng.normal(todos.mean(), todos.std(), (len(vocab), dim)).astype(np.float32)
    matriz[vocab["<pad>"]] = 0.0

    encontradas, faltantes = 0, []
    for token, i in vocab.items():
        if token in ("<pad>", "<oov>"):
            continue
        c = next((c for c in candidatos(token) if c in vectores), None)
        if c is None:
            faltantes.append(token)
        else:
            matriz[i] = vectores[c]
            encontradas += 1

    total = len(vocab) - 2
    np.save(SALIDA, matriz)
    info = {
        "fuente": "GloVe Twitter 27B, 100d (nlp.stanford.edu/projects/glove)",
        "dimension": dim,
        "vocabulario": total,
        "encontradas": encontradas,
        "cobertura": round(encontradas / total, 4),
        "ejemplos_sin_vector": faltantes[:40],
    }
    COBERTURA.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Matriz {matriz.shape} guardada en {SALIDA.relative_to(ROOT)}")
    print(f"Cobertura: {encontradas}/{total} palabras ({info['cobertura']:.1%})")
    return matriz


def cargar_glove():
    """Matriz de embeddings GloVe alineada con preprocessed/vocab.json."""
    if not SALIDA.exists():
        raise FileNotFoundError(
            f"Falta {SALIDA.relative_to(ROOT)}. Ejecuta: python src/entrega2_rnn/glove.py")
    return np.load(SALIDA)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Matriz GloVe Twitter para el vocabulario")
    p.add_argument("--zip", default=str(ZIP_POR_DEFECTO))
    construir(p.parse_args().zip)
