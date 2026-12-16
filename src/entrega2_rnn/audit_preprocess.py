"""
Audit the output of preprocess.py.

Runs automatic checks (shapes, label values, ID ranges, padding, leakage,
consistency between files) and prints decoded examples for a human look.

    python src/entrega2_rnn/audit_preprocess.py                    # audits ./preprocessed
    python src/entrega2_rnn/audit_preprocess.py --dir preprocessed --examples 8
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ["train", "val", "test"]
problems = []


def check(ok: bool, msg: str):
    print(("  OK    " if ok else "  FAIL  ") + msg)
    if not ok:
        problems.append(msg)


def main(folder: str, n_examples: int, seed: int):
    out = Path(folder)
    d = np.load(out / "rnn_data.npz")
    vocab = json.loads((out / "vocab.json").read_text(encoding="utf-8"))
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    csvs = {k: pd.read_csv(out / "clean_splits" / f"{k}.csv", keep_default_na=False)
            for k in SPLITS}
    inv = {i: w for w, i in vocab.items()}
    max_len, pad_side = meta["max_len"], meta["padding"]

    print("\n1. Files and shapes")
    check(sorted(d.files) == sorted([f"{p}_{k}" for k in SPLITS for p in "Xy"]),
          f"npz contains X/y for train, val, test: {sorted(d.files)}")
    for k in SPLITS:
        X, y = d[f"X_{k}"], d[f"y_{k}"]
        check(X.ndim == 2 and X.shape[1] == max_len,
              f"X_{k} shape {X.shape}, width = max_len ({max_len})")
        check(len(X) == len(y) == len(csvs[k]),
              f"{k}: X={len(X)}, y={len(y)}, csv={len(csvs[k])} rows match")
        check(np.issubdtype(X.dtype, np.integer) and np.issubdtype(y.dtype, np.integer),
              f"{k}: integer dtypes (X {X.dtype}, y {y.dtype})")

    print("\n2. Labels")
    label_map = meta["label_map"]
    for k in SPLITS:
        y = d[f"y_{k}"]
        check(set(np.unique(y)) <= set(label_map.values()),
              f"{k}: labels only in {sorted(label_map.values())}")
        check(np.array_equal(y, csvs[k]["label"].to_numpy()),
              f"{k}: npz labels identical to csv 'label' column (same row order)")
        check((csvs[k]["sentiment"].map(label_map) == csvs[k]["label"]).all(),
              f"{k}: 'sentiment' text and 'label' number agree")
        dist = pd.Series(y).map({v: s for s, v in label_map.items()}) \
                 .value_counts(normalize=True).round(3).to_dict()
        print(f"        {k} distribution: {dist}")

    print("\n3. Vocabulary and IDs")
    ids = sorted(vocab.values())
    check(ids == list(range(len(vocab))), "vocab IDs are unique and go 0..N-1 with no gaps")
    check(vocab.get("<pad>") == 0 and vocab.get("<oov>") == 1, "<pad> = 0 and <oov> = 1")
    check(meta["vocab_size"] == len(vocab),
          f"metadata vocab_size ({meta['vocab_size']}) = len(vocab) ({len(vocab)})")
    for k in SPLITS:
        X = d[f"X_{k}"]
        check(X.min() >= 0 and X.max() < len(vocab),
              f"{k}: all IDs within [0, {len(vocab) - 1}] (min {X.min()}, max {X.max()})")

    print("\n4. Padding")
    for k in SPLITS:
        X = d[f"X_{k}"]
        nonpad = X != 0
        lengths = nonpad.sum(1)
        if pad_side == "pre":   # zeros only at the start: once a word appears, no more zeros
            bad = (np.cumsum(nonpad, 1) > 0) & ~nonpad
        else:                   # zeros only at the end
            bad = (np.cumsum(nonpad[:, ::-1], 1) > 0)[:, ::-1] & ~nonpad
        check(not bad.any(1).any(), f"{k}: padding only on the '{pad_side}' side "
              f"({bad.any(1).sum()} bad rows)")
        check((lengths > 0).all(), f"{k}: no empty sequences ({(lengths == 0).sum()} empty)")
        full = (lengths == max_len).sum()
        print(f"        {k}: length min {lengths.min()}, mean {lengths.mean():.1f}, "
              f"rows filling all {max_len} slots (maybe truncated): {full}")

    print("\n5. Leakage and duplicates")
    texts = {k: set(csvs[k]["text"]) for k in SPLITS}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        n = len(texts[a] & texts[b])
        check(n == 0, f"no identical texts shared by {a} and {b} ({n} found)")
    for k in SPLITS:
        check(not csvs[k]["text"].duplicated().any(), f"{k}: no duplicate texts inside the split")
        check((csvs[k]["text"].str.strip() != "").all(), f"{k}: no empty texts")

    print("\n6. Re-encoding check (csv text -> tokens -> IDs must equal npz)")
    try:
        from preprocess import tokenize_rnn, encode
        for k in SPLITS:
            X2 = encode([tokenize_rnn(t) for t in csvs[k]["text"]], vocab, max_len)
            diff = (X2 != d[f"X_{k}"]).any(1).sum()
            check(diff == 0, f"{k}: re-encoded csv matches npz ({diff} rows differ)")
    except ImportError:
        print("  SKIP  preprocess.py not importable from here")

    print("\n7. Metadata")
    y = d["y_train"]
    counts = np.bincount(y, minlength=len(label_map))
    expected = {str(c): round(float(len(y) / (len(label_map) * counts[c])), 4)
                for c in range(len(label_map))}
    check(meta["class_weight"] == expected, f"class weights match train counts {expected}")
    oov = {k: round(float((d[f"X_{k}"] == 1).sum() / (d[f"X_{k}"] > 0).sum()), 4)
           for k in SPLITS}
    print(f"        OOV rate: {oov}  (val/test a bit above train is normal)")

    print(f"\n8. Random examples to read (train)")
    rng = np.random.default_rng(seed)
    for i in rng.choice(len(csvs["train"]), size=n_examples, replace=False):
        row = csvs["train"].iloc[i]
        words = [inv[j] for j in d["X_train"][i] if j != 0]
        print(f"\n  [{row['sentiment']}] {row['text']}")
        print(f"  -> {' '.join(words)}")

    print("\n" + ("ALL CHECKS PASSED" if not problems
                  else f"{len(problems)} PROBLEM(S):\n  - " + "\n  - ".join(problems)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="preprocessed")
    p.add_argument("--examples", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    main(a.dir, a.examples, a.seed)