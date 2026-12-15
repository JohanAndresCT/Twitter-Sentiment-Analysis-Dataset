"""
Preprocessing for the Twitter US Airline Sentiment dataset (vanilla RNN).

Reads data/raw/Tweets.csv (made by src/entrega2_rnn/download_data.py), cleans it, makes stratified
train/val/test splits, and turns the text into padded integer sequences.

Two stages, matching how the work is split:
  1. SHARED  -> clean_splits/{train,val,test}.csv   (light normalization;
                usable by any model, including a transformer)
  2. RNN     -> rnn_data.npz + vocab.json + metadata.json
                (lowercased word tokens, vocabulary built on train only,
                 padded integer sequences)

Usage:
    python src/entrega2_rnn/preprocess.py                       # uses data/raw/Tweets.csv
    python src/entrega2_rnn/preprocess.py --data archive1.zip   # a zip or folder also works
In a notebook you can also do:
    from preprocess import run; run("data/raw/Tweets.csv")
"""

import argparse
import html
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------- config
SEED = 42
VAL_SIZE = 0.15
TEST_SIZE = 0.15
MIN_FREQ = 2            # words seen fewer times in train become <oov>
LEN_PERCENTILE = 99     # max_len = this percentile of train sequence lengths
PADDING = "pre"         # "pre" keeps real words at the end -> safer for a vanilla RNN
TRUNCATING = "post"     # if a tweet is too long, cut its end
LABELS = {"negative": 0, "neutral": 1, "positive": 2}
PAD, OOV = "<pad>", "<oov>"   # ids 0 and 1


# ------------------------------------------------------- 1. shared stage
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")


def normalize_shared(text: str) -> str:
    """Light cleanup every model can use (same convention as BERTweet /
    twitter-roberta): fix HTML entities, URLs -> 'http', mentions -> '@user'.
    No lowercasing, no stopword removal."""
    text = html.unescape(text)                 # &amp; -> &, &lt; -> <
    text = URL_RE.sub("http", text)
    text = MENTION_RE.sub("@user", text)
    return re.sub(r"\s+", " ", text).strip()


def load_data(source: str) -> pd.DataFrame:
    """Accepts Tweets.csv, a folder that contains it, or the Kaggle zip."""
    source = Path(source)
    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as z, z.open("Tweets.csv") as f:
            df = pd.read_csv(f)
    else:
        if source.is_dir():
            source = source / "Tweets.csv"
        if not source.exists():
            raise FileNotFoundError(f"{source} not found - run src/entrega2_rnn/download_data.py first")
        df = pd.read_csv(source)
    return df[["tweet_id", "text", "airline_sentiment"]].rename(
        columns={"airline_sentiment": "sentiment"})


def clean_and_dedupe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["text"] = df["text"].map(normalize_shared)
    n0 = len(df)
    # Same text with different labels -> ambiguous, drop all copies.
    n_labels = df.groupby("text")["sentiment"].transform("nunique")
    df = df[n_labels == 1]
    n1 = len(df)
    # Exact duplicates (after normalization) -> keep one, so the same tweet
    # can't land in both train and test (leakage).
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    print(f"rows: {n0} -> {n1} (conflicting labels removed) "
          f"-> {len(df)} (duplicates removed)")
    df["label"] = df["sentiment"].map(LABELS)
    return df


def split(df: pd.DataFrame):
    train, temp = train_test_split(
        df, test_size=VAL_SIZE + TEST_SIZE, stratify=df["label"],
        random_state=SEED)
    val, test = train_test_split(
        temp, test_size=TEST_SIZE / (VAL_SIZE + TEST_SIZE),
        stratify=temp["label"], random_state=SEED)
    return train, val, test


# ---------------------------------------------------------- 2. RNN stage
# Tokens: @user, emoticons like :) :( ;-) :d <3, words (with apostrophes,
# e.g. don't), numbers, ! and ?, and emoji / other symbols as single tokens.
# Hashtags lose the '#' and keep the word ("#ridiculous" -> "ridiculous").
TOKEN_RE = re.compile(
    r"@user|<3|[:;=]-?[)(\]\[dpo/\\|*]|[a-z]+(?:'[a-z]+)?|\d+|[!?]"
    r"|[^\w\s.,:;\"'()\-#&/*\[\]<>=\\|]")


def tokenize_rnn(text: str) -> list[str]:
    text = text.lower()
    text = text.replace("’", "'").replace("‘", "'")   # curly ' -> '
    text = re.sub(r"[“”️‍]", "", text)    # curly quotes, emoji modifiers
    text = re.sub(r"(\D)\1{2,}", r"\1\1", text)  # "sooooo" -> "soo", "!!!!" -> "!!" (digits untouched)
    return TOKEN_RE.findall(text)


def build_vocab(token_lists) -> dict[str, int]:
    counts = Counter(t for toks in token_lists for t in toks)
    words = sorted((w for w, c in counts.items() if c >= MIN_FREQ),
                   key=lambda w: (-counts[w], w))
    return {PAD: 0, OOV: 1, **{w: i + 2 for i, w in enumerate(words)}}


def encode(token_lists, vocab, max_len) -> np.ndarray:
    X = np.zeros((len(token_lists), max_len), dtype=np.int32)   # 0 = <pad>
    for i, toks in enumerate(token_lists):
        ids = [vocab.get(t, 1) for t in toks]
        ids = ids[:max_len] if TRUNCATING == "post" else ids[-max_len:]
        if ids:
            if PADDING == "pre":
                X[i, -len(ids):] = ids
            else:
                X[i, :len(ids)] = ids
    return X


# ------------------------------------------------------------------ main
def run(data_path: str = "data/raw/Tweets.csv", out_dir: str = "preprocessed"):
    out = Path(out_dir)
    (out / "clean_splits").mkdir(parents=True, exist_ok=True)

    # Stage 1: shared
    df = clean_and_dedupe(load_data(data_path))
    splits = dict(zip(["train", "val", "test"], split(df)))
    for name, part in splits.items():
        part[["tweet_id", "text", "sentiment", "label"]].to_csv(
            out / "clean_splits" / f"{name}.csv", index=False, encoding="utf-8")
        dist = part["sentiment"].value_counts(normalize=True).round(3).to_dict()
        print(f"{name:5s}: {len(part):5d} rows  {dist}")

    # Stage 2: RNN-specific
    tokens = {k: [tokenize_rnn(t) for t in v["text"]] for k, v in splits.items()}
    vocab = build_vocab(tokens["train"])                 # train only!
    lengths = [len(t) for t in tokens["train"]]
    max_len = int(np.percentile(lengths, LEN_PERCENTILE))

    arrays = {}
    for k in splits:
        arrays[f"X_{k}"] = encode(tokens[k], vocab, max_len)
        arrays[f"y_{k}"] = splits[k]["label"].to_numpy(dtype=np.int32)
    np.savez_compressed(out / "rnn_data.npz", **arrays)

    # Class weights ("balanced"): n_samples / (n_classes * count_c)
    y = arrays["y_train"]
    counts = np.bincount(y, minlength=len(LABELS))
    class_weight = {int(c): round(float(len(y) / (len(LABELS) * counts[c])), 4)
                    for c in range(len(LABELS))}

    oov_rate = {k: round(float((arrays[f"X_{k}"] == 1).sum()
                               / max((arrays[f"X_{k}"] > 0).sum(), 1)), 4)
                for k in splits}
    meta = {
        "label_map": LABELS,
        "vocab_size": len(vocab),
        "max_len": max_len,
        "padding": PADDING, "truncating": TRUNCATING,
        "pad_id": 0, "oov_id": 1,
        "class_weight": class_weight,
        "oov_rate": oov_rate,
        "seed": SEED,
        "train_len_stats": {"mean": round(float(np.mean(lengths)), 2),
                            "p95": int(np.percentile(lengths, 95)),
                            "max": int(max(lengths))},
        "cleaning": ["html.unescape", "URLs -> 'http'", "mentions -> '@user'",
                     "drop texts with conflicting labels",
                     "drop duplicate texts (after normalization)",
                     "RNN only: lowercase, repeated chars capped at 2, "
                     f"words with < {MIN_FREQ} train occurrences -> <oov>"],
    }
    (out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=0),
                                    encoding="utf-8")
    (out / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                       encoding="utf-8")

    print(f"vocab size: {len(vocab)}  max_len: {max_len}  "
          f"class_weight: {class_weight}  oov rate: {oov_rate}")
    example = splits["train"]["text"].iloc[0]
    print("\nexample:", example)
    print("tokens: ", tokenize_rnn(example))
    print("ids:    ", arrays["X_train"][0].tolist())
    return arrays, vocab, meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/raw/Tweets.csv")
    p.add_argument("--out", default="preprocessed")
    a = p.parse_args()
    run(a.data, a.out)