"""
preprocessing.py
================
Step 1 of the pipeline.
- Loads RACE dataset from HuggingFace
- Cleans text (lowercase, punctuation removal)
- Builds One-Hot Encoding (OHE) features using CountVectorizer(binary=True)
- Adds handcrafted lexical features
- Saves everything to data/processed/ for the model training scripts

Run:  python src/preprocessing.py
"""

import os
import re
import joblib
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import CountVectorizer
from scipy.sparse import hstack, save_npz, csr_matrix

# ─────────────────────────────────────────────
#  CONFIG  (change these if you want)
# ─────────────────────────────────────────────
DATA_RAW   = "data/raw"
DATA_PROC  = "data/processed"
MAX_WORDS  = 300    # words to keep from each article (articles are very long)
MAX_VOCAB  = 5000   # vocabulary size for One-Hot Encoding
# Set to None to use the full dataset; set e.g. 10_000 to train faster
TRAIN_LIMIT = None   # None = use ALL ~87 k training questions

os.makedirs(DATA_RAW,  exist_ok=True)
os.makedirs(DATA_PROC, exist_ok=True)


# ═══════════════════════════════════════════════════════
#  TEXT UTILITIES
# ═══════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    """Lowercase and strip punctuation."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def truncate(text: str, max_words: int = MAX_WORDS) -> str:
    """Keep only the first max_words words (keeps memory manageable)."""
    return " ".join(text.split()[:max_words])


# ═══════════════════════════════════════════════════════
#  DATASET → DATAFRAME
# ═══════════════════════════════════════════════════════

def split_to_df(hf_split, limit=None) -> pd.DataFrame:
    """
    HuggingFace RACE format per example:
      article   : str
      question  : str
      options   : list[str]  (length 4)
      answer    : str  ("A" | "B" | "C" | "D")
    """
    rows = []
    for i, item in enumerate(hf_split):
        if limit and i >= limit:
            break
        rows.append({
            "article":  item["article"],
            "question": item["question"],
            "A":        item["options"][0],
            "B":        item["options"][1],
            "C":        item["options"][2],
            "D":        item["options"][3],
            "answer":   item["answer"],   # "A","B","C","D"
        })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════
#  BINARY VERIFICATION EXAMPLES
# ═══════════════════════════════════════════════════════

ANSWER_TO_IDX = {"A": 0, "B": 1, "C": 2, "D": 3}

def build_binary_examples(df: pd.DataFrame):
    """
    Expand each row into 4 binary examples:
      label = 1  →  this option IS the correct answer
      label = 0  →  this option is a distractor

    Returns:
      texts : list of str   combined "article question option" strings
      y     : np.ndarray    binary labels
      q_ids : np.ndarray    which question each example belongs to (for 4-way eval)
    """
    texts, y, q_ids = [], [], []
    for q_id, row in df.iterrows():
        art   = clean_text(truncate(row["article"]))
        quest = clean_text(row["question"])
        correct_idx = ANSWER_TO_IDX[row["answer"]]

        for opt_idx, opt_key in enumerate(["A", "B", "C", "D"]):
            opt = clean_text(row[opt_key])
            # Combine all three into one string for OHE
            combined = f"{art} {quest} {opt}"
            texts.append(combined)
            y.append(1 if opt_idx == correct_idx else 0)
            q_ids.append(q_id)

    return texts, np.array(y), np.array(q_ids)


# ═══════════════════════════════════════════════════════
#  HANDCRAFTED LEXICAL FEATURES
# ═══════════════════════════════════════════════════════

def word_overlap(text_a: str, text_b: str) -> float:
    """Fraction of words in text_b that also appear in text_a."""
    set_a = set(text_a.split())
    set_b = set(text_b.split())
    return len(set_a & set_b) / max(len(set_b), 1)


def handcrafted_features(df: pd.DataFrame) -> np.ndarray:
    """
    Returns shape (4 * len(df), 4) — 4 features per (article, question, option):
      1. word overlap between article and option
      2. word overlap between question and option
      3. length of option (in words, normalised)
      4. length of question (in words, normalised)
    """
    feats = []
    for _, row in df.iterrows():
        art   = clean_text(truncate(row["article"]))
        quest = clean_text(row["question"])
        for opt_key in ["A", "B", "C", "D"]:
            opt = clean_text(row[opt_key])
            feats.append([
                word_overlap(art,   opt),
                word_overlap(quest, opt),
                min(len(opt.split())   / 50, 1.0),   # normalise to [0,1]
                min(len(quest.split()) / 30, 1.0),
            ])
    return np.array(feats, dtype=np.float32)


# ═══════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════

def run_preprocessing():
    print("=" * 60)
    print("  RACE Dataset Preprocessing")
    print("=" * 60)

    # ── 1. Load from HuggingFace ───────────────────────────────────
    # Load ALL data and do manual 80/10/10 split
    dataset = load_dataset("race", "all")
    all_data = split_to_df(dataset["train"]) + split_to_df(dataset["validation"]) + split_to_df(dataset["test"])
    # Combine all splits into one dataframe
    all_df = pd.concat([split_to_df(dataset["train"]), 
                        split_to_df(dataset["validation"]), 
                        split_to_df(dataset["test"])], ignore_index=True)

    # Shuffle and split 80/10/10
    all_df = all_df.sample(frac=1, random_state=42).reset_index(drop=True)
    n_total = len(all_df)
    n_train = int(0.80 * n_total)
    n_val = int(0.10 * n_total)


    # ── 2. Convert to Dataframes ───────────────────────────────────
    train_df = all_df[:n_train]
    val_df = all_df[n_train:n_train + n_val]
    test_df = all_df[n_train + n_val:]

    # save raw CSVs for reference / EDA notebook
    train_df.to_csv(f"{DATA_RAW}/train.csv", index=False)
    val_df.to_csv(  f"{DATA_RAW}/val.csv",   index=False)
    test_df.to_csv( f"{DATA_RAW}/test.csv",  index=False)

    print(f"   Train questions : {len(train_df):,}")
    print(f"   Val   questions : {len(val_df):,}")
    print(f"   Test  questions : {len(test_df):,}")

    # ── 3. Build binary examples ───────────────────────────────────
    print("[3/5] Expanding into binary verification examples (4x)...")
    X_train_txt, y_train, q_ids_train = build_binary_examples(train_df)
    X_val_txt,   y_val,   q_ids_val   = build_binary_examples(val_df)
    X_test_txt,  y_test,  q_ids_test  = build_binary_examples(test_df)
    print(f"   Train examples: {len(y_train):,}  (pos={y_train.sum():,})")

    # ── 4. One-Hot Encoding ────────────────────────────────────────
    print(f"[4/5] Fitting One-Hot Encoder (binary CountVectorizer, vocab={MAX_VOCAB})...")
    vectorizer = CountVectorizer(
        binary=True,              # 1 if word present, 0 if not (true OHE)
        max_features=MAX_VOCAB,
        stop_words="english",
        ngram_range=(1, 1),       # unigrams only (keeps it fast)
    )
    X_train_ohe = vectorizer.fit_transform(X_train_txt)
    X_val_ohe   = vectorizer.transform(X_val_txt)
    X_test_ohe  = vectorizer.transform(X_test_txt)

    # ── 5. Combine OHE + Handcrafted features ─────────────────────
    print("[5/5] Adding handcrafted lexical features and saving...")
    hc_train = csr_matrix(handcrafted_features(train_df))
    hc_val   = csr_matrix(handcrafted_features(val_df))
    hc_test  = csr_matrix(handcrafted_features(test_df))

    X_train = hstack([X_train_ohe, hc_train]).tocsr()
    X_val   = hstack([X_val_ohe,   hc_val  ]).tocsr()
    X_test  = hstack([X_test_ohe,  hc_test ]).tocsr()

    # ── Save ───────────────────────────────────────────────────────
    save_npz(f"{DATA_PROC}/X_train.npz",    X_train)
    save_npz(f"{DATA_PROC}/X_val.npz",      X_val)
    save_npz(f"{DATA_PROC}/X_test.npz",     X_test)
    np.save( f"{DATA_PROC}/y_train.npy",    y_train)
    np.save( f"{DATA_PROC}/y_val.npy",      y_val)
    np.save( f"{DATA_PROC}/y_test.npy",     y_test)
    np.save( f"{DATA_PROC}/q_ids_train.npy",q_ids_train)
    np.save( f"{DATA_PROC}/q_ids_val.npy",  q_ids_val)
    np.save( f"{DATA_PROC}/q_ids_test.npy", q_ids_test)

    joblib.dump(vectorizer, f"{DATA_PROC}/vectorizer.pkl")

    # Save DataFrames (needed by Model B and inference)
    train_df.to_pickle(f"{DATA_PROC}/train_df.pkl")
    val_df.to_pickle(  f"{DATA_PROC}/val_df.pkl")
    test_df.to_pickle( f"{DATA_PROC}/test_df.pkl")

    print("\n✅  Preprocessing complete!  All files saved to data/processed/")
    print(f"   Feature matrix shape: {X_train.shape}")


if __name__ == "__main__":
    run_preprocessing()
