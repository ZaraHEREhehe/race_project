"""
preprocessing.py
================
STEP 1 of the pipeline — run this FIRST before anything else.

What this file does:
  1. Loads the RACE reading comprehension dataset from HuggingFace
  2. Cleans the text (lowercase, remove punctuation)
  3. Converts each question into 4 binary examples (one per answer option)
  4. Builds One-Hot Encoding (OHE) features using CountVectorizer
  5. Adds simple hand-crafted word-overlap features
  6. Saves everything to data/processed/ so training scripts can use it

How to run:
    python src/preprocessing.py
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
#  SETTINGS  (change these if you want)
# ─────────────────────────────────────────────

DATA_RAW  = "data/raw"       # folder for original CSV files
DATA_PROC = "data/processed" # folder for processed feature matrices

MAX_WORDS = 300   # we only keep the first 300 words of each article (saves memory)
MAX_VOCAB = 5000  # vocabulary size for One-Hot Encoding

# Create folders if they don't exist
os.makedirs(DATA_RAW,  exist_ok=True)
os.makedirs(DATA_PROC, exist_ok=True)


# ═══════════════════════════════════════════════════════
#  TEXT HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    """
    Makes text lowercase and removes punctuation.
    Example: "Hello, World!" → "hello world"
    """
    text = text.lower()                        # make everything lowercase
    text = re.sub(r"[^a-z0-9\s]", " ", text)  # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()   # remove extra spaces
    return text


def truncate(text: str, max_words: int = MAX_WORDS) -> str:
    """
    Keeps only the first max_words words of a text.
    Articles are very long — we truncate to save memory.
    Example: truncate("a b c d e", max_words=3) → "a b c"
    """
    return " ".join(text.split()[:max_words])


# ═══════════════════════════════════════════════════════
#  DATASET LOADING
# ═══════════════════════════════════════════════════════

def split_to_df(hf_split, limit=None) -> pd.DataFrame:
    """
    Converts a HuggingFace RACE dataset split into a Pandas DataFrame.

    Each RACE example has:
      - article  : the reading passage
      - question : the question
      - options  : list of 4 answer choices [A, B, C, D]
      - answer   : correct answer letter ("A", "B", "C", or "D")
    """
    rows = []
    for i, item in enumerate(hf_split):
        if limit and i >= limit:
            break  # stop early if a limit is set
        rows.append({
            "article":  item["article"],
            "question": item["question"],
            "A":        item["options"][0],
            "B":        item["options"][1],
            "C":        item["options"][2],
            "D":        item["options"][3],
            "answer":   item["answer"],   # correct answer: "A", "B", "C", or "D"
        })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════
#  BINARY EXAMPLE BUILDER
# ═══════════════════════════════════════════════════════

# Maps answer letters to index numbers
ANSWER_TO_IDX = {"A": 0, "B": 1, "C": 2, "D": 3}

def build_binary_examples(df: pd.DataFrame):
    """
    Expands each question into 4 binary training examples (one per answer option).

    For each question we create 4 rows:
      - label = 1  →  this option IS the correct answer
      - label = 0  →  this option is a wrong answer (distractor)

    The feature for each example is: article + question + option combined into one string.

    Returns:
      texts : list of combined strings
      y     : numpy array of labels (0 or 1)
      q_ids : numpy array of question IDs (so we know which 4 rows belong together)
    """
    texts, y, q_ids = [], [], []

    for q_id, row in df.iterrows():
        art   = clean_text(truncate(row["article"]))  # clean the article
        quest = clean_text(row["question"])            # clean the question
        correct_idx = ANSWER_TO_IDX[row["answer"]]    # index of correct answer (0-3)

        # Loop over all 4 options
        for opt_idx, opt_key in enumerate(["A", "B", "C", "D"]):
            opt      = clean_text(row[opt_key])
            combined = f"{art} {quest} {opt}"  # combine all 3 into one string
            texts.append(combined)
            y.append(1 if opt_idx == correct_idx else 0)  # 1=correct, 0=wrong
            q_ids.append(q_id)  # track which question this belongs to

    return texts, np.array(y), np.array(q_ids)


# ═══════════════════════════════════════════════════════
#  HAND-CRAFTED FEATURES
# ═══════════════════════════════════════════════════════

def word_overlap(text_a: str, text_b: str) -> float:
    """
    Measures how many words in text_b also appear in text_a.
    Returns a fraction between 0.0 (no overlap) and 1.0 (full overlap).
    Example: overlap("cat sat mat", "cat dog") → 0.5 (1 out of 2 words match)
    """
    set_a = set(text_a.split())
    set_b = set(text_b.split())
    return len(set_a & set_b) / max(len(set_b), 1)  # avoid division by zero


def handcrafted_features(df: pd.DataFrame) -> np.ndarray:
    """
    Creates 4 simple numeric features for each (article, question, option) triple.

    Features:
      [0] How much the article and option overlap in words
      [1] How much the question and option overlap in words
      [2] Length of the option (normalised to 0–1)
      [3] Length of the question (normalised to 0–1)

    Returns shape: (4 * number_of_questions, 4)
    """
    feats = []
    for _, row in df.iterrows():
        art   = clean_text(truncate(row["article"]))
        quest = clean_text(row["question"])

        for opt_key in ["A", "B", "C", "D"]:
            opt = clean_text(row[opt_key])
            feats.append([
                word_overlap(art,   opt),                    # article ↔ option overlap
                word_overlap(quest, opt),                    # question ↔ option overlap
                min(len(opt.split())   / 50, 1.0),          # option length (capped at 1)
                min(len(quest.split()) / 30, 1.0),          # question length (capped at 1)
            ])
    return np.array(feats, dtype=np.float32)


# ═══════════════════════════════════════════════════════
#  MAIN — runs when you execute: python src/preprocessing.py
# ═══════════════════════════════════════════════════════

def run_preprocessing():
    print("=" * 60)
    print("  RACE Dataset Preprocessing")
    print("=" * 60)

    # ── Step 1: Load the dataset from HuggingFace ──────────────────
    print("[1/5] Loading RACE dataset from HuggingFace...")
    dataset = load_dataset("race", "all")

    # Combine all splits (train + validation + test) into one big dataframe
    all_df = pd.concat([
        split_to_df(dataset["train"]),
        split_to_df(dataset["validation"]),
        split_to_df(dataset["test"]),
    ], ignore_index=True)

    # Shuffle the data randomly (seed=42 makes it reproducible)
    all_df = all_df.sample(frac=1, random_state=42).reset_index(drop=True)

    # ── Step 2: Split into train / val / test (80% / 10% / 10%) ───
    print("[2/5] Splitting into train/val/test sets (80/10/10)...")
    n_total = len(all_df)
    n_train = int(0.80 * n_total)   # 80% for training
    n_val   = int(0.10 * n_total)   # 10% for validation

    train_df = all_df[:n_train]
    val_df   = all_df[n_train : n_train + n_val]
    test_df  = all_df[n_train + n_val:]

    # Save raw CSVs so you can open them in Excel or inspect them
    train_df.to_csv(f"{DATA_RAW}/train.csv", index=False)
    val_df.to_csv(  f"{DATA_RAW}/val.csv",   index=False)
    test_df.to_csv( f"{DATA_RAW}/test.csv",  index=False)

    print(f"   Train: {len(train_df):,} questions")
    print(f"   Val:   {len(val_df):,} questions")
    print(f"   Test:  {len(test_df):,} questions")

    # ── Step 3: Build binary examples (4 per question) ─────────────
    print("[3/5] Expanding into binary examples (4 per question)...")
    X_train_txt, y_train, q_ids_train = build_binary_examples(train_df)
    X_val_txt,   y_val,   q_ids_val   = build_binary_examples(val_df)
    X_test_txt,  y_test,  q_ids_test  = build_binary_examples(test_df)
    print(f"   Train examples: {len(y_train):,}  (correct answers: {y_train.sum():,})")

    # ── Step 4: One-Hot Encoding ────────────────────────────────────
    # binary=True means each word is either present (1) or not (0)
    print(f"[4/5] Building One-Hot Encoding features (vocab size = {MAX_VOCAB})...")
    vectorizer = CountVectorizer(
        binary=True,              # 1 if word present, 0 if absent (true OHE)
        max_features=MAX_VOCAB,   # only keep the top 5000 most common words
        stop_words="english",     # ignore very common words like "the", "is"
        ngram_range=(1, 1),       # unigrams only (single words)
    )
    X_train_ohe = vectorizer.fit_transform(X_train_txt)  # learn vocab from training data
    X_val_ohe   = vectorizer.transform(X_val_txt)        # apply same vocab to val
    X_test_ohe  = vectorizer.transform(X_test_txt)       # apply same vocab to test

    # ── Step 5: Add hand-crafted features and save ─────────────────
    print("[5/5] Adding hand-crafted features and saving to disk...")
    hc_train = csr_matrix(handcrafted_features(train_df))
    hc_val   = csr_matrix(handcrafted_features(val_df))
    hc_test  = csr_matrix(handcrafted_features(test_df))

    # Combine OHE features + hand-crafted features side by side
    X_train = hstack([X_train_ohe, hc_train]).tocsr()
    X_val   = hstack([X_val_ohe,   hc_val  ]).tocsr()
    X_test  = hstack([X_test_ohe,  hc_test ]).tocsr()

    # Save feature matrices (sparse format — saves disk space)
    save_npz(f"{DATA_PROC}/X_train.npz",     X_train)
    save_npz(f"{DATA_PROC}/X_val.npz",       X_val)
    save_npz(f"{DATA_PROC}/X_test.npz",      X_test)

    # Save labels and question IDs
    np.save(f"{DATA_PROC}/y_train.npy",      y_train)
    np.save(f"{DATA_PROC}/y_val.npy",        y_val)
    np.save(f"{DATA_PROC}/y_test.npy",       y_test)
    np.save(f"{DATA_PROC}/q_ids_train.npy",  q_ids_train)
    np.save(f"{DATA_PROC}/q_ids_val.npy",    q_ids_val)
    np.save(f"{DATA_PROC}/q_ids_test.npy",   q_ids_test)

    # Save the vectorizer (we need it later at inference time)
    joblib.dump(vectorizer, f"{DATA_PROC}/vectorizer.pkl")

    # Save DataFrames (needed by Model B training and inference)
    train_df.to_pickle(f"{DATA_PROC}/train_df.pkl")
    val_df.to_pickle(  f"{DATA_PROC}/val_df.pkl")
    test_df.to_pickle( f"{DATA_PROC}/test_df.pkl")

    print("\n Preprocessing complete! All files saved to data/processed/")
    print(f"   Final feature matrix shape: {X_train.shape}")
    print("   (rows = training examples, columns = OHE features + 4 hand-crafted)")


if __name__ == "__main__":
    run_preprocessing()