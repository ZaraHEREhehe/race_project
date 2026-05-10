"""
model_b_train.py
================
STEP 3 — run this AFTER preprocessing.py and model_a_train.py.

What this file does:
  Trains all Model B components for DISTRACTOR and HINT GENERATION.

  Given a passage + question + correct answer, Model B produces:
    - 3 plausible but WRONG answer options (distractors)
    - Graduated hints that guide the reader toward the answer

  What we train:
    1. OHE Distractor Ranker   — ranks candidate words by similarity to correct answer
    2. Frequency-Based Demo    — shows top frequent words as distractors (no training needed)
    3. ML Distractor Ranker    — Logistic Regression that scores each answer option
    4. Rule-Based Hint Demo    — picks sentences by word overlap with question
    5. ML Hint Ranker          — Logistic Regression that scores each sentence as a hint

How to run:
    python src/model_b_train.py
"""

import os
import re
import numpy as np
import pandas as pd
import joblib
from collections import Counter
from sklearn.linear_model       import LogisticRegression
from sklearn.metrics            import accuracy_score, f1_score, confusion_matrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise   import cosine_similarity
from scipy.sparse import load_npz


# ─────────────────────────────────────────────
#  FOLDER PATHS
# ─────────────────────────────────────────────
DATA_PROC = "data/processed"
MODEL_DIR = "models/model_b/traditional"
os.makedirs(MODEL_DIR, exist_ok=True)


# ─────────────────────────────────────────────
#  TEXT HELPER FUNCTIONS
# ─────────────────────────────────────────────

# Words we ignore when comparing text (they carry no useful meaning)
STOP_WORDS = {
    "a","an","the","is","was","were","are","be","been","being",
    "have","has","had","do","does","did","will","would","could",
    "should","may","might","shall","can","and","but","or","nor",
    "for","so","yet","if","then","than","that","this","these",
    "those","i","you","he","she","it","we","they","me","him",
    "her","us","them","my","your","his","its","our","their",
    "in","on","at","by","to","of","from","with","about","into",
    "through","during","before","after","above","below","up","down",
    "out","off","over","under","again","further","once","not","no",
}

def clean_text(text: str) -> str:
    """Lowercases text and removes punctuation."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def tokenize(text: str) -> list:
    """Splits text into words, removing stop words."""
    return [w for w in clean_text(text).split() if w not in STOP_WORDS]

def sentences(article: str) -> list:
    """Splits an article into individual sentences (at least 4 words each)."""
    sents = re.split(r'(?<=[.!?])\s+', article.strip())
    return [s.strip() for s in sents if len(s.split()) >= 4]


# ═══════════════════════════════════════════════════════
#  DISTRACTOR APPROACH 1: OHE + Cosine Similarity Ranker
# ═══════════════════════════════════════════════════════

class OHEDistractorRanker:
    """
    Generates plausible distractors using One-Hot Encoding + Cosine Similarity.

    How it works:
      1. Build a vocabulary from the training articles
      2. For each word/phrase in the passage, compute its cosine similarity
         to the correct answer
      3. Select words that are RELATED but NOT identical to the answer
         (moderate similarity = plausible but wrong)

    Cosine similarity = measures how similar two vectors are (0=different, 1=identical)
    """

    def __init__(self, vocab_size: int = 3000):
        # CountVectorizer with binary=True is our One-Hot Encoder
        self.vectorizer = CountVectorizer(
            binary=True,
            max_features=vocab_size,
            stop_words="english",
        )
        self._fitted = False  # track if we've called fit() yet

    def fit(self, corpus: list):
        """
        Learn the vocabulary from a list of article strings.
        Must be called before generate_distractors().
        """
        self.vectorizer.fit(corpus)
        self._fitted = True
        return self

    def _extract_candidates(self, article: str, correct_answer: str) -> list:
        """
        Gets candidate words from the article that could be distractors.
        Removes the correct answer words and keeps frequent content words.
        """
        answer_words = set(tokenize(correct_answer))
        freq         = Counter(tokenize(article))  # count word frequencies

        # Keep words that are NOT in the correct answer and are longer than 2 chars
        candidates = [
            w for w, cnt in freq.items()
            if cnt >= 1 and w not in answer_words and len(w) > 2
        ]
        return candidates[:50]   # limit to top 50 for speed

    def generate_distractors(self, article: str, question: str,
                              correct_answer: str, n: int = 3) -> list:
        """
        Returns top-n distractor candidates ranked by similarity to the correct answer.

        Strategy: pick candidates with MODERATE similarity (not identical, not completely different)
        so they look plausible but are actually wrong.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before generate_distractors()")

        candidates = self._extract_candidates(article, correct_answer)
        if len(candidates) < n:
            return candidates  # not enough candidates found

        # Convert correct answer and candidates to OHE vectors
        ans_vec   = self.vectorizer.transform([clean_text(correct_answer)])
        cand_vecs = self.vectorizer.transform([clean_text(c) for c in candidates])

        # Compute cosine similarity between each candidate and the correct answer
        sims = cosine_similarity(cand_vecs, ans_vec).flatten()

        # Score: prefer moderate similarity + prefer longer candidates
        lengths = np.array([len(c.split()) for c in candidates], dtype=float)
        scores  = sims * 0.6 + (lengths / max(lengths.max(), 1)) * 0.4

        # Filter out exact matches (sim=1.0) and irrelevant candidates (sim≈0)
        valid = (sims < 0.95) & (sims > 0.01)
        if valid.sum() < n:
            valid = np.ones(len(candidates), dtype=bool)  # fallback: allow all

        # Pick top-n diverse distractors (avoid near-duplicates)
        ranked_idx = np.argsort(-scores * valid)
        selected   = []
        for i in ranked_idx:
            if not valid[i]:
                continue
            dup = False
            for s in selected:
                if sims[i] > 0.9 and sims[ranked_idx[0]] > 0.9:
                    dup = True
                    break
            if not dup:
                selected.append(candidates[i])
            if len(selected) == n:
                break

        # If we still don't have enough, pad with remaining candidates
        while len(selected) < n and len(candidates) > len(selected):
            for c in candidates:
                if c not in selected:
                    selected.append(c)
                    break

        return selected[:n]


# ═══════════════════════════════════════════════════════
#  DISTRACTOR APPROACH 2: Frequency-Based Substitution
# ═══════════════════════════════════════════════════════

def frequency_based_distractors(article: str, correct_answer: str, n: int = 3) -> list:
    """
    Simple approach: find the most frequent content words in the passage
    that are NOT the correct answer. These become the distractors.

    No training needed — just word counting!
    Works because frequent words in a passage are often important and plausible.
    """
    answer_words = set(tokenize(correct_answer))
    freq = Counter(tokenize(article))  # count all words

    # Pick the most common words that are not part of the correct answer
    distractors = [
        word for word, _ in freq.most_common(30)
        if word not in answer_words and len(word) > 3
    ]
    return distractors[:n]


# ═══════════════════════════════════════════════════════
#  DISTRACTOR APPROACH 3: ML Ranker (Logistic Regression)
# ═══════════════════════════════════════════════════════

def build_distractor_features(article: str, question: str,
                               option: str, correct_answer: str) -> list:
    """
    Creates a 6-feature vector for one answer option.

    Features:
      [0] Similarity between this option and the correct answer (word overlap)
      [1] How much of this option appears in the article
      [2] How much of this option appears in the question
      [3] How long this option is (normalised 0–1)
      [4] Is this option found verbatim in the article? (1 or 0)
      [5] Average frequency of option words in the article
    """
    art_words = set(tokenize(article))
    q_words   = set(tokenize(question))
    opt_words = set(tokenize(option))
    ans_words = set(tokenize(correct_answer))

    # Simple set-based cosine similarity
    union     = opt_words | ans_words
    intersect = opt_words & ans_words
    cos_sim   = len(intersect) / max(len(union) ** 0.5, 1)

    # Average frequency of this option's words in the article
    freq     = Counter(tokenize(article))
    avg_freq = (sum(freq.get(w, 0) for w in opt_words)
                / max(len(opt_words), 1)) / max(max(freq.values(), default=1), 1)

    return [
        cos_sim,                                               # similarity to answer
        len(opt_words & art_words) / max(len(opt_words), 1), # article overlap
        len(opt_words & q_words)   / max(len(opt_words), 1), # question overlap
        min(len(opt_words) / 10.0, 1.0),                     # option length
        1.0 if option.lower() in article.lower() else 0.0,   # found in article?
        avg_freq,                                             # word frequency
    ]


def train_distractor_ml_ranker(train_df: pd.DataFrame):
    """
    Trains a Logistic Regression to distinguish distractors from correct answers.

    For each question, we create 4 training examples (one per option):
      - label = 0  →  this option IS a distractor (wrong answer)
      - label = 1  →  this option IS the correct answer

    At inference, we rank options by "probability of being a distractor"
    and pick the top 3 as our generated distractors.

    We also compute "distractor ranker accuracy":
    How often is the top-ranked distractor candidate NOT the correct answer?
    (A higher score = the model correctly avoids picking the answer as a distractor)
    """
    print("\n[3] Training ML Distractor Ranker (Logistic Regression)...")
    X_feats, y_labels = [], []

    for _, row in train_df.iterrows():
        article        = row["article"]
        question       = row["question"]
        correct_key    = row["answer"]          # "A", "B", "C", or "D"
        correct_answer = row[correct_key]

        for opt_key in ["A", "B", "C", "D"]:
            option = row[opt_key]
            feats  = build_distractor_features(article, question, option, correct_answer)
            label  = 0 if opt_key != correct_key else 1  # 0=distractor, 1=correct
            X_feats.append(feats)
            y_labels.append(label)

    X = np.array(X_feats, dtype=np.float32)
    y = np.array(y_labels)

    model = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=500,
        random_state=42,
    )
    model.fit(X, y)

    # Standard classification metrics
    y_pred = model.predict(X)
    print(f"   Training Accuracy: {accuracy_score(y, y_pred):.4f}")
    print(f"   Training F1      : {f1_score(y, y_pred, average='macro'):.4f}")
    print(f"   Confusion Matrix (0=distractor, 1=correct):\n{confusion_matrix(y, y_pred)}")

    # Distractor ranker accuracy: for each question, does the top-ranked distractor
    # avoid being the correct answer?
    correct_count = 0
    total_count   = 0
    for i in range(0, len(X), 4):
        group_scores = model.predict_proba(X[i:i+4])[:, 0]  # probability of being distractor
        group_labels = y[i:i+4]
        top_idx      = np.argmax(group_scores)
        if group_labels[top_idx] == 0:   # top pick is a distractor (not the correct answer)
            correct_count += 1
        total_count += 1
    print(f"   Distractor Ranker Accuracy: {correct_count/max(total_count,1):.4f}")

    joblib.dump(model, f"{MODEL_DIR}/distractor_ranker.pkl")
    print(f"    Saved → {MODEL_DIR}/distractor_ranker.pkl")
    return model


# ═══════════════════════════════════════════════════════
#  HINT GENERATION — Rule-Based Extractive (no ML needed)
# ═══════════════════════════════════════════════════════

def rule_based_hints(article: str, question: str, n_hints: int = 3) -> list:
    """
    Selects the best hint sentences from the article using word overlap.

    How it works:
      1. Score each sentence by how many question words it contains
      2. Sort from LEAST relevant (general hint) to MOST relevant (specific hint)
      3. Pick n evenly-spaced sentences as graduated hints

    Hint 1: general context clue
    Hint 3: near-explicit pointer to the answer
    """
    q_words = set(tokenize(question))
    sents   = sentences(article)

    # Score each sentence by word overlap with the question
    scored = []
    for sent in sents:
        s_words = set(tokenize(sent))
        overlap = len(q_words & s_words) / max(len(q_words), 1)
        scored.append((overlap, sent))

    # Sort ascending: general (low overlap) → specific (high overlap)
    scored.sort(key=lambda x: x[0])

    # Pick n_hints evenly spaced across the sorted list
    if len(scored) <= n_hints:
        hints = [s for _, s in scored]
    else:
        step  = len(scored) // n_hints
        hints = [scored[i * step][1] for i in range(n_hints)]

    return hints


# ═══════════════════════════════════════════════════════
#  HINT GENERATION — ML-Scored Extractor
# ═══════════════════════════════════════════════════════

def sentence_features(sent: str, question: str, article: str,
                       sent_position: int, total_sents: int) -> list:
    """
    Creates a 4-feature vector for one sentence.

    Features:
      [0] How much this sentence overlaps with the question (keyword overlap)
      [1] Where this sentence appears in the article (0=start, 1=end)
      [2] How long this sentence is (normalised 0–1)
      [3] How much this sentence overlaps with the article's opening words
          (the opening words often contain the main topic)
    """
    q_words   = set(tokenize(question))
    s_words   = set(tokenize(sent))
    art_words = set(tokenize(article[:200]))   # first 200 chars ≈ topic words

    return [
        len(q_words & s_words) / max(len(q_words), 1),    # question overlap
        sent_position / max(total_sents - 1, 1),           # position in article
        min(len(s_words) / 30.0, 1.0),                     # sentence length
        len(art_words & s_words) / max(len(art_words), 1), # topic word overlap
    ]


def train_hint_ml_ranker(train_df: pd.DataFrame):
    """
    Trains a Logistic Regression to score sentences as hint candidates.

    Training logic:
      - For each sentence in the article, label it 1 if it contains any word
        from the correct answer (it's relevant), else label it 0.
      - Train the model to predict this relevance score.

    At inference, we use the model's scores to rank sentences from general to specific.
    """
    print("\n[5] Training ML Hint Ranker (Logistic Regression on sentence features)...")
    X_feats, y_labels = [], []

    for _, row in train_df.iterrows():
        article        = row["article"]
        question       = row["question"]
        correct_answer = row[row["answer"]]
        ans_words      = set(tokenize(correct_answer))

        sents = sentences(article)
        for pos, sent in enumerate(sents):
            feats   = sentence_features(sent, question, article, pos, len(sents))
            s_words = set(tokenize(sent))
            # Label: 1 if this sentence contains any word from the correct answer
            label   = 1 if ans_words & s_words else 0
            X_feats.append(feats)
            y_labels.append(label)

    X = np.array(X_feats, dtype=np.float32)
    y = np.array(y_labels)

    model = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=500,
        random_state=42,
    )
    model.fit(X, y)

    y_pred = model.predict(X)
    print(f"   Training Accuracy: {accuracy_score(y, y_pred):.4f}")
    print(f"   Training F1      : {f1_score(y, y_pred, average='macro'):.4f}")

    joblib.dump(model, f"{MODEL_DIR}/hint_ranker.pkl")
    print(f"    Saved → {MODEL_DIR}/hint_ranker.pkl")
    return model


def ml_scored_hints(article: str, question: str, hint_model,
                    n_hints: int = 3) -> list:
    """
    Uses the trained hint ranker to score and rank sentences as hints.
    Returns n_hints sentences ordered from general (low score) to specific (high score).
    """
    sents = sentences(article)
    if not sents:
        return []

    # Build features for every sentence
    feats = np.array([
        sentence_features(s, question, article, i, len(sents))
        for i, s in enumerate(sents)
    ], dtype=np.float32)

    # Get the model's relevance score for each sentence
    scores = hint_model.predict_proba(feats)[:, 1]
    ranked = np.argsort(scores)  # ascending: least relevant first

    # Pick n evenly-spaced sentences
    if len(ranked) <= n_hints:
        return [sents[i] for i in ranked]
    step  = len(ranked) // n_hints
    hints = [sents[ranked[i * step]] for i in range(n_hints)]
    return hints


# ═══════════════════════════════════════════════════════
#  EVALUATION — Distractor Precision / Recall / F1
# ═══════════════════════════════════════════════════════

def evaluate_distractors(df: pd.DataFrame, ohe_ranker: OHEDistractorRanker,
                          n_eval: int = 500):
    """
    Evaluates how well the OHE distractor ranker generates distractors.

    Gold standard: the 3 wrong answers from the RACE dataset.
    We check how many of our generated distractors match the gold ones.

    Metrics:
      - Precision: of our generated distractors, how many are real RACE distractors?
      - Recall: of the real RACE distractors, how many did we generate?
      - F1: harmonic mean of precision and recall
      - Accuracy: fraction of examples where we got at least 1 match
    """
    print("\n Evaluating Distractor Generation...")
    precision_scores = []
    recall_scores    = []

    for _, row in df.head(n_eval).iterrows():
        correct_key    = row["answer"]
        correct_answer = row[correct_key]

        # Gold distractors: the 3 wrong options from the dataset
        gold_distractors = {
            row[k].lower().strip()
            for k in ["A","B","C","D"] if k != correct_key
        }

        # Our generated distractors
        generated = ohe_ranker.generate_distractors(
            row["article"], row["question"], correct_answer, n=3
        )
        gen_set = {g.lower().strip() for g in generated}

        # Count how many generated distractors match gold ones
        hits = len(gold_distractors & gen_set)
        precision_scores.append(hits / max(len(gen_set),           1))
        recall_scores.append(   hits / max(len(gold_distractors),  1))

    prec = np.mean(precision_scores)
    rec  = np.mean(recall_scores)
    f1   = 2 * prec * rec / max(prec + rec, 1e-9)  # F1 formula, avoid division by zero
    acc  = np.mean([p > 0 for p in precision_scores])  # fraction with ≥1 match

    print(f"   Precision : {prec:.4f}")
    print(f"   Recall    : {rec:.4f}")
    print(f"   F1        : {f1:.4f}")
    print(f"   Accuracy (≥1 match): {acc:.4f}")
    return {"precision": prec, "recall": rec, "f1": f1, "accuracy": acc}


# ═══════════════════════════════════════════════════════
#  MAIN — runs when you execute: python src/model_b_train.py
# ═══════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  Model B — Distractor & Hint Generator")
    print("=" * 60)

    # Load the preprocessed DataFrames
    print("\n Loading DataFrames...")
    train_df = pd.read_pickle(f"{DATA_PROC}/train_df.pkl")
    val_df   = pd.read_pickle(f"{DATA_PROC}/val_df.pkl")
    print(f"   Train: {len(train_df):,} questions  |  Val: {len(val_df):,} questions")

    # ── 1. Train OHE Distractor Ranker ───────────────────────────────
    print("\n[1] Fitting OHE Distractor Ranker on article corpus...")
    ohe_ranker = OHEDistractorRanker(vocab_size=3000)
    ohe_ranker.fit(train_df["article"].tolist())  # learn vocab from articles

    # Demo: show distractors for the first sample
    sample         = train_df.iloc[0]
    correct_answer = sample[sample["answer"]]
    d = ohe_ranker.generate_distractors(sample["article"], sample["question"], correct_answer)
    print(f"   Sample distractors: {d}")

    # Save with joblib (NOT pickle — joblib handles numpy arrays better)
    joblib.dump(ohe_ranker, f"{MODEL_DIR}/ohe_distractor_ranker.pkl")
    print(f"    Saved → {MODEL_DIR}/ohe_distractor_ranker.pkl")

    # ── 2. Frequency-Based Demo (no training needed) ──────────────────
    print("\n[2] Frequency-Based Distractor demo (no ML needed)...")
    d2 = frequency_based_distractors(sample["article"], correct_answer)
    print(f"   Frequency distractors: {d2}")

    # ── 3. ML Distractor Ranker ────────────────────────────────────────
    dist_ranker = train_distractor_ml_ranker(train_df)

    # ── 4. Rule-Based Hints Demo ────────────────────────────────────────
    print("\n[4] Rule-Based Hint demo (no ML needed)...")
    hints = rule_based_hints(sample["article"], sample["question"])
    for i, h in enumerate(hints, 1):
        print(f"   Hint {i}: {h[:80]}...")  # show first 80 chars

    # ── 5. ML Hint Ranker ──────────────────────────────────────────────
    hint_ranker = train_hint_ml_ranker(train_df)

    # ── Evaluate distractor generation on validation set ──────────────
    metrics = evaluate_distractors(val_df, ohe_ranker, n_eval=500)

    print("\n  Model B training complete!")
    print(f"   Distractor F1 on val: {metrics['f1']:.4f}")


if __name__ == "__main__":
    main()