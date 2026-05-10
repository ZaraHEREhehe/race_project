"""
model_b_train.py
================
Trains ALL Model B components:

  Distractor Generation:
    1. OHE + Cosine Similarity ranker  (primary, as required)
    2. Frequency-Based Substitution    (alternative approach)
    3. ML Ranker (Logistic Regression) trained on distractor features

  Hint Generation:
    4. Rule-Based Extractive Hints     (bag-of-words overlap)
    5. ML-Scored Hint Extractor        (Logistic Regression on sentence features)

Run AFTER preprocessing.py:
    python src/model_b_train.py
"""

import os
import re
import pickle
import numpy as np
import pandas as pd
import joblib
from collections import Counter
from sklearn.linear_model       import LogisticRegression
from sklearn.metrics            import (accuracy_score, f1_score,
                                        precision_score, recall_score,
                                        confusion_matrix)
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise   import cosine_similarity
from scipy.sparse import load_npz

# ─────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────
DATA_PROC  = "data/processed"
MODEL_DIR  = "models/model_b/traditional"
os.makedirs(MODEL_DIR, exist_ok=True)

# ─────────────────────────────────────────────
#  TEXT UTILITIES  (same as preprocessing.py)
# ─────────────────────────────────────────────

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
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def tokenize(text: str) -> list:
    return [w for w in clean_text(text).split() if w not in STOP_WORDS]

def sentences(article: str) -> list:
    """Split article into sentences (simple rule-based)."""
    sents = re.split(r'(?<=[.!?])\s+', article.strip())
    return [s.strip() for s in sents if len(s.split()) >= 4]


# ═══════════════════════════════════════════════════════
#  DISTRACTOR APPROACH 1: OHE + Cosine Similarity
# ═══════════════════════════════════════════════════════

class OHEDistractorRanker:
    """
    Ranks candidate distractor phrases from the passage using OHE vectors
    and cosine similarity to the correct answer.

    Good distractors:  semantically related (moderate similarity) 
                       but NOT identical to the correct answer.
    """

    def __init__(self, vocab_size: int = 3000):
        self.vectorizer = CountVectorizer(
            binary=True,
            max_features=vocab_size,
            stop_words="english",
        )
        self._fitted = False

    def fit(self, corpus: list):
        """corpus: list of article strings."""
        self.vectorizer.fit(corpus)
        self._fitted = True
        return self

    def _extract_candidates(self, article: str, correct_answer: str) -> list:
        """
        Extract candidate single words and short phrases from the article.
        Exclude the correct answer words.
        """
        answer_words = set(tokenize(correct_answer))
        words = tokenize(article)
        freq  = Counter(words)

        # Keep content words that appear at least twice
        candidates = [
            w for w, cnt in freq.items()
            if cnt >= 1 and w not in answer_words and len(w) > 2
        ]
        return candidates[:50]   # limit for speed

    def generate_distractors(self, article: str, question: str,
                              correct_answer: str, n: int = 3) -> list:
        """Return top-n distractor candidates."""
        if not self._fitted:
            raise RuntimeError("Call fit() before generate_distractors()")

        candidates = self._extract_candidates(article, correct_answer)
        if len(candidates) < n:
            return candidates   # not enough candidates

        # Vectorise correct answer and each candidate
        ans_vec   = self.vectorizer.transform([clean_text(correct_answer)])
        cand_vecs = self.vectorizer.transform([clean_text(c) for c in candidates])

        # Cosine similarity: we want candidates moderately similar (plausible)
        sims = cosine_similarity(cand_vecs, ans_vec).flatten()

        # Score: prefer moderate similarity (0.05–0.5) + prefer longer candidates
        lengths = np.array([len(c.split()) for c in candidates], dtype=float)
        scores  = sims * 0.6 + (lengths / max(lengths.max(), 1)) * 0.4

        # Remove exact matches (sim=1.0) and near-zero similarity
        valid = (sims < 0.95) & (sims > 0.01)
        if valid.sum() < n:
            valid = np.ones(len(candidates), dtype=bool)   # fallback

        ranked_idx = np.argsort(-scores * valid)
        # Ensure diversity: don't pick very similar candidates
        selected   = []
        for i in ranked_idx:
            if not valid[i]:
                continue
            # Avoid near-duplicates among selected distractors
            dup = False
            for s in selected:
                if sims[i] > 0.9 and sims[ranked_idx[0]] > 0.9:
                    dup = True
                    break
            if not dup:
                selected.append(candidates[i])
            if len(selected) == n:
                break

        # Pad if necessary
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
    Identify high-frequency content words in the passage.
    Substitute: return frequent words that are NOT the correct answer.
    """
    answer_words = set(tokenize(correct_answer))
    freq = Counter(tokenize(article))

    distractors = [
        word for word, _ in freq.most_common(30)
        if word not in answer_words and len(word) > 3
    ]
    return distractors[:n]


# ═══════════════════════════════════════════════════════
#  DISTRACTOR APPROACH 3: ML Ranker (trained on RACE data)
# ═══════════════════════════════════════════════════════

def build_distractor_features(article: str, question: str,
                               option: str, correct_answer: str) -> list:
    """
    Feature vector for distractor ML ranker:
      [0] cosine similarity of option to correct_answer (OHE-based, simple)
      [1] word overlap: option ∩ article / len(option)
      [2] word overlap: option ∩ question / len(option)
      [3] option length (normalised)
      [4] is option IN the article? (1 if yes)
      [5] frequency of option words in article
    """
    art_words  = set(tokenize(article))
    q_words    = set(tokenize(question))
    opt_words  = set(tokenize(option))
    ans_words  = set(tokenize(correct_answer))

    # Simple cosine via binary sets
    union     = opt_words | ans_words
    intersect = opt_words & ans_words
    cos_sim   = len(intersect) / max(len(union) ** 0.5, 1)

    freq = Counter(tokenize(article))
    avg_freq = (sum(freq.get(w, 0) for w in opt_words)
                / max(len(opt_words), 1)) / max(max(freq.values(), default=1), 1)

    return [
        cos_sim,
        len(opt_words & art_words) / max(len(opt_words), 1),
        len(opt_words & q_words)   / max(len(opt_words), 1),
        min(len(opt_words) / 10.0, 1.0),
        1.0 if option.lower() in article.lower() else 0.0,
        avg_freq,
    ]


def train_distractor_ml_ranker(train_df: pd.DataFrame):
    """
    Build binary training data:
      label = 0  → this option is a WRONG answer (it IS a real distractor)
      label = 1  → this option is the CORRECT answer (not a distractor)
    We want the ranker to score distractors highly (label=0).
    """
    print("\n[3] Training ML Distractor Ranker (Logistic Regression)...")
    X_feats, y_labels = [], []

    for _, row in train_df.iterrows():
        article        = row["article"]
        question       = row["question"]
        correct_key    = row["answer"]   # "A","B","C","D"
        correct_answer = row[correct_key]

        for opt_key in ["A", "B", "C", "D"]:
            option = row[opt_key]
            feats  = build_distractor_features(article, question, option, correct_answer)
            label  = 0 if opt_key != correct_key else 1  # 0 = distractor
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

    # Quick self-evaluation
    y_pred = model.predict(X)
    print(f"   Training Accuracy: {accuracy_score(y, y_pred):.4f}")
    print(f"   Training F1      : {f1_score(y, y_pred, average='macro'):.4f}")

    cm = confusion_matrix(y, y_pred)
    print(f"   Confusion Matrix (0=distractor, 1=correct):\n{cm}")
    
    # Distractor ranker accuracy: top-ranked option per question is NOT correct answer
    correct_count = 0
    total_count   = 0
    for i in range(0, len(X), 4):
        group_scores = model.predict_proba(X[i:i+4])[:, 0]  # prob of being distractor
        group_labels = y[i:i+4]
        top_idx      = np.argmax(group_scores)
        if group_labels[top_idx] == 0:   # top pick is a distractor (not correct)
            correct_count += 1
        total_count += 1
    print(f"   Distractor Ranker Accuracy: {correct_count/max(total_count,1):.4f}")
   
    joblib.dump(model, f"{MODEL_DIR}/distractor_ranker.pkl")
    print(f"   💾 Saved → {MODEL_DIR}/distractor_ranker.pkl")
    return model


# ═══════════════════════════════════════════════════════
#  HINT GENERATION — Rule-Based Extractive
# ═══════════════════════════════════════════════════════

def rule_based_hints(article: str, question: str, n_hints: int = 3) -> list:
    """
    Score each sentence by word overlap with the question.
    Return top-n as graduated hints (most general → most specific).
    Hint 1: lowest overlap (general), Hint 3: highest overlap (near-explicit).
    """
    q_words = set(tokenize(question))
    sents   = sentences(article)

    scored = []
    for sent in sents:
        s_words = set(tokenize(sent))
        overlap = len(q_words & s_words) / max(len(q_words), 1)
        scored.append((overlap, sent))

    scored.sort(key=lambda x: x[0])   # ascending: general → specific

    # Pick n_hints spread across the ranked list
    if len(scored) <= n_hints:
        hints = [s for _, s in scored]
    else:
        step  = len(scored) // n_hints
        hints = [scored[i * step][1] for i in range(n_hints)]

    return hints


# ═══════════════════════════════════════════════════════
#  HINT GENERATION — ML Scored
# ═══════════════════════════════════════════════════════

def sentence_features(sent: str, question: str, article: str,
                       sent_position: int, total_sents: int) -> list:
    """
    Features for ML hint ranker:
      [0] keyword overlap between sentence and question
      [1] relative position in article (0=start, 1=end)
      [2] sentence length (normalised)
      [3] keyword overlap between sentence and article title proxy (first sent)
    """
    q_words    = set(tokenize(question))
    s_words    = set(tokenize(sent))
    art_words  = set(tokenize(article[:200]))   # proxy for topic words

    return [
        len(q_words & s_words) / max(len(q_words), 1),
        sent_position / max(total_sents - 1, 1),
        min(len(s_words) / 30.0, 1.0),
        len(art_words & s_words) / max(len(art_words), 1),
    ]


def train_hint_ml_ranker(train_df: pd.DataFrame):
    """
    Binary classification: does this sentence contain key information
    relevant to the question? (Proxy: sentences that contain correct-answer words = 1)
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
            feats = sentence_features(sent, question, article, pos, len(sents))
            # Label: 1 if sentence contains any word from the correct answer
            s_words = set(tokenize(sent))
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
    print(f"   💾 Saved → {MODEL_DIR}/hint_ranker.pkl")
    return model


def ml_scored_hints(article: str, question: str, hint_model,
                    n_hints: int = 3) -> list:
    """
    Use the trained hint_ranker to score each sentence and return
    the top-n as graduated hints (ordered general → specific).
    """
    sents = sentences(article)
    if not sents:
        return []

    feats = np.array([
        sentence_features(s, question, article, i, len(sents))
        for i, s in enumerate(sents)
    ], dtype=np.float32)

    scores = hint_model.predict_proba(feats)[:, 1]
    ranked = np.argsort(scores)   # ascending (most general first)

    if len(ranked) <= n_hints:
        return [sents[i] for i in ranked]
    step  = len(ranked) // n_hints
    hints = [sents[ranked[i * step]] for i in range(n_hints)]
    return hints


# ═══════════════════════════════════════════════════════
#  EVALUATION
# ═══════════════════════════════════════════════════════

def evaluate_distractors(df: pd.DataFrame, ohe_ranker: OHEDistractorRanker,
                          n_eval: int = 500):
    """
    Precision, Recall, F1 for distractor generation.
    Gold distractors = the 3 wrong options from the RACE dataset.
    """
    print("\n📊 Evaluating Distractor Generation...")
    precision_scores = []
    recall_scores    = []

    for _, row in df.head(n_eval).iterrows():
        correct_key    = row["answer"]
        correct_answer = row[correct_key]
        gold_distractors = {
            row[k].lower().strip()
            for k in ["A","B","C","D"] if k != correct_key
        }

        generated = ohe_ranker.generate_distractors(
            row["article"], row["question"], correct_answer, n=3
        )
        gen_set   = {g.lower().strip() for g in generated}

        hits = len(gold_distractors & gen_set)
        precision_scores.append(hits / max(len(gen_set),  1))
        recall_scores.append(   hits / max(len(gold_distractors), 1))

    prec = np.mean(precision_scores)
    rec  = np.mean(recall_scores)
    f1   = 2 * prec * rec / max(prec + rec, 1e-9)
    acc  = np.mean([p > 0 for p in precision_scores])   # % of examples with ≥1 hit

    print(f"   Precision : {prec:.4f}")
    print(f"   Recall    : {rec:.4f}")
    print(f"   F1        : {f1:.4f}")
    print(f"   Accuracy (≥1 match): {acc:.4f}")
    return {"precision": prec, "recall": rec, "f1": f1, "accuracy": acc}


# ═══════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  Model B — Distractor & Hint Generator")
    print("=" * 60)

    # Load DataFrames (created by preprocessing.py)
    print("\n📂 Loading DataFrames...")
    train_df = pd.read_pickle(f"{DATA_PROC}/train_df.pkl")
    val_df   = pd.read_pickle(f"{DATA_PROC}/val_df.pkl")
    print(f"   Train: {len(train_df):,}  |  Val: {len(val_df):,}")

    # ── 1. OHE Distractor Ranker ─────────────────────────────────────
    print("\n[1] Fitting OHE Distractor Ranker on article corpus...")
    ohe_ranker = OHEDistractorRanker(vocab_size=3000)
    ohe_ranker.fit(train_df["article"].tolist())

    # Demo
    sample = train_df.iloc[0]
    correct_answer = sample[sample["answer"]]
    d = ohe_ranker.generate_distractors(
        sample["article"], sample["question"], correct_answer
    )
    print(f"   Sample distractors: {d}")

    # Use joblib (NOT pickle) so inference.py can load it without '\x05' errors
    joblib.dump(ohe_ranker, f"{MODEL_DIR}/ohe_distractor_ranker.pkl")
    print(f"   💾 Saved → {MODEL_DIR}/ohe_distractor_ranker.pkl")

    # ── 2. Frequency-Based (demo) ─────────────────────────────────────
    print("\n[2] Frequency-Based Distractor demo...")
    d2 = frequency_based_distractors(sample["article"], correct_answer)
    print(f"   Frequency distractors: {d2}")

    # ── 3. ML Distractor Ranker ────────────────────────────────────────
    dist_ranker = train_distractor_ml_ranker(train_df)

    # ── 4. Rule-Based Hints (demo) ─────────────────────────────────────
    print("\n[4] Rule-Based Hint demo...")
    hints = rule_based_hints(sample["article"], sample["question"])
    for i, h in enumerate(hints, 1):
        print(f"   Hint {i}: {h[:80]}...")

    # ── 5. ML Hint Ranker ──────────────────────────────────────────────
    hint_ranker = train_hint_ml_ranker(train_df)

    # ── Evaluation ─────────────────────────────────────────────────────
    metrics = evaluate_distractors(val_df, ohe_ranker, n_eval=500)

    print("\n✅  Model B training complete!")
    print(f"   Distractor F1 on val: {metrics['f1']:.4f}")


if __name__ == "__main__":
    main()
