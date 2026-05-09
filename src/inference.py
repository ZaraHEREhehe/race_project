"""
inference.py
============
Unified API that loads all saved models and exposes simple functions
used by the Streamlit UI (app.py).

Functions:
  verify_answer(article, question, option)   -> (label, confidence)
  predict_best_answer(article, question, options) -> (best_option, scores)
  generate_distractors(article, question, answer) -> list of 3 distractors
  generate_hints(article, question)          -> list of 3 hints
  generate_question(article)                 -> question string (template-based)
"""

import re
import pickle
import numpy as np
import joblib
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity

# ─────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────
DATA_PROC    = "data/processed"
MODEL_A_DIR  = "models/model_a/traditional"
MODEL_B_DIR  = "models/model_b/traditional"

# ─────────────────────────────────────────────
#  TEXT UTILITIES  (shared across files)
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
    sents = re.split(r'(?<=[.!?])\s+', article.strip())
    return [s.strip() for s in sents if len(s.split()) >= 4]

def truncate(text: str, max_words: int = 300) -> str:
    return " ".join(text.split()[:max_words])

# ═══════════════════════════════════════════════════════
#  OHEDistractorRanker CLASS (FIXES THE ERROR)
# ═══════════════════════════════════════════════════════

class OHEDistractorRanker:
    def __init__(self, vocab_size=3000):
        self.vectorizer = None
        self.vocab_size = vocab_size
    
    def generate_distractors(self, article, question, correct_answer, n=3):
        if self.vectorizer is None:
            answer_words = set(tokenize(correct_answer))
            freq = Counter(tokenize(article))
            return [w for w, _ in freq.most_common(30) if w not in answer_words and len(w) > 3][:n]
        
        answer_words = set(tokenize(correct_answer))
        words = tokenize(article)
        freq = Counter(words)
        
        candidates = [w for w, cnt in freq.items() if cnt >= 1 and w not in answer_words and len(w) > 2][:50]
        
        if len(candidates) < n:
            return candidates
        
        ans_vec = self.vectorizer.transform([clean_text(correct_answer)])
        cand_vecs = self.vectorizer.transform([clean_text(c) for c in candidates])
        sims = cosine_similarity(cand_vecs, ans_vec).flatten()
        
        valid = (sims < 0.95) & (sims > 0.01)
        if valid.sum() < n:
            valid = np.ones(len(candidates), dtype=bool)
        
        ranked_idx = np.argsort(-sims * valid)
        selected = []
        for i in ranked_idx:
            if valid[i] and candidates[i] not in selected:
                selected.append(candidates[i])
            if len(selected) == n:
                break
        
        return selected[:n]

# ═══════════════════════════════════════════════════════
#  MODEL LOADER  (lazy – loads once, caches in memory)
# ═══════════════════════════════════════════════════════

_cache = {}

def _load(key: str, path: str):
    if key not in _cache:
        try:
            if path.endswith(".pkl"):
                with open(path, "rb") as f:
                    _cache[key] = pickle.load(f)
            else:
                _cache[key] = joblib.load(path)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"❌ Model file not found: {path}\n"
                "   Please run preprocessing.py → model_a_train.py → model_b_train.py first."
            )
    return _cache[key]


def load_all_models():
    """Pre-load all models into memory (call once at app startup)."""
    print("🔄 Loading models...")
    _load("vectorizer",        f"{DATA_PROC}/vectorizer.pkl")
    _load("ensemble",          f"{MODEL_A_DIR}/ensemble.pkl")
    _load("ohe_ranker",        f"{MODEL_B_DIR}/ohe_distractor_ranker.pkl")
    _load("dist_ranker",       f"{MODEL_B_DIR}/distractor_ranker.pkl")
    _load("hint_ranker",       f"{MODEL_B_DIR}/hint_ranker.pkl")
    print("✅ All models loaded!")


# ═══════════════════════════════════════════════════════
#  MODEL A — ANSWER VERIFICATION
# ═══════════════════════════════════════════════════════

def _ohe_features(article: str, question: str, option: str) -> object:
    """Compute OHE + handcrafted features for a single (article, q, opt) triple."""
    from scipy.sparse import hstack, csr_matrix

    vect     = _load("vectorizer", f"{DATA_PROC}/vectorizer.pkl")
    combined = f"{clean_text(truncate(article))} {clean_text(question)} {clean_text(option)}"
    ohe_vec  = vect.transform([combined])

    # Handcrafted features
    art_words = set(tokenize(article))
    q_words   = set(tokenize(question))
    opt_words = set(tokenize(option))

    def overlap(a, b): return len(a & b) / max(len(b), 1)

    hc = csr_matrix([[
        overlap(art_words, opt_words),
        overlap(q_words,   opt_words),
        min(len(opt_words)  / 50, 1.0),
        min(len(q_words)    / 30, 1.0),
    ]])
    return hstack([ohe_vec, hc])


def verify_answer(article: str, question: str, option: str) -> tuple:
    """
    Predict whether `option` is the correct answer to `question` given `article`.

    Returns:
      label      : 1 (correct) or 0 (incorrect)
      confidence : float  probability of being correct [0..1]
    """
    ensemble = _load("ensemble", f"{MODEL_A_DIR}/ensemble.pkl")
    X = _ohe_features(article, question, option)

    probs = []
    for name, model in ensemble.items():
        p = model.predict_proba(X)[:, 1][0]
        probs.append(p)
    confidence = float(np.mean(probs))
    label      = 1 if confidence >= 0.5 else 0
    return label, confidence


def predict_best_answer(article: str, question: str,
                         options: dict) -> tuple:
    """
    Given options = {"A": "...", "B": "...", "C": "...", "D": "..."},
    return the key ("A"/"B"/"C"/"D") with highest confidence + all scores.

    Returns:
      best_key : str
      scores   : dict  {key: confidence}
    """
    ensemble = _load("ensemble", f"{MODEL_A_DIR}/ensemble.pkl")
    scores   = {}

    for key, opt_text in options.items():
        X = _ohe_features(article, question, opt_text)
        probs = [m.predict_proba(X)[:, 1][0] for m in ensemble.values()]
        scores[key] = float(np.mean(probs))

    best_key = max(scores, key=scores.get)
    return best_key, scores


# ═══════════════════════════════════════════════════════
#  MODEL B — DISTRACTOR GENERATION
# ═══════════════════════════════════════════════════════

def generate_distractors(article: str, question: str,
                          correct_answer: str, n: int = 3) -> list:
    """
    Generate n plausible-but-wrong answer options using:
      1. OHE + cosine similarity ranker (primary)
      2. Frequency-based fallback if primary gives < n results
    """
    ohe_ranker = _load("ohe_ranker", f"{MODEL_B_DIR}/ohe_distractor_ranker.pkl")

    distractors = ohe_ranker.generate_distractors(
        article, question, correct_answer, n=n
    )

    # Fallback: frequency-based
    if len(distractors) < n:
        ans_words = set(tokenize(correct_answer))
        freq      = Counter(tokenize(article))
        extras    = [
            w for w, _ in freq.most_common(20)
            if w not in ans_words and w not in distractors and len(w) > 3
        ]
        distractors += extras[: n - len(distractors)]

    return distractors[:n]


# ═══════════════════════════════════════════════════════
#  MODEL B — HINT GENERATION
# ═══════════════════════════════════════════════════════

def _sentence_features(sent: str, question: str,
                        article: str, pos: int, total: int) -> list:
    q_words   = set(tokenize(question))
    s_words   = set(tokenize(sent))
    art_words = set(tokenize(article[:200]))
    return [
        len(q_words & s_words) / max(len(q_words), 1),
        pos / max(total - 1, 1),
        min(len(s_words) / 30.0, 1.0),
        len(art_words & s_words) / max(len(art_words), 1),
    ]


def generate_hints(article: str, question: str, n_hints: int = 3) -> list:
    """
    Return n_hints sentences from the article as graduated hints.
    Hint 1: most general  →  Hint n: most specific (highest relevance to question).
    Uses ML hint ranker; falls back to rule-based if model unavailable.
    """
    sents = sentences(article)
    if not sents:
        return ["Please read the article carefully."]

    try:
        hint_model = _load("hint_ranker", f"{MODEL_B_DIR}/hint_ranker.pkl")
        feats = np.array([
            _sentence_features(s, question, article, i, len(sents))
            for i, s in enumerate(sents)
        ], dtype=np.float32)
        scores = hint_model.predict_proba(feats)[:, 1]
        ranked = np.argsort(scores)   # ascending: general → specific
    except Exception:
        # Fallback: sort by keyword overlap
        q_words = set(tokenize(question))
        scores  = [len(set(tokenize(s)) & q_words) / max(len(q_words), 1)
                   for s in sents]
        ranked  = np.argsort(scores)

    if len(ranked) <= n_hints:
        return [sents[i] for i in ranked]

    step  = max(len(ranked) // n_hints, 1)
    hints = [sents[ranked[min(i * step, len(ranked) - 1)]] for i in range(n_hints)]
    return hints


# ═══════════════════════════════════════════════════════
#  TEMPLATE-BASED QUESTION GENERATION
# ═══════════════════════════════════════════════════════

WH_TEMPLATES = [
    ("who",   "Who {verb} {rest}?"),
    ("what",  "What {verb} {rest}?"),
    ("when",  "When {verb} {rest}?"),
    ("where", "Where {verb} {rest}?"),
    ("why",   "Why {verb} {rest}?"),
    ("how",   "How {verb} {rest}?"),
]

def generate_question(article: str) -> str:
    """
    Template-based question generation:
    1. Extract the most informative sentence (highest unique content-word count)
    2. Convert it into a Wh- question using a simple heuristic
    """
    sents = sentences(article)
    if not sents:
        return "What is the main idea of the passage?"

    # Score: unique content words  (most informative = most content words)
    def score(s):
        return len(set(tokenize(s)))

    best_sent = max(sents, key=score)
    words     = best_sent.split()

    # Simple transformation: if sentence starts with "The/A/An + noun", make a Who/What question
    # Otherwise use a generic "What does the article say about X?" template
    if len(words) < 5:
        return f"What is the main idea of the passage?"

    # Try to identify subject and verb (very basic heuristic)
    # Pattern: [Subject] [verb] [rest]
    subject = " ".join(words[:2])
    verb    = words[2] if len(words) > 2 else "is"
    rest    = " ".join(words[3:]) if len(words) > 3 else subject

    # Pick best Wh-word by simple keyword matching
    sent_lower = best_sent.lower()
    if any(w in sent_lower for w in ["he","she","they","man","woman","person","people"]):
        wh = "Who"
    elif any(w in sent_lower for w in ["time","year","when","day","month"]):
        wh = "When"
    elif any(w in sent_lower for w in ["place","city","country","location","where"]):
        wh = "Where"
    elif any(w in sent_lower for w in ["because","reason","why"]):
        wh = "Why"
    else:
        wh = "What"

    question = f"{wh} {verb} {rest}"
    # Clean up
    question = re.sub(r"\s+", " ", question).strip()
    if not question.endswith("?"):
        question += "?"

    return question


# ═══════════════════════════════════════════════════════
#  QUICK SELF-TEST
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":
    import time

    sample_article = (
        "Marie Curie was a Polish-born physicist and chemist who became the first "
        "woman to win a Nobel Prize. She discovered polonium and radium and conducted "
        "pioneering research on radioactivity. Her husband Pierre Curie collaborated "
        "with her on much of her early work. Marie Curie died in 1934 from aplastic "
        "anemia, believed to be caused by her long-term exposure to radiation."
    )
    sample_question = "What disease caused Marie Curie's death?"
    sample_correct  = "aplastic anemia"
    sample_options  = {
        "A": "aplastic anemia",
        "B": "radiation poisoning",
        "C": "pneumonia",
        "D": "heart disease",
    }

    print("Loading models...")
    load_all_models()

    t0 = time.time()

    print("\n── Answer Verification ──")
    label, conf = verify_answer(sample_article, sample_question, sample_correct)
    print(f"  '{sample_correct}'  label={label}  confidence={conf:.3f}")

    print("\n── Best Answer Prediction ──")
    best, scores = predict_best_answer(sample_article, sample_question, sample_options)
    print(f"  Best: {best}  |  Scores: {scores}")

    print("\n── Distractor Generation ──")
    distractors = generate_distractors(sample_article, sample_question, sample_correct)
    print(f"  Distractors: {distractors}")

    print("\n── Hint Generation ──")
    hints = generate_hints(sample_article, sample_question)
    for i, h in enumerate(hints, 1):
        print(f"  Hint {i}: {h}")

    print("\n── Question Generation ──")
    q = generate_question(sample_article)
    print(f"  Generated Q: {q}")

    print(f"\n⏱  Total inference time: {time.time()-t0:.2f}s")
