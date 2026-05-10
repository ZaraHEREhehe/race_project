"""
inference.py
============
UNIFIED API — loads all saved models and exposes simple functions.

This is the "brain" of the application. The Streamlit UI (app.py) calls
these functions to get predictions without needing to know how models work.

Public functions:
  verify_answer(article, question, option)       → (label, confidence)
  predict_best_answer(article, question, options) → (best_key, scores)
  generate_distractors(article, question, answer) → list of 3 distractors
  generate_hints(article, question)              → list of 3 hints
  generate_question_and_answer(article)          → (question_str, answer_str)
  generate_question(article)                     → question_str (legacy wrapper)
"""

import re
import numpy as np
import joblib
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity


# ═══════════════════════════════════════════════════════
#  OHEDistractorRanker CLASS
#  (must be defined here so joblib can load the saved model)
# ═══════════════════════════════════════════════════════

class OHEDistractorRanker:
    """
    This class is defined in both model_b_train.py and inference.py.
    Python needs the class definition to exist when loading a saved .pkl file,
    so we include it here too.

    It ranks candidate distractor phrases from the passage using OHE vectors
    and cosine similarity to the correct answer.
    """

    def __init__(self, vocab_size: int = 3000):
        self.vectorizer = None
        self.vocab_size = vocab_size
        self._fitted    = False

    def generate_distractors(self, article: str, question: str,
                              correct_answer: str, n: int = 3) -> list:
        """Returns top-n distractor candidates from the article."""
        import re
        from collections import Counter
        from sklearn.metrics.pairwise import cosine_similarity

        # Words to ignore
        STOP_WORDS = {
            "a","an","the","is","was","were","are","be","been","being",
            "have","has","had","do","does","did","will","would","could",
            "should","may","might","shall","can","and","but","or","nor",
            "for","so","yet","if","then","than","that","this","these",
            "those","i","you","he","she","it","we","they","me","him",
            "her","us","them","my","your","his","its","our","their",
        }

        def clean(text):
            text = text.lower()
            text = re.sub(r"[^a-z0-9\s]", " ", text)
            return re.sub(r"\s+", " ", text).strip()

        def tok(text):
            return [w for w in clean(text).split() if w not in STOP_WORDS]

        answer_words = set(tok(correct_answer))

        # Fallback if the vectorizer wasn't loaded
        if self.vectorizer is None:
            freq = Counter(tok(article))
            return [w for w, _ in freq.most_common(30)
                    if w not in answer_words and len(w) > 3][:n]

        # Normal path: use OHE + cosine similarity
        freq       = Counter(tok(article))
        candidates = [w for w, cnt in freq.items()
                      if cnt >= 1 and w not in answer_words and len(w) > 2][:50]

        if len(candidates) < n:
            return candidates

        ans_vec   = self.vectorizer.transform([clean(correct_answer)])
        cand_vecs = self.vectorizer.transform([clean(c) for c in candidates])
        sims      = cosine_similarity(cand_vecs, ans_vec).flatten()

        # Keep candidates with moderate similarity (not identical, not irrelevant)
        valid = (sims < 0.95) & (sims > 0.01)
        if valid.sum() < n:
            valid = np.ones(len(candidates), dtype=bool)

        ranked_idx = np.argsort(-sims * valid)
        selected   = []
        for i in ranked_idx:
            if valid[i] and candidates[i] not in selected:
                selected.append(candidates[i])
            if len(selected) == n:
                break

        return selected[:n]


# ─────────────────────────────────────────────
#  FILE PATHS
# ─────────────────────────────────────────────
DATA_PROC   = "data/processed"
MODEL_A_DIR = "models/model_a/traditional"
MODEL_B_DIR = "models/model_b/traditional"


# ─────────────────────────────────────────────
#  TEXT HELPER FUNCTIONS
# ─────────────────────────────────────────────

# Common words that don't carry useful meaning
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

def truncate(text: str, max_words: int = 300) -> str:
    """Keeps only the first max_words words of a text."""
    return " ".join(text.split()[:max_words])


# ═══════════════════════════════════════════════════════
#  MODEL LOADER  (lazy loading — loads once, caches in memory)
# ═══════════════════════════════════════════════════════

_cache = {}  # dictionary to store loaded models so we don't reload them every time

def _load(key: str, path: str):
    """
    Loads a model from disk and caches it in memory.
    Next time the same model is needed, we return the cached version (much faster).
    """
    if key not in _cache:
        try:
            # joblib.load works for both joblib-saved AND pickle-saved files
            # Never use pickle.load on joblib-saved files — it causes errors
            _cache[key] = joblib.load(path)
        except FileNotFoundError:
            raise FileNotFoundError(
                f" Model file not found: {path}\n"
                "   Please run preprocessing.py → model_a_train.py → model_b_train.py first."
            )
    return _cache[key]


def load_all_models():
    """
    Pre-loads all models into memory at app startup.
    Call this once when the app starts to avoid slow first-request delays.
    """
    print(" Loading models...")
    _load("vectorizer",  f"{DATA_PROC}/vectorizer.pkl")
    _load("ensemble",    f"{MODEL_A_DIR}/ensemble.pkl")
    _load("ohe_ranker",  f"{MODEL_B_DIR}/ohe_distractor_ranker.pkl")
    _load("dist_ranker", f"{MODEL_B_DIR}/distractor_ranker.pkl")
    _load("hint_ranker", f"{MODEL_B_DIR}/hint_ranker.pkl")
    print(" All models loaded!")


# ═══════════════════════════════════════════════════════
#  MODEL A — ANSWER VERIFICATION
# ═══════════════════════════════════════════════════════

def _ohe_features(article: str, question: str, option: str):
    """
    Builds the feature vector for one (article, question, option) triple.

    Steps:
      1. Combine article + question + option into one string
      2. Apply OHE vectorizer → sparse binary vector
      3. Add 4 hand-crafted features (word overlaps, lengths)
      4. Concatenate them horizontally → final feature vector
    """
    from scipy.sparse import hstack, csr_matrix

    vect     = _load("vectorizer", f"{DATA_PROC}/vectorizer.pkl")
    combined = f"{clean_text(truncate(article))} {clean_text(question)} {clean_text(option)}"
    ohe_vec  = vect.transform([combined])  # → sparse matrix

    # Hand-crafted features: word overlaps and lengths
    art_words = set(tokenize(article))
    q_words   = set(tokenize(question))
    opt_words = set(tokenize(option))

    def overlap(a, b):
        return len(a & b) / max(len(b), 1)

    hc = csr_matrix([[
        overlap(art_words, opt_words),    # article ↔ option overlap
        overlap(q_words,   opt_words),    # question ↔ option overlap
        min(len(opt_words) / 50, 1.0),   # option length
        min(len(q_words)   / 30, 1.0),   # question length
    ]])
    return hstack([ohe_vec, hc])  # join OHE + hand-crafted features


def verify_answer(article: str, question: str, option: str) -> tuple:
    """
    Predicts whether the given option is the correct answer.

    Returns:
      label      : 1 (correct) or 0 (incorrect)
      confidence : float probability of being correct [0.0 – 1.0]

    Internally uses the soft-voting ensemble (LR + SVM + NB).
    """
    ensemble = _load("ensemble", f"{MODEL_A_DIR}/ensemble.pkl")
    X = _ohe_features(article, question, option)

    # Average probability from all 3 ensemble models
    probs = [model.predict_proba(X)[:, 1][0] for model in ensemble.values()]
    confidence = float(np.mean(probs))
    label      = 1 if confidence >= 0.5 else 0
    return label, confidence


def predict_best_answer(article: str, question: str, options: dict) -> tuple:
    """
    Given 4 options, picks the one the ensemble is most confident about.

    Args:
      options : dict like {"A": "...", "B": "...", "C": "...", "D": "..."}

    Returns:
      best_key : "A", "B", "C", or "D"
      scores   : dict with confidence for each option e.g. {"A": 0.7, "B": 0.2, ...}
    """
    ensemble = _load("ensemble", f"{MODEL_A_DIR}/ensemble.pkl")
    scores   = {}

    for key, opt_text in options.items():
        X            = _ohe_features(article, question, opt_text)
        probs        = [m.predict_proba(X)[:, 1][0] for m in ensemble.values()]
        scores[key]  = float(np.mean(probs))

    best_key = max(scores, key=scores.get)  # pick option with highest confidence
    return best_key, scores


# ═══════════════════════════════════════════════════════
#  MODEL B — DISTRACTOR GENERATION
# ═══════════════════════════════════════════════════════

def _extract_noun_phrases(article: str) -> list:
    """
    Extracts meaningful candidate phrases from the article.
    Uses only string matching and regex — no NLP libraries needed.

    Priority order:
      1. Multi-word proper nouns like "International Space Station"
      2. Years like "1969"
      3. Single proper nouns in the middle of sentences
    """
    candidates = []

    # 1. Multi-word proper noun sequences (two or more Title-Case words in a row)
    multi = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', article)
    candidates.extend(multi)

    # 2. Years (1900–2099)
    years = re.findall(r'\b(19|20)\d{2}\b', article)
    candidates.extend(years)

    # 3. Single proper nouns NOT at the start of a sentence
    #    (we skip sentence-start words because they're always capitalised)
    for sent in sentences(article):
        words = sent.split()
        for i, w in enumerate(words):
            if i == 0:
                continue  # skip first word (always capitalised)
            clean_w = w.strip(".,!?;:\"'")
            if re.match(r'^[A-Z][a-z]{2,}$', clean_w):
                candidates.append(clean_w)

    # Remove duplicates while preserving order
    seen   = set()
    unique = []
    for c in candidates:
        key = c.strip().lower()
        if key not in seen:
            seen.add(key)
            unique.append(c.strip())

    return unique


def generate_distractors(article: str, question: str,
                          correct_answer: str, n: int = 3) -> list:
    """
    Generates n plausible but wrong answer options.

    Strategy:
      1. Extract all noun phrases and important words from the passage
      2. Remove anything that matches the correct answer
      3. Return the top-n most prominent ones as distractors
         (prominent = appear early in passage or as proper nouns)

    Why these work as distractors:
      They come from the same passage, so they're topically related and plausible,
      but they're not the actual answer to the question.
    """
    answer_lower = correct_answer.strip().lower()

    # Get all candidate phrases from the article
    candidates = _extract_noun_phrases(article)

    # Remove candidates that are identical or subsets of the correct answer
    filtered = []
    for c in candidates:
        c_lower = c.strip().lower()
        if (c_lower == answer_lower
                or c_lower in answer_lower
                or answer_lower in c_lower):
            continue   # skip — too similar to the correct answer
        filtered.append(c)

    # Deduplicate and pick top-n
    seen        = set()
    distractors = []
    for c in filtered:
        key = c.strip().lower()
        if key not in seen:
            seen.add(key)
            distractors.append(c.strip())
        if len(distractors) == n:
            break

    # Fallback: if we don't have enough, use frequent capitalized words
    if len(distractors) < n:
        freq = Counter(w.strip(".,!?;:\"'") for w in article.split()
                       if len(w) > 4 and w[0].isupper())
        for word, _ in freq.most_common(20):
            if (word.lower() != answer_lower
                    and word not in distractors
                    and len(distractors) < n):
                distractors.append(word)

    return distractors[:n]


# ═══════════════════════════════════════════════════════
#  MODEL B — HINT GENERATION
# ═══════════════════════════════════════════════════════

def _sentence_features(sent: str, question: str, article: str,
                        pos: int, total: int) -> list:
    """Builds features for one sentence (same as in model_b_train.py)."""
    q_words   = set(tokenize(question))
    s_words   = set(tokenize(sent))
    art_words = set(tokenize(article[:200]))
    return [
        len(q_words & s_words) / max(len(q_words), 1),     # question overlap
        pos / max(total - 1, 1),                            # position in article
        min(len(s_words) / 30.0, 1.0),                     # sentence length
        len(art_words & s_words) / max(len(art_words), 1), # topic overlap
    ]


def generate_hints(article: str, question: str, n_hints: int = 3) -> list:
    """
    Returns n_hints sentences from the article as graduated hints.

    Hint 1: most general (lowest relevance to question)
    Hint n: most specific (highest relevance to question)

    Uses the ML hint ranker if available, falls back to keyword overlap otherwise.
    """
    sents = sentences(article)
    if not sents:
        return ["Please read the article carefully."]

    try:
        hint_model = _load("hint_ranker", f"{MODEL_B_DIR}/hint_ranker.pkl")
        feats  = np.array([
            _sentence_features(s, question, article, i, len(sents))
            for i, s in enumerate(sents)
        ], dtype=np.float32)
        scores = hint_model.predict_proba(feats)[:, 1]
        ranked = np.argsort(scores)   # ascending: general → specific

    except Exception:
        # Fallback: sort by keyword overlap if ML model fails
        q_words = set(tokenize(question))
        scores  = [len(set(tokenize(s)) & q_words) / max(len(q_words), 1)
                   for s in sents]
        ranked  = np.argsort(scores)  # ascending

    # Pick n_hints sentences spread evenly across the ranked list
    if len(ranked) <= n_hints:
        return [sents[i] for i in ranked]

    step  = max(len(ranked) // n_hints, 1)
    hints = [sents[ranked[min(i * step, len(ranked) - 1)]] for i in range(n_hints)]
    return hints


# ═══════════════════════════════════════════════════════
#  QUESTION GENERATION — Template-Based with ML Ranking
#
#  Process:
#    Step 1: Find the best candidate sentence in the article
#    Step 2: Extract a meaningful answer phrase from that sentence
#    Step 3: Transform sentence into a Wh-question by replacing the answer with "?"
#    Step 4: Use the question ranker to pick the best generated question
# ═══════════════════════════════════════════════════════

# Verbs that suggest the subject is a person (used to choose "Who" questions)
PERSON_VERBS = {
    "founded","born","created","invented","discovered","wrote","built",
    "led","won","died","married","graduated","developed","established",
    "designed","launched","achieved","announced","published","received",
}


def _extract_answer_phrase_smart(sentence: str) -> str:
    """
    Extracts the most important phrase from a sentence to use as the answer.

    Tries multiple strategies in order:
      1. Named entity (multi-word proper noun like "Albert Einstein")
      2. Noun after a linking verb ("is a physician" → "physician")
      3. Object of an action verb ("discovered radioactivity" → "radioactivity")
      4. Year or number
      5. Longest capitalized word or long noun in the sentence
      6. Subject of the sentence
      7. Fallback: longest word overall
    """
    words = sentence.split()
    if not words:
        return None

    # Strategy 1: Named entity (2–3 consecutive Title-Case words)
    proper_seq = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b', sentence)
    for seq in proper_seq:
        if seq.split()[0] == words[0]:
            continue   # skip first word (sentence capitalisation)
        if seq.lower() in {"the","it","this","that","he","she","we","they"}:
            continue   # skip pronouns
        if len(seq) >= 4:
            return seq

    # Strategy 2: Noun after linking verbs (is/are/was/were)
    copula_pattern = (r'\b(is|are|was|were|be|been)\s+(?:a|an|the)?\s*'
                      r'([a-z]+(?:\s+[a-z]+){0,2}?)(?:\s+and|\s+or|\s+that|\.|\,|$)')
    matches = re.findall(copula_pattern, sentence, re.IGNORECASE)
    if matches:
        phrase       = matches[-1][1].strip()
        phrase_words = phrase.split()
        answer       = " ".join(phrase_words[-2:]) if len(phrase_words) > 2 else phrase
        if 3 <= len(answer) <= 50:
            return answer

    # Strategy 3: Object of an action verb
    action_pattern = (r'\b(created|developed|won|produced|built|discovered|invented|'
                      r'wrote|made|found|designed|launched|achieved)\s+(?:the\s+)?'
                      r'([a-z\s]+?)(?:\s+in|\s+at|\s+by|\s+while|\.|\,|$)')
    matches = re.findall(action_pattern, sentence, re.IGNORECASE)
    if matches:
        phrase       = matches[-1][1].strip()
        phrase_words = phrase.split()[:3]
        answer       = " ".join(phrase_words)
        if 3 <= len(answer) <= 50:
            return answer

    # Strategy 4: Year (19xx or 20xx)
    year_match = re.search(r'\b(19|20)\d{2}\b', sentence)
    if year_match:
        return year_match.group()

    # Strategy 4b: Large round number
    round_num = re.search(r'\b([1-9]\d{2,}|[1-9]0{1,})\b(?![,.])', sentence)
    if round_num:
        return round_num.group()

    # Strategy 5: Longest capitalized or long noun in sentence
    candidate_words = []
    for i, w in enumerate(words):
        if i == 0:
            continue  # skip first word
        clean = w.strip(".,!?;:\"'")
        if clean and clean[0].isupper() and len(clean) >= 4:
            candidate_words.append((clean, len(clean)))
        elif len(clean) >= 6 and clean.islower():
            candidate_words.append((clean, len(clean)))

    if candidate_words:
        return max(candidate_words, key=lambda x: x[1])[0]

    # Strategy 6: Subject of sentence (word after opening article)
    if re.match(r'^(The|A|An|This|That|These|Those)\s+', sentence, re.IGNORECASE):
        rest = re.sub(r'^(The|A|An|This|That|These|Those)\s+', '', sentence,
                      flags=re.IGNORECASE).split()
        if rest:
            first = rest[0].strip(".,!?;:\"'")
            if len(first) >= 3:
                return first

    # Strategy 7: Fallback — longest word (6+ chars)
    long_words = [w.strip(".,!?;:\"'") for w in words if len(w.strip(".,!?;:\"'")) >= 6]
    if long_words:
        return max(long_words, key=len)

    return None  # couldn't find an answer phrase


def _pick_wh_word(answer: str, sentence: str) -> str:
    """
    Chooses the best Wh-word for the type of answer.

    Rules:
      Year → When
      Number → How many
      Person verb in sentence → Who
      Place word in sentence → Where
      Default → What
    """
    if re.match(r'^(19|20)\d{2}$', answer.strip()):
        return "When"   # it's a year → "When did X happen?"

    if re.match(r'^\d[\d,]*$', answer.strip()):
        return "How many"   # it's a number → "How many X were there?"

    sent_lower = sentence.lower()
    if any(v in sent_lower for v in PERSON_VERBS):
        return "Who"    # sentence has person verb → "Who founded X?"

    place_words = {"city","country","town","village","nation","state",
                   "planet","continent","island","region","located","place"}
    if any(w in sent_lower for w in place_words):
        return "Where"  # place mentioned → "Where is X located?"

    return "What"   # default


def _build_question_simple(sentence: str, answer: str, wh: str) -> str:
    """
    Builds a Wh-question by removing the answer from the sentence.

    Examples:
      "Albert Einstein discovered relativity" + answer="Albert Einstein" + wh="Who"
      → "Who discovered relativity?"

      "The Battle of Hastings was in 1066" + answer="1066" + wh="When"
      → "When was the Battle of Hastings?"
    """
    clean = sentence.rstrip('.!?').strip()

    if answer not in clean:
        # If we can't find the answer in the sentence, use a simple fallback
        return f"{wh} {answer}?"

    idx    = clean.find(answer)
    before = clean[:idx].strip()
    after  = clean[idx + len(answer):].strip()

    # Strategy 1: answer was after a linking verb
    if before.lower() in ["is", "are", "was", "were", "be", "been"]:
        return f"{wh} {before} {after}?"

    # Strategy 2: answer was at the start of the sentence
    if not before:
        return f"{wh} {after}?"

    # Strategy 3: normal case — put Wh-word at front
    before_lower = before.lower()
    if any(v in before_lower for v in ["is","are","was","were","do","does","did","have","has","had"]):
        question = f"{wh} {before} {after}?"
    else:
        question = f"{wh} {before} {after}?"

    # Clean up extra spaces and punctuation
    question = re.sub(r'\s+', ' ', question)
    question = question.rstrip('.!?,;:') + '?'
    return question


def generate_question_and_answer(article: str) -> tuple:
    """
    Generates a question and its answer from a reading passage.

    Steps:
      1. Find short, information-rich sentences (8–30 words)
      2. Extract an answer phrase from each candidate sentence
      3. Build a Wh-question by removing the answer phrase
      4. Use the question ranker to pick the best candidate
      5. Return (question, answer) pair

    Returns:
      (question_string, answer_string)
    """
    sents = sentences(article)
    if not sents:
        return "What is the main idea of the passage?", "unknown"

    # Prefer shorter, clearer sentences (easier to turn into good questions)
    simple_sents = [s for s in sents if 8 <= len(s.split()) <= 30]
    if not simple_sents:
        simple_sents = sents  # fallback to all sentences

    # Score sentences: more proper nouns + more content words = better candidate
    def score_sent(s):
        proper_count  = len(re.findall(r'\b[A-Z][a-z]{2,}\b', s))  # proper nouns
        content_count = len(set(tokenize(s)))                        # unique content words
        word_count    = len(s.split())
        length_bonus  = 1 if 8 <= word_count <= 25 else 0
        return proper_count * 2.0 + content_count * 0.5 + length_bonus

    ranked_sents = sorted(simple_sents, key=score_sent, reverse=True)

    # Try the top 5 candidate sentences
    candidates = []
    for sent in ranked_sents[:5]:
        answer = _extract_answer_phrase_smart(sent)
        if not answer or len(answer) < 2:
            continue
        if answer.lower() in STOP_WORDS:
            continue
        if answer not in sent:
            continue   # answer must be findable in the sentence

        wh       = _pick_wh_word(answer, sent)
        question = _build_question_simple(sent, answer, wh)

        if not question or len(question.split()) < 4:
            continue
        if not question.endswith('?'):
            question += '?'

        candidates.append((question, answer))

    if not candidates:
        return "What is the main idea of the passage?", "unknown"

    # Use the trained question ranker to pick the best candidate
    try:
        q_ranker = _load("question_ranker", f"{MODEL_A_DIR}/question_ranker.pkl")

        best_question = None
        best_answer   = None
        best_score    = 0.0

        for question, answer in candidates:
            q_words   = set(tokenize(question))
            art_words = set(tokenize(article))
            ans_words = set(tokenize(answer))

            has_wh   = any(w in question.lower() for w in ["who","what","where","when","why","how"])
            has_verb = any(w in question.lower() for w in ["is","are","was","do","does","has","have","can","will","could","should"])

            q_feats = np.array([[
                min(len(q_words) / 20.0, 1.0),
                len(art_words & q_words) / max(len(q_words), 1),
                len(ans_words & q_words) / max(len(q_words), 1),
                1.0 if has_wh   else 0.0,
                1.0 if has_verb else 0.0,
            ]], dtype=np.float32)

            score = q_ranker.predict_proba(q_feats)[:, 1][0]

            if score > best_score:
                best_score    = score
                best_question = question
                best_answer   = answer

        if best_question:
            return best_question, best_answer

    except Exception:
        pass   # ranker not available, fall through to first candidate

    return candidates[0]


def generate_question(article: str) -> str:
    """
    Backward-compatible wrapper — returns only the question string.
    Internally calls generate_question_and_answer().
    """
    q, _ = generate_question_and_answer(article)
    return q


# ═══════════════════════════════════════════════════════
#  QUICK SELF-TEST  (runs when you execute: python src/inference.py)
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":
    import time

    # Sample article about Marie Curie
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

    print("Loading all models...")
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
    q, a = generate_question_and_answer(sample_article)
    print(f"  Generated Q: {q}")
    print(f"  Generated A: {a}")

    print(f"\n⏱  Total inference time: {time.time()-t0:.2f}s")