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

# Add this after the imports (around line 20-30)

# ═══════════════════════════════════════════════════════
#  OHEDistractorRanker CLASS (Required for loading models)
# ═══════════════════════════════════════════════════════

class OHEDistractorRanker:
    """Ranks candidate distractor phrases from the passage using OHE vectors"""
    
    def __init__(self, vocab_size: int = 3000):
        self.vectorizer = None
        self.vocab_size = vocab_size
        self._fitted = False
    
    def generate_distractors(self, article: str, question: str, 
                              correct_answer: str, n: int = 3) -> list:
        """Return top-n distractor candidates."""
        import re
        from collections import Counter
        from sklearn.metrics.pairwise import cosine_similarity
        
        STOP_WORDS = {
            "a","an","the","is","was","were","are","be","been","being",
            "have","has","had","do","does","did","will","would","could",
            "should","may","might","shall","can","and","but","or","nor",
            "for","so","yet","if","then","than","that","this","these",
            "those","i","you","he","she","it","we","they","me","him",
            "her","us","them","my","your","his","its","our","their",
        }
        
        def clean_text(text):
            text = text.lower()
            text = re.sub(r"[^a-z0-9\s]", " ", text)
            return re.sub(r"\s+", " ", text).strip()
        
        def tokenize(text):
            return [w for w in clean_text(text).split() if w not in STOP_WORDS]
        
        if self.vectorizer is None:
            answer_words = set(tokenize(correct_answer))
            freq = Counter(tokenize(article))
            return [w for w, _ in freq.most_common(30) 
                   if w not in answer_words and len(w) > 3][:n]
        
        answer_words = set(tokenize(correct_answer))
        freq = Counter(tokenize(article))
        candidates = [w for w, cnt in freq.items() 
                     if cnt >= 1 and w not in answer_words and len(w) > 2][:50]
        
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
#  MODEL LOADER  (lazy – loads once, caches in memory)
# ═══════════════════════════════════════════════════════

_cache = {}

def _load(key: str, path: str):
    if key not in _cache:
        try:
            # joblib.load handles BOTH joblib-saved AND pickle-saved files correctly.
            # Never use pickle.load on joblib-saved files — it causes '\x05' errors.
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

def _extract_noun_phrases(article: str) -> list:
    """
    Extract meaningful candidate phrases from the article for use as distractors.
    Uses only classical string matching (no NLP tools) as required by the doc.

    Priority:
      1. Multi-word proper noun sequences  ("Crew Dragon", "Falcon 9", "Mars")
      2. Years / numbers
      3. Single mid-sentence proper nouns
    """
    candidates = []

    # 1. Multi-word proper noun sequences (e.g. "International Space Station")
    multi = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', article)
    candidates.extend(multi)

    # 2. Years
    years = re.findall(r'\b(19|20)\d{2}\b', article)
    candidates.extend(years)

    # 3. Single proper nouns NOT at a sentence boundary
    #    (sentence-start words are always capitalised, so skip them)
    for sent in sentences(article):
        words = sent.split()
        for i, w in enumerate(words):
            if i == 0:
                continue
            clean_w = w.strip(".,!?;:\"'")
            if re.match(r'^[A-Z][a-z]{2,}$', clean_w):
                candidates.append(clean_w)

    # Deduplicate, preserve order, strip whitespace
    seen = set()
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
    Generate n plausible-but-wrong answer options.

    Strategy (Section 5.3 / 5.4 of project doc):
      1. Extract all noun phrases from the passage
      2. Remove the correct answer
      3. Return the top-n most frequent/prominent ones as distractors
         (these are semantically related because they come from the same passage)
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
            continue
        filtered.append(c)

    # Remove duplicates and pick the top n (first occurrence = most prominent in text)
    seen = set()
    distractors = []
    for c in filtered:
        key = c.strip().lower()
        if key not in seen:
            seen.add(key)
            distractors.append(c.strip())
        if len(distractors) == n:
            break

    # Fallback: if still not enough, use high-frequency content words as phrases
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
#  TEMPLATE-BASED QUESTION GENERATION  (Section 4.2.3)
#
#  Step 1 — Extract best candidate sentence
#  Step 2 — Extract a meaningful answer phrase from it
#  Step 3 — Transform sentence into a Wh- question by masking the answer
#  Step 4 — Return (question, answer) together so they always match
# ═══════════════════════════════════════════════════════

# Verbs that hint the subject is a person/organisation
PERSON_VERBS = {
    "founded","born","created","invented","discovered","wrote","built",
    "led","won","died","married","graduated","developed","established",
    "designed","launched","achieved","announced","published","received",
}

def _extract_answer_phrase(sentence: str) -> str:
    """
    Extract the most meaningful answer phrase from a sentence.
    Priority order (as required by doc — classical ML, no NLP tools):
      1. Longest proper-noun sequence  (e.g. "International Space Station")
      2. Single mid-sentence proper noun (e.g. "SpaceX")
      3. Year / number
      4. Last long content word
    """
    # 1. Multi-word proper noun sequences (2+ consecutive Title-Case words)
    proper_sequences = re.findall(
        r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', sentence
    )
    if proper_sequences:
        return max(proper_sequences, key=len)   # pick the longest

    # 2. Single proper noun NOT at the very start (first word is always capitalised)
    words = sentence.split()
    for i, w in enumerate(words):
        if i == 0:
            continue   # skip — could just be sentence-start capitalisation
        if re.match(r'^[A-Z][a-z]{2,}$', w):
            return w

    # 3. Year
    year_match = re.search(r'\b(19|20)\d{2}\b', sentence)
    if year_match:
        return year_match.group()

    # 4. Any standalone number
    num_match = re.search(r'\b\d[\d,]*\b', sentence)
    if num_match:
        return num_match.group()

    # 5. Fallback — last content word longer than 4 chars
    content = [w.strip(".,!?;:\"'") for w in words if len(w) > 4 and w.isalpha()]
    return content[-1] if content else (words[-1] if words else "")


def _pick_wh_word(answer: str, sentence: str) -> str:
    """Choose the best Wh-word for the answer type."""
    # Year → When
    if re.match(r'^(19|20)\d{2}$', answer.strip()):
        return "When"
    # Pure number → How many
    if re.match(r'^\d[\d,]*$', answer.strip()):
        return "How many"
    # Check for person-indicating verbs → Who
    sent_lower = sentence.lower()
    if any(v in sent_lower for v in PERSON_VERBS):
        return "Who"
    # Place indicators → Where
    place_words = {"city","country","town","village","nation","state",
                   "planet","continent","island","region","located","place"}
    if any(w in sent_lower for w in place_words):
        return "Where"
    # Default → What
    return "What"


def _extract_answer_phrase_smart(sentence: str) -> str:
    # intelligently extract answer phrase with multiple strategies
    
    # 1. Multi-word proper noun sequences (e.g. "International Space Station")
    proper_sequences = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', sentence)
    if proper_sequences:
        longest = max(proper_sequences, key=len)
        if len(longest) > 2:
            return longest
    
    # 2. Single proper noun (not at sentence start)
    words = sentence.split()
    for i, w in enumerate(words):
        if i == 0:
            continue
        clean_w = w.strip(".,!?;:\"'")
        if re.match(r'^[A-Z][a-z]{2,}$', clean_w) and len(clean_w) > 2:
            return clean_w
    
    # 3. Year (19xx or 20xx)
    year_match = re.search(r'\b(19|20)\d{2}\b', sentence)
    if year_match:
        return year_match.group()
    
    # 4. Large numbers
    num_match = re.search(r'\b\d{2,}\b', sentence)
    if num_match:
        return num_match.group()
    
    # 5. Noun phrase after verbs (is, was, are, called, made, etc.)
    verb_pattern = r'\b(is|are|was|were|been|called|named|made|known|found|considered|used|become|became)\s+([A-Za-z\s]{5,30}?)(?:\.|,|;|and|or|that|which|$)'
    matches = re.findall(verb_pattern, sentence, re.IGNORECASE)
    if matches:
        phrase = matches[-1][1].strip()
        words_in_phrase = phrase.split()[:3]
        answer = " ".join(words_in_phrase)
        if 2 <= len(answer) <= 50:
            return answer
    
    # 6. Capitalized phrase (title-case sequence)
    title_case_phrases = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', sentence)
    if title_case_phrases:
        valid = [p for p in title_case_phrases if len(words) > 0 and p != words[0]]
        if valid:
            return max(valid, key=len)
    
    # 7. Last resort: longest meaningful word (4+ chars, capitalized)
    content_words = [w.strip(".,!?;:\"'") 
                     for w in words 
                     if len(w.strip(".,!?;:\"'")) > 3 
                     and w[0].isupper()
                     and w.lower() not in STOP_WORDS]
    if content_words:
        return content_words[-1]
    
    # 8. absolute fallback
    return None

def _build_question(sentence: str, answer: str, wh: str) -> str:
    """
    Build a grammatical Wh-question by masking the answer phrase.

    Strategy: find the answer in the sentence, split into before/after,
    then form:  "Wh- did [before] [after]?"

    Example:
      sentence = "SpaceX became the first company to send astronauts to
                  the International Space Station using its Crew Dragon."
      answer   = "International Space Station"
      →  before = "SpaceX became the first company to send astronauts to the"
      →  after  = "using its Crew Dragon."
      →  "What did SpaceX become the first company to send astronauts to?"
    """
    # Strip trailing punctuation from sentence
    clean = sentence.rstrip('.!?').strip()

    # Strip a leading time/place phrase like "In 2020, " or "By 1990, "
    clean = re.sub(r'^(In|By|During|Since|After|Before)\s+\S+,?\s*', '', clean)

    if answer not in clean:
        # Fallback: can't find the answer — make a generic question
        return f"What does the passage say about {answer}?"

    idx    = clean.index(answer)
    before = clean[:idx].strip()
    after  = clean[idx + len(answer):].strip()

    # Remove dangling articles/prepositions at the end of 'before'
    before = re.sub(r'\s+(the|a|an)\s*$', '', before, flags=re.I).strip()

    # Build the question
    if before:
        # "What did SpaceX become the first company to send astronauts to?"
        question = f"{wh} did {before} {after}".strip()
    else:
        # answer was at the start — "What used its Crew Dragon capsule?"
        question = f"{wh} {after}".strip()

    # Tidy up: collapse spaces, remove trailing prepositions, add "?"
    question = re.sub(r'\s+', ' ', question)
    question = re.sub(r'\s+(to|from|with|in|on|at|for|of|by|the|a|an)\s*$',
                      '', question, flags=re.I)
    question = question.rstrip('.!?,;:')
    if not question.endswith('?'):
        question += '?'

    return question


def generate_question_and_answer(article: str) -> tuple:
    # generates high-quality (question, answer) pairs using ML ranker
    sents = sentences(article)
    if not sents:
        return "What is the main idea of the passage?", "unknown"

    # score sentences by richness (proper nouns, content diversity, reasonable length)
    def score_sent(s):
        proper_count  = len(re.findall(r'\b[A-Z][a-z]{2,}\b', s))
        content_count = len(set(tokenize(s)))
        word_count    = len(s.split())
        length_bonus  = 2 if 8 <= word_count <= 35 else 0
        return proper_count * 1.5 + content_count * 0.5 + length_bonus

    ranked_sents = sorted(sents, key=score_sent, reverse=True)

    # collect candidate (question, answer) pairs
    candidates = []
    
    for sent in ranked_sents[:5]:  # try top 5 sentences
        answer = _extract_answer_phrase_smart(sent)
        if not answer or len(answer) < 2:
            continue
        if answer.lower() in STOP_WORDS:
            continue
        if answer not in sent:  # answer must be findable in sentence
            continue
        
        wh = _pick_wh_word(answer, sent)
        question = _build_question(sent, answer, wh)
        
        # skip malformed questions
        if not question or len(question.split()) < 4:
            continue
        if not question.endswith('?'):
            question += '?'
        
        candidates.append((question, answer))
    
    # if no candidates, return fallback
    if not candidates:
        return "What is the main idea of the passage?", "unknown"
    
    # rank candidates using trained question ranker
    try:
        q_ranker = _load("question_ranker", f"{MODEL_A_DIR}/question_ranker.pkl")
        
        best_question = None
        best_answer = None
        best_score = 0.0
        
        for question, answer in candidates:
            q_words = set(tokenize(question))
            art_words = set(tokenize(article))
            ans_words = set(tokenize(answer))
            
            has_wh = any(w in question.lower() for w in ["who","what","where","when","why","how"])
            has_verb = any(w in question.lower() for w in ["is","are","was","do","does","has","have","can","will","could","should"])
            
            q_feats = np.array([[
                min(len(q_words) / 20.0, 1.0),
                len(art_words & q_words) / max(len(q_words), 1),
                len(ans_words & q_words) / max(len(q_words), 1),
                1.0 if has_wh else 0.0,
                1.0 if has_verb else 0.0,
            ]], dtype=np.float32)
            
            score = q_ranker.predict_proba(q_feats)[:, 1][0]
            
            # pick the highest-scoring question
            if score > best_score:
                best_score = score
                best_question = question
                best_answer = answer
        
        if best_question and best_score >= 0.5:
            return best_question, best_answer
        elif best_question:
            # even if score < 0.5, return the best one we found
            return best_question, best_answer
    
    except Exception as e:
        # ranker not available, just pick first candidate
        pass
    
    # fallback: return first candidate if ranker fails
    return candidates[0] if candidates else ("What is the main idea?", "unknown")


# Keep the old name as an alias so nothing else breaks
def generate_question(article: str) -> str:
    """Backward-compatible wrapper — returns only the question string."""
    q, _ = generate_question_and_answer(article)
    return q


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
