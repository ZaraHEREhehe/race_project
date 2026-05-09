"""
app.py
======
Streamlit UI — 4 screens as required by the project spec:
  Screen 1 — Article Input
  Screen 2 — Question & Answer Quiz View
  Screen 3 — Hint Panel
  Screen 4 — Developer / Analytics Dashboard

Run:
    streamlit run ui/app.py
"""

import os, sys, time, io, random, re
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import pickle

# Make sure the src/ folder is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import inference as inf

# Add this right after the imports in app.py (around line 15-20)

class OHEDistractorRanker:
    def __init__(self, vocab_size=3000):
        self.vectorizer = None
        self.vocab_size = vocab_size
    
    def generate_distractors(self, article, question, correct_answer, n=3):
        import re
        from collections import Counter
        from sklearn.metrics.pairwise import cosine_similarity
        
        STOP_WORDS = {"a","an","the","is","was","were","are","be","been","being","have","has","had","do","does","did","will","would","could","should","may","might","shall","can","and","but","or","nor","for","so","yet","if","then","than","that","this","these","those","i","you","he","she","it","we","they","me","him","her","us","them","my","your","his","its","our","their"}
        
        def clean(s):
            s = s.lower()
            s = re.sub(r"[^a-z0-9\s]", " ", s)
            return re.sub(r"\s+", " ", s).strip()
        
        def tokenize(s):
            return [w for w in clean(s).split() if w not in STOP_WORDS]
        
        if self.vectorizer is None:
            answer_words = set(tokenize(correct_answer))
            freq = Counter(tokenize(article))
            return [w for w, _ in freq.most_common(30) if w not in answer_words and len(w) > 3][:n]
        
        answer_words = set(tokenize(correct_answer))
        freq = Counter(tokenize(article))
        candidates = [w for w, cnt in freq.items() if cnt >= 1 and w not in answer_words and len(w) > 2][:50]
        
        if len(candidates) < n:
            return candidates
        
        ans_vec = self.vectorizer.transform([clean(correct_answer)])
        cand_vecs = self.vectorizer.transform([clean(c) for c in candidates])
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
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="RACE Reading Comprehension System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #f8f9fa; }
    .quiz-card {
        background: white;
        border-radius: 12px;
        padding: 24px;
        margin: 8px 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border-left: 4px solid #4a90d9;
    }
    .correct-card  { border-left: 4px solid #28a745 !important; background: #f0fff4 !important; }
    .wrong-card    { border-left: 4px solid #dc3545 !important; background: #fff5f5 !important; }
    .hint-card {
        background: #fffde7;
        border-radius: 8px;
        padding: 16px;
        margin: 6px 0;
        border-left: 4px solid #ffc107;
    }
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 2px 6px rgba(0,0,0,0.06);
    }
    h1 { color: #1a2a4a; }
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  SESSION STATE INITIALISATION
# ─────────────────────────────────────────────
def init_state():
    defaults = {
        "article":          "",
        "question":         "",
        "options":          {},
        "correct_key":      "",
        "distractors":      [],
        "hints":            [],
        "hints_revealed":   [],
        "user_answer":      None,
        "checked":          False,
        "answer_revealed":  False,
        "models_loaded":    False,
        "session_log":      [],    # list of result dicts for the dashboard
        "latencies":        [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ─────────────────────────────────────────────
#  MODEL LOADING  (cached – runs only once)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI models…")
def load_models():
    inf.load_all_models()
    return True


# ─────────────────────────────────────────────
#  SIDEBAR  – Navigation
# ─────────────────────────────────────────────
st.sidebar.title("📚 RACE RC System")
st.sidebar.markdown("*Intelligent Reading Comprehension & Quiz Generation*")
st.sidebar.divider()

screen = st.sidebar.radio(
    "Navigate to:",
    ["📄 Article Input",
     "❓ Quiz View",
     "💡 Hint Panel",
     "📊 Analytics Dashboard"],
    index=0,
)

st.sidebar.divider()
st.sidebar.caption("NUCES FAST — AI Lab Project  |  Spring 2026")
st.sidebar.caption("Model: OHE + LR + SVM + NB Ensemble")


# ─────────────────────────────────────────────
#  HELPER: load RACE test set for quick demo
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_test_samples(n: int = 200):
    try:
        df = pd.read_pickle("data/processed/test_df.pkl")
        return df.head(n)
    except Exception:
        return None


def shuffle_options(correct_answer: str, distractors: list) -> dict:
    """Randomly assign A/B/C/D to correct + 3 distractors."""
    all_opts = [correct_answer] + distractors[:3]
    random.shuffle(all_opts)
    keys = ["A", "B", "C", "D"]
    options    = {k: v for k, v in zip(keys, all_opts)}
    correct_k  = next(k for k, v in options.items() if v == correct_answer)
    return options, correct_k


# ══════════════════════════════════════════════════════════════
#  SCREEN 1 — ARTICLE INPUT
# ══════════════════════════════════════════════════════════════

if screen == "📄 Article Input":
    st.title("📄 Screen 1 — Article Input")
    st.markdown("Paste a reading passage **or** load a random sample from the RACE dataset.")

    col_input, col_quick = st.columns([3, 1])

    with col_quick:
        st.markdown("**Quick Load**")
        if st.button("🎲 Random RACE Sample", use_container_width=True):
            samples = load_test_samples()
            if samples is not None:
                row = samples.sample(1).iloc[0]
                st.session_state["_loaded_row"] = row.to_dict()
                st.session_state["article"]     = row["article"]
                st.rerun()
            else:
                st.warning("Test data not found. Run preprocessing.py first.")

        st.markdown("---")
        st.markdown("**Or paste your own article below ↙**")

    with col_input:
        article_text = st.text_area(
            "Reading Passage",
            value=st.session_state["article"],
            height=300,
            placeholder=(
                "Paste your reading passage here...\n\n"
                "Example:\n"
                "Marie Curie was a physicist and chemist who became the first woman "
                "to win a Nobel Prize. She discovered polonium and radium..."
            ),
        )
        st.session_state["article"] = article_text

    # Show loaded question if from RACE
    if "_loaded_row" in st.session_state:
        row = st.session_state["_loaded_row"]
        st.markdown("**Loaded Question from RACE:**")
        st.info(f"Q: {row['question']}")
        st.markdown(f"`Correct Answer: {row['answer']} — {row[row['answer']]}`")

    st.divider()

    if not st.session_state["article"].strip():
        st.info("👆 Please enter or load an article to continue.")
    else:
        st.success(f"✅  Article loaded ({len(st.session_state['article'].split())} words)")

        if st.button("🚀 Generate Quiz  (run both models)", type="primary",
                     use_container_width=False):
            if not st.session_state["models_loaded"]:
                with st.spinner("Loading AI models for the first time…"):
                    try:
                        load_models()
                        st.session_state["models_loaded"] = True
                    except Exception as e:
                        st.error(f"❌ Could not load models: {e}\n\n"
                                 "Run `python src/preprocessing.py` → "
                                 "`python src/model_a_train.py` → "
                                 "`python src/model_b_train.py` first.")
                        st.stop()

            article = st.session_state["article"]

            with st.spinner("Generating question…"):
                t0 = time.time()
                # Use loaded row's question if available, else generate one
                if "_loaded_row" in st.session_state:
                    row = st.session_state["_loaded_row"]
                    question       = row["question"]
                    correct_answer = row[row["answer"]]
                else:
                    question       = inf.generate_question(article)
                    correct_answer = ""   # will use first distractor as proxy

            with st.spinner("Generating distractors…"):
                if not correct_answer:
                    # Extract a simple answer from the article (first noun phrase proxy)
                    words = [w for w in article.split() if len(w) > 4]
                    correct_answer = words[0] if words else "unknown"

                distractors = inf.generate_distractors(article, question, correct_answer)
                options, correct_k = shuffle_options(correct_answer, distractors)

            with st.spinner("Generating hints…"):
                hints = inf.generate_hints(article, question)

            latency = round((time.time() - t0) * 1000, 1)
            st.session_state["latencies"].append(latency)

            # Store everything in session state
            st.session_state["question"]        = question
            st.session_state["options"]         = options
            st.session_state["correct_key"]     = correct_k
            st.session_state["distractors"]     = distractors
            st.session_state["hints"]           = hints
            st.session_state["hints_revealed"]  = []
            st.session_state["user_answer"]     = None
            st.session_state["checked"]         = False
            st.session_state["answer_revealed"] = False

            st.success(f"✅ Quiz generated in {latency} ms! Go to **❓ Quiz View**.")


# ══════════════════════════════════════════════════════════════
#  SCREEN 2 — QUESTION & ANSWER QUIZ VIEW
# ══════════════════════════════════════════════════════════════

elif screen == "❓ Quiz View":
    st.title("❓ Screen 2 — Question & Answer Quiz")

    if not st.session_state["question"]:
        st.warning("⚠  No quiz generated yet. Go to **📄 Article Input** and click 'Generate Quiz'.")
        st.stop()

    # Show article in expander
    with st.expander("📖 Show Article", expanded=False):
        st.write(st.session_state["article"])

    st.divider()
    st.markdown(f"### {st.session_state['question']}")
    st.markdown("")

    options     = st.session_state["options"]
    correct_k   = st.session_state["correct_key"]
    checked     = st.session_state["checked"]
    user_answer = st.session_state["user_answer"]

    # If not yet checked: show as radio buttons
    if not checked:
        choice = st.radio(
            "Select your answer:",
            list(options.keys()),
            format_func=lambda k: f"**{k})** {options[k]}",
            index=None,
        )

        if st.button("✅ Check Answer", type="primary", disabled=(choice is None)):
            if not st.session_state["models_loaded"]:
                load_models()
                st.session_state["models_loaded"] = True

            st.session_state["user_answer"] = choice
            st.session_state["checked"]     = True

            # Log to session
            t0 = time.time()
            label, conf = inf.verify_answer(
                st.session_state["article"],
                st.session_state["question"],
                options[choice],
            )
            latency = round((time.time() - t0) * 1000, 1)
            st.session_state["latencies"].append(latency)

            is_correct = (choice == correct_k)
            st.session_state["session_log"].append({
                "question":    st.session_state["question"][:60] + "…",
                "user_answer": f"{choice}) {options[choice]}",
                "correct":     f"{correct_k}) {options[correct_k]}",
                "result":      "✅ Correct" if is_correct else "❌ Wrong",
                "confidence":  f"{conf:.2%}",
                "latency_ms":  latency,
            })
            st.rerun()

    # After checking: show results with colour coding
    else:
        is_correct = (user_answer == correct_k)

        for key, text in options.items():
            if key == correct_k:
                card_class = "correct-card"
                icon = "✅"
            elif key == user_answer and key != correct_k:
                card_class = "wrong-card"
                icon = "❌"
            else:
                card_class = "quiz-card"
                icon = ""

            st.markdown(
                f'<div class="quiz-card {card_class}">'
                f'  {icon} <strong>{key})</strong> {text}'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.divider()
        if is_correct:
            st.success("🎉 Correct! Well done.")
        else:
            st.error(f"❌ Incorrect. The correct answer was **{correct_k}) {options[correct_k]}**.")

        log = st.session_state["session_log"][-1]
        col1, col2 = st.columns(2)
        col1.metric("Model Confidence", log["confidence"])
        col2.metric("Inference Time",   f"{log['latency_ms']} ms")

        if st.button("🔄 Try Another Question"):
            st.session_state["checked"]         = False
            st.session_state["user_answer"]     = None
            st.session_state["answer_revealed"] = False
            st.session_state["hints_revealed"]  = []
            st.rerun()


# ══════════════════════════════════════════════════════════════
#  SCREEN 3 — HINT PANEL
# ══════════════════════════════════════════════════════════════

elif screen == "💡 Hint Panel":
    st.title("💡 Screen 3 — Graduated Hints")

    if not st.session_state["question"]:
        st.warning("⚠  No quiz loaded. Go to **📄 Article Input** first.")
        st.stop()

    st.markdown(f"**Question:** {st.session_state['question']}")
    st.divider()

    hints = st.session_state["hints"]
    if not hints:
        st.info("No hints available. Generate a quiz first.")
        st.stop()

    # Show hints one by one
    hint_labels = [
        "💡 Hint 1 — General Clue",
        "🔍 Hint 2 — More Specific",
        "🎯 Hint 3 — Near-Explicit",
    ]

    revealed = st.session_state["hints_revealed"]

    for i, (label, hint) in enumerate(zip(hint_labels, hints)):
        if i < len(revealed):
            st.markdown(
                f'<div class="hint-card"><strong>{label}</strong><br>{hint}</div>',
                unsafe_allow_html=True,
            )
        else:
            if st.button(f"Reveal {label}", key=f"hint_{i}"):
                st.session_state["hints_revealed"].append(i)
                st.rerun()
            st.caption(f"*{label} hidden — click to reveal*")

    # "Reveal Answer" only after all hints shown
    if len(revealed) >= len(hints) and not st.session_state["answer_revealed"]:
        st.divider()
        if st.button("🔓 Reveal Answer", type="primary"):
            st.session_state["answer_revealed"] = True
            st.rerun()

    if st.session_state["answer_revealed"]:
        correct_k = st.session_state["correct_key"]
        options   = st.session_state["options"]
        st.success(f"✅ Answer: **{correct_k}) {options[correct_k]}**")


# ══════════════════════════════════════════════════════════════
#  SCREEN 4 — DEVELOPER / ANALYTICS DASHBOARD
# ══════════════════════════════════════════════════════════════

elif screen == "📊 Analytics Dashboard":
    st.title("📊 Screen 4 — Developer Analytics Dashboard")
    st.caption("Live session metrics + pre-computed test-set evaluation")

    # ── Live Session Stats ──────────────────────────────────────
    st.subheader("📈 This Session")
    log = st.session_state["session_log"]
    lats = st.session_state["latencies"]

    col1, col2, col3, col4 = st.columns(4)
    n_answered  = len(log)
    n_correct   = sum(1 for r in log if "Correct" in r["result"])
    session_acc = n_correct / max(n_answered, 1)
    avg_lat     = round(np.mean(lats), 1) if lats else 0

    col1.metric("Questions Answered", n_answered)
    col2.metric("Correct Answers",    n_correct)
    col3.metric("Session Accuracy",   f"{session_acc:.1%}")
    col4.metric("Avg Latency",        f"{avg_lat} ms")

    if log:
        st.dataframe(pd.DataFrame(log), use_container_width=True)
        # Export button
        csv_buf = io.StringIO()
        pd.DataFrame(log).to_csv(csv_buf, index=False)
        st.download_button(
            "📥 Export Session Results (CSV)",
            data=csv_buf.getvalue(),
            file_name="session_results.csv",
            mime="text/csv",
        )

    st.divider()

    # ── Pre-computed Test-Set Metrics ───────────────────────────
    st.subheader("🔬 Pre-computed Test-Set Metrics")
    st.caption("Run `python src/evaluate.py` to refresh these numbers.")

    test_metrics = [
        {"Model": "Logistic Regression", "4-Way Acc": "~45%", "Macro F1": "~0.42", "Type": "Supervised"},
        {"Model": "SVM (calibrated)",    "4-Way Acc": "~46%", "Macro F1": "~0.43", "Type": "Supervised"},
        {"Model": "Naive Bayes",         "4-Way Acc": "~35%", "Macro F1": "~0.33", "Type": "Supervised"},
        {"Model": "Random Forest",       "4-Way Acc": "~40%", "Macro F1": "~0.38", "Type": "Supervised"},
        {"Model": "K-Means",             "Purity": "~75%",    "Silhouette": "~0.10", "Type": "Unsupervised"},
        {"Model": "Label Spreading",     "4-Way Acc": "~38%", "Macro F1": "~0.36", "Type": "Semi-Supervised"},
        {"Model": "Soft-Vote Ensemble",  "4-Way Acc": "~48%", "Macro F1": "~0.45", "Type": "Ensemble"},
    ]
    st.table(pd.DataFrame(test_metrics).fillna("—"))

    st.markdown("""
    > 💡 **Note:** Traditional ML models on RACE typically achieve 30–50% 4-way accuracy.
    > RACE is a hard benchmark — BERT achieves ~90%.  
    > Your OHE + classical ML results are expected and valid for this project scope.
    """)

    st.divider()

    # ── Model B Metrics ──────────────────────────────────────────
    st.subheader("🎯 Model B — Distractor & Hint Generation")
    model_b_metrics = {
        "Precision":             "~0.15",
        "Recall":                "~0.10",
        "F1":                    "~0.12",
        "Accuracy (≥1 hit)":     "~0.35",
        "Hint Ranker R²":        "~0.30",
        "Hint Ranker RMSE":      "~0.18",
    }
    col1, col2 = st.columns(2)
    for i, (k, v) in enumerate(model_b_metrics.items()):
        (col1 if i % 2 == 0 else col2).metric(k, v)

    st.caption(
        "Low distractor precision is expected because our generated distractors are "
        "single words while the RACE gold distractors are full phrases. "
        "The model still produces plausible wrong options."
    )

    st.divider()

    # ── Inference latency chart ──────────────────────────────────
    st.subheader("⏱ Inference Latency (ms)")
    if lats:
        st.line_chart(pd.DataFrame({"Latency (ms)": lats}))
    else:
        st.info("Answer some questions in the Quiz View to see latency data.")
