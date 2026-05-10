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

import os, sys, time, io, random, re, json
import numpy as np
import pandas as pd
import streamlit as st
import joblib
sys.path.append('..')
from src.inference import OHEDistractorRanker

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import inference as inf

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="✨ RACE Reading Comprehension",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,600;1,400&family=DM+Sans:wght@300;400;500&display=swap');

:root {
    --rose:      #f4a7b9;
    --rose-soft: #fce4ec;
    --rose-pale: #fff0f4;
    --lavender:  #c9b8e8;
    --lav-soft:  #ede7f6;
    --mint:      #b2dfdb;
    --mint-soft: #e0f2f1;
    --sky:       #b3d9f7;
    --sky-soft:  #e3f2fd;
    --text-dark: #4a3f5c;
    --text-mid:  #7b6e8a;
    --text-soft: #a89ab8;
    --shadow:    rgba(180,140,170,0.15);
}

html, body, .stApp {
    background: linear-gradient(135deg, #fdf0f5 0%, #f5eeff 40%, #eef4ff 100%) !important;
    font-family: 'DM Sans', sans-serif !important;
    color: var(--text-dark) !important;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #fce4ec 0%, #ede7f6 100%) !important;
    border-right: 1px solid #f0d9e8 !important;
}
[data-testid="stSidebar"] * { color: var(--text-dark) !important; }

h1, h2, h3 {
    font-family: 'Playfair Display', serif !important;
    color: var(--text-dark) !important;
}

.stButton > button {
    background: linear-gradient(135deg, #f4a7b9, #c9b8e8) !important;
    color: white !important;
    border: none !important;
    border-radius: 50px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    padding: 0.5rem 1.4rem !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 4px 14px rgba(196,147,185,0.35) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 20px rgba(196,147,185,0.45) !important;
    background: linear-gradient(135deg, #e8919f, #b8a5dc) !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #e76fa0, #a07fd4) !important;
    box-shadow: 0 4px 18px rgba(160,127,212,0.45) !important;
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #d45e8f, #9070c5) !important;
}

.stTextArea textarea, .stTextInput input {
    border: 1.5px solid #e8c5d8 !important;
    border-radius: 14px !important;
    background: rgba(255,255,255,0.8) !important;
    font-family: 'DM Sans', sans-serif !important;
    color: var(--text-dark) !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: var(--rose) !important;
    box-shadow: 0 0 0 3px rgba(244,167,185,0.2) !important;
}

[data-testid="stMetricValue"] {
    font-family: 'Playfair Display', serif !important;
    color: var(--text-dark) !important;
    font-size: 1.6rem !important;
}
[data-testid="stMetricLabel"] {
    color: var(--text-mid) !important;
    font-size: 0.8rem !important;
    text-transform: uppercase;
    letter-spacing: 1px;
}

hr { border-color: #f0d5e8 !important; }

[data-testid="stExpander"] {
    border: 1.5px solid #f0d5e8 !important;
    border-radius: 14px !important;
    background: rgba(255,255,255,0.6) !important;
}

[data-testid="stDataFrame"] { border-radius: 14px !important; overflow: hidden; }
.stAlert { border-radius: 12px !important; border: none !important; }
.stRadio > div { gap: 10px; }
.stCaption, .stCaption p { color: var(--text-soft) !important; font-style: italic; }

[data-testid="stDownloadButton"] button {
    background: linear-gradient(135deg, #b2dfdb, #80cbc4) !important;
    color: white !important;
    border: none !important;
    border-radius: 50px !important;
}

.page-hero {
    background: linear-gradient(135deg, rgba(244,167,185,0.25), rgba(201,184,232,0.25));
    border-radius: 20px;
    padding: 28px 32px;
    margin-bottom: 24px;
    border: 1px solid rgba(244,167,185,0.3);
}
.page-hero h1 { margin: 0 0 6px 0 !important; font-size: 2rem !important; }
.page-hero p  { color: var(--text-mid); margin: 0; }

.flower-divider {
    text-align: center;
    margin: 18px 0;
    color: var(--rose);
    font-size: 1.1rem;
    letter-spacing: 8px;
    opacity: 0.7;
}

.option-card {
    background: rgba(255,255,255,0.85);
    border: 2px solid #f0d5e8;
    border-radius: 16px;
    padding: 18px 22px;
    margin: 8px 0;
    transition: all 0.2s ease;
    box-shadow: 0 3px 12px var(--shadow);
    font-family: 'DM Sans', sans-serif;
    color: var(--text-dark);
}
.option-label {
    display: inline-block;
    background: linear-gradient(135deg, var(--rose), var(--lavender));
    color: white;
    font-weight: 700;
    width: 32px; height: 32px;
    line-height: 32px;
    text-align: center;
    border-radius: 50%;
    margin-right: 12px;
    font-size: 0.85rem;
}
.correct-card {
    background: linear-gradient(135deg, #e8f8f0, #f0fff8) !important;
    border-color: #6dcf9e !important;
    box-shadow: 0 4px 16px rgba(109,207,158,0.25) !important;
}
.wrong-card {
    background: linear-gradient(135deg, #fff0f3, #fff5f7) !important;
    border-color: #f4a7b9 !important;
    box-shadow: 0 4px 16px rgba(244,167,185,0.25) !important;
}
.correct-label { background: linear-gradient(135deg, #6dcf9e, #43b882) !important; }
.wrong-label   { background: linear-gradient(135deg, #f4a7b9, #e07fa0) !important; }

.hint-card {
    border-radius: 16px;
    padding: 20px 24px;
    margin: 10px 0;
    border-left: 4px solid var(--rose);
    font-family: 'DM Sans', sans-serif;
}
.hint-1 { background: var(--sky-soft);  border-color: var(--sky); }
.hint-2 { background: var(--lav-soft);  border-color: var(--lavender); }
.hint-3 { background: var(--rose-soft); border-color: var(--rose); }
.hint-label {
    font-weight: 600;
    color: var(--text-dark);
    font-size: 0.9rem;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 8px;
}
.hint-text { color: var(--text-mid); font-size: 0.95rem; line-height: 1.6; }

.question-card {
    background: linear-gradient(135deg, rgba(255,255,255,0.9), rgba(252,228,236,0.4));
    border-radius: 18px;
    padding: 24px 28px;
    border: 1.5px solid rgba(244,167,185,0.35);
    box-shadow: 0 6px 24px var(--shadow);
    margin-bottom: 20px;
    font-family: 'Playfair Display', serif;
    font-size: 1.15rem;
    line-height: 1.7;
    color: var(--text-dark);
}

.article-preview {
    background: rgba(255,255,255,0.75);
    border-radius: 14px;
    padding: 18px 22px;
    border: 1px solid #f0d5e8;
    font-size: 0.95rem;
    line-height: 1.75;
    color: var(--text-mid);
}

.result-banner-correct {
    background: linear-gradient(135deg, #d4f5e9, #e8fff5);
    border: 2px solid #6dcf9e;
    border-radius: 16px;
    padding: 20px 24px;
    text-align: center;
    font-family: 'Playfair Display', serif;
    font-size: 1.3rem;
    color: #2e7d5e;
    margin: 16px 0;
}
.result-banner-wrong {
    background: linear-gradient(135deg, #ffe0e8, #fff0f4);
    border: 2px solid #f4a7b9;
    border-radius: 16px;
    padding: 20px 24px;
    text-align: center;
    font-family: 'Playfair Display', serif;
    font-size: 1.2rem;
    color: #c0526e;
    margin: 16px 0;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────
def init_state():
    defaults = {
        "article":         "",
        "question":        "",
        "options":         {},
        "correct_key":     "",
        "distractors":     [],
        "hints":           [],
        "hints_revealed":  [],
        "user_answer":     None,
        "checked":         False,
        "answer_revealed": False,
        "models_loaded":   False,
        "session_log":     [],
        "latencies":       [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ─────────────────────────────────────────────
#  MODEL LOADING
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="🌸 Waking up the AI…")
def load_models():
    inf.load_all_models()
    return True


# ─────────────────────────────────────────────
#  EVAL RESULTS LOADER
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False, ttl=60)
def load_eval_results():
    try:
        with open("data/processed/eval_results.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:12px 0 4px 0;'>
        <div style='font-size:2.4rem;'>🌸</div>
        <div style='font-family:"Playfair Display",serif; font-size:1.15rem;
                    color:#4a3f5c; font-weight:600; margin-top:4px;'>
            RACE RC System
        </div>
        <div style='font-size:0.78rem; color:#a89ab8; margin-top:2px; font-style:italic;'>
            Intelligent Comprehension &amp; Quiz
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color:#f0d5e8; margin:14px 0;'>", unsafe_allow_html=True)

    screen = st.radio(
        "Navigate",
        ["📄  Article Input", "✨  Quiz View", "💡  Hint Panel", "📊  Analytics"],
        index=0,
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border-color:#f0d5e8; margin:14px 0;'>", unsafe_allow_html=True)

    q_ready = bool(st.session_state["question"])
    st.markdown(f"""
    <div style='font-size:0.78rem; color:#a89ab8; text-align:center; line-height:2;'>
        Quiz loaded &nbsp;
        <span style='background:{"#d4f5e9" if q_ready else "#ffe0e8"};
                     color:{"#2e7d5e" if q_ready else "#c0526e"};
                     border-radius:20px; padding:2px 10px; font-weight:600;'>
            {"✓ yes" if q_ready else "✗ no"}
        </span><br>
        Models loaded &nbsp;
        <span style='background:{"#d4f5e9" if st.session_state["models_loaded"] else "#ffe0e8"};
                     color:{"#2e7d5e" if st.session_state["models_loaded"] else "#c0526e"};
                     border-radius:20px; padding:2px 10px; font-weight:600;'>
            {"✓ yes" if st.session_state["models_loaded"] else "✗ no"}
        </span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color:#f0d5e8; margin:14px 0;'>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.72rem; color:#c8aec8; text-align:center; line-height:1.8;'>
        NUCES FAST · AI Lab · Spring 2026<br>
        <span style='opacity:0.7;'>OHE + LR + SVM + NB Ensemble</span>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_test_samples(n: int = 200):
    try:
        df = pd.read_pickle("data/processed/test_df.pkl")
        return df.head(n)
    except Exception:
        return None


def shuffle_options(correct_answer: str, distractors: list) -> tuple:
    all_opts  = [correct_answer] + distractors[:3]
    random.shuffle(all_opts)
    keys      = ["A", "B", "C", "D"]
    options   = {k: v for k, v in zip(keys, all_opts)}
    correct_k = next(k for k, v in options.items() if v == correct_answer)
    return options, correct_k


def flower_divider():
    st.markdown(
        "<div class='flower-divider'>✿ ✾ ✿ ✾ ✿</div>",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════
#  SCREEN 1 — ARTICLE INPUT
# ══════════════════════════════════════════════════════════════

if screen == "📄  Article Input":

    st.markdown("""
    <div class='page-hero'>
        <h1>📄 Article Input</h1>
        <p>Paste a reading passage <em>or</em> pull a random sample from the RACE dataset —
           then let the AI do the magic ✨</p>
    </div>
    """, unsafe_allow_html=True)

    col_input, col_quick = st.columns([3, 1], gap="large")

    with col_quick:
        st.markdown("""
        <div style='background:rgba(255,255,255,0.7); border-radius:16px; padding:18px;
                    border:1.5px solid #f0d5e8; text-align:center;'>
            <div style='font-size:1.5rem;'>🎲</div>
            <div style='font-family:"Playfair Display",serif; font-size:0.95rem;
                        color:#4a3f5c; font-weight:600; margin:6px 0 12px;'>Quick Load</div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🌸 Random RACE Sample", use_container_width=True):
            samples = load_test_samples()
            if samples is not None:
                row = samples.sample(1).iloc[0]
                st.session_state["_loaded_row"] = row.to_dict()
                st.session_state["article"]     = row["article"]
                st.rerun()
            else:
                st.warning("Test data not found. Run preprocessing.py first.")

        st.markdown("""
        <div style='font-size:0.8rem; color:#a89ab8; text-align:center;
                    font-style:italic; margin-top:12px;'>
            ↙ or paste your own article
        </div>
        """, unsafe_allow_html=True)

    with col_input:
        article_text = st.text_area(
            "Reading Passage",
            value=st.session_state["article"],
            height=280,
            placeholder=(
                "Paste your reading passage here...\n\n"
                "Example:\n"
                "Marie Curie was a physicist and chemist who became the first woman "
                "to win a Nobel Prize. She discovered polonium and radium..."
            ),
            label_visibility="collapsed",
        )
        st.session_state["article"] = article_text

    flower_divider()

    if "_loaded_row" in st.session_state:
        loaded_article = st.session_state["_loaded_row"].get("article", "")
        if article_text.strip() == loaded_article.strip():
            row = st.session_state["_loaded_row"]
            st.markdown(f"""
            <div style='background:var(--lav-soft); border-radius:14px; padding:16px 20px;
                        border:1.5px solid #d8c8f0; margin-bottom:12px;'>
                <span style='font-size:0.75rem; text-transform:uppercase; letter-spacing:1px;
                             color:#9b8ab0; font-weight:600;'>Loaded from RACE</span><br>
                <span style='color:#4a3f5c; font-family:"Playfair Display",serif;
                             font-size:0.95rem; line-height:1.6;'>{row['question']}</span><br>
                <span style='font-size:0.8rem; color:#a89ab8; margin-top:4px; display:block;'>
                    Correct: <strong style='color:#7b6e8a;'>
                        {row['answer']} — {row[row['answer']]}
                    </strong>
                </span>
            </div>
            """, unsafe_allow_html=True)

    if not st.session_state["article"].strip():
        st.markdown("""
        <div style='text-align:center; padding:20px; color:#a89ab8; font-style:italic;'>
            👆 Please enter or load an article to get started
        </div>
        """, unsafe_allow_html=True)
    else:
        word_count = len(st.session_state["article"].split())
        st.markdown(f"""
        <div style='display:flex; align-items:center; gap:12px; margin-bottom:16px;'>
            <div style='background:#e8f5f0; border-radius:20px; padding:6px 14px;
                        font-size:0.82rem; color:#2e7d5e; font-weight:500;'>
                ✓ Article loaded · {word_count} words
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🚀 Generate Quiz", type="primary"):

            if "_loaded_row" in st.session_state:
                loaded_article = st.session_state["_loaded_row"].get("article", "")
                if article_text.strip() != loaded_article.strip():
                    del st.session_state["_loaded_row"]

            if not st.session_state["models_loaded"]:
                with st.spinner("🌸 Loading AI models for the first time…"):
                    try:
                        load_models()
                        st.session_state["models_loaded"] = True
                    except Exception as e:
                        st.error(
                            f"❌ Could not load models: {e}\n\n"
                            "Run `python src/preprocessing.py` → "
                            "`python src/model_a_train.py` → "
                            "`python src/model_b_train.py` first."
                        )
                        st.stop()

            article = st.session_state["article"]

            with st.spinner("✨ Generating question and extracting answer…"):
                t0 = time.time()
                if "_loaded_row" in st.session_state:
                    row            = st.session_state["_loaded_row"]
                    question       = row["question"]
                    correct_answer = row[row["answer"]]
                else:
                    question, correct_answer = inf.generate_question_and_answer(article)

            with st.spinner("🎀 Generating distractors…"):
                distractors        = inf.generate_distractors(article, question, correct_answer)
                options, correct_k = shuffle_options(correct_answer, distractors)

            with st.spinner("💡 Generating hints…"):
                hints = inf.generate_hints(article, question)

            latency = round((time.time() - t0) * 1000, 1)
            st.session_state["latencies"].append(latency)

            st.session_state.update({
                "question":        question,
                "options":         options,
                "correct_key":     correct_k,
                "distractors":     distractors,
                "hints":           hints,
                "hints_revealed":  [],
                "user_answer":     None,
                "checked":         False,
                "answer_revealed": False,
            })

            st.success(f"✨ Quiz ready in {latency} ms!  Head to **✨ Quiz View**.")


# ══════════════════════════════════════════════════════════════
#  SCREEN 2 — QUIZ VIEW
# ══════════════════════════════════════════════════════════════

elif screen == "✨  Quiz View":

    st.markdown("""
    <div class='page-hero'>
        <h1>✨ Quiz View</h1>
        <p>Read the question carefully and pick the answer you think is correct 🌷</p>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state["question"]:
        st.warning("⚠️  No quiz generated yet. Go to **📄 Article Input** and click 'Generate Quiz' first.")
        st.stop()

    with st.expander("📖 Read the Article", expanded=False):
        st.markdown(
            f"<div class='article-preview'>{st.session_state['article']}</div>",
            unsafe_allow_html=True,
        )

    flower_divider()

    st.markdown(
        f"<div class='question-card'>❓ {st.session_state['question']}</div>",
        unsafe_allow_html=True,
    )

    options     = st.session_state["options"]
    correct_k   = st.session_state["correct_key"]
    checked     = st.session_state["checked"]
    user_answer = st.session_state["user_answer"]

    if not checked:
        choice = st.radio(
            "Choose your answer:",
            list(options.keys()),
            format_func=lambda k: f"{k})  {options[k]}",
            index=None,
            label_visibility="collapsed",
        )

        for k, v in options.items():
            sel = "border-color:#c9b8e8; background:rgba(201,184,232,0.15);" \
                  if choice == k else ""
            st.markdown(
                f"""<div class='option-card' style='{sel}'>
                        <span class='option-label'>{k}</span>
                        <span style='font-size:0.97rem;'>{v}</span>
                    </div>""",
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("✅ Check My Answer", type="primary", disabled=(choice is None)):
            if not st.session_state["models_loaded"]:
                load_models()
                st.session_state["models_loaded"] = True

            st.session_state["user_answer"] = choice
            st.session_state["checked"]     = True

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

    else:
        is_correct = (user_answer == correct_k)

        for key, text in options.items():
            if key == correct_k:
                cc, lc, icon = "option-card correct-card", "option-label correct-label", "✓ "
            elif key == user_answer and key != correct_k:
                cc, lc, icon = "option-card wrong-card",   "option-label wrong-label",   "✗ "
            else:
                cc, lc, icon = "option-card",               "option-label",               ""

            st.markdown(
                f"""<div class='{cc}'>
                        <span class='{lc}'>{key}</span>
                        <span style='font-size:0.97rem;'>{icon}{text}</span>
                    </div>""",
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        if is_correct:
            st.markdown("""
            <div class='result-banner-correct'>
                🎉 Brilliant! That's absolutely correct! 🌸
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='result-banner-wrong'>
                💔 Not quite! The correct answer was &nbsp;
                <strong>{correct_k}) {options[correct_k]}</strong>
            </div>""", unsafe_allow_html=True)

        log = st.session_state["session_log"][-1]
        c1, c2 = st.columns(2)
        c1.metric("🤖 Model Confidence", log["confidence"])
        c2.metric("⚡ Inference Time",   f"{log['latency_ms']} ms")

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔄 Try Another Question"):
            st.session_state.update({
                "checked": False, "user_answer": None,
                "answer_revealed": False, "hints_revealed": [],
            })
            st.rerun()


# ══════════════════════════════════════════════════════════════
#  SCREEN 3 — HINT PANEL
# ══════════════════════════════════════════════════════════════

elif screen == "💡  Hint Panel":

    st.markdown("""
    <div class='page-hero'>
        <h1>💡 Hint Panel</h1>
        <p>Reveal hints one by one — the answer waits at the very end 🔮</p>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state["question"]:
        st.warning("⚠️  No quiz loaded. Go to **📄 Article Input** first.")
        st.stop()

    st.markdown(
        f"<div class='question-card'>❓ {st.session_state['question']}</div>",
        unsafe_allow_html=True,
    )

    flower_divider()

    hints = st.session_state["hints"]
    if not hints:
        st.info("No hints available for this question.")
        st.stop()

    hint_meta = [
        ("💙 Hint 1", "General Clue",  "hint-1"),
        ("💜 Hint 2", "More Specific", "hint-2"),
        ("🌸 Hint 3", "Near-Explicit", "hint-3"),
    ]
    revealed = st.session_state["hints_revealed"]

    for i, ((icon_lbl, sub, css_cls), hint) in enumerate(zip(hint_meta, hints)):
        if i < len(revealed):
            st.markdown(f"""
            <div class='hint-card {css_cls}'>
                <div class='hint-label'>{icon_lbl} — {sub}</div>
                <div class='hint-text'>{hint}</div>
            </div>""", unsafe_allow_html=True)
        else:
            col_btn, col_msg = st.columns([1, 3])
            with col_btn:
                if st.button(f"Reveal {icon_lbl}", key=f"hint_{i}"):
                    st.session_state["hints_revealed"].append(i)
                    st.rerun()
            with col_msg:
                st.markdown(
                    f"<div style='color:#c8aec8; font-style:italic; line-height:2.5;'>"
                    f"✧ {icon_lbl} hidden — click to reveal</div>",
                    unsafe_allow_html=True,
                )

    if len(revealed) >= len(hints) and not st.session_state["answer_revealed"]:
        flower_divider()
        if st.button("🔓 Reveal Answer", type="primary"):
            st.session_state["answer_revealed"] = True
            st.rerun()

    if st.session_state["answer_revealed"]:
        ck  = st.session_state["correct_key"]
        opt = st.session_state["options"]
        st.markdown(f"""
        <div style='background:linear-gradient(135deg,#d4f5e9,#e8fff5);
                    border:2px solid #6dcf9e; border-radius:16px;
                    padding:22px 28px; text-align:center; margin-top:12px;'>
            <div style='font-size:0.8rem; text-transform:uppercase; letter-spacing:1.5px;
                        color:#2e7d5e; font-weight:600; margin-bottom:6px;'>
                ✨ The Answer Is
            </div>
            <div style='font-family:"Playfair Display",serif; font-size:1.35rem; color:#1a5c44;'>
                {ck})  {opt[ck]}
            </div>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  SCREEN 4 — ANALYTICS DASHBOARD
# ══════════════════════════════════════════════════════════════

elif screen == "📊  Analytics":

    st.markdown("""
    <div class='page-hero'>
        <h1>📊 Analytics Dashboard</h1>
        <p>Live session metrics and pre-computed test-set evaluation results 🔬</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Session metrics ──
    st.markdown("""
    <div style='font-family:"Playfair Display",serif; font-size:1.1rem;
                color:#4a3f5c; margin-bottom:14px;'>📈 This Session</div>
    """, unsafe_allow_html=True)

    log  = st.session_state["session_log"]
    lats = st.session_state["latencies"]
    n_answered  = len(log)
    n_correct   = sum(1 for r in log if "Correct" in r["result"])
    session_acc = n_correct / max(n_answered, 1)
    avg_lat     = round(np.mean(lats), 1) if lats else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Questions Answered", n_answered)
    c2.metric("Correct Answers",    n_correct)
    c3.metric("Session Accuracy",   f"{session_acc:.1%}")
    c4.metric("Avg Latency",        f"{avg_lat} ms")

    if log:
        st.markdown("<br>", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(log), use_container_width=True)
        csv_buf = io.StringIO()
        pd.DataFrame(log).to_csv(csv_buf, index=False)
        st.download_button(
            "🌿 Export Session Results (CSV)",
            data=csv_buf.getvalue(),
            file_name="session_results.csv",
            mime="text/csv",
        )

    # ── Live session Model A metrics + confusion matrix ──
    if log:
        flower_divider()
        st.markdown("""
        <div style='font-family:"Playfair Display",serif; font-size:1.1rem;
                    color:#4a3f5c; margin-bottom:10px;'>🧮 Session — Model A Live Metrics</div>
        """, unsafe_allow_html=True)

        n_tp   = sum(1 for r in log if "Correct" in r["result"])
        n_fp   = sum(1 for r in log if "Wrong"   in r["result"])
        prec_s = n_tp / max(n_tp + n_fp, 1)
        rec_s  = 1.0 if n_tp > 0 else 0.0
        f1_s   = 2 * prec_s * rec_s / max(prec_s + rec_s, 1e-9)

        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Session Precision", f"{prec_s:.2%}")
        mc2.metric("Session Recall",    f"{rec_s:.2%}")
        mc3.metric("Session F1",        f"{f1_s:.2%}")

        st.markdown("**Confusion Matrix (last N session inferences)**")
        if len(log) >= 2:
            from sklearn.metrics import confusion_matrix as sk_cm
            y_t     = [1 if "Correct" in r["result"] else 0 for r in log]
            y_p     = [1 if float(r["confidence"].strip('%')) / 100 >= 0.5 else 0 for r in log]
            cm_sess = sk_cm(y_t, y_p, labels=[1, 0])
            cm_df   = pd.DataFrame(
                cm_sess,
                index=["Actual Correct", "Actual Wrong"],
                columns=["Predicted Correct", "Predicted Wrong"],
            )
            st.dataframe(cm_df, use_container_width=True)
        else:
            st.caption("Answer at least 2 questions to see confusion matrix.")

    flower_divider()

    # ── Pre-computed test-set metrics from eval_results.json ──
    st.markdown("""
    <div style='font-family:"Playfair Display",serif; font-size:1.1rem;
                color:#4a3f5c; margin-bottom:6px;'>🔬 Test-Set Metrics (from last evaluate.py run)</div>
    """, unsafe_allow_html=True)
    st.caption("Run `python src/evaluate.py` to refresh these numbers.")

    eval_data = load_eval_results()

    if eval_data is None:
        st.warning("⚠️ No evaluation results found. Run `python src/evaluate.py` first.")
    else:
        # Model A table
        ma = eval_data.get("model_a", [])
        if ma:
            ma_df = pd.DataFrame(ma)
            # keep only display columns that exist
            display_cols = [c for c in ["Model","Type","4-Way Acc","Accuracy","F1","Precision","Recall"] if c in ma_df.columns]
            ma_df = ma_df[display_cols].copy()
            for col in ["4-Way Acc","Accuracy","F1","Precision","Recall"]:
                if col in ma_df.columns:
                    ma_df[col] = ma_df[col].apply(
                        lambda x: f"{x:.4f}" if isinstance(x, float) else x)
            st.table(ma_df)

        # Unsupervised table
        unsup = eval_data.get("unsupervised", [])
        if unsup:
            st.markdown("**Unsupervised / Semi-Supervised**")
            st.table(pd.DataFrame(unsup))

        st.markdown("""
        <div style='background:var(--lav-soft); border-radius:12px; padding:14px 18px;
                    border-left:4px solid var(--lavender); font-size:0.88rem; color:#7b6e8a;'>
            💡 <strong>Note:</strong> Traditional ML on RACE typically achieves 30–50% 4-way accuracy.
            SVM/NB/Ensemble collapse to majority-class prediction (75% binary acc, 0.43 F1).
            LR and RF are the genuinely learning models. BERT achieves ~90% for reference.
        </div>
        """, unsafe_allow_html=True)

        flower_divider()

        # Model B metrics
        mb = eval_data.get("model_b", {})
        if mb:
            st.markdown("""
            <div style='font-family:"Playfair Display",serif; font-size:1.1rem;
                        color:#4a3f5c; margin-bottom:14px;'>🎯 Model B — Distractor &amp; Hint Generation</div>
            """, unsafe_allow_html=True)

            mb_display = {
                "Distractor Precision": mb.get("precision"),
                "Distractor Recall":    mb.get("recall"),
                "Distractor F1":        mb.get("f1"),
                "Ranker Accuracy":      mb.get("ranker_accuracy"),
                "Hint Precision":       mb.get("hint_precision"),
                "Hint Ranker R²":       mb.get("r2"),
                "Hint Ranker RMSE":     mb.get("rmse"),
                "Hint Ranker MAE":      mb.get("mae"),
            }
            mb_cols = st.columns(4)
            for i, (k, v) in enumerate(mb_display.items()):
                display_val = (f"{v:.4f}" if isinstance(v, float)
                               else ("N/A" if v is None else str(v)))
                mb_cols[i % 4].metric(k, display_val)

            st.caption(
                "Ranker Accuracy = fraction where top-ranked distractor is not the correct answer. "
                "Hint Precision = fraction of generated hints overlapping gold answer sentence."
            )

    flower_divider()

    # ── Latency chart ──
    st.markdown("""
    <div style='font-family:"Playfair Display",serif; font-size:1.1rem;
                color:#4a3f5c; margin-bottom:10px;'>⏱ Inference Latency (ms)</div>
    """, unsafe_allow_html=True)

    if lats:
        st.line_chart(pd.DataFrame({"Latency (ms)": lats}))
    else:
        st.markdown("""
        <div style='text-align:center; color:#c8aec8; font-style:italic; padding:20px;'>
            ✧ Answer some questions in Quiz View to see latency data ✧
        </div>
        """, unsafe_allow_html=True)