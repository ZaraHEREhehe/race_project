# RACE Reading Comprehension & Quiz Generation System
**NUCES FAST — Artificial Intelligence Lab Project | BS CS Spring 2026**

---

## Quick Start (5 commands)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Preprocess the RACE dataset  (downloads automatically from HuggingFace)
python src/preprocessing.py

# 3. Train Model A  (LR, SVM, NB, RF, K-Means, Label Propagation, Ensemble)
python src/model_a_train.py

# 4. Train Model B  (Distractor Ranker + Hint Ranker)
python src/model_b_train.py

# 5. Launch the Streamlit UI
streamlit run ui/app.py
```

That's it! The models download and train automatically.

---

## Project Structure

```
race_rc_project/
├── data/
│   ├── raw/          # Original RACE CSV files (auto-created)
│   └── processed/    # Feature matrices, pickled DataFrames
├── models/
│   ├── model_a/traditional/   # LR, SVM, NB, RF, KMeans, LabelSpreading, GMM, ensemble
│   └── model_b/traditional/   # OHE distractor ranker, ML distractor ranker, hint ranker
├── src/
│   ├── preprocessing.py   # Step 1: load RACE, build OHE features
│   ├── model_a_train.py   # Step 2: train all Model A classifiers
│   ├── model_b_train.py   # Step 3: train distractor & hint models
│   ├── inference.py       # Unified prediction API
│   └── evaluate.py        # Full evaluation report
├── ui/
│   └── app.py             # Streamlit app (4 screens)
├── requirements.txt
└── README.md
```

---

## What Each File Does

| File | Purpose |
|------|---------|
| `preprocessing.py` | Loads RACE from HuggingFace, cleans text, builds One-Hot Encoding (OHE) + handcrafted features, saves sparse matrices |
| `model_a_train.py` | Trains **LR, SVM, NB, RF** (supervised), **K-Means, GMM** (unsupervised), **Label Spreading** (semi-supervised), and a **Soft-Voting Ensemble** |
| `model_b_train.py` | Trains **OHE+Cosine distractor ranker**, **ML distractor ranker**, **rule-based hint extractor**, and **ML hint ranker** |
| `inference.py` | Single API: `verify_answer()`, `predict_best_answer()`, `generate_distractors()`, `generate_hints()`, `generate_question()` |
| `evaluate.py` | Prints full metrics: Accuracy, 4-Way Accuracy, F1, Precision, Recall, EM, Confusion Matrix, R², RMSE, MAE |
| `ui/app.py` | Streamlit UI with 4 screens + analytics dashboard |

---

## Expected Performance

Traditional ML on RACE is hard. Expect:

| Model | 4-Way Accuracy |
|-------|---------------|
| Naive Bayes | ~35% |
| Random Forest | ~40% |
| Logistic Regression | ~45% |
| SVM | ~46% |
| **Soft-Vote Ensemble** | **~48%** |

> Random chance = 25%.  BERT-base = ~90%.  
> Your classical ML results are valid and expected for this project scope.

---

## Ethical Considerations

- **Bias**: RACE passages come from Chinese school exams. Models may not generalise to all English dialects.
- **Accessibility**: the Streamlit UI uses high-contrast colours and works with keyboard navigation.
- **Academic Integrity**: AI-generated questions must be reviewed by a human before use in real exams.
- **Transparency**: the UI clearly labels all outputs as AI-generated.

---

## References

- Lai et al. (2017). RACE: Large-scale ReAding Comprehension Dataset From Examinations. EMNLP.
- Devlin et al. (2019). BERT. NAACL.
- Du et al. (2017). Learning to Ask. ACL.
- Guo et al. (2016). Generating Distractors for Reading Comprehension Questions. AAAI.
- Papineni et al. (2002). BLEU. ACL.
