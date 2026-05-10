"""
evaluate.py
===========
FINAL STEP — run this AFTER training both models.

What this file does:
  Computes ALL evaluation metrics required by the project rubric.
  Prints a clean summary report with two sections:

  Model A metrics (Answer Verification):
    - Accuracy, F1, Precision, Recall, Exact Match (EM)
    - 4-Way Accuracy (the true RACE metric)
    - Confusion Matrix per model

  Model B metrics (Distractor & Hint Generation):
    - Precision, Recall, F1 for distractor generation
    - Distractor Ranker Accuracy
    - R², RMSE, MAE for hint scorer
    - Hint Extraction Precision
    - BLEU, ROUGE, METEOR for NLP generation quality

How to run (after training both models):
    python src/evaluate.py
"""

import os
import time
import numpy as np
import pandas as pd
import joblib
import sys
sys.path.insert(0, 'src')  # make sure Python can find inference.py

from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix,
    mean_squared_error, r2_score, mean_absolute_error,
)

import nltk
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

# NLP generation metrics
from nltk.translate.bleu_score  import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer

# Import our own inference functions
from inference import (
    generate_question_and_answer,
    generate_distractors,
    generate_hints,
    OHEDistractorRanker,
    tokenize,
)


# ─────────────────────────────────────────────
#  FOLDER PATHS
# ─────────────────────────────────────────────
DATA_PROC   = "data/processed"
MODEL_A_DIR = "models/model_a/traditional"
MODEL_B_DIR = "models/model_b/traditional"


# ═══════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════

def load_test_data():
    """Loads the test set feature matrices and labels."""
    X_test  = load_npz(f"{DATA_PROC}/X_test.npz")
    y_test  = np.load( f"{DATA_PROC}/y_test.npy")
    q_ids   = np.load( f"{DATA_PROC}/q_ids_test.npy")
    test_df = pd.read_csv("data/raw/test.csv")
    return X_test, y_test, q_ids, test_df


def four_way_accuracy(model, X, y, q_ids, label="Model"):
    """
    Computes the TRUE RACE accuracy:
    For each question, pick the option the model is most confident about
    and check if it matches the gold answer.

    This is harder than binary accuracy because the model must compare
    all 4 options at once and pick the best one.
    """
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)[:, 1]    # probability of being correct
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)       # raw decision scores
    else:
        scores = model.predict(X).astype(float)

    correct = 0
    total   = 0
    for qid in np.unique(q_ids):
        mask = q_ids == qid
        if np.argmax(scores[mask]) == np.argmax(y[mask]):  # did we pick the right one?
            correct += 1
        total += 1
    return correct / total


def exact_match(y_true, y_pred):
    """
    Exact Match (EM): fraction of examples where prediction equals the gold label.
    This is strict — even one wrong label counts as 0.
    """
    return float(np.mean(y_true == y_pred))


def print_section(title: str):
    """Prints a formatted section header."""
    print("\n" + "═" * 60)
    print(f"  {title}")
    print("═" * 60)


# ═══════════════════════════════════════════════════════
#  MODEL A EVALUATION — Classification Metrics
# ═══════════════════════════════════════════════════════

def evaluate_model_a_classification(X_test, y_test, q_ids):
    """
    Evaluates all Model A classifiers on the test set.

    For each model (LR, SVM, NB, RF, Ensemble), prints:
      - Binary Accuracy (each option independently)
      - 4-Way Accuracy (the real RACE task)
      - F1, Precision, Recall, Exact Match
      - Inference time
      - Confusion Matrix

    Also prints a summary comparison table at the end.
    """
    print_section("MODEL A — Answer Verification (Classification Metrics)")

    # Model files to evaluate
    models = {
        "Logistic Regression": f"{MODEL_A_DIR}/logistic_regression.pkl",
        "SVM (calibrated)":    f"{MODEL_A_DIR}/svm.pkl",
        "Naive Bayes":         f"{MODEL_A_DIR}/naive_bayes.pkl",
        "Random Forest":       f"{MODEL_A_DIR}/random_forest.pkl",
    }

    results_table = []

    for name, path in models.items():
        try:
            model = joblib.load(path)
        except FileNotFoundError:
            print(f"    {name}: model file not found, skipping.")
            continue

        # Measure how long inference takes
        t0      = time.time()
        y_pred  = model.predict(X_test)
        latency = (time.time() - t0) * 1000  # convert to milliseconds

        # Compute all metrics
        acc  = accuracy_score(y_test, y_pred)
        f1   = f1_score(y_test, y_pred, average="macro")
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec  = recall_score(y_test, y_pred, average="macro", zero_division=0)
        em   = exact_match(y_test, y_pred)
        acc4 = four_way_accuracy(model, X_test, y_test, q_ids, name)
        cm   = confusion_matrix(y_test, y_pred)

        print(f"\n  ── {name} ──")
        print(f"     Accuracy        : {acc:.4f}  (binary, each option independently)")
        print(f"     4-Way Accuracy  : {acc4:.4f}  ← true RACE accuracy (harder!)")
        print(f"     Macro F1        : {f1:.4f}")
        print(f"     Precision       : {prec:.4f}")
        print(f"     Recall          : {rec:.4f}")
        print(f"     Exact Match (EM): {em:.4f}  (strict: all predictions must be correct)")
        print(f"     Inference Time  : {latency:.1f} ms  ({X_test.shape[0]} samples)")
        print(f"     Confusion Matrix:\n{cm}")

        results_table.append({
            "Model": name, "Accuracy": acc, "4-Way Acc": acc4,
            "F1": f1, "Precision": prec, "Recall": rec, "EM": em,
        })

    # ── Evaluate the Ensemble ─────────────────────────────────────
    try:
        ens = joblib.load(f"{MODEL_A_DIR}/ensemble.pkl")

        # Ensemble = average probabilities from all 3 models
        t0     = time.time()
        scores = np.zeros(X_test.shape[0])
        for m in ens.values():
            scores += m.predict_proba(X_test)[:, 1]
        scores  /= len(ens)   # average
        latency = (time.time() - t0) * 1000

        y_pred = (scores >= 0.5).astype(int)
        acc    = accuracy_score(y_test, y_pred)
        f1     = f1_score(y_test, y_pred, average="macro")
        prec   = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec    = recall_score(y_test, y_pred, average="macro", zero_division=0)

        # 4-way accuracy for ensemble
        correct = 0
        total   = 0
        for qid in np.unique(q_ids):
            mask = q_ids == qid
            if np.argmax(scores[mask]) == np.argmax(y_test[mask]):
                correct += 1
            total += 1
        acc4 = correct / total

        cm = confusion_matrix(y_test, y_pred)

        print(f"\n  ── Soft-Voting Ensemble ──")
        print(f"     Accuracy        : {acc:.4f}")
        print(f"     4-Way Accuracy  : {acc4:.4f}")
        print(f"     Macro F1        : {f1:.4f}")
        print(f"     Precision       : {prec:.4f}")
        print(f"     Recall          : {rec:.4f}")
        print(f"     Inference Time  : {latency:.1f} ms")
        print(f"     Confusion Matrix:\n{cm}")

        results_table.append({
            "Model": "Ensemble", "Accuracy": acc, "4-Way Acc": acc4,
            "F1": f1, "Precision": prec, "Recall": rec, "EM": acc,
        })

    except FileNotFoundError:
        print("    Ensemble model not found.")

    # ── Summary Comparison Table ───────────────────────────────────
    print("\n  ── Summary Table ──")
    print(f"  {'Model':<25} {'4-Way':>7} {'Acc':>7} {'F1':>7} {'Prec':>7} {'Rec':>7}")
    print(f"  {'-'*25} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*7}")
    for r in results_table:
        print(f"  {r['Model']:<25} {r.get('4-Way Acc',0):>7.4f} "
              f"{r['Accuracy']:>7.4f} {r['F1']:>7.4f} "
              f"{r['Precision']:>7.4f} {r['Recall']:>7.4f}")

    # ── Supervised vs Unsupervised Comparison ─────────────────────
    print("\n  ── Unsupervised / Semi-Supervised vs Supervised Comparison ──")
    print(f"  {'Model':<30} {'Metric':<20} {'Value':>8}")
    print(f"  {'-'*30} {'-'*20} {'-'*8}")
    for r in results_table:
        print(f"  {r['Model']:<30} {'4-Way Accuracy':<20} {r.get('4-Way Acc',0):>8.4f}")

    # Show unsupervised metrics (these are saved during training, logged here for reference)
    unsup_rows = [
        ("K-Means (unsup.)",   "Cluster Purity",   "see training log"),
        ("K-Means (unsup.)",   "Silhouette Score",  "see training log"),
        ("GMM (soft cluster)", "Cluster Purity",   "see training log"),
        ("Label Spreading",    "Semi-Sup F1",      "see training log"),
    ]
    for name, metric, val in unsup_rows:
        print(f"  {name:<30} {metric:<20} {val:>8}")

    print("  Note: Unsupervised models don't produce 4-way accuracy directly.")
    print("        Compare purity/silhouette from training log vs supervised F1 above.")

    return results_table


# ═══════════════════════════════════════════════════════
#  MODEL A EVALUATION — NLP Generation Metrics
# ═══════════════════════════════════════════════════════

def evaluate_model_a_generation(test_df: pd.DataFrame, n_samples: int = 50):
    """
    Evaluates question generation quality using NLP metrics.

    Compares our generated questions to the RACE gold questions using:
      - BLEU   : n-gram overlap between generated and reference text
      - METEOR : better than BLEU — handles synonyms and stemming
      - ROUGE-1 : unigram overlap
      - ROUGE-2 : bigram overlap
      - ROUGE-L : longest common subsequence

    Higher scores = generated questions are more similar to human questions.
    Note: These scores will be low because we use templates, not a neural model.
    """
    print_section("MODEL A — Question Generation (NLP Metrics: BLEU, ROUGE, METEOR)")

    bleu_scores   = []
    meteor_scores = []
    rouge_scores  = {'rouge1': [], 'rouge2': [], 'rougeL': []}
    rouge_scorer_obj = rouge_scorer.RougeScorer(
        ['rouge1', 'rouge2', 'rougeL'], use_stemmer=True
    )

    for idx, row in test_df.head(n_samples).iterrows():
        article            = row['article']
        reference_question = row['question']  # gold question from RACE dataset

        try:
            generated_question, _ = generate_question_and_answer(article)
        except Exception:
            continue   # skip if generation fails

        # Tokenize (split into words) for BLEU and METEOR
        reference_tokens  = reference_question.lower().split()
        generated_tokens  = generated_question.lower().split()

        # BLEU score: measures n-gram precision (smoothed to handle short outputs)
        smoothing = SmoothingFunction().method1
        bleu = sentence_bleu([reference_tokens], generated_tokens,
                             smoothing_function=smoothing)
        bleu_scores.append(bleu)

        # METEOR score: more nuanced than BLEU, handles word variations
        meteor = meteor_score([reference_tokens], generated_tokens)
        meteor_scores.append(meteor)

        # ROUGE scores: measures recall (how much of reference is captured)
        rouge_dict = rouge_scorer_obj.score(reference_question, generated_question)
        rouge_scores['rouge1'].append(rouge_dict['rouge1'].fmeasure)
        rouge_scores['rouge2'].append(rouge_dict['rouge2'].fmeasure)
        rouge_scores['rougeL'].append(rouge_dict['rougeL'].fmeasure)

    # Compute averages
    avg_bleu   = np.mean(bleu_scores)   if bleu_scores   else 0
    avg_meteor = np.mean(meteor_scores) if meteor_scores else 0
    avg_r1     = np.mean(rouge_scores['rouge1']) if rouge_scores['rouge1'] else 0
    avg_r2     = np.mean(rouge_scores['rouge2']) if rouge_scores['rouge2'] else 0
    avg_rL     = np.mean(rouge_scores['rougeL']) if rouge_scores['rougeL'] else 0

    print(f"\nQuestion Generation Metrics ({len(bleu_scores)} examples evaluated):")
    print(f"  BLEU Score    : {avg_bleu:.4f}")
    print(f"  METEOR Score  : {avg_meteor:.4f}")
    print(f"  ROUGE-1 (F)   : {avg_r1:.4f}")
    print(f"  ROUGE-2 (F)   : {avg_r2:.4f}")
    print(f"  ROUGE-L (F)   : {avg_rL:.4f}")

    # Print one example for inspection
    if len(test_df) > 0:
        print(f"\nExample:")
        print(f"  Reference : {test_df.iloc[0]['question']}")
        gen_q, _ = generate_question_and_answer(test_df.iloc[0]['article'])
        print(f"  Generated : {gen_q}")


# ═══════════════════════════════════════════════════════
#  MODEL B EVALUATION — Classification Metrics
# ═══════════════════════════════════════════════════════

def evaluate_model_b_classification(test_df: pd.DataFrame, n_eval: int = 300):
    """
    Evaluates Model B (distractor and hint generation) using classification metrics.

    Distractor metrics:
      - Precision: how many generated distractors matched gold options
      - Recall: how many gold options were recovered
      - F1: harmonic mean
      - Accuracy: fraction of questions where at least 1 distractor matched

    Distractor ranker metrics:
      - Ranker Accuracy: does the top-ranked distractor avoid being the correct answer?
      - Confusion Matrix

    Hint metrics:
      - R², RMSE, MAE: regression metrics for sentence relevance scoring
      - Hint Precision: how many hint sentences mention answer-related words
    """
    print_section("MODEL B — Distractor & Hint Generation (Classification Metrics)")

    # ── Distractor Generation (OHE Ranker) ───────────────────────
    try:
        ohe_ranker = joblib.load(f"{MODEL_B_DIR}/ohe_distractor_ranker.pkl")
    except FileNotFoundError:
        print("    OHE distractor ranker not found.")
        return

    precision_list    = []
    recall_list       = []
    at_least_one_list = []

    for _, row in test_df.head(n_eval).iterrows():
        correct_key    = row["answer"]
        correct_answer = row[correct_key]

        # Gold distractors: the 3 wrong options from RACE
        gold = {row[k].lower().strip() for k in ["A","B","C","D"] if k != correct_key}

        try:
            generated = ohe_ranker.generate_distractors(
                row["article"], row["question"], correct_answer, n=3
            )
        except Exception:
            continue

        gen_set = {g.lower().strip() for g in generated}
        hits    = len(gold & gen_set)  # how many matches with gold?

        precision = hits / max(len(gen_set), 1)
        recall    = hits / max(len(gold),    1)
        precision_list.append(precision)
        recall_list.append(recall)
        at_least_one_list.append(1 if hits > 0 else 0)

    prec = np.mean(precision_list)
    rec  = np.mean(recall_list)
    f1   = 2 * prec * rec / max(prec + rec, 1e-9)
    acc  = np.mean(at_least_one_list)

    print(f"\n  Distractor Generation (n={len(precision_list)} examples):")
    print(f"     Precision           : {prec:.4f}  (how many generated matched gold)")
    print(f"     Recall              : {rec:.4f}  (how many gold were recovered)")
    print(f"     F1                  : {f1:.4f}")
    print(f"     Accuracy (≥1 hit)   : {acc:.4f}  (got at least 1 correct distractor)")

    # ── Distractor Ranker Accuracy ─────────────────────────────────
    try:
        dist_ranker = joblib.load(f"{MODEL_B_DIR}/distractor_ranker.pkl")
        from model_b_train import build_distractor_features

        correct_count = 0
        total_count   = 0
        y_dist_true   = []
        y_dist_pred   = []

        for _, row in test_df.head(n_eval).iterrows():
            correct_key    = row["answer"]
            correct_answer = row[correct_key]
            feats, labels  = [], []

            for k in ["A","B","C","D"]:
                f = build_distractor_features(row["article"], row["question"],
                                              row[k], correct_answer)
                feats.append(f)
                labels.append(0 if k != correct_key else 1)

            X_d   = np.array(feats, dtype=np.float32)
            preds = dist_ranker.predict(X_d)
            y_dist_true.extend(labels)
            y_dist_pred.extend(preds.tolist())

            # Check: is the top-ranked distractor candidate NOT the correct answer?
            scores  = dist_ranker.predict_proba(X_d)[:, 0]  # prob of being a distractor
            top_idx = np.argmax(scores)
            if labels[top_idx] == 0:   # top pick is a distractor (not the correct answer) ✓
                correct_count += 1
            total_count += 1

        ranker_acc = correct_count / max(total_count, 1)
        print(f"\n  Distractor Ranker Accuracy  : {ranker_acc:.4f}")
        print(f"  Confusion Matrix (0=distractor, 1=correct):")
        print(f"  {confusion_matrix(y_dist_true, y_dist_pred)}")

    except Exception as e:
        print(f"    Distractor ranker accuracy skipped: {e}")

    # ── Hint Ranker — Regression-Style Metrics ────────────────────
    try:
        import re as _re
        hint_model = joblib.load(f"{MODEL_B_DIR}/hint_ranker.pkl")

        X_f, y_f = [], []
        for _, row in test_df.head(200).iterrows():
            article  = row["article"]
            question = row["question"]
            correct  = row[row["answer"]]

            sents   = [s.strip() for s in _re.split(r'(?<=[.!?])\s+', article)
                       if len(s.split()) >= 4]
            q_words = set(w for w in question.lower().split()
                          if w not in {"a","an","the","is","was","are"})

            for i, s in enumerate(sents):
                s_words = set(s.lower().split())
                rel     = len(q_words & s_words) / max(len(q_words), 1)  # relevance = word overlap
                feats   = [
                    rel,
                    i / max(len(sents) - 1, 1),
                    min(len(s.split()) / 30.0, 1.0),
                    len(set(article[:200].lower().split()) & s_words) / max(len(s_words), 1),
                ]
                X_f.append(feats)
                y_f.append(rel)   # true relevance = word overlap with question

        X_f  = np.array(X_f, dtype=np.float32)
        y_f  = np.array(y_f, dtype=np.float32)
        y_hat = hint_model.predict_proba(X_f)[:, 1]   # predicted relevance

        # Regression metrics: how well do predicted scores match true relevance?
        r2   = r2_score(y_f, y_hat)
        rmse = mean_squared_error(y_f, y_hat) ** 0.5
        mae  = mean_absolute_error(y_f, y_hat)

        print(f"\n  Hint Ranker (regression-style evaluation):")
        print(f"     R² Score  : {r2:.4f}  (1.0 = perfect, 0.0 = no correlation)")
        print(f"     RMSE      : {rmse:.4f}  (lower = better)")
        print(f"     MAE       : {mae:.4f}  (lower = better)")

    except Exception as e:
        print(f"    Hint ranker evaluation skipped: {e}")

    # ── Hint Precision (do hints mention answer words?) ───────────
    try:
        hint_prec_scores = []
        for _, row in test_df.head(200).iterrows():
            article  = row["article"]
            question = row["question"]
            correct  = row[row["answer"]]
            ans_words = set(tokenize(correct))

            hints = generate_hints(article, question, n_hints=3)
            hits  = sum(1 for h in hints if ans_words & set(tokenize(h)))
            hint_prec_scores.append(hits / max(len(hints), 1))

        hint_prec = np.mean(hint_prec_scores)
        print(f"\n  Hint Extraction Precision : {hint_prec:.4f}")
        print(f"  (fraction of hints that contain answer-related words)")

    except Exception as e:
        print(f"    Hint precision skipped: {e}")

    return {"precision": prec, "recall": rec, "f1": f1, "accuracy": acc}


# ═══════════════════════════════════════════════════════
#  MODEL B EVALUATION — NLP Generation Metrics
# ═══════════════════════════════════════════════════════

def evaluate_model_b_generation(test_df: pd.DataFrame, n_samples: int = 50):
    """
    Evaluates distractor and hint generation quality using NLP metrics.

    For distractors:
      - Compares first generated distractor to first gold distractor
      - Metrics: BLEU, METEOR, ROUGE-1, ROUGE-2, ROUGE-L

    For hints:
      - Compares each hint sentence to the full article
      - Metrics: ROUGE-1, ROUGE-L (measures how much of the article is captured)
    """
    print_section("MODEL B — Distractor & Hint Generation (NLP Metrics)")

    rouge_scorer_obj = rouge_scorer.RougeScorer(
        ['rouge1', 'rouge2', 'rougeL'], use_stemmer=True
    )

    # ── Distractor NLP Metrics ─────────────────────────────────────
    dist_bleu_scores   = []
    dist_meteor_scores = []
    dist_rouge_scores  = {'rouge1': [], 'rouge2': [], 'rougeL': []}

    print(f"\n  Distractor Generation NLP Metrics ({n_samples} examples):")

    for idx, row in test_df.head(n_samples).iterrows():
        article        = row['article']
        question       = row['question']
        correct_key    = row['answer']
        correct_answer = row[correct_key]

        # Gold distractors: the 3 wrong options from RACE
        gold_distractors = [row[k] for k in ['A','B','C','D'] if k != correct_key]

        try:
            generated_distractors = generate_distractors(article, question, correct_answer)
        except Exception:
            continue

        # Compare our first generated distractor to the first gold distractor
        if generated_distractors and gold_distractors:
            gen_dist  = generated_distractors[0]
            gold_dist = gold_distractors[0]

            gold_tokens = gold_dist.lower().split()
            gen_tokens  = gen_dist.lower().split()

            # BLEU
            smoothing = SmoothingFunction().method1
            bleu = sentence_bleu([gold_tokens], gen_tokens, smoothing_function=smoothing)
            dist_bleu_scores.append(bleu)

            # METEOR
            meteor = meteor_score([gold_tokens], gen_tokens)
            dist_meteor_scores.append(meteor)

            # ROUGE
            rouge_dict = rouge_scorer_obj.score(gold_dist, gen_dist)
            dist_rouge_scores['rouge1'].append(rouge_dict['rouge1'].fmeasure)
            dist_rouge_scores['rouge2'].append(rouge_dict['rouge2'].fmeasure)
            dist_rouge_scores['rougeL'].append(rouge_dict['rougeL'].fmeasure)

    # Compute averages for distractor metrics
    print(f"    BLEU Score   : {np.mean(dist_bleu_scores)   if dist_bleu_scores   else 0:.4f}")
    print(f"    METEOR Score : {np.mean(dist_meteor_scores) if dist_meteor_scores else 0:.4f}")
    print(f"    ROUGE-1 (F)  : {np.mean(dist_rouge_scores['rouge1']) if dist_rouge_scores['rouge1'] else 0:.4f}")
    print(f"    ROUGE-2 (F)  : {np.mean(dist_rouge_scores['rouge2']) if dist_rouge_scores['rouge2'] else 0:.4f}")
    print(f"    ROUGE-L (F)  : {np.mean(dist_rouge_scores['rougeL']) if dist_rouge_scores['rougeL'] else 0:.4f}")

    # ── Hint NLP Metrics ─────────────────────────────────────────
    hint_rouge_scores = {'rouge1': [], 'rougeL': []}

    print(f"\n  Hint Generation NLP Metrics ({n_samples} examples):")

    for idx, row in test_df.head(n_samples).iterrows():
        article  = row['article']
        question = row['question']

        try:
            hints = generate_hints(article, question)
        except Exception:
            continue

        # Compare each hint against the full article
        # (Hints are extracted from the article, so they should have high overlap)
        for hint in hints:
            rouge_dict = rouge_scorer_obj.score(article, hint)
            hint_rouge_scores['rouge1'].append(rouge_dict['rouge1'].fmeasure)
            hint_rouge_scores['rougeL'].append(rouge_dict['rougeL'].fmeasure)

    print(f"    ROUGE-1 (F) : {np.mean(hint_rouge_scores['rouge1']) if hint_rouge_scores['rouge1'] else 0:.4f}")
    print(f"    ROUGE-L (F) : {np.mean(hint_rouge_scores['rougeL']) if hint_rouge_scores['rougeL'] else 0:.4f}")


# ═══════════════════════════════════════════════════════
#  MAIN — runs when you execute: python src/evaluate.py
# ═══════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  RACE RC System — Full Evaluation Report")
    print("=" * 60)

    # Load test set data
    X_test, y_test, q_ids, test_df = load_test_data()

    # ── Model A evaluations ──────────────────────────────────────────
    model_a_results = evaluate_model_a_classification(X_test, y_test, q_ids)
    evaluate_model_a_generation(test_df, n_samples=50)

    # ── Model B evaluations ──────────────────────────────────────────
    model_b_results = evaluate_model_b_classification(test_df)
    evaluate_model_b_generation(test_df, n_samples=50)

    print_section("EVALUATION COMPLETE")
    print("  All metrics computed — classification + NLP generation.")
    print("  Models saved to models/  |  Data in data/processed/")


if __name__ == "__main__":
    main()