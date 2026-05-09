"""
evaluate.py
===========
Computes ALL evaluation metrics required by the project rubric for
both Model A and Model B, and prints a clean summary report.

Run AFTER training both models:
    python src/evaluate.py
"""

import os
import time
import pickle
import numpy as np
import pandas as pd
import joblib
from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report,
    mean_squared_error, r2_score, mean_absolute_error,
)

DATA_PROC   = "data/processed"
MODEL_A_DIR = "models/model_a/traditional"
MODEL_B_DIR = "models/model_b/traditional"


# ═══════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════

def load_test_data():
    X_test  = load_npz(f"{DATA_PROC}/X_test.npz")
    y_test  = np.load( f"{DATA_PROC}/y_test.npy")
    q_ids   = np.load( f"{DATA_PROC}/q_ids_test.npy")
    test_df = pd.read_pickle(f"{DATA_PROC}/test_df.pkl")
    return X_test, y_test, q_ids, test_df


def four_way_accuracy(model, X, y, q_ids, label="Model"):
    """Return 4-way accuracy: for each question, pick the highest-scoring option."""
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)
    else:
        scores = model.predict(X).astype(float)

    correct = 0
    total   = 0
    for qid in np.unique(q_ids):
        mask = q_ids == qid
        if np.argmax(scores[mask]) == np.argmax(y[mask]):
            correct += 1
        total += 1
    return correct / total


def exact_match(y_true, y_pred):
    """Binary exact match: fraction where prediction == gold label exactly."""
    return float(np.mean(y_true == y_pred))


def print_section(title: str):
    print("\n" + "═" * 60)
    print(f"  {title}")
    print("═" * 60)


# ═══════════════════════════════════════════════════════
#  MODEL A EVALUATION
# ═══════════════════════════════════════════════════════

def evaluate_model_a(X_test, y_test, q_ids):
    print_section("MODEL A — Answer Verification Metrics")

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
            print(f"  ⚠  {name}: model file not found, skipping.")
            continue

        t0     = time.time()
        y_pred = model.predict(X_test)
        latency = (time.time() - t0) * 1000   # ms

        acc  = accuracy_score(y_test, y_pred)
        f1   = f1_score(y_test, y_pred, average="macro")
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec  = recall_score(y_test, y_pred, average="macro", zero_division=0)
        em   = exact_match(y_test, y_pred)
        acc4 = four_way_accuracy(model, X_test, y_test, q_ids, name)
        cm   = confusion_matrix(y_test, y_pred)

        print(f"\n  ── {name} ──")
        print(f"     Accuracy        : {acc:.4f}")
        print(f"     4-Way Accuracy  : {acc4:.4f}  ← true RACE accuracy")
        print(f"     Macro F1        : {f1:.4f}")
        print(f"     Precision       : {prec:.4f}")
        print(f"     Recall          : {rec:.4f}")
        print(f"     Exact Match (EM): {em:.4f}")
        print(f"     Inference Time  : {latency:.1f} ms  ({X_test.shape[0]} samples)")
        print(f"     Confusion Matrix:\n{cm}")

        results_table.append({
            "Model": name, "Accuracy": acc, "4-Way Acc": acc4,
            "F1": f1, "Precision": prec, "Recall": rec, "EM": em,
        })

    # Ensemble
    try:
        with open(f"{MODEL_A_DIR}/ensemble.pkl", "rb") as f:
            ens = pickle.load(f)

        t0 = time.time()
        scores = np.zeros(X_test.shape[0])
        for m in ens.values():
            scores += m.predict_proba(X_test)[:, 1]
        scores /= len(ens)
        latency = (time.time() - t0) * 1000

        y_pred = (scores >= 0.5).astype(int)
        acc    = accuracy_score(y_test, y_pred)
        f1     = f1_score(y_test, y_pred, average="macro")
        prec   = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec    = recall_score(y_test, y_pred, average="macro", zero_division=0)

        # 4-way for ensemble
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
        print("  ⚠  Ensemble model not found.")

    # Print summary table
    print("\n  ── Summary Table ──")
    print(f"  {'Model':<25} {'4-Way':>7} {'Acc':>7} {'F1':>7} {'Prec':>7} {'Rec':>7}")
    print(f"  {'-'*25} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*7}")
    for r in results_table:
        print(f"  {r['Model']:<25} {r.get('4-Way Acc',0):>7.4f} "
              f"{r['Accuracy']:>7.4f} {r['F1']:>7.4f} "
              f"{r['Precision']:>7.4f} {r['Recall']:>7.4f}")

    return results_table


# ═══════════════════════════════════════════════════════
#  MODEL B EVALUATION
# ═══════════════════════════════════════════════════════

def evaluate_model_b(test_df: pd.DataFrame, n_eval: int = 300):
    print_section("MODEL B — Distractor & Hint Generation Metrics")

    # Distractor Ranker
    try:
        with open(f"{MODEL_B_DIR}/ohe_distractor_ranker.pkl", "rb") as f:
            ohe_ranker = pickle.load(f)
    except FileNotFoundError:
        print("  ⚠  OHE distractor ranker not found.")
        return

    precision_list, recall_list = [], []
    at_least_one_list = []

    for _, row in test_df.head(n_eval).iterrows():
        correct_key    = row["answer"]
        correct_answer = row[correct_key]
        gold = {row[k].lower().strip() for k in ["A","B","C","D"] if k != correct_key}

        generated = ohe_ranker.generate_distractors(
            row["article"], row["question"], correct_answer, n=3
        )
        gen_set = {g.lower().strip() for g in generated}

        hits      = len(gold & gen_set)
        precision = hits / max(len(gen_set), 1)
        recall    = hits / max(len(gold),    1)
        precision_list.append(precision)
        recall_list.append(recall)
        at_least_one_list.append(1 if hits > 0 else 0)

    prec = np.mean(precision_list)
    rec  = np.mean(recall_list)
    f1   = 2 * prec * rec / max(prec + rec, 1e-9)
    acc  = np.mean(at_least_one_list)

    print(f"\n  Distractor Generation (n={n_eval} examples):")
    print(f"     Precision              : {prec:.4f}")
    print(f"     Recall                 : {rec:.4f}")
    print(f"     F1                     : {f1:.4f}")
    print(f"     Accuracy (≥1 hit)      : {acc:.4f}")

    # R² for regression-style hint scorer
    try:
        import re as _re
        hint_model = joblib.load(f"{MODEL_B_DIR}/hint_ranker.pkl")

        # Build pseudo ground-truth: overlap score as continuous "relevance"
        X_f, y_f = [], []
        for _, row in test_df.head(200).iterrows():
            article  = row["article"]
            question = row["question"]
            correct  = row[row["answer"]]
            sents    = [s.strip() for s in _re.split(r'(?<=[.!?])\s+', article)
                        if len(s.split()) >= 4]
            q_words  = set(w for w in question.lower().split()
                           if w not in {"a","an","the","is","was","are"})
            for i, s in enumerate(sents):
                s_words = set(s.lower().split())
                rel     = len(q_words & s_words) / max(len(q_words), 1)
                feats   = [
                    rel,
                    i / max(len(sents) - 1, 1),
                    min(len(s.split()) / 30.0, 1.0),
                    len(set(article[:200].lower().split()) & s_words) / max(len(s_words), 1),
                ]
                X_f.append(feats)
                y_f.append(rel)

        X_f = np.array(X_f, dtype=np.float32)
        y_f = np.array(y_f, dtype=np.float32)
        y_hat = hint_model.predict_proba(X_f)[:, 1]

        r2   = r2_score(y_f, y_hat)
        rmse = mean_squared_error(y_f, y_hat) ** 0.5
        mae  = mean_absolute_error(y_f, y_hat)

        print(f"\n  Hint Ranker (regression-style):")
        print(f"     R² Score               : {r2:.4f}")
        print(f"     RMSE                   : {rmse:.4f}")
        print(f"     MAE                    : {mae:.4f}")
    except Exception as e:
        print(f"  ⚠  Hint ranker evaluation skipped: {e}")

    return {"precision": prec, "recall": rec, "f1": f1, "accuracy": acc}


# ═══════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  RACE RC System — Full Evaluation Report")
    print("=" * 60)

    X_test, y_test, q_ids, test_df = load_test_data()

    model_a_results = evaluate_model_a(X_test, y_test, q_ids)
    model_b_results = evaluate_model_b(test_df)

    print_section("EVALUATION COMPLETE")
    print("  All metrics computed. See tables above for detailed results.")
    print("  Models saved to models/  |  Data in data/processed/")


if __name__ == "__main__":
    main()
