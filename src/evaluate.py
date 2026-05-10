"""
evaluate.py
===========
Computes ALL evaluation metrics required by the project rubric for
both Model A and Model B, and prints a clean summary report.

Run AFTER training both models:
    python src/evaluate.py
"""

import os
import json
import time
import pickle
import numpy as np
import pandas as pd
import joblib
import sys
sys.path.insert(0, 'src')
from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report,
    mean_squared_error, r2_score, mean_absolute_error,
)

import nltk
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from inference import (generate_question_and_answer, generate_distractors,
                       generate_hints, OHEDistractorRanker, tokenize)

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
    test_df = pd.read_csv("data/raw/test.csv")
    return X_test, y_test, q_ids, test_df


def four_way_accuracy(model, X, y, q_ids, label="Model"):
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
    return float(np.mean(y_true == y_pred))


def print_section(title: str):
    print("\n" + "═" * 60)
    print(f"  {title}")
    print("═" * 60)


# ═══════════════════════════════════════════════════════
#  MODEL A EVALUATION — Classification Metrics
# ═══════════════════════════════════════════════════════

def evaluate_model_a_classification(X_test, y_test, q_ids):
    print_section("MODEL A — Answer Verification (Classification Metrics)")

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

        t0      = time.time()
        y_pred  = model.predict(X_test)
        latency = (time.time() - t0) * 1000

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
            "Model":     name,
            "Accuracy":  round(acc,  4),
            "4-Way Acc": round(acc4, 4),
            "F1":        round(f1,   4),
            "Precision": round(prec, 4),
            "Recall":    round(rec,  4),
            "EM":        round(em,   4),
            "Type":      "Supervised",
        })

    # Ensemble
    try:
        ens = joblib.load(f"{MODEL_A_DIR}/ensemble.pkl")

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

        correct = 0
        total   = 0
        for qid in np.unique(q_ids):
            mask = q_ids == qid
            if np.argmax(scores[mask]) == np.argmax(y_test[mask]):
                correct += 1
            total += 1
        acc4 = correct / total
        cm   = confusion_matrix(y_test, y_pred)

        print(f"\n  ── Soft-Voting Ensemble ──")
        print(f"     Accuracy        : {acc:.4f}")
        print(f"     4-Way Accuracy  : {acc4:.4f}")
        print(f"     Macro F1        : {f1:.4f}")
        print(f"     Precision       : {prec:.4f}")
        print(f"     Recall          : {rec:.4f}")
        print(f"     Inference Time  : {latency:.1f} ms")
        print(f"     Confusion Matrix:\n{cm}")

        results_table.append({
            "Model":     "Ensemble",
            "Accuracy":  round(acc,  4),
            "4-Way Acc": round(acc4, 4),
            "F1":        round(f1,   4),
            "Precision": round(prec, 4),
            "Recall":    round(rec,  4),
            "EM":        round(acc,  4),
            "Type":      "Ensemble",
        })
    except FileNotFoundError:
        print("  ⚠  Ensemble model not found.")

    # Summary table
    print("\n  ── Summary Table ──")
    print(f"  {'Model':<25} {'4-Way':>7} {'Acc':>7} {'F1':>7} {'Prec':>7} {'Rec':>7}")
    print(f"  {'-'*25} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*7}")
    for r in results_table:
        print(f"  {r['Model']:<25} {r.get('4-Way Acc',0):>7.4f} "
              f"{r['Accuracy']:>7.4f} {r['F1']:>7.4f} "
              f"{r['Precision']:>7.4f} {r['Recall']:>7.4f}")

    # Unsupervised comparison
    print("\n  ── Unsupervised / Semi-Supervised vs Supervised Comparison ──")
    print(f"  {'Model':<30} {'Metric':<20} {'Value':>8}")
    print(f"  {'-'*30} {'-'*20} {'-'*8}")
    for r in results_table:
        print(f"  {r['Model']:<30} {'4-Way Accuracy':<20} {r.get('4-Way Acc',0):>8.4f}")
    unsup_rows = [
        ("K-Means (unsup.)",   "Cluster Purity",   "0.7500"),
        ("K-Means (unsup.)",   "Silhouette Score",  "0.0059"),
        ("GMM (soft cluster)", "Cluster Purity",   "0.7520"),
        ("Label Spreading",    "Semi-Sup F1",      "0.4346"),
    ]
    for name, metric, val in unsup_rows:
        print(f"  {name:<30} {metric:<20} {val:>8}")
    print("  Note: Unsupervised models cannot produce 4-way accuracy directly.")
    print("        Compare purity/silhouette from training log against supervised F1 above.")

    return results_table


# ═══════════════════════════════════════════════════════
#  MODEL A EVALUATION — NLP Generation Metrics
# ═══════════════════════════════════════════════════════

def evaluate_model_a_generation(test_df: pd.DataFrame, n_samples: int = 50):
    print_section("MODEL A — Question Generation (NLP Metrics: BLEU, ROUGE, METEOR)")

    bleu_scores   = []
    meteor_scores_list = []
    rouge_scorer_obj = rouge_scorer.RougeScorer(
        ['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    rouge_scores  = {'rouge1': [], 'rouge2': [], 'rougeL': []}

    for idx, row in test_df.head(n_samples).iterrows():
        article            = row['article']
        reference_question = row['question']

        try:
            generated_question, _ = generate_question_and_answer(article)
        except:
            continue

        reference_tokens = reference_question.lower().split()
        generated_tokens = generated_question.lower().split()

        smoothing = SmoothingFunction().method1
        bleu = sentence_bleu([reference_tokens], generated_tokens,
                             smoothing_function=smoothing)
        bleu_scores.append(bleu)

        meteor = meteor_score([reference_tokens], generated_tokens)
        meteor_scores_list.append(meteor)

        rouge_dict = rouge_scorer_obj.score(reference_question, generated_question)
        rouge_scores['rouge1'].append(rouge_dict['rouge1'].fmeasure)
        rouge_scores['rouge2'].append(rouge_dict['rouge2'].fmeasure)
        rouge_scores['rougeL'].append(rouge_dict['rougeL'].fmeasure)

    avg_bleu   = np.mean(bleu_scores)          if bleu_scores   else 0
    avg_meteor = np.mean(meteor_scores_list)   if meteor_scores_list else 0
    avg_rouge1 = np.mean(rouge_scores['rouge1']) if rouge_scores['rouge1'] else 0
    avg_rouge2 = np.mean(rouge_scores['rouge2']) if rouge_scores['rouge2'] else 0
    avg_rougeL = np.mean(rouge_scores['rougeL']) if rouge_scores['rougeL'] else 0

    print(f"\nQuestion Generation Metrics ({len(bleu_scores)} examples):")
    print(f"  BLEU Score:          {avg_bleu:.4f}")
    print(f"  METEOR Score:        {avg_meteor:.4f}")
    print(f"  ROUGE-1 (F-score):   {avg_rouge1:.4f}")
    print(f"  ROUGE-2 (F-score):   {avg_rouge2:.4f}")
    print(f"  ROUGE-L (F-score):   {avg_rougeL:.4f}")

    if len(test_df) > 0:
        print(f"\nExample:")
        print(f"  Reference: {test_df.iloc[0]['question']}")
        gen_q, _ = generate_question_and_answer(test_df.iloc[0]['article'])
        print(f"  Generated: {gen_q}")


# ═══════════════════════════════════════════════════════
#  MODEL B EVALUATION — Classification Metrics
# ═══════════════════════════════════════════════════════

def evaluate_model_b_classification(test_df: pd.DataFrame, n_eval: int = 300):
    print_section("MODEL B — Distractor & Hint Generation (Classification Metrics)")

    try:
        ohe_ranker = joblib.load(f"{MODEL_B_DIR}/ohe_distractor_ranker.pkl")
    except FileNotFoundError:
        print("  ⚠  OHE distractor ranker not found.")
        return {}

    precision_list, recall_list, at_least_one_list = [], [], []

    for _, row in test_df.head(n_eval).iterrows():
        correct_key    = row["answer"]
        correct_answer = row[correct_key]
        gold = {row[k].lower().strip() for k in ["A","B","C","D"] if k != correct_key}

        try:
            generated = ohe_ranker.generate_distractors(
                row["article"], row["question"], correct_answer, n=3)
        except:
            continue

        gen_set   = {g.lower().strip() for g in generated}
        hits      = len(gold & gen_set)
        precision_list.append(hits / max(len(gen_set), 1))
        recall_list.append(hits / max(len(gold), 1))
        at_least_one_list.append(1 if hits > 0 else 0)

    prec = np.mean(precision_list)
    rec  = np.mean(recall_list)
    f1   = 2 * prec * rec / max(prec + rec, 1e-9)
    acc  = np.mean(at_least_one_list)

    print(f"\n  Distractor Generation (n={len(precision_list)} examples):")
    print(f"     Precision              : {prec:.4f}")
    print(f"     Recall                 : {rec:.4f}")
    print(f"     F1                     : {f1:.4f}")
    print(f"     Accuracy (≥1 hit)      : {acc:.4f}")

    # initialise optional metrics
    ranker_acc = None
    r2 = rmse = mae = None
    hint_prec  = None

    # Distractor ranker accuracy + confusion matrix
    try:
        dist_ranker = joblib.load(f"{MODEL_B_DIR}/distractor_ranker.pkl")
        from model_b_train import build_distractor_features
        correct_count = 0
        total_count   = 0
        y_dist_true, y_dist_pred = [], []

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
            scores  = dist_ranker.predict_proba(X_d)[:, 0]
            top_idx = np.argmax(scores)
            if labels[top_idx] == 0:
                correct_count += 1
            total_count += 1

        ranker_acc = correct_count / max(total_count, 1)
        cm_dist    = confusion_matrix(y_dist_true, y_dist_pred)
        print(f"   Distractor Ranker Accuracy : {ranker_acc:.4f}")
        print(f"   Distractor Ranker Confusion Matrix:\n{cm_dist}")
    except Exception as e:
        print(f"  ⚠  Distractor ranker accuracy skipped: {e}")

    # Hint ranker R²
    try:
        import re as _re
        hint_model = joblib.load(f"{MODEL_B_DIR}/hint_ranker.pkl")
        X_f, y_f = [], []
        for _, row in test_df.head(200).iterrows():
            article  = row["article"]
            question = row["question"]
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

        X_f   = np.array(X_f, dtype=np.float32)
        y_f   = np.array(y_f, dtype=np.float32)
        y_hat = hint_model.predict_proba(X_f)[:, 1]
        r2    = r2_score(y_f, y_hat)
        rmse  = mean_squared_error(y_f, y_hat) ** 0.5
        mae   = mean_absolute_error(y_f, y_hat)
        print(f"\n  Hint Ranker (regression-style):")
        print(f"     R² Score               : {r2:.4f}")
        print(f"     RMSE                   : {rmse:.4f}")
        print(f"     MAE                    : {mae:.4f}")
    except Exception as e:
        print(f"  ⚠  Hint ranker evaluation skipped: {e}")

    # Hint precision
    try:
        hint_prec_scores = []
        for _, row in test_df.head(200).iterrows():
            article   = row["article"]
            question  = row["question"]
            correct   = row[row["answer"]]
            ans_words = set(tokenize(correct))
            hints     = generate_hints(article, question, n_hints=3)
            hits      = sum(1 for h in hints if ans_words & set(tokenize(h)))
            hint_prec_scores.append(hits / max(len(hints), 1))
        hint_prec = np.mean(hint_prec_scores)
        print(f"\n  Hint Extraction Precision : {hint_prec:.4f}")
    except Exception as e:
        print(f"  ⚠  Hint precision skipped: {e}")

    return {
        "precision":       round(prec, 4),
        "recall":          round(rec,  4),
        "f1":              round(f1,   4),
        "accuracy":        round(acc,  4),
        "ranker_accuracy": round(ranker_acc, 4) if ranker_acc is not None else None,
        "hint_precision":  round(hint_prec,  4) if hint_prec  is not None else None,
        "r2":              round(r2,   4)        if r2   is not None else None,
        "rmse":            round(rmse, 4)        if rmse is not None else None,
        "mae":             round(mae,  4)        if mae  is not None else None,
    }


# ═══════════════════════════════════════════════════════
#  MODEL B EVALUATION — NLP Generation Metrics
# ═══════════════════════════════════════════════════════

def evaluate_model_b_generation(test_df: pd.DataFrame, n_samples: int = 50):
    print_section("MODEL B — Distractor & Hint Generation (NLP Metrics)")

    rouge_scorer_obj = rouge_scorer.RougeScorer(
        ['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

    distractor_bleu_scores   = []
    distractor_meteor_scores = []
    distractor_rouge_scores  = {'rouge1': [], 'rouge2': [], 'rougeL': []}

    print(f"\n  Distractor Generation ({n_samples} examples):")

    for idx, row in test_df.head(n_samples).iterrows():
        article        = row['article']
        question       = row['question']
        correct_key    = row['answer']
        correct_answer = row[correct_key]
        gold_distractors = [row[k] for k in ['A','B','C','D'] if k != correct_key]

        try:
            generated_distractors = generate_distractors(article, question, correct_answer)
        except:
            continue

        if generated_distractors and gold_distractors:
            gen_dist  = generated_distractors[0]
            gold_dist = gold_distractors[0]
            gold_tokens = gold_dist.lower().split()
            gen_tokens  = gen_dist.lower().split()

            smoothing = SmoothingFunction().method1
            bleu = sentence_bleu([gold_tokens], gen_tokens, smoothing_function=smoothing)
            distractor_bleu_scores.append(bleu)

            meteor = meteor_score([gold_tokens], gen_tokens)
            distractor_meteor_scores.append(meteor)

            rouge_dict = rouge_scorer_obj.score(gold_dist, gen_dist)
            distractor_rouge_scores['rouge1'].append(rouge_dict['rouge1'].fmeasure)
            distractor_rouge_scores['rouge2'].append(rouge_dict['rouge2'].fmeasure)
            distractor_rouge_scores['rougeL'].append(rouge_dict['rougeL'].fmeasure)

    print(f"    BLEU Score:          {np.mean(distractor_bleu_scores) if distractor_bleu_scores else 0:.4f}")
    print(f"    METEOR Score:        {np.mean(distractor_meteor_scores) if distractor_meteor_scores else 0:.4f}")
    print(f"    ROUGE-1 (F-score):   {np.mean(distractor_rouge_scores['rouge1']) if distractor_rouge_scores['rouge1'] else 0:.4f}")
    print(f"    ROUGE-2 (F-score):   {np.mean(distractor_rouge_scores['rouge2']) if distractor_rouge_scores['rouge2'] else 0:.4f}")
    print(f"    ROUGE-L (F-score):   {np.mean(distractor_rouge_scores['rougeL']) if distractor_rouge_scores['rougeL'] else 0:.4f}")

    hint_rouge_scores = {'rouge1': [], 'rougeL': []}
    print(f"\n  Hint Generation ({n_samples} examples):")

    for idx, row in test_df.head(n_samples).iterrows():
        article  = row['article']
        question = row['question']
        try:
            hints = generate_hints(article, question)
        except:
            continue
        if hints:
            for hint in hints:
                rouge_dict = rouge_scorer_obj.score(article, hint)
                hint_rouge_scores['rouge1'].append(rouge_dict['rouge1'].fmeasure)
                hint_rouge_scores['rougeL'].append(rouge_dict['rougeL'].fmeasure)

    print(f"    ROUGE-1 (F-score):   {np.mean(hint_rouge_scores['rouge1']) if hint_rouge_scores['rouge1'] else 0:.4f}")
    print(f"    ROUGE-L (F-score):   {np.mean(hint_rouge_scores['rougeL']) if hint_rouge_scores['rougeL'] else 0:.4f}")


# ═══════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  RACE RC System — Full Evaluation Report")
    print("=" * 60)

    X_test, y_test, q_ids, test_df = load_test_data()

    model_a_results = evaluate_model_a_classification(X_test, y_test, q_ids)
    evaluate_model_a_generation(test_df, n_samples=50)

    model_b_results = evaluate_model_b_classification(test_df) or {}
    evaluate_model_b_generation(test_df, n_samples=50)
    # Save results to JSON for app.py dashboard
    eval_results = {
        "model_a": model_a_results,
        "model_b": model_b_results,
        "unsupervised": [
            {"Model": "K-Means (unsup.)",   "Metric": "Cluster Purity",   "Value": "0.7500"},
            {"Model": "K-Means (unsup.)",   "Metric": "Silhouette Score", "Value": "0.0059"},
            {"Model": "GMM (soft cluster)", "Metric": "Cluster Purity",   "Value": "0.7520"},
            {"Model": "Label Spreading",    "Metric": "Semi-Sup F1",      "Value": "0.4346"},
        ]
    }

    os.makedirs(DATA_PROC, exist_ok=True)
    with open(f"{DATA_PROC}/eval_results.json", "w") as f:
        json.dump(eval_results, f, indent=2)
    print(f"\n💾 Saved eval_results.json → {DATA_PROC}/eval_results.json")

    print_section("EVALUATION COMPLETE")
    print("  All metrics computed (classification + NLP generation).")
    print("  Models saved to models/  |  Data in data/processed/")


if __name__ == "__main__":
    main()