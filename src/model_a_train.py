"""
model_a_train.py
================
STEP 2 — run this AFTER preprocessing.py.

What this file does:
  Trains all Model A classifiers for ANSWER VERIFICATION.
  Model A takes (article + question + option) and predicts if the option is correct.

  Supervised models (they learn from labeled data):
    1. Logistic Regression   — a simple but strong linear classifier
    2. Support Vector Machine (SVM) — finds the best boundary between classes
    3. Naive Bayes           — fast probabilistic classifier
    4. Random Forest         — many decision trees working together

  Unsupervised / Semi-Supervised (explore patterns without full labels):
    5. K-Means Clustering    — groups similar examples together (no labels needed)
    6. Label Propagation     — uses a small labeled set + unlabeled data together
    7. Gaussian Mixture Model (GMM) — soft probabilistic clustering

  Ensemble:
    8. Soft-Voting Ensemble  — combines LR + SVM + NB by averaging their probabilities

  Bonus:
    9. Question Ranker       — SVM that scores question quality (for generation)

How to run:
    python src/model_a_train.py
"""

import os
import pickle
import numpy as np
import re
import pandas as pd
import joblib
from scipy.sparse import load_npz

from sklearn.linear_model    import LogisticRegression
from sklearn.svm             import LinearSVC, SVC
from sklearn.naive_bayes     import MultinomialNB
from sklearn.ensemble        import RandomForestClassifier
from sklearn.cluster         import MiniBatchKMeans
from sklearn.mixture         import GaussianMixture
from sklearn.semi_supervised import LabelSpreading
from sklearn.metrics         import (accuracy_score, f1_score,
                                     precision_score, recall_score,
                                     confusion_matrix)
from sklearn.calibration     import CalibratedClassifierCV


# ─────────────────────────────────────────────
#  FOLDER PATHS
# ─────────────────────────────────────────────
DATA_PROC = "data/processed"
MODEL_DIR = "models/model_a/traditional"
os.makedirs(MODEL_DIR, exist_ok=True)  # create folder if it doesn't exist


# ═══════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════

def load_data():
    """Loads the preprocessed feature matrices and labels from disk."""
    print("📂 Loading preprocessed features...")
    X_train = load_npz(f"{DATA_PROC}/X_train.npz")
    X_val   = load_npz(f"{DATA_PROC}/X_val.npz")
    X_test  = load_npz(f"{DATA_PROC}/X_test.npz")
    y_train = np.load( f"{DATA_PROC}/y_train.npy")
    y_val   = np.load( f"{DATA_PROC}/y_val.npy")
    y_test  = np.load( f"{DATA_PROC}/y_test.npy")
    q_ids_val  = np.load(f"{DATA_PROC}/q_ids_val.npy")
    q_ids_test = np.load(f"{DATA_PROC}/q_ids_test.npy")
    print(f"   X_train shape: {X_train.shape}   Correct answers in train: {y_train.sum():,}")
    return X_train, X_val, X_test, y_train, y_val, y_test, q_ids_val, q_ids_test


def evaluate_binary(name: str, model, X_val, y_val):
    """
    Prints the standard classification metrics for a model.
    Metrics: Accuracy, Macro F1, Precision, Recall, Confusion Matrix.
    """
    y_pred = model.predict(X_val)  # get predictions

    acc  = accuracy_score(y_val, y_pred)
    f1   = f1_score(y_val, y_pred, average="macro")
    prec = precision_score(y_val, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_val, y_pred, average="macro", zero_division=0)

    print(f"\n  ── {name} ──")
    print(f"     Accuracy : {acc:.4f}")
    print(f"     Macro F1 : {f1:.4f}")
    print(f"     Precision: {prec:.4f}")
    print(f"     Recall   : {rec:.4f}")
    print(f"     Confusion Matrix:\n{confusion_matrix(y_val, y_pred)}")
    return {"accuracy": acc, "f1": f1, "precision": prec, "recall": rec}


def four_way_accuracy(name: str, model, X_val, y_val, q_ids):
    """
    Computes TRUE accuracy on the RACE task.

    Instead of checking each option independently, we group all 4 options
    for each question and see if the model picks the right one.
    This is the real metric — it's much harder than binary accuracy.
    """
    # Get confidence scores for each option
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_val)[:, 1]    # probability of being correct
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_val)       # raw decision scores
    else:
        scores = model.predict(X_val).astype(float)

    correct = 0
    total   = 0

    for qid in np.unique(q_ids):
        mask          = q_ids == qid          # get the 4 examples for this question
        group_scores  = scores[mask]          # model's scores for options A/B/C/D
        group_labels  = y_val[mask]           # true labels (one 1, three 0s)
        predicted_idx = np.argmax(group_scores)   # which option did the model pick?
        true_idx      = np.argmax(group_labels)   # which option is actually correct?
        if predicted_idx == true_idx:
            correct += 1
        total += 1

    acc4 = correct / total
    print(f"   4-Way Accuracy [{name}]: {acc4:.4f}  ({correct}/{total} questions)")
    return acc4


def save_model(model, filename: str):
    """Saves a trained model to disk using joblib."""
    joblib.dump(model, f"{MODEL_DIR}/{filename}")
    print(f"    Saved → {MODEL_DIR}/{filename}")


def clean_text(text: str) -> str:
    """Lowercases text and removes punctuation."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def truncate(text: str, max_words: int = 300) -> str:
    """Keeps only the first max_words of a text."""
    return " ".join(text.split()[:max_words])


# ═══════════════════════════════════════════════════════
#  1. LOGISTIC REGRESSION
# ═══════════════════════════════════════════════════════

def train_logistic_regression(X_train, y_train, X_val, y_val, q_ids_val):
    """
    Trains Logistic Regression — a simple linear classifier.

    Think of it like drawing a straight line between correct and wrong answers.
    It works surprisingly well on text classification tasks.

    Key settings:
      - C=1.0        : regularization strength (prevents overfitting)
      - solver=saga  : efficient algorithm for large sparse data
      - class_weight : compensates for 3:1 ratio of wrong:correct answers
    """
    print("\n[1] Training Logistic Regression...")
    model = LogisticRegression(
        C=1.0,
        max_iter=1000,
        solver="saga",
        class_weight="balanced",   # handles the 3 wrong answers vs 1 correct imbalance
        n_jobs=-1,                 # use all CPU cores
        random_state=42,
    )
    model.fit(X_train, y_train)
    metrics = evaluate_binary("Logistic Regression", model, X_val, y_val)
    four_way_accuracy("LR", model, X_val, y_val, q_ids_val)
    save_model(model, "logistic_regression.pkl")
    return model, metrics


# ═══════════════════════════════════════════════════════
#  2. SUPPORT VECTOR MACHINE (SVM)
# ═══════════════════════════════════════════════════════

def train_svm(X_train, y_train, X_val, y_val, q_ids_val):
    """
    Trains an SVM — finds the widest margin between correct and wrong answers.

    LinearSVC is very fast on sparse text data.
    We wrap it with CalibratedClassifierCV so it can output probabilities
    (needed for the ensemble and 4-way accuracy evaluation).
    """
    print("\n[2] Training Linear SVM (calibrated for probabilities)...")
    base_svm = LinearSVC(
        C=0.5,
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    )
    # Wrap with calibration so we get probability outputs (not just 0/1)
    model = CalibratedClassifierCV(base_svm, cv=3, method="sigmoid")
    model.fit(X_train, y_train)
    metrics = evaluate_binary("SVM (calibrated)", model, X_val, y_val)
    four_way_accuracy("SVM", model, X_val, y_val, q_ids_val)
    save_model(model, "svm.pkl")
    return model, metrics


# ═══════════════════════════════════════════════════════
#  3. NAIVE BAYES
# ═══════════════════════════════════════════════════════

def train_naive_bayes(X_train, y_train, X_val, y_val, q_ids_val):
    """
    Trains Multinomial Naive Bayes — a fast probabilistic classifier.

    Naive Bayes assumes each word contributes independently to the prediction.
    It works well on binary (0/1) feature matrices like our OHE features.
    alpha=1.0 is Laplace smoothing (handles words not seen during training).
    """
    print("\n[3] Training Multinomial Naive Bayes...")
    model = MultinomialNB(alpha=1.0)   # alpha = smoothing parameter
    model.fit(X_train, y_train)
    metrics = evaluate_binary("Naive Bayes", model, X_val, y_val)
    four_way_accuracy("NB", model, X_val, y_val, q_ids_val)
    save_model(model, "naive_bayes.pkl")
    return model, metrics


# ═══════════════════════════════════════════════════════
#  4. RANDOM FOREST
# ═══════════════════════════════════════════════════════

def train_random_forest(X_train, y_train, X_val, y_val, q_ids_val):
    """
    Trains a Random Forest — an ensemble of many decision trees.

    Each tree learns different patterns. The final prediction is a majority vote.
    We use a smaller forest (100 trees) because high-dimensional sparse data
    can be slow with too many trees.

    This model is also useful for difficulty estimation (how hard is this question?).
    """
    print("\n[4] Training Random Forest (this may take a few minutes)...")
    model = RandomForestClassifier(
        n_estimators=100,     # number of trees
        max_depth=20,         # max depth of each tree (prevents overfitting)
        min_samples_leaf=5,   # minimum samples needed at each leaf node
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)
    metrics = evaluate_binary("Random Forest", model, X_val, y_val)
    four_way_accuracy("RF", model, X_val, y_val, q_ids_val)
    save_model(model, "random_forest.pkl")
    return model, metrics


# ═══════════════════════════════════════════════════════
#  5. K-MEANS CLUSTERING  (unsupervised — no labels needed)
# ═══════════════════════════════════════════════════════

def train_kmeans(X_train, y_train):
    """
    Trains K-Means Clustering — an unsupervised algorithm.

    K-Means groups similar examples together WITHOUT using any labels.
    We use k=2 hoping it will naturally find "correct answer" vs "wrong answer" clusters.

    Evaluation:
      - Cluster Purity: how much one class dominates each cluster (higher = better)
      - Silhouette Score: how well-separated the clusters are (-1 to 1, higher = better)
    """
    print("\n[5] Training K-Means Clustering (k=2, unsupervised)...")
    from sklearn.metrics import silhouette_score

    # MiniBatchKMeans is faster than regular KMeans on large datasets
    model = MiniBatchKMeans(
        n_clusters=2,    # 2 clusters: correct vs incorrect options
        random_state=42,
        batch_size=4096,
        n_init=10,
    )
    cluster_labels = model.fit_predict(X_train)

    # Calculate cluster purity: for each cluster, what fraction is the majority class?
    purities = []
    for k in range(2):
        mask = cluster_labels == k
        if mask.sum() == 0:
            continue
        majority = max(y_train[mask].sum(), mask.sum() - y_train[mask].sum())
        purities.append(majority / mask.sum())
    purity = np.mean(purities)

    # Silhouette score — expensive to compute, so we sample 5000 points
    sample_size = min(5000, X_train.shape[0])
    idx      = np.random.choice(X_train.shape[0], sample_size, replace=False)
    X_sample = X_train[idx]
    cl_sample = cluster_labels[idx]
    try:
        sil = silhouette_score(X_sample, cl_sample, metric="cosine",
                               sample_size=2000, random_state=42)
    except Exception:
        sil = float("nan")

    print(f"   Cluster Purity   : {purity:.4f}  (how pure each cluster is)")
    print(f"   Silhouette Score : {sil:.4f}  (how well-separated clusters are)")

    save_model(model, "kmeans.pkl")
    return model, {"purity": purity, "silhouette": sil}


# ═══════════════════════════════════════════════════════
#  6. LABEL PROPAGATION  (semi-supervised)
# ═══════════════════════════════════════════════════════

def train_label_propagation(X_train, y_train, X_val, y_val, q_ids_val):
    """
    Trains Label Spreading — a semi-supervised algorithm.

    Semi-supervised means we use:
      - A small set of LABELED examples (we know the answer)
      - A large set of UNLABELED examples (label = -1, meaning "unknown")

    The algorithm spreads labels from labeled to nearby unlabeled examples.
    This simulates a real scenario where labeling data is expensive.

    Note: We subsample because LabelSpreading needs dense (non-sparse) data.
    """
    print("\n[6] Training Label Propagation / Spreading (semi-supervised)...")

    # Use 5,000 labeled + 10,000 unlabeled examples
    N_LABELLED   = 5_000
    N_UNLABELLED = 10_000
    N_TOTAL      = min(N_LABELLED + N_UNLABELLED, X_train.shape[0])

    # Build mixed label array: real labels for first N_LABELLED, -1 for the rest
    y_mixed = np.full(N_TOTAL, -1, dtype=int)   # start with all "unknown"
    y_mixed[:N_LABELLED] = y_train[:N_LABELLED] # fill in the labeled portion

    X_semi = X_train[:N_TOTAL]

    # Convert sparse matrix to dense (LabelSpreading requires this)
    print(f"   Converting {N_TOTAL} samples to dense format for LabelSpreading...")
    X_dense = X_semi.toarray().astype(np.float32)

    model = LabelSpreading(
        kernel="knn",      # use k-nearest-neighbors to spread labels
        n_neighbors=7,     # look at 7 nearest neighbors
        alpha=0.2,         # 0.2 = trust original labels 80%, neighbors 20%
        max_iter=30,
        n_jobs=-1,
    )
    model.fit(X_dense, y_mixed)

    # Evaluate on a subset of validation data (dense format required)
    X_val_dense = X_val[:5000].toarray().astype(np.float32)
    y_val_sub   = y_val[:5000]

    y_pred = model.predict(X_val_dense)
    acc = accuracy_score(y_val_sub, y_pred)
    f1  = f1_score(y_val_sub, y_pred, average="macro", zero_division=0)

    print(f"\n  ── Label Spreading ──")
    print(f"     Accuracy : {acc:.4f}")
    print(f"     Macro F1 : {f1:.4f}")
    print(f"     (evaluated on first 5000 validation examples)")

    save_model(model, "label_spreading.pkl")
    return model, {"accuracy": acc, "f1": f1}


# ═══════════════════════════════════════════════════════
#  7. GAUSSIAN MIXTURE MODEL  (soft clustering)
# ═══════════════════════════════════════════════════════

def train_gmm(X_train, y_train):
    """
    Trains a Gaussian Mixture Model — probabilistic soft clustering.

    Unlike K-Means (which assigns each point to exactly one cluster),
    GMM gives each point a PROBABILITY of belonging to each cluster.
    This is called "soft assignment" — a point can partially belong to both clusters.

    Since GMM needs dense data, we first reduce dimensions with TruncatedSVD (like PCA).
    """
    print("\n[7] Training Gaussian Mixture Model (soft clustering)...")
    from sklearn.decomposition import TruncatedSVD
    from sklearn.metrics import silhouette_score

    # Sample 20,000 examples (GMM is memory-intensive on the full dataset)
    SAMPLE = min(20_000, X_train.shape[0])
    idx      = np.random.choice(X_train.shape[0], SAMPLE, replace=False)
    X_sample = X_train[idx]
    y_sample = y_train[idx]

    # Reduce from 5000+ dimensions down to 50 (makes GMM feasible)
    print(f"   Reducing to 50 dimensions with TruncatedSVD on {SAMPLE} samples...")
    svd       = TruncatedSVD(n_components=50, random_state=42)
    X_reduced = svd.fit_transform(X_sample)

    model = GaussianMixture(
        n_components=2,            # 2 clusters (correct / incorrect)
        covariance_type="diag",    # diagonal covariance (faster, good enough)
        random_state=42,
        max_iter=100,
        n_init=3,
    )
    model.fit(X_reduced)
    cluster_labels = model.predict(X_reduced)

    # Compute cluster purity
    purities = []
    for k in range(2):
        mask = cluster_labels == k
        if mask.sum() == 0:
            continue
        majority = max(y_sample[mask].sum(), mask.sum() - y_sample[mask].sum())
        purities.append(majority / mask.sum())
    purity = np.mean(purities)
    print(f"   GMM Cluster Purity: {purity:.4f}")

    save_model(model, "gmm.pkl")
    save_model(svd,   "gmm_svd.pkl")  # save the dimension reducer too
    return model, svd, {"purity": purity}


# ═══════════════════════════════════════════════════════
#  8. SOFT-VOTING ENSEMBLE
# ═══════════════════════════════════════════════════════

def build_ensemble(lr_model, svm_model, nb_model,
                   X_train, y_train, X_val, y_val, q_ids_val):
    """
    Combines LR + SVM + NB into one ensemble using soft voting.

    Soft voting = average the probability scores from each model.
    Final prediction = 1 if average probability >= 0.5, else 0.

    This usually beats any single model because each model makes different mistakes.
    """
    print("\n[8] Building Soft-Voting Ensemble (LR + SVM + NB)...")

    def ensemble_predict_proba(X):
        """Average the probability outputs of the 3 models."""
        p_lr  = lr_model.predict_proba(X)[:, 1]   # LR's confidence
        p_svm = svm_model.predict_proba(X)[:, 1]  # SVM's confidence
        p_nb  = nb_model.predict_proba(X)[:, 1]   # NB's confidence
        return (p_lr + p_svm + p_nb) / 3.0        # simple average

    # Evaluate on validation set
    scores_val = ensemble_predict_proba(X_val)
    y_pred_val = (scores_val >= 0.5).astype(int)

    acc = accuracy_score(y_val, y_pred_val)
    f1  = f1_score(y_val, y_pred_val, average="macro")
    print(f"\n  ── Soft-Voting Ensemble ──")
    print(f"     Accuracy : {acc:.4f}")
    print(f"     Macro F1 : {f1:.4f}")

    # 4-way accuracy for ensemble
    correct = 0
    total   = 0
    for qid in np.unique(q_ids_val):
        mask = q_ids_val == qid
        if np.argmax(scores_val[mask]) == np.argmax(y_val[mask]):
            correct += 1
        total += 1
    print(f"   4-Way Accuracy [Ensemble]: {correct/total:.4f}")

    # Save as a dict with all 3 component models
    # inference.py will load this and call each model inside
    ensemble_bundle = {
        "lr":  lr_model,
        "svm": svm_model,
        "nb":  nb_model,
    }
    joblib.dump(ensemble_bundle, f"{MODEL_DIR}/ensemble.pkl")
    print(f"    Saved → {MODEL_DIR}/ensemble.pkl")

    return ensemble_bundle, {"accuracy": acc, "f1": f1, "4way": correct / total}


# ═══════════════════════════════════════════════════════
#  9. QUESTION RANKER
# ═══════════════════════════════════════════════════════

def train_question_ranker(train_df: pd.DataFrame):
    """
    Trains an SVM classifier that scores generated question quality.

    Used in inference.py when we generate questions from a passage.
    After generating several candidate questions, this ranker picks the best one.

    Features (5 per question):
      [0] Question length (normalised)
      [1] How many question words appear in the article
      [2] How many question words appear in the answer
      [3] Does the question contain a Wh-word? (who, what, where, etc.)
      [4] Does the question contain a verb?

    Training data:
      - Real RACE questions → label = 1 (good question)
      - Synthetic bad questions → label = 0 (bad question)
    """
    print("\n[9] Training Question Ranker (SVM)...")
    X_feats, y_labels = [], []

    # Real RACE questions are "good" questions (label=1)
    for _, row in train_df.head(3000).iterrows():
        q   = clean_text(row["question"])
        art = clean_text(truncate(row["article"]))
        ans = clean_text(row[row["answer"]])

        q_words   = set(q.split())
        art_words = set(art.split())
        ans_words = set(ans.split())

        has_wh   = any(w in q.lower() for w in ["who","what","where","when","why","how"])
        has_verb = any(w in q.lower() for w in ["is","are","was","do","does","has","have","can","will"])

        feats = [
            min(len(q_words) / 20.0, 1.0),                      # question length
            len(art_words & q_words) / max(len(q_words), 1),    # article overlap
            len(ans_words & q_words) / max(len(q_words), 1),    # answer overlap
            1.0 if has_wh else 0.0,                             # has Wh-word?
            1.0 if has_verb else 0.0,                           # has verb?
        ]
        X_feats.append(feats)
        y_labels.append(1)   # good question

    # Create synthetic "bad" questions with opposite feature values (label=0)
    for _ in range(len(y_labels)):
        X_feats.append([0.1, 0.05, 0.0, 0.0, 0.0])  # very short, no overlap, no grammar
        y_labels.append(0)   # bad question

    X = np.array(X_feats, dtype=np.float32)
    y = np.array(y_labels)

    model = SVC(C=1.0, kernel="rbf", probability=True, random_state=42)
    model.fit(X, y)

    acc = accuracy_score(y, model.predict(X))
    print(f"   Training Accuracy: {acc:.4f}")

    save_model(model, "question_ranker.pkl")
    return model


# ═══════════════════════════════════════════════════════
#  COMPARISON TABLE PRINTER
# ═══════════════════════════════════════════════════════

def print_comparison(results: dict):
    """Prints a clean summary table comparing all models."""
    print("\n" + "=" * 60)
    print("  MODEL COMPARISON TABLE")
    print("=" * 60)
    print(f"  {'Model':<30} {'Accuracy':>10} {'Macro F1':>10}")
    print(f"  {'-'*30} {'-'*10} {'-'*10}")
    for name, m in results.items():
        if "accuracy" in m:
            print(f"  {name:<30} {m['accuracy']:>10.4f} {m.get('f1', 0):>10.4f}")
    print("=" * 60)


# ═══════════════════════════════════════════════════════
#  MAIN — runs when you execute: python src/model_a_train.py
# ═══════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  Model A — Training All Classifiers")
    print("=" * 60)

    # Load the raw DataFrames (needed for the question ranker)
    train_df = pd.read_pickle(f"{DATA_PROC}/train_df.pkl")

    # Load preprocessed feature matrices
    X_train, X_val, X_test, y_train, y_val, y_test, q_ids_val, q_ids_test = load_data()

    results = {}   # dictionary to collect metrics from all models

    # ── Train supervised models ──────────────────────────────────────
    lr_model,  r1 = train_logistic_regression(X_train, y_train, X_val, y_val, q_ids_val)
    svm_model, r2 = train_svm(X_train, y_train, X_val, y_val, q_ids_val)
    nb_model,  r3 = train_naive_bayes(X_train, y_train, X_val, y_val, q_ids_val)
    rf_model,  r4 = train_random_forest(X_train, y_train, X_val, y_val, q_ids_val)
    results["Logistic Regression"] = r1
    results["SVM (calibrated)"]    = r2
    results["Naive Bayes"]         = r3
    results["Random Forest"]       = r4

    # ── Train unsupervised / semi-supervised models ──────────────────
    km_model,        r5       = train_kmeans(X_train, y_train)
    ls_model,        r6       = train_label_propagation(X_train, y_train, X_val, y_val, q_ids_val)
    gmm_model, svd,  r7       = train_gmm(X_train, y_train)
    results["K-Means (unsup.)"]   = r5
    results["Label Spreading"]    = r6
    results["GMM (soft cluster)"] = r7

    # ── Build ensemble and question ranker ───────────────────────────
    ens, r8   = build_ensemble(lr_model, svm_model, nb_model,
                               X_train, y_train, X_val, y_val, q_ids_val)
    q_ranker  = train_question_ranker(train_df)
    results["Soft-Voting Ensemble"] = r8

    # ── Print summary comparison table ───────────────────────────────
    print_comparison(results)

    # ── Final test-set evaluation using the ensemble ─────────────────
    print("\n Final Test-Set Evaluation (Ensemble):")
    scores_test = (
        lr_model.predict_proba(X_test)[:, 1]
        + svm_model.predict_proba(X_test)[:, 1]
        + nb_model.predict_proba(X_test)[:, 1]
    ) / 3.0
    y_pred_test = (scores_test >= 0.5).astype(int)
    print(f"   Test Accuracy : {accuracy_score(y_test, y_pred_test):.4f}")
    print(f"   Test Macro F1 : {f1_score(y_test, y_pred_test, average='macro'):.4f}")

    print("\n  Model A training complete!")


if __name__ == "__main__":
    main()