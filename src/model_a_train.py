"""
model_a_train.py
================
Trains ALL Model A components as required by the project:

  Supervised:
    1. Logistic Regression   (answer verification)
    2. Support Vector Machine (answer verification)
    3. Naive Bayes            (question-type classification)
    4. Random Forest          (difficulty estimation)

  Unsupervised / Semi-Supervised:
    5. K-Means Clustering     (latent answer-pattern discovery)
    6. Label Propagation      (semi-supervised verification)
    7. Gaussian Mixture Model (soft cluster membership)

  Ensemble:
    8. Soft-Voting Ensemble   (LR + SVM + NB combined)

Run AFTER preprocessing.py:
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
from sklearn.svm             import LinearSVC
from sklearn.naive_bayes     import MultinomialNB
from sklearn.ensemble        import RandomForestClassifier, VotingClassifier
from sklearn.cluster         import KMeans, MiniBatchKMeans
from sklearn.mixture         import GaussianMixture
from sklearn.semi_supervised import LabelPropagation, LabelSpreading
from sklearn.metrics         import (accuracy_score, f1_score,
                                     precision_score, recall_score,
                                     confusion_matrix, classification_report)
from sklearn.calibration     import CalibratedClassifierCV
from sklearn.preprocessing   import MaxAbsScaler

# ─────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────
DATA_PROC  = "data/processed"
MODEL_DIR  = "models/model_a/traditional"
os.makedirs(MODEL_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════

def load_data():
    """Load the preprocessed feature matrices and labels."""
    print("📂 Loading preprocessed features...")
    X_train = load_npz(f"{DATA_PROC}/X_train.npz")
    X_val   = load_npz(f"{DATA_PROC}/X_val.npz")
    X_test  = load_npz(f"{DATA_PROC}/X_test.npz")
    y_train = np.load( f"{DATA_PROC}/y_train.npy")
    y_val   = np.load( f"{DATA_PROC}/y_val.npy")
    y_test  = np.load( f"{DATA_PROC}/y_test.npy")
    q_ids_val  = np.load(f"{DATA_PROC}/q_ids_val.npy")
    q_ids_test = np.load(f"{DATA_PROC}/q_ids_test.npy")
    print(f"   X_train shape: {X_train.shape}   y_train positives: {y_train.sum():,}")
    return X_train, X_val, X_test, y_train, y_val, y_test, q_ids_val, q_ids_test


def evaluate_binary(name: str, model, X_val, y_val):
    """Print standard classification metrics."""
    y_pred = model.predict(X_val)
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
    For each group of 4 options (one question), pick the option the
    model is most confident about.  This is the true RACE accuracy.
    """
    # Get probability of label=1 (being the correct answer)
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_val)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_val)
    else:
        scores = model.predict(X_val).astype(float)

    correct = 0
    total   = 0
    for qid in np.unique(q_ids):
        mask = q_ids == qid
        group_scores = scores[mask]       # 4 scores
        group_labels = y_val[mask]        # one 1, three 0s
        predicted    = np.argmax(group_scores)
        true_answer  = np.argmax(group_labels)
        if predicted == true_answer:
            correct += 1
        total += 1

    acc4 = correct / total
    print(f"   4-Way Accuracy [{name}]: {acc4:.4f}  ({correct}/{total})")
    return acc4


def save_model(model, filename: str):
    joblib.dump(model, f"{MODEL_DIR}/{filename}")
    print(f"   💾 Saved → {MODEL_DIR}/{filename}")


# ═══════════════════════════════════════════════════════
#  1. LOGISTIC REGRESSION
# ═══════════════════════════════════════════════════════

def train_logistic_regression(X_train, y_train, X_val, y_val, q_ids_val):
    print("\n[1] Training Logistic Regression...")
    model = LogisticRegression(
        C=1.0,              # regularisation strength (higher = less regularised)
        max_iter=1000,
        solver="saga",      # efficient for sparse large data
        class_weight="balanced",   # handles the 3:1 neg:pos imbalance
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)
    metrics = evaluate_binary("Logistic Regression", model, X_val, y_val)
    four_way_accuracy("LR", model, X_val, y_val, q_ids_val)
    save_model(model, "logistic_regression.pkl")
    return model, metrics


# ═══════════════════════════════════════════════════════
#  2. SUPPORT VECTOR MACHINE
# ═══════════════════════════════════════════════════════

def train_svm(X_train, y_train, X_val, y_val, q_ids_val):
    print("\n[2] Training Linear SVM (calibrated for probabilities)...")
    # LinearSVC is fast on sparse data; wrap with CalibratedClassifierCV
    # so we can get probability scores for the 4-way accuracy evaluation
    base_svm = LinearSVC(
        C=0.5,
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    )
    model = CalibratedClassifierCV(base_svm, cv=3, method="sigmoid")
    model.fit(X_train, y_train)
    metrics = evaluate_binary("SVM (calibrated)", model, X_val, y_val)
    four_way_accuracy("SVM", model, X_val, y_val, q_ids_val)
    save_model(model, "svm.pkl")
    return model, metrics


# ═══════════════════════════════════════════════════════
#  3. NAIVE BAYES  (question-type classification proxy)
# ═══════════════════════════════════════════════════════

def train_naive_bayes(X_train, y_train, X_val, y_val, q_ids_val):
    """
    MultinomialNB works with the OHE sparse matrix (all values are 0/1).
    We use it as a fast baseline and for the ensemble.
    """
    print("\n[3] Training Multinomial Naive Bayes...")
    model = MultinomialNB(alpha=1.0)   # alpha = Laplace smoothing
    model.fit(X_train, y_train)
    metrics = evaluate_binary("Naive Bayes", model, X_val, y_val)
    four_way_accuracy("NB", model, X_val, y_val, q_ids_val)
    save_model(model, "naive_bayes.pkl")
    return model, metrics


# ═══════════════════════════════════════════════════════
#  4. RANDOM FOREST  (difficulty estimation / ensemble)
# ═══════════════════════════════════════════════════════

def train_random_forest(X_train, y_train, X_val, y_val, q_ids_val):
    """
    RF is slower on high-dim sparse data, so we use a smaller forest.
    It contributes diversity to the ensemble.
    """
    print("\n[4] Training Random Forest (this may take a few minutes)...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=5,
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
#  5. K-MEANS CLUSTERING  (unsupervised)
# ═══════════════════════════════════════════════════════

def train_kmeans(X_train, y_train):
    """
    K-Means on OHE features discovers latent answer-pattern clusters.
    We use MiniBatchKMeans for speed on large sparse data.
    Evaluation: silhouette score and cluster purity vs. true labels.
    """
    print("\n[5] Training K-Means Clustering (k=2, unsupervised)...")
    from sklearn.metrics import silhouette_score

    model = MiniBatchKMeans(
        n_clusters=2,        # 2 clusters: correct vs. incorrect options
        random_state=42,
        batch_size=4096,
        n_init=10,
    )
    cluster_labels = model.fit_predict(X_train)

    # Cluster purity: for each cluster, what fraction is majority class?
    purities = []
    for k in range(2):
        mask = cluster_labels == k
        if mask.sum() == 0:
            continue
        majority = max(y_train[mask].sum(), mask.sum() - y_train[mask].sum())
        purities.append(majority / mask.sum())
    purity = np.mean(purities)

    # Silhouette score (expensive on large data, sample 5 k points)
    sample_size = min(5000, X_train.shape[0])
    idx = np.random.choice(X_train.shape[0], sample_size, replace=False)
    X_sample = X_train[idx]
    cl_sample = cluster_labels[idx]
    try:
        sil = silhouette_score(X_sample, cl_sample, metric="cosine",
                               sample_size=2000, random_state=42)
    except Exception:
        sil = float("nan")

    print(f"   Cluster Purity   : {purity:.4f}")
    print(f"   Silhouette Score : {sil:.4f}  (sample={sample_size})")

    save_model(model, "kmeans.pkl")
    return model, {"purity": purity, "silhouette": sil}


# ═══════════════════════════════════════════════════════
#  6. LABEL PROPAGATION  (semi-supervised)
# ═══════════════════════════════════════════════════════

def train_label_propagation(X_train, y_train, X_val, y_val, q_ids_val):
    """
    Uses a small labelled subset + unlabelled data (label=-1).
    LabelSpreading is more robust than LabelPropagation on large graphs.

    NOTE: Label Propagation is memory-intensive for very large datasets.
    We subsample here for practicality while still demonstrating the concept.
    """
    print("\n[6] Training Label Propagation / Spreading (semi-supervised)...")

    # Use 5 000 labelled + 10 000 unlabelled examples
    N_LABELLED   = 5_000
    N_UNLABELLED = 10_000
    N_TOTAL      = min(N_LABELLED + N_UNLABELLED, X_train.shape[0])

    # Build mixed label array: real labels for first N_LABELLED, -1 for rest
    y_mixed = np.full(N_TOTAL, -1, dtype=int)
    y_mixed[:N_LABELLED] = y_train[:N_LABELLED]

    X_semi = X_train[:N_TOTAL]

    # LabelSpreading needs a dense or specific format; use toarray() on subsample
    # (sparse not supported by LabelSpreading directly)
    print(f"   Converting subsample ({N_TOTAL}) to dense for LabelSpreading...")
    X_dense = X_semi.toarray().astype(np.float32)

    model = LabelSpreading(
        kernel="knn",
        n_neighbors=7,
        alpha=0.2,       # 0.2 = more weight on original labels
        max_iter=30,
        n_jobs=-1,
    )
    model.fit(X_dense, y_mixed)

    # Evaluate on validation set (dense subset)
    X_val_dense = X_val[:5000].toarray().astype(np.float32)
    y_val_sub   = y_val[:5000]
    q_ids_sub   = q_ids_val[:5000]

    y_pred = model.predict(X_val_dense)
    acc  = accuracy_score(y_val_sub, y_pred)
    f1   = f1_score(y_val_sub, y_pred, average="macro", zero_division=0)
    print(f"\n  ── Label Spreading ──")
    print(f"     Accuracy : {acc:.4f}")
    print(f"     Macro F1 : {f1:.4f}")
    print(f"     (evaluated on subsample of validation set)")

    save_model(model, "label_spreading.pkl")
    return model, {"accuracy": acc, "f1": f1}


# ═══════════════════════════════════════════════════════
#  7. GAUSSIAN MIXTURE MODEL  (soft clustering)
# ═══════════════════════════════════════════════════════

def train_gmm(X_train, y_train):
    """
    GMM assigns soft (probabilistic) membership to each cluster.
    We use PCA first to reduce dimensionality (GMM needs dense data).
    """
    print("\n[7] Training Gaussian Mixture Model (soft clustering)...")
    from sklearn.decomposition import TruncatedSVD
    from sklearn.metrics import silhouette_score

    # Reduce to 50 dimensions first (GMM is dense-only)
    SAMPLE = min(20_000, X_train.shape[0])
    idx = np.random.choice(X_train.shape[0], SAMPLE, replace=False)
    X_sample = X_train[idx]
    y_sample = y_train[idx]

    print(f"   Running TruncatedSVD (50 components) on {SAMPLE} samples...")
    svd = TruncatedSVD(n_components=50, random_state=42)
    X_reduced = svd.fit_transform(X_sample)

    model = GaussianMixture(
        n_components=2,
        covariance_type="diag",   # faster, still good
        random_state=42,
        max_iter=100,
        n_init=3,
    )
    model.fit(X_reduced)
    cluster_labels = model.predict(X_reduced)

    # Purity
    purities = []
    for k in range(2):
        mask = cluster_labels == k
        if mask.sum() == 0:
            continue
        majority = max(y_sample[mask].sum(),
                       mask.sum() - y_sample[mask].sum())
        purities.append(majority / mask.sum())
    purity = np.mean(purities)
    print(f"   GMM Cluster Purity: {purity:.4f}")

    save_model(model, "gmm.pkl")
    save_model(svd,   "gmm_svd.pkl")
    return model, svd, {"purity": purity}


# ═══════════════════════════════════════════════════════
#  8. SOFT-VOTING ENSEMBLE
# ═══════════════════════════════════════════════════════

def build_ensemble(lr_model, svm_model, nb_model,
                   X_train, y_train, X_val, y_val, q_ids_val):
    """
    Soft voting: average the probability outputs of LR, SVM, NB.
    Each base model already returns calibrated probabilities.
    """
    print("\n[8] Building Soft-Voting Ensemble (LR + SVM + NB)...")

    # Manual soft voting (VotingClassifier struggles with sparse + calibrated)
    def ensemble_predict_proba(X):
        p_lr  = lr_model.predict_proba(X)[:, 1]
        p_svm = svm_model.predict_proba(X)[:, 1]
        p_nb  = nb_model.predict_proba(X)[:, 1]
        avg = (p_lr + p_svm + p_nb) / 3.0
        return avg

    scores_val = ensemble_predict_proba(X_val)
    y_pred_val = (scores_val >= 0.5).astype(int)

    acc  = accuracy_score(y_val, y_pred_val)
    f1   = f1_score(y_val, y_pred_val, average="macro")
    print(f"\n  ── Soft-Voting Ensemble ──")
    print(f"     Accuracy : {acc:.4f}")
    print(f"     Macro F1 : {f1:.4f}")

    # 4-way
    correct = 0
    total   = 0
    for qid in np.unique(q_ids_val):
        mask = q_ids_val == qid
        grp_scores = scores_val[mask]
        grp_labels = y_val[mask]
        if np.argmax(grp_scores) == np.argmax(grp_labels):
            correct += 1
        total += 1
    print(f"   4-Way Accuracy [Ensemble]: {correct/total:.4f}")

    # Save ensemble as a dict of component models (used by inference.py)
    ensemble_bundle = {
        "lr":  lr_model,
        "svm": svm_model,
        "nb":  nb_model,
    }
    # Use joblib (NOT pickle) — consistent with how inference.py loads files
    joblib.dump(ensemble_bundle, f"{MODEL_DIR}/ensemble.pkl")
    print(f"   💾 Saved → {MODEL_DIR}/ensemble.pkl")

    return ensemble_bundle, {"accuracy": acc, "f1": f1, "4way": correct/total}


# ═══════════════════════════════════════════════════════
#  COMPARISON TABLE
# ═══════════════════════════════════════════════════════

def print_comparison(results: dict):
    print("\n" + "=" * 60)
    print("  MODEL COMPARISON TABLE")
    print("=" * 60)
    print(f"  {'Model':<30} {'Accuracy':>10} {'Macro F1':>10}")
    print(f"  {'-'*30} {'-'*10} {'-'*10}")
    for name, m in results.items():
        if "accuracy" in m:
            print(f"  {name:<30} {m['accuracy']:>10.4f} {m.get('f1', 0):>10.4f}")
    print("=" * 60)


def train_question_ranker(train_df: pd.DataFrame):
    # trains classifier to score question quality (spec 4.2.3 Step 3)
    print("\n[9] Training Question Ranker (SVM)...")
    from sklearn.svm import SVC
    import pandas as pd
    
    X_feats, y_labels = [], []
    
    # real RACE questions are all "good" (label=1)
    for _, row in train_df.head(3000).iterrows():
        q = clean_text(row["question"])
        art = clean_text(truncate(row["article"]))
        ans = clean_text(row[row["answer"]])
        
        q_words = set(q.split())
        art_words = set(art.split())
        ans_words = set(ans.split())
        
        # 5 features: length, article overlap, answer overlap, has Wh-word, has verb
        has_wh = any(w in q.lower() for w in ["who","what","where","when","why","how"])
        has_verb = any(w in q.lower() for w in ["is","are","was","do","does","has","have","can","will"])
        
        feats = [
            min(len(q_words) / 20.0, 1.0),
            len(art_words & q_words) / max(len(q_words), 1),
            len(ans_words & q_words) / max(len(q_words), 1),
            1.0 if has_wh else 0.0,
            1.0 if has_verb else 0.0,
        ]
        X_feats.append(feats)
        y_labels.append(1)
    
    # synthetic "bad" questions (opposite: very short, no keywords, no grammar)
    for _ in range(len(y_labels)):
        X_feats.append([0.1, 0.05, 0.0, 0.0, 0.0])
        y_labels.append(0)
    
    X = np.array(X_feats, dtype=np.float32)
    y = np.array(y_labels)
    
    model = SVC(C=1.0, kernel="rbf", probability=True, random_state=42)
    model.fit(X, y)
    
    acc = accuracy_score(y, model.predict(X))
    print(f"   Training Accuracy: {acc:.4f}")
    
    save_model(model, "question_ranker.pkl")
    return model


def clean_text(text: str) -> str:
    # helper (copy from preprocessing.py if not already present)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def truncate(text: str, max_words: int = 300) -> str:
    # helper (copy from preprocessing.py if not already present)
    return " ".join(text.split()[:max_words])

# ═══════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════

def main():
    # Load raw DataFrames (needed for question ranker training)
    train_df = pd.read_pickle(f"{DATA_PROC}/train_df.pkl")
    print("=" * 60)
    print("  Model A — Training All Classifiers")
    print("=" * 60)

    X_train, X_val, X_test, y_train, y_val, y_test, q_ids_val, q_ids_test = load_data()

    results = {}

    # Supervised models
    lr_model,  r1 = train_logistic_regression(X_train, y_train, X_val, y_val, q_ids_val)
    svm_model, r2 = train_svm(X_train, y_train, X_val, y_val, q_ids_val)
    nb_model,  r3 = train_naive_bayes(X_train, y_train, X_val, y_val, q_ids_val)
    rf_model,  r4 = train_random_forest(X_train, y_train, X_val, y_val, q_ids_val)
    results["Logistic Regression"] = r1
    results["SVM (calibrated)"]    = r2
    results["Naive Bayes"]         = r3
    results["Random Forest"]       = r4

    # Unsupervised / Semi-supervised
    km_model, r5   = train_kmeans(X_train, y_train)
    ls_model, r6   = train_label_propagation(X_train, y_train, X_val, y_val, q_ids_val)
    gmm_model, svd, r7 = train_gmm(X_train, y_train)
    results["K-Means (unsup.)"]    = r5
    results["Label Spreading"]     = r6
    results["GMM (soft cluster)"]  = r7

    # Ensemble
    ens, r8 = build_ensemble(lr_model, svm_model, nb_model,
                             X_train, y_train, X_val, y_val, q_ids_val)
    q_ranker = train_question_ranker(train_df)
    results["Soft-Voting Ensemble"] = r8

    # Print summary table
    print_comparison(results)

    # Final test-set evaluation using best model (ensemble)
    print("\n📊 Final Test-Set Evaluation (Ensemble):")
    scores_test = (
        lr_model.predict_proba(X_test)[:,1]
        + svm_model.predict_proba(X_test)[:,1]
        + nb_model.predict_proba(X_test)[:,1]
    ) / 3.0
    y_pred_test = (scores_test >= 0.5).astype(int)
    print(f"   Test Accuracy : {accuracy_score(y_test, y_pred_test):.4f}")
    print(f"   Test Macro F1 : {f1_score(y_test, y_pred_test, average='macro'):.4f}")

    print("\n✅  Model A training complete!")


if __name__ == "__main__":
    main()
