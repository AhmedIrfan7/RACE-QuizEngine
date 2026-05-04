import os
import numpy as np
import joblib
from collections import Counter
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.semi_supervised import LabelPropagation
from sklearn.metrics import silhouette_score, f1_score, accuracy_score
from sklearn.preprocessing import normalize


def compute_purity(y_true, y_pred):
    clusters = {}
    for pred, true in zip(y_pred, y_true):
        if pred not in clusters:
            clusters[pred] = []
        clusters[pred].append(true)
    total   = len(y_true)
    correct = sum(Counter(v).most_common(1)[0][1] for v in clusters.values())
    return round(correct / total, 4)


def train_kmeans(X_train, y_train, n_clusters=2, save_path=None):
    print(f"Training K-Means with {n_clusters} clusters...")
    print("Using MiniBatchKMeans for memory efficiency...")

    X_dense = X_train

    model = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=42,
        batch_size=1024,
        max_iter=100,
        n_init=3
    )
    model.fit(X_dense)

    labels = model.labels_

    print("Computing Silhouette Score (on 5000 sample subset)...")
    sample_size = min(5000, X_train.shape[0])
    indices     = np.random.RandomState(42).choice(X_train.shape[0], sample_size, replace=False)

    X_sample      = X_train[indices]
    labels_sample = labels[indices]

    unique_labels = np.unique(labels_sample)
    if len(unique_labels) < 2:
        sil_score = 0.0
        print("WARNING: Only one cluster found in sample. Silhouette = 0.")
    else:
        sil_score = silhouette_score(X_sample, labels_sample, metric="cosine", sample_size=2000)

    purity = compute_purity(y_train, labels)

    print("")
    print("=" * 45)
    print("K-MEANS CLUSTERING RESULTS")
    print("=" * 45)
    print(f"  Number of clusters : {n_clusters}")
    print(f"  Silhouette Score   : {sil_score:.4f}")
    print(f"  Cluster Purity     : {purity:.4f}")
    print(f"  Inertia            : {model.inertia_:.2f}")
    print("=" * 45)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(model, save_path)
        print("K-Means model saved to", save_path)

    return model, sil_score, purity


def train_gmm(X_train, y_train, n_components=2, save_path=None):
    print(f"Training Gaussian Mixture Model with {n_components} components...")
    print("Using subset of 10000 samples for GMM (memory constraint)...")

    sample_size = min(10000, X_train.shape[0])
    indices     = np.random.RandomState(42).choice(X_train.shape[0], sample_size, replace=False)
    X_sample    = X_train[indices].toarray() if hasattr(X_train[indices], 'toarray') else X_train[indices]
    y_sample    = y_train[indices]

    model = GaussianMixture(
        n_components=n_components,
        random_state=42,
        covariance_type="diag",
        max_iter=50,
        n_init=1
    )
    model.fit(X_sample)

    labels  = model.predict(X_sample)
    purity  = compute_purity(y_sample, labels)

    print("")
    print("=" * 45)
    print("GAUSSIAN MIXTURE MODEL RESULTS")
    print("=" * 45)
    print(f"  Number of components : {n_components}")
    print(f"  Cluster Purity       : {purity:.4f}")
    print(f"  Log-likelihood       : {model.lower_bound_:.4f}")
    print(f"  Converged            : {model.converged_}")
    print("=" * 45)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(model, save_path)
        print("GMM model saved to", save_path)

    return model, purity


def train_label_propagation(X_train, y_train, labeled_fraction=0.2, save_path=None):
    print("Training Label Propagation (Semi-Supervised)...")
    print(f"Using {labeled_fraction*100:.0f}% labeled data, rest unlabeled...")

    sample_size = min(5000, X_train.shape[0])
    indices     = np.random.RandomState(42).choice(X_train.shape[0], sample_size, replace=False)

    X_sample = X_train[indices].toarray() if hasattr(X_train[indices], 'toarray') else X_train[indices]
    y_sample = y_train[indices].copy()

    n_labeled   = int(sample_size * labeled_fraction)
    y_semi      = y_sample.copy()
    y_semi[n_labeled:] = -1

    print(f"  Labeled samples  : {n_labeled}")
    print(f"  Unlabeled samples: {sample_size - n_labeled}")

    model = LabelPropagation(
        kernel="knn",
        n_neighbors=7,
        max_iter=100,
        gamma=20
    )
    model.fit(X_sample, y_semi)

    preds   = model.predict(X_sample)
    acc     = accuracy_score(y_sample, preds)
    f1      = f1_score(y_sample, preds, average="macro")

    print("")
    print("=" * 45)
    print("LABEL PROPAGATION RESULTS")
    print("=" * 45)
    print(f"  Labeled fraction : {labeled_fraction*100:.0f}%")
    print(f"  Accuracy         : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Macro F1         : {f1:.4f}")
    print("=" * 45)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(model, save_path)
        print("Label Propagation model saved to", save_path)

    return model, acc, f1


def print_unsupervised_comparison(kmeans_results, gmm_results, lp_results, supervised_results):
    print("")
    print("=" * 70)
    print("UNSUPERVISED vs SEMI-SUPERVISED vs SUPERVISED COMPARISON")
    print("=" * 70)
    print(f"{'Method':<30} {'Metric':<20} {'Score':>10}")
    print("-" * 70)

    print(f"{'K-Means (Unsupervised)':<30} {'Silhouette Score':<20} {kmeans_results[0]:>10.4f}")
    print(f"{'K-Means (Unsupervised)':<30} {'Purity Score':<20} {kmeans_results[1]:>10.4f}")
    print(f"{'GMM (Unsupervised)':<30} {'Purity Score':<20} {gmm_results[0]:>10.4f}")
    print(f"{'Label Propagation (Semi)':<30} {'Accuracy':<20} {lp_results[0]:>10.4f}")
    print(f"{'Label Propagation (Semi)':<30} {'Macro F1':<20} {lp_results[1]:>10.4f}")
    print("-" * 70)
    for name, acc, f1 in supervised_results:
        print(f"{'[Supervised] '+name:<30} {'Accuracy':<20} {acc:>10.4f}")
        print(f"{'[Supervised] '+name:<30} {'Macro F1':<20} {f1:>10.4f}")
    print("=" * 70)
    print("")
    print("Key Finding: Supervised models outperform unsupervised approaches")
    print("because they use labeled data. Label Propagation bridges the gap")
    print("by using a small labeled set to guide predictions on unlabeled data.")


if __name__ == "__main__":
    print("unsupervised_models.py loaded successfully.")