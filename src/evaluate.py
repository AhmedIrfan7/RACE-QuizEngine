import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, confusion_matrix
)


def compute_model_a_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    exact_match = float(acc)
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "exact_match": round(exact_match, 4),
        "confusion_matrix": cm.tolist()
    }


def compute_model_b_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "confusion_matrix": cm.tolist()
    }


def compute_purity(labels_true, labels_pred):
    from collections import Counter
    clusters = {}
    for pred, true in zip(labels_pred, labels_true):
        if pred not in clusters:
            clusters[pred] = []
        clusters[pred].append(true)
    total = len(labels_true)
    correct = sum(Counter(v).most_common(1)[0][1] for v in clusters.values())
    return round(correct / total, 4)


if __name__ == "__main__":
    print("evaluate.py loaded successfully.")