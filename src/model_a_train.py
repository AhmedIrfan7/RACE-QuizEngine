import os
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, confusion_matrix
)


def train_logistic_regression(X_train, y_train, save_path):
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
        solver="lbfgs",
        C=1.0
    )
    model.fit(X_train, y_train)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(model, save_path)
    print("Logistic Regression saved to", save_path)
    return model


def train_svm(X_train, y_train, save_path):
    model = LinearSVC(
        class_weight="balanced",
        random_state=42,
        max_iter=2000,
        C=1.0
    )
    model.fit(X_train, y_train)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(model, save_path)
    print("SVM saved to", save_path)
    return model


def train_naive_bayes(X_train, y_train, save_path):
    model = ComplementNB(alpha=1.0)
    model.fit(X_train, y_train)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(model, save_path)
    print("Naive Bayes saved to", save_path)
    return model


def evaluate_model(model, X_test, y_test, model_name):
    preds = model.predict(X_test)
    acc   = accuracy_score(y_test, preds)
    f1    = f1_score(y_test, preds, average="macro")
    prec  = precision_score(y_test, preds, average="macro", zero_division=0)
    rec   = recall_score(y_test, preds, average="macro", zero_division=0)
    cm    = confusion_matrix(y_test, preds)

    print("")
    print("=" * 45)
    print(f"MODEL: {model_name}")
    print("=" * 45)
    print(f"  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Macro F1  : {f1:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  Confusion Matrix:")
    print(f"    TN={cm[0][0]}  FP={cm[0][1]}")
    print(f"    FN={cm[1][0]}  TP={cm[1][1]}")
    print("=" * 45)

    return {
        "model_name": model_name,
        "accuracy":   round(acc, 4),
        "macro_f1":   round(f1, 4),
        "precision":  round(prec, 4),
        "recall":     round(rec, 4),
        "confusion_matrix": cm.tolist()
    }


def compute_exact_match(model, X_test, y_test):
    preds = model.predict(X_test)
    em = accuracy_score(y_test, preds)
    print(f"  Exact Match (EM): {em:.4f}")
    return round(em, 4)


def print_comparison_table(results):
    print("")
    print("=" * 65)
    print("MODEL COMPARISON TABLE")
    print("=" * 65)
    print(f"{'Model':<25} {'Accuracy':>10} {'Macro F1':>10} {'Precision':>10} {'Recall':>10}")
    print("-" * 65)
    for r in results:
        print(
            f"{r['model_name']:<25}"
            f"{r['accuracy']:>10.4f}"
            f"{r['macro_f1']:>10.4f}"
            f"{r['precision']:>10.4f}"
            f"{r['recall']:>10.4f}"
        )
    print("=" * 65)
    best = max(results, key=lambda x: x["macro_f1"])
    print(f"Best model by Macro F1: {best['model_name']} ({best['macro_f1']:.4f})")


if __name__ == "__main__":
    print("model_a_train.py loaded successfully.")