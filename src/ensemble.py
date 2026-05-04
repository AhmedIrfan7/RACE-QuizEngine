import os
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def get_lr_proba(lr_model, X):
    return lr_model.predict_proba(X)


def get_nb_proba(nb_model, X):
    return nb_model.predict_proba(X)


def get_svm_scores(svm_model, X):
    raw_scores = svm_model.decision_function(X)
    svm_proba  = 1 / (1 + np.exp(-raw_scores))
    proba      = np.column_stack([1 - svm_proba, svm_proba])
    return proba


def soft_vote(lr_model, svm_model, nb_model, X, weights=None):
    lr_proba  = get_lr_proba(lr_model, X)
    nb_proba  = get_nb_proba(nb_model, X)
    svm_proba = get_svm_scores(svm_model, X)

    if weights is None:
        weights = [1.0, 1.0, 1.0]

    w_lr, w_svm, w_nb = weights
    total_weight = w_lr + w_svm + w_nb

    avg_proba = (
        w_lr  * lr_proba  +
        w_svm * svm_proba +
        w_nb  * nb_proba
    ) / total_weight

    preds = np.argmax(avg_proba, axis=1)
    return preds, avg_proba


def evaluate_ensemble(lr_model, svm_model, nb_model, X_test, y_test, weights=None):
    preds, proba = soft_vote(lr_model, svm_model, nb_model, X_test, weights)

    acc  = accuracy_score(y_test, preds)
    f1   = f1_score(y_test, preds, average="macro")
    prec = precision_score(y_test, preds, average="macro", zero_division=0)
    rec  = recall_score(y_test, preds, average="macro", zero_division=0)

    print("")
    print("=" * 45)
    print("SOFT VOTING ENSEMBLE RESULTS")
    print("=" * 45)
    print(f"  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Macro F1  : {f1:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  Weights   : LR={weights[0] if weights else 1}, SVM={weights[1] if weights else 1}, NB={weights[2] if weights else 1}")
    print("=" * 45)

    return {
        "model_name": "Soft Voting Ensemble",
        "accuracy":   round(acc, 4),
        "macro_f1":   round(f1, 4),
        "precision":  round(prec, 4),
        "recall":     round(rec, 4)
    }


def save_ensemble_config(weights, save_path):
    config = {
        "type":    "soft_voting",
        "weights": weights,
        "models":  ["logistic_regression", "svm", "naive_bayes"]
    }
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(config, save_path)
    print("Ensemble config saved to", save_path)
    return config


def print_ensemble_comparison(individual_results, ensemble_result):
    print("")
    print("=" * 70)
    print("ENSEMBLE vs INDIVIDUAL MODELS — FINAL COMPARISON")
    print("=" * 70)
    print(f"{'Model':<28} {'Accuracy':>10} {'Macro F1':>10} {'Precision':>10} {'Recall':>10}")
    print("-" * 70)

    for r in individual_results:
        print(
            f"{r['model_name']:<28}"
            f"{r['accuracy']:>10.4f}"
            f"{r['macro_f1']:>10.4f}"
            f"{r['precision']:>10.4f}"
            f"{r['recall']:>10.4f}"
        )

    print("-" * 70)
    r = ensemble_result
    print(
        f"{'★ ' + r['model_name']:<28}"
        f"{r['accuracy']:>10.4f}"
        f"{r['macro_f1']:>10.4f}"
        f"{r['precision']:>10.4f}"
        f"{r['recall']:>10.4f}"
    )
    print("=" * 70)

    best_individual_f1 = max(r["macro_f1"] for r in individual_results)
    improvement = ensemble_result["macro_f1"] - best_individual_f1

    if improvement > 0:
        print(f"Ensemble IMPROVES over best individual by {improvement:.4f} Macro F1")
    else:
        print(f"Ensemble within {abs(improvement):.4f} of best individual model.")
        print("This is acceptable — ensemble provides robustness even without large gains.")


if __name__ == "__main__":
    print("ensemble.py loaded successfully.")