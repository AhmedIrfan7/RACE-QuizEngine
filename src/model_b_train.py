import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score


def train_distractor_ranker(X_train, y_train, save_path):
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X_train, y_train)
    joblib.dump(model, save_path)
    print("Distractor ranker saved to", save_path)
    return model


def train_hint_ranker(X_train, y_train, save_path):
    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )
    model.fit(X_train, y_train)
    joblib.dump(model, save_path)
    print("Hint ranker saved to", save_path)
    return model


def evaluate_distractor_model(model, X_test, y_test):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, average="macro", zero_division=0)
    rec = recall_score(y_test, preds, average="macro", zero_division=0)
    f1 = f1_score(y_test, preds, average="macro", zero_division=0)
    print("Distractor Ranker — Accuracy:", round(acc, 4),
          "| Precision:", round(prec, 4),
          "| Recall:", round(rec, 4),
          "| F1:", round(f1, 4))
    return acc, prec, rec, f1


if __name__ == "__main__":
    print("model_b_train.py loaded successfully.")