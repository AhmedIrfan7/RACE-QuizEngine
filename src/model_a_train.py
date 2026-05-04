import os
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import accuracy_score, f1_score


def train_logistic_regression(X_train, y_train, save_path):
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X_train, y_train)
    joblib.dump(model, save_path)
    print("Logistic Regression saved to", save_path)
    return model


def train_svm(X_train, y_train, save_path):
    model = LinearSVC(
        class_weight="balanced",
        random_state=42,
        max_iter=2000
    )
    model.fit(X_train, y_train)
    joblib.dump(model, save_path)
    print("SVM saved to", save_path)
    return model


def train_naive_bayes(X_train, y_train, save_path):
    model = ComplementNB()
    model.fit(X_train, y_train)
    joblib.dump(model, save_path)
    print("Naive Bayes saved to", save_path)
    return model


def evaluate_model(model, X_test, y_test, model_name):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    print(model_name, "— Accuracy:", round(acc, 4), "| Macro F1:", round(f1, 4))
    return acc, f1


if __name__ == "__main__":
    print("model_a_train.py loaded successfully.")