import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
import joblib


STOPWORDS = [
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "is", "was", "are", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "shall", "can",
    "not", "no", "nor", "so", "yet", "both", "either", "neither",
    "this", "that", "these", "those", "it", "its", "as", "if", "then",
    "than", "when", "where", "who", "which", "what", "how", "why",
    "he", "she", "they", "we", "you", "i", "me", "him", "her", "us",
    "them", "my", "your", "his", "their", "our", "also", "just", "up",
    "about", "into", "through", "during", "before", "after", "above",
    "below", "between", "each", "other", "such", "own", "same", "too",
    "very", "s", "t", "than", "then", "once", "here", "there", "all",
    "am", "any", "only", "same", "so", "while", "out", "over", "more"
]


def load_data(data_dir):
    if not os.path.exists(data_dir):
        print("ERROR: data directory not found:", data_dir)
        return None, None, None

    train_path = os.path.join(data_dir, "train.csv")
    val_path   = os.path.join(data_dir, "val.csv")
    test_path  = os.path.join(data_dir, "test.csv")

    if not os.path.exists(train_path):
        print("ERROR: train.csv not found in", data_dir)
        return None, None, None

    train_df = pd.read_csv(train_path)
    val_df   = pd.read_csv(val_path)
    test_df  = pd.read_csv(test_path)

    print("Loaded — train:", train_df.shape, "val:", val_df.shape, "test:", test_df.shape)
    return train_df, val_df, test_df


def clean_text(text):
    import string
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = "".join([ch for ch in text if not ch.isdigit()])
    text = " ".join(text.split())
    return text


def remove_stopwords(text):
    tokens = text.split()
    filtered = [w for w in tokens if w not in STOPWORDS]
    return " ".join(filtered)


def preprocess_text(text):
    text = clean_text(text)
    text = remove_stopwords(text)
    return text


def build_input_text(article, question, option):
    combined = article + " " + article + " " + question + " " + option
    return preprocess_text(combined)


def build_binary_dataset(df):
    rows = []
    label_map = {"A": 0, "B": 1, "C": 2, "D": 3}
    option_cols = ["A", "B", "C", "D"]

    for _, row in df.iterrows():
        article  = str(row["article"])
        question = str(row["question"])
        correct  = str(row["answer"]).strip().upper()

        for opt in option_cols:
            option_text = str(row[opt])
            input_text  = build_input_text(article, question, option_text)
            label       = 1 if opt == correct else 0
            rows.append({"text": input_text, "label": label})

    result = pd.DataFrame(rows)
    print("Binary dataset built — rows:", len(result))
    print("Label balance:")
    print(result["label"].value_counts(normalize=True).round(4))
    return result


def fit_vectorizer(texts, max_features=5000):
    vectorizer = CountVectorizer(
        binary=True,
        max_features=max_features,
        lowercase=True,
        token_pattern=r"(?u)\b\w\w+\b"
    )
    vectorizer.fit(texts)
    print("Vectorizer fitted, vocabulary size:", len(vectorizer.vocabulary_))
    return vectorizer


def transform_texts(vectorizer, texts):
    return vectorizer.transform(texts)


def save_vectorizer(vectorizer, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(vectorizer, save_path)
    print("Vectorizer saved to", save_path)


def save_features(X, y, X_path, y_path):
    os.makedirs(os.path.dirname(X_path), exist_ok=True)
    joblib.dump(X, X_path)
    joblib.dump(y, y_path)
    print("Features saved, X shape:", X.shape, "| y shape:", y.shape)


def load_vectorizer(load_path):
    if not os.path.exists(load_path):
        print("ERROR: vectorizer not found at", load_path)
        return None
    return joblib.load(load_path)


def load_features(X_path, y_path):
    X = joblib.load(X_path)
    y = joblib.load(y_path)
    print("Features loaded — X:", X.shape, "| y:", y.shape)
    return X, y


if __name__ == "__main__":
    print("preprocessing.py loaded successfully.")