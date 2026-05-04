import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
import joblib


def load_race_data(data_dir):
    train_path = os.path.join(data_dir, "train.csv")
    val_path = os.path.join(data_dir, "val.csv")
    test_path = os.path.join(data_dir, "test.csv")

    if not os.path.exists(train_path):
        print("ERROR: train.csv not found in", data_dir)
        return None, None, None

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    return train_df, val_df, test_df


def check_duplicate_splits(train_df, val_df, test_df):
    train_ids = set(train_df["id"].tolist())
    val_ids = set(val_df["id"].tolist())
    if train_ids == val_ids:
        return True
    return False


def fix_duplicate_splits(train_df):
    print("Duplicate splits detected. Creating 70/15/15 split from train.csv.")
    train, temp = train_test_split(train_df, test_size=0.30, random_state=42)
    val, test = train_test_split(temp, test_size=0.50, random_state=42)
    print("New sizes — Train:", len(train), "Val:", len(val), "Test:", len(test))
    return train, val, test


def clean_text(text):
    import string
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = "".join([ch for ch in text if not ch.isdigit()])
    text = " ".join(text.split())
    return text


def remove_stopwords(text):
    stopwords = [
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
        "for", "of", "with", "by", "from", "is", "was", "are", "were",
        "be", "been", "being", "have", "has", "had", "do", "does", "did",
        "will", "would", "could", "should", "may", "might", "shall", "can",
        "not", "no", "nor", "so", "yet", "both", "either", "neither",
        "this", "that", "these", "those", "it", "its", "as", "if", "then",
        "than", "when", "where", "who", "which", "what", "how", "why",
        "he", "she", "they", "we", "you", "i", "me", "him", "her", "us",
        "them", "my", "your", "his", "their", "our", "also", "just", "up"
    ]
    tokens = text.split()
    filtered = [w for w in tokens if w not in stopwords]
    return " ".join(filtered)


def preprocess_text(text):
    text = clean_text(text)
    text = remove_stopwords(text)
    return text


if __name__ == "__main__":
    print("preprocessing.py loaded successfully.")