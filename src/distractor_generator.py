import os
import re
import string
import random
import numpy as np
import joblib
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix
)
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


STOPWORDS = [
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


def clean_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = "".join([ch for ch in text if not ch.isdigit()])
    text = " ".join(text.split())
    return text


def extract_candidate_phrases(article, correct_answer, max_candidates=20):
    sentences     = re.split(r'(?<=[.!?])\s+', article.strip())
    words         = article.lower().split()
    words         = [w.strip(string.punctuation) for w in words]
    words         = [w for w in words if w not in STOPWORDS and len(w) > 3]
    word_freq     = Counter(words)
    correct_clean = clean_text(correct_answer)

    candidates = []
    seen       = set()

    for sent in sentences:
        sent_words = sent.lower().split()
        sent_words = [w.strip(string.punctuation) for w in sent_words]
        sent_words = [w for w in sent_words if w not in STOPWORDS and len(w) > 3]

        for word in sent_words:
            if word not in seen and word not in correct_clean:
                seen.add(word)
                candidates.append({
                    "phrase":    word,
                    "frequency": word_freq.get(word, 0),
                    "in_answer": 1 if word in correct_clean else 0
                })

    for length in [2, 3]:
        for sent in sentences[:5]:
            sent_clean = clean_text(sent)
            tokens     = sent_clean.split()
            for i in range(len(tokens) - length + 1):
                phrase = " ".join(tokens[i:i+length])
                if phrase not in seen and correct_clean not in phrase:
                    seen.add(phrase)
                    candidates.append({
                        "phrase":    phrase,
                        "frequency": 1,
                        "in_answer": 0
                    })

    return candidates[:max_candidates]


def build_distractor_features(candidates, correct_answer, article):
    vectorizer = CountVectorizer(binary=True, max_features=500)
    texts      = [c["phrase"] for c in candidates]
    texts.append(correct_answer)
    texts.append(article[:500])

    try:
        vectorizer.fit(texts)
        X_candidates   = vectorizer.transform([c["phrase"] for c in candidates])
        X_answer       = vectorizer.transform([correct_answer])
        X_article      = vectorizer.transform([article[:500]])
        sim_to_answer  = cosine_similarity(X_candidates, X_answer).flatten()
        sim_to_article = cosine_similarity(X_candidates, X_article).flatten()
    except Exception:
        sim_to_answer  = np.zeros(len(candidates))
        sim_to_article = np.zeros(len(candidates))

    features = []
    for i, c in enumerate(candidates):
        features.append([
            sim_to_answer[i],
            sim_to_article[i],
            c["frequency"],
            len(c["phrase"].split()),
            c["in_answer"]
        ])

    return np.array(features)


def build_distractor_training_data(df, sample_size=2000):
    random.seed(42)
    np.random.seed(42)

    all_features = []
    all_labels   = []

    sample = df.sample(min(sample_size, len(df)), random_state=42)

    for _, row in sample.iterrows():
        article = str(row["article"])
        answer  = str(row["answer"]).strip().upper()
        correct = str(row[answer])

        wrong_options = []
        for opt in ["A", "B", "C", "D"]:
            if opt != answer:
                wrong_options.append(str(row[opt]))

        candidates = extract_candidate_phrases(article, correct, max_candidates=15)
        if len(candidates) < 2:
            continue

        features = build_distractor_features(candidates, correct, article)

        for i, c in enumerate(candidates):
            is_distractor = 1 if c["phrase"] in [
                clean_text(w) for w in wrong_options
            ] else 0
            all_features.append(features[i])
            all_labels.append(is_distractor)

    X = np.array(all_features)
    y = np.array(all_labels)

    print("Distractor training data built:")
    print("  Samples  :", len(X))
    print("  Positive :", y.sum(), f"({y.mean()*100:.1f}%)")
    return X, y


def train_distractor_ranker(X_train, y_train, save_path):
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X_train, y_train)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(model, save_path)
    print("Distractor ranker saved to", save_path)
    return model


def evaluate_distractor_ranker(model, X_test, y_test):
    preds = model.predict(X_test)
    acc   = accuracy_score(y_test, preds)
    prec  = precision_score(y_test, preds, average="macro", zero_division=0)
    rec   = recall_score(y_test, preds, average="macro", zero_division=0)
    f1    = f1_score(y_test, preds, average="macro", zero_division=0)
    cm    = confusion_matrix(y_test, preds)

    print("")
    print("=" * 45)
    print("DISTRACTOR RANKER EVALUATION")
    print("=" * 45)
    print(f"  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  Macro F1  : {f1:.4f}")
    print(f"  Confusion Matrix:")
    print(f"    TN={cm[0][0]}  FP={cm[0][1]}")
    print(f"    FN={cm[1][0]}  TP={cm[1][1]}")
    print("=" * 45)

    return {
        "accuracy":  round(acc, 4),
        "precision": round(prec, 4),
        "recall":    round(rec, 4),
        "f1":        round(f1, 4),
        "confusion_matrix": cm.tolist()
    }


def apply_diversity_penalty(candidates, selected, penalty=0.5):
    if len(selected) == 0:
        return candidates

    penalized = []
    for c in candidates:
        c_words     = set(c["phrase"].split())
        max_overlap = 0
        for s in selected:
            s_words     = set(s["phrase"].split())
            overlap     = len(c_words.intersection(s_words))
            denom       = max(len(c_words), 1)
            max_overlap = max(max_overlap, overlap / denom)
        score  = c.get("score", 0.5) * (1 - penalty * max_overlap)
        c_copy = dict(c)
        c_copy["score"] = score
        penalized.append(c_copy)

    penalized.sort(key=lambda x: x["score"], reverse=True)
    return penalized


def generate_distractors(article, correct_answer, ranker, n_distractors=3):
    candidates = extract_candidate_phrases(
        article, correct_answer, max_candidates=20
    )

    if len(candidates) == 0:
        return [
            "None of the above",
            "Cannot be determined",
            "Not mentioned in the passage"
        ][:n_distractors]

    features = build_distractor_features(candidates, correct_answer, article)

    if ranker is None:
        scores = np.array([c["frequency"] for c in candidates], dtype=float)
        if scores.max() > 0:
            scores = scores / scores.max()
    else:
        try:
            scores = ranker.predict_proba(features)[:, 1]
        except Exception:
            try:
                raw    = ranker.decision_function(features)
                scores = 1 / (1 + np.exp(-raw))
            except Exception:
                scores = np.ones(len(candidates)) * 0.5

    for i in range(len(candidates)):
        candidates[i]["score"] = float(scores[i])

    candidates.sort(key=lambda x: x["score"], reverse=True)

    selected      = []
    seen_texts    = set()
    correct_clean = clean_text(correct_answer)

    for c in candidates:
        phrase = c["phrase"].strip()

        if phrase == correct_clean:
            continue
        if phrase in seen_texts:
            continue
        if len(phrase) < 2:
            continue

        if len(selected) > 0:
            remaining  = [
                cand for cand in candidates
                if cand["phrase"] not in seen_texts
                and cand["phrase"] != phrase
            ]
            candidates = apply_diversity_penalty(remaining, selected)

        selected.append(c)
        seen_texts.add(phrase)

        if len(selected) == n_distractors:
            break

    fallbacks = [
        "None of the above",
        "Cannot be determined",
        "Not mentioned in passage"
    ]
    for fb in fallbacks:
        if len(selected) >= n_distractors:
            break
        if fb not in seen_texts:
            selected.append({"phrase": fb, "score": 0.0})
            seen_texts.add(fb)

    return [c["phrase"] for c in selected[:n_distractors]]


if __name__ == "__main__":
    print("distractor_generator.py loaded successfully.")