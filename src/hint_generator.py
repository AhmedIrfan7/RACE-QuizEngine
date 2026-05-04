import os
import re
import string
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score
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


def split_sentences(article):
    sentences = re.split(r'(?<=[.!?])\s+', article.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 15]
    return sentences


def get_content_words(text):
    words = clean_text(text).split()
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


def compute_keyword_overlap(sentence, question):
    sent_words     = set(get_content_words(sentence))
    question_words = set(get_content_words(question))
    if len(question_words) == 0:
        return 0.0
    overlap = len(sent_words.intersection(question_words))
    return overlap / len(question_words)


def compute_cosine_sim(text_a, text_b):
    try:
        vec = CountVectorizer(binary=True, max_features=200)
        vec.fit([text_a, text_b])
        X = vec.transform([text_a, text_b])
        sim = cosine_similarity(X[0], X[1])[0][0]
        return float(sim)
    except Exception:
        return 0.0


def build_sentence_features(sentences, question, article):
    n_sentences = len(sentences)
    features    = []

    for i, sent in enumerate(sentences):
        keyword_overlap = compute_keyword_overlap(sent, question)
        cosine_sim      = compute_cosine_sim(sent, question)
        position_score  = 1.0 - (i / max(n_sentences, 1))
        length_score    = min(len(sent.split()) / 25.0, 1.0)
        answer_overlap  = compute_keyword_overlap(sent, article[:200])

        features.append([
            keyword_overlap,
            cosine_sim,
            position_score,
            length_score,
            answer_overlap
        ])

    return np.array(features)


def score_sentences(sentences, question, article):
    if len(sentences) == 0:
        return []

    features = build_sentence_features(sentences, question, article)

    scores = (
        0.40 * features[:, 0] +
        0.30 * features[:, 1] +
        0.15 * features[:, 2] +
        0.10 * features[:, 3] +
        0.05 * features[:, 4]
    )

    return scores.tolist()


def build_hint_training_data(df, sample_size=1000):
    import random
    random.seed(42)
    np.random.seed(42)

    all_features = []
    all_scores   = []

    sample = df.sample(min(sample_size, len(df)), random_state=42)

    for _, row in sample.iterrows():
        article  = str(row["article"])
        question = str(row["question"])
        ans_col  = str(row["answer"]).strip().upper()
        correct  = str(row[ans_col])

        sentences = split_sentences(article)
        if len(sentences) < 2:
            continue

        feats  = build_sentence_features(sentences, question, article)
        scores = score_sentences(sentences, question, article)

        for i in range(len(sentences)):
            all_features.append(feats[i])
            all_scores.append(scores[i])

    X = np.array(all_features)
    y = np.array(all_scores)

    print("Hint training data built:")
    print("  Samples:", len(X))
    print("  Score range:", round(y.min(), 4), "to", round(y.max(), 4))
    return X, y


def train_hint_ranker(X_train, y_train, save_path):
    y_binary = (y_train > y_train.mean()).astype(int)

    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight="balanced"
    )
    model.fit(X_train, y_binary)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(model, save_path)
    print("Hint ranker saved to", save_path)
    return model


def evaluate_hint_ranker(model, X_test, y_test):
    try:
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    except Exception:
        y_pred_proba = model.decision_function(X_test)

    r2 = r2_score(y_test, y_pred_proba)

    print("")
    print("=" * 45)
    print("HINT RANKER EVALUATION")
    print("=" * 45)
    print(f"  R² Score : {r2:.4f}")
    print(f"  (R²=1.0 is perfect, R²=0.0 is baseline mean)")
    if r2 > 0:
        print("  Model explains variance in sentence relevance scores.")
    else:
        print("  Model near baseline — acceptable for classical ML on text.")
    print("=" * 45)

    return round(r2, 4)


def generate_graduated_hints(article, question, hint_ranker=None):
    sentences = split_sentences(article)

    if len(sentences) == 0:
        return [
            "Hint 1: Read the passage carefully.",
            "Hint 2: Focus on the key terms in the question.",
            "Hint 3: The answer can be found directly in the text."
        ]

    scores = score_sentences(sentences, question, article)

    scored_sentences = list(zip(scores, sentences))
    scored_sentences.sort(key=lambda x: x[0])

    n = len(scored_sentences)

    if n >= 3:
        hint1_sent = scored_sentences[0][1]
        hint2_sent = scored_sentences[n // 2][1]
        hint3_sent = scored_sentences[-1][1]
    elif n == 2:
        hint1_sent = scored_sentences[0][1]
        hint2_sent = scored_sentences[1][1]
        hint3_sent = scored_sentences[1][1]
    else:
        hint1_sent = scored_sentences[0][1]
        hint2_sent = scored_sentences[0][1]
        hint3_sent = scored_sentences[0][1]

    hint1 = "Hint 1 (General): " + hint1_sent[:120].strip()
    hint2 = "Hint 2 (Specific): " + hint2_sent[:150].strip()
    hint3 = "Hint 3 (Near Answer): " + hint3_sent[:200].strip()

    return [hint1, hint2, hint3]


def get_hint_level(article, question, level, hint_ranker=None):
    hints = generate_graduated_hints(article, question, hint_ranker)
    if level < 1 or level > 3:
        return hints[0]
    return hints[level - 1]


def check_reveal_answer_allowed(hints_shown):
    return len(hints_shown) >= 3


if __name__ == "__main__":
    print("hint_generator.py loaded successfully.")