import os
import re
import random
import joblib
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import CountVectorizer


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

WH_TEMPLATES = {
    "what": [
        "What is {answer} in the passage?",
        "What does the passage say about {answer}?",
        "What is mentioned about {answer}?",
    ],
    "who": [
        "Who is {answer} according to the passage?",
        "Who does {answer} refer to in the passage?",
    ],
    "where": [
        "Where does {answer} take place?",
        "Where is {answer} mentioned in the passage?",
    ],
    "when": [
        "When did {answer} occur according to the passage?",
        "When is {answer} mentioned in the passage?",
    ],
    "why": [
        "Why is {answer} important in the passage?",
        "Why does the passage mention {answer}?",
    ],
    "how": [
        "How is {answer} described in the passage?",
        "How does {answer} relate to the main topic?",
    ]
}


def split_into_sentences(article):
    sentences = re.split(r'(?<=[.!?])\s+', article.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    return sentences


def get_content_words(text):
    words = text.lower().split()
    content = [w for w in words if w not in STOPWORDS and len(w) > 3]
    return content


def score_sentence_overlap(sentence, answer):
    sent_words   = set(get_content_words(sentence))
    answer_words = set(get_content_words(answer))
    if len(answer_words) == 0:
        return 0.0
    overlap = len(sent_words.intersection(answer_words))
    return overlap / len(answer_words)


def extract_candidate_sentences(article, answer, top_k=3):
    sentences = split_into_sentences(article)
    scored = []
    for i, sent in enumerate(sentences):
        score = score_sentence_overlap(sent, answer)
        position_bonus = 1.0 / (i + 1)
        length_score   = min(len(sent.split()) / 30.0, 1.0)
        final_score    = score + 0.1 * position_bonus + 0.05 * length_score
        scored.append((final_score, sent))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_sentences = [s for _, s in scored[:top_k]]
    return top_sentences


def apply_wh_template(sentence, answer, wh_word="what"):
    wh_word = wh_word.lower()
    if wh_word not in WH_TEMPLATES:
        wh_word = "what"

    templates = WH_TEMPLATES[wh_word]
    template  = random.choice(templates)

    answer_short = " ".join(answer.split()[:5])
    question = template.format(answer=answer_short)
    return question


def generate_question_candidates(article, answer):
    candidates  = extract_candidate_sentences(article, answer, top_k=3)
    wh_words    = ["what", "who", "where", "when", "why", "how"]
    questions   = []

    for sent in candidates:
        sent_lower = sent.lower()
        if any(w in sent_lower for w in ["person", "people", "he", "she", "they"]):
            wh = "who"
        elif any(w in sent_lower for w in ["place", "city", "country", "where"]):
            wh = "where"
        elif any(w in sent_lower for w in ["year", "time", "when", "day", "month"]):
            wh = "when"
        elif any(w in sent_lower for w in ["because", "reason", "why"]):
            wh = "why"
        else:
            wh = "what"

        question = apply_wh_template(sent, answer, wh)
        questions.append({
            "question":  question,
            "source":    sent[:100],
            "wh_word":   wh
        })

    return questions


def build_ranker_features(questions):
    feature_rows = []
    for q in questions:
        question_text = q["question"]
        source_text   = q["source"]

        num_words      = len(question_text.split())
        has_answer_ref = 1 if "passage" in question_text.lower() else 0
        source_length  = len(source_text.split())
        wh_score = {
            "what": 1.0, "who": 0.9, "where": 0.8,
            "when": 0.8, "why": 0.7, "how": 0.6
        }.get(q["wh_word"], 0.5)

        feature_rows.append([
            num_words,
            has_answer_ref,
            source_length,
            wh_score
        ])

    return np.array(feature_rows)


def train_question_ranker(questions_list, labels, save_path):
    features = build_ranker_features(questions_list)
    ranker   = LinearSVC(max_iter=1000, random_state=42)
    ranker.fit(features, labels)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(ranker, save_path)
    print("Question ranker saved to", save_path)
    return ranker


def rank_questions(questions, ranker):
    if len(questions) == 0:
        return questions
    features = build_ranker_features(questions)
    scores   = ranker.decision_function(features)
    ranked   = sorted(
        zip(scores, questions),
        key=lambda x: x[0],
        reverse=True
    )
    return [q for _, q in ranked]


def select_best_question(article, answer, ranker=None):
    candidates = generate_question_candidates(article, answer)

    if len(candidates) == 0:
        return {
            "question": f"What does the passage say about {answer[:50]}?",
            "wh_word":  "what",
            "source":   ""
        }

    if ranker is not None:
        ranked = rank_questions(candidates, ranker)
        return ranked[0]

    return candidates[0]


def build_ranker_training_data(df, sample_size=500):
    random.seed(42)
    np.random.seed(42)

    all_questions = []
    all_labels    = []

    sample = df.sample(min(sample_size, len(df)), random_state=42)

    for _, row in sample.iterrows():
        article = str(row["article"])
        answer  = str(row[str(row["answer"])])
        candidates = generate_question_candidates(article, answer)

        for i, q in enumerate(candidates):
            all_questions.append(q)
            all_labels.append(1 if i == 0 else 0)

    print("Ranker training data built:")
    print("  Total questions:", len(all_questions))
    print("  Positive labels:", sum(all_labels))
    return all_questions, all_labels


if __name__ == "__main__":
    print("question_generator.py loaded successfully.")