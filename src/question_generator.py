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

# Verb fragments that indicate the answer is NOT a person/place/time
# — if answer starts with these, always default to "what"
VERB_FRAGMENTS = [
    "said", "told", "asked", "thought", "felt", "wanted", "needed",
    "tried", "went", "came", "had", "was", "were", "have", "been",
    "is", "are", "make", "made", "take", "took", "give", "gave",
    "see", "saw", "know", "knew", "think", "get", "got", "put",
    "would", "could", "should", "might", "must", "shall", "will",
    "let", "help", "keep", "kept", "show", "showed", "find", "found",
    "become", "became", "leave", "left", "turn", "turned", "bring",
    "brought", "begin", "began", "start", "started", "stop", "stopped",
    "feel", "look", "looked", "seem", "seemed", "appear", "appeared",
    "mean", "meant", "love", "loved", "like", "liked", "need", "needed"
]

PERSON_KEYWORDS = [
    "person", "people", "man", "woman", "boy", "girl", "child", "children",
    "student", "teacher", "doctor", "nurse", "father", "mother", "brother",
    "sister", "friend", "president", "king", "queen", "prince", "princess",
    "mr", "mrs", "ms", "dr", "sir", "professor", "officer", "soldier",
    "worker", "manager", "director", "author", "writer", "artist", "player",
    "he", "she", "his", "her", "him", "herself", "himself"
]

PLACE_KEYWORDS = [
    "place", "city", "country", "town", "village", "street", "road",
    "river", "mountain", "school", "hospital", "home", "house", "building",
    "office", "store", "shop", "park", "garden", "forest", "lake", "ocean",
    "sea", "island", "continent", "region", "area", "district", "location",
    "address", "campus", "station", "airport", "library", "museum",
    "restaurant", "hotel", "church", "temple", "market", "centre", "center"
]

TIME_KEYWORDS = [
    "year", "day", "month", "week", "hour", "minute", "second", "time",
    "morning", "afternoon", "evening", "night", "century", "decade",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "today", "yesterday", "tomorrow", "ago", "later", "soon", "date",
    "spring", "summer", "autumn", "winter", "season", "period", "era",
    "recently", "currently", "previously", "formerly", "lately"
]

REASON_KEYWORDS = [
    "because", "reason", "cause", "therefore", "since", "result",
    "effect", "purpose", "why", "thus", "hence", "due", "owing",
    "consequently", "accordingly", "so that", "in order", "aim", "goal"
]

HOW_KEYWORDS = [
    "method", "way", "process", "procedure", "technique", "approach",
    "manner", "means", "system", "strategy", "plan", "step", "steps",
    "percent", "percentage", "number", "amount", "rate", "degree",
    "level", "extent", "measure", "quantity", "size", "distance",
    "temperature", "speed", "weight", "height", "width", "depth"
]

WH_TEMPLATES = {
    "what": [
        "What is {answer} according to the passage?",
        "What does the passage say about {answer}?",
        "What is mentioned about {answer} in the passage?",
        "What role does {answer} play in the passage?",
        "What does {answer} refer to in the passage?",
    ],
    "who": [
        "Who is {answer} in the passage?",
        "Who does {answer} describe in the passage?",
        "Who is referred to as {answer} in the passage?",
    ],
    "where": [
        "Where does {answer} take place according to the passage?",
        "Where is {answer} located in the passage?",
        "Where is {answer} mentioned in the passage?",
    ],
    "when": [
        "When did {answer} happen according to the passage?",
        "When is {answer} mentioned in the passage?",
        "When does {answer} occur in the passage?",
    ],
    "why": [
        "Why is {answer} important according to the passage?",
        "Why does the passage mention {answer}?",
        "Why is {answer} significant in the passage?",
    ],
    "how": [
        "How is {answer} described in the passage?",
        "How does {answer} relate to the main topic?",
        "How is {answer} used in the passage?",
    ]
}


def clean_answer_for_template(answer):
    """
    Truncate answer to max 4 words and strip trailing punctuation.
    Prevents long phrases from being pasted verbatim into templates.
    """
    if not answer or not answer.strip():
        return "this"

    words = answer.strip().split()

    # If answer starts with a verb fragment, take only the first noun-like word
    first = words[0].lower().rstrip(".,;:")
    if first in VERB_FRAGMENTS:
        # Find first content word that is not a stopword or verb fragment
        for w in words[1:]:
            clean = w.lower().rstrip(".,;:")
            if clean not in STOPWORDS and clean not in VERB_FRAGMENTS and len(clean) > 2:
                return w.rstrip(".,;:")
        # If no good word found, just take first 2 words
        return " ".join(words[:2])

    # Normal case: take first 4 words max
    short = " ".join(words[:4])
    return short.rstrip(".,;:")


def is_verb_fragment_answer(answer):
    """
    Returns True if the answer text looks like a sentence fragment starting
    with a verb — these cannot be used in Who/Where/When templates.
    Examples: 'said that he had seen', 'told him to leave'
    """
    if not answer:
        return False
    first_word = answer.strip().split()[0].lower().rstrip(".,;:")
    return first_word in VERB_FRAGMENTS


def select_wh_word(sentence, answer):
    """
    Select the best Wh-word based on answer content and sentence keywords.
    Always returns 'what' for verb fragment answers to avoid nonsense questions.
    """
    answer_lower  = answer.lower()
    answer_words  = [w.strip(".,;:") for w in answer_lower.split()]
    sent_lower    = sentence.lower()

    # Rule 0: If answer starts with a verb fragment, always use "what"
    if is_verb_fragment_answer(answer):
        return "what"

    # Rule 0b: If answer is just punctuation or very short, use "what"
    if len(answer.strip()) < 3:
        return "what"

    # Rule 1: Check if answer itself contains person keywords
    if any(kw in answer_words for kw in PERSON_KEYWORDS):
        return "who"

    # Rule 2: Check if answer itself contains place keywords
    if any(kw in answer_words for kw in PLACE_KEYWORDS):
        return "where"

    # Rule 3: Check if answer itself contains time keywords
    if any(kw in answer_words for kw in TIME_KEYWORDS):
        return "when"

    # Rule 4: Check sentence for reason keywords
    if any(kw in sent_lower for kw in REASON_KEYWORDS):
        return "why"

    # Rule 5: Check if answer is a number or contains how/method keywords
    answer_stripped = answer.strip()
    if answer_stripped.replace(",", "").replace(".", "").isdigit():
        return "how"
    if any(kw in answer_words for kw in HOW_KEYWORDS):
        return "how"

    # Rule 6: Check sentence for contextual keywords
    if any(kw in sent_lower for kw in PERSON_KEYWORDS):
        # Only use "who" if the answer also sounds like a person reference
        if any(kw in answer_words for kw in ["he", "she", "his", "her", "him"]):
            return "who"

    if any(kw in sent_lower for kw in PLACE_KEYWORDS):
        return "where"

    if any(kw in sent_lower for kw in TIME_KEYWORDS):
        return "when"

    # Default: "what" is the safest and most common question type
    return "what"


def apply_wh_template(sentence, answer, wh_word="what"):
    """
    Apply Wh-word template to generate a question.
    Cleans answer before inserting into template.
    """
    wh_word = wh_word.lower()
    if wh_word not in WH_TEMPLATES:
        wh_word = "what"

    # Safety check: for who/where/when, re-validate
    if wh_word == "who" and is_verb_fragment_answer(answer):
        wh_word = "what"
    if wh_word == "where" and is_verb_fragment_answer(answer):
        wh_word = "what"
    if wh_word == "when" and is_verb_fragment_answer(answer):
        wh_word = "what"

    templates    = WH_TEMPLATES[wh_word]
    template     = random.choice(templates)
    answer_clean = clean_answer_for_template(answer)

    if not answer_clean or len(answer_clean.strip()) < 2:
        answer_clean = "this topic"

    question = template.format(answer=answer_clean)
    return question


def split_into_sentences(article):
    """Split article into clean sentences."""
    sentences = re.split(r'(?<=[.!?])\s+', article.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    return sentences


def get_content_words(text):
    """Extract meaningful content words."""
    words   = text.lower().split()
    content = [w.strip(".,;:!?\"'") for w in words
               if w.strip(".,;:!?\"'") not in STOPWORDS
               and len(w.strip(".,;:!?\"'")) > 3]
    return content


def score_sentence_overlap(sentence, answer):
    """Score how much a sentence overlaps with the answer."""
    sent_words   = set(get_content_words(sentence))
    answer_words = set(get_content_words(answer))
    if len(answer_words) == 0:
        return 0.0
    overlap = len(sent_words.intersection(answer_words))
    return overlap / len(answer_words)


def extract_candidate_sentences(article, answer, top_k=3):
    """Find sentences most relevant to the answer."""
    sentences = split_into_sentences(article)
    if len(sentences) == 0:
        return [article[:200]]

    scored = []
    for i, sent in enumerate(sentences):
        score          = score_sentence_overlap(sent, answer)
        position_bonus = 1.0 / (i + 1)
        length_score   = min(len(sent.split()) / 30.0, 1.0)
        final_score    = score + 0.1 * position_bonus + 0.05 * length_score
        scored.append((final_score, sent))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_sentences = [s for _, s in scored[:top_k]]
    return top_sentences


def generate_question_candidates(article, answer):
    """
    Generate multiple question candidates using Wh-word templates.
    Each candidate uses a different source sentence.
    """
    candidates = extract_candidate_sentences(article, answer, top_k=3)
    questions  = []

    for sent in candidates:
        wh       = select_wh_word(sent, answer)
        question = apply_wh_template(sent, answer, wh)
        questions.append({
            "question": question,
            "source":   sent[:100],
            "wh_word":  wh
        })

    # Deduplicate by wh_word — avoid 3 identical "what" questions
    seen_wh = set()
    unique  = []
    for q in questions:
        if q["wh_word"] not in seen_wh:
            unique.append(q)
            seen_wh.add(q["wh_word"])
        else:
            # Add with a different template by cycling
            unique.append(q)

    return unique if unique else questions


def build_ranker_features(questions):
    """Build numeric feature vectors for question ranking."""
    feature_rows = []
    for q in questions:
        question_text = q["question"]
        source_text   = q["source"]

        num_words       = len(question_text.split())
        has_passage_ref = 1 if "passage" in question_text.lower() else 0
        source_length   = len(source_text.split())
        ends_with_q     = 1 if question_text.strip().endswith("?") else 0
        wh_score = {
            "what":  1.0,
            "who":   0.9,
            "where": 0.85,
            "when":  0.85,
            "why":   0.75,
            "how":   0.7
        }.get(q["wh_word"], 0.5)

        # Penalise questions that are too short or too long
        length_penalty = 1.0
        if num_words < 6:
            length_penalty = 0.6
        elif num_words > 20:
            length_penalty = 0.8

        feature_rows.append([
            num_words,
            has_passage_ref,
            source_length,
            wh_score,
            ends_with_q,
            length_penalty
        ])

    return np.array(feature_rows)


def train_question_ranker(questions_list, labels, save_path):
    """Train LinearSVC ranker on question features."""
    features = build_ranker_features(questions_list)
    ranker   = LinearSVC(max_iter=1000, random_state=42)
    ranker.fit(features, labels)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(ranker, save_path)
    print("Question ranker saved to", save_path)
    return ranker


def rank_questions(questions, ranker):
    """Rank questions using trained ranker."""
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
    """
    Full pipeline: generate candidates and select the best one.
    Uses ranker if available, otherwise returns first candidate.
    Falls back to a safe default question if generation fails.
    """
    try:
        candidates = generate_question_candidates(article, answer)
    except Exception:
        candidates = []

    if len(candidates) == 0:
        answer_clean = clean_answer_for_template(answer)
        return {
            "question": f"What does the passage say about {answer_clean}?",
            "wh_word":  "what",
            "source":   ""
        }

    if ranker is not None:
        try:
            ranked = rank_questions(candidates, ranker)
            return ranked[0]
        except Exception:
            return candidates[0]

    return candidates[0]


def build_ranker_training_data(df, sample_size=500):
    """Build training data for the question ranker."""
    random.seed(42)
    np.random.seed(42)

    all_questions = []
    all_labels    = []

    sample = df.sample(min(sample_size, len(df)), random_state=42)

    label_map = {"0": "A", "1": "B", "2": "C", "3": "D"}

    for _, row in sample.iterrows():
        try:
            article    = str(row["article"])
            answer_key = str(row["answer"]).strip()
            answer_key = label_map.get(answer_key, answer_key)
            answer     = str(row[answer_key])

            candidates = generate_question_candidates(article, answer)

            for i, q in enumerate(candidates):
                all_questions.append(q)
                all_labels.append(1 if i == 0 else 0)
        except Exception:
            continue

    print("Ranker training data built:")
    print("  Total questions:", len(all_questions))
    print("  Positive labels:", sum(all_labels))
    return all_questions, all_labels


if __name__ == "__main__":
    # Quick sanity test
    article = (
        "The Amazon rainforest produces more than twenty percent of the world's oxygen. "
        "It covers over five million square kilometers across nine countries in South America. "
        "Scientists believe many species in the Amazon have not yet been discovered. "
        "Deforestation caused by agriculture and logging threatens this vital ecosystem. "
        "Conservation efforts aim to protect the remaining forest for future generations."
    )

    test_answers = [
        "More than twenty percent of the world's oxygen",
        "Scientists",
        "South America",
        "1987",
        "said that he had seen",
        "because of deforestation",
        "five million square kilometers",
    ]

    print("question_generator.py — sanity test")
    print("=" * 55)
    for ans in test_answers:
        wh = select_wh_word("", ans)
        q  = select_best_question(article, ans, ranker=None)
        print(f"Answer : {ans[:50]}")
        print(f"Wh-word: {wh}")
        print(f"Question: {q['question']}")
        print()
    print("All tests done.")
