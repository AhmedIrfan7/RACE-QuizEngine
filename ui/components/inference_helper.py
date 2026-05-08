import os
import sys
import joblib
import numpy as np
import time
import re

MODEL_A_DIR  = os.path.join("models", "model_a", "traditional")
MODEL_B_DIR  = os.path.join("models", "model_b", "traditional")
DATA_RAW_DIR = os.path.join("data", "raw")

# ── stopwords for answer extraction ──────────────────────────────────────────
_STOPWORDS = {
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "by","from","is","was","are","were","be","been","being","have","has",
    "had","do","does","did","will","would","could","should","may","might",
    "shall","can","not","no","nor","so","yet","this","that","these","those",
    "it","its","as","if","then","than","when","where","who","which","what",
    "how","why","he","she","they","we","you","i","me","him","her","us","them",
    "my","your","his","their","our","also","just","up","very","more","most",
    "some","such","each","all","both","about","after","before","between",
    "through","during","into","over","under","again","further","once","here",
    "there","any","few","other","own","same","than","too","while","although"
}


# ── Model loading ─────────────────────────────────────────────────────────────

def load_all_models(base_dir):
    """Load all trained model pkl files from disk."""
    models = {}
    errors = []

    paths = {
        "vectorizer":  os.path.join(base_dir, MODEL_A_DIR, "vectorizer.pkl"),
        "lr":          os.path.join(base_dir, MODEL_A_DIR, "logistic_regression.pkl"),
        "svm":         os.path.join(base_dir, MODEL_A_DIR, "svm.pkl"),
        "nb":          os.path.join(base_dir, MODEL_A_DIR, "naive_bayes.pkl"),
        "ensemble":    os.path.join(base_dir, MODEL_A_DIR, "ensemble_config.pkl"),
        "q_ranker":    os.path.join(base_dir, MODEL_A_DIR, "question_ranker.pkl"),
        "dist_ranker": os.path.join(base_dir, MODEL_B_DIR, "distractor_ranker.pkl"),
        "hint_ranker": os.path.join(base_dir, MODEL_B_DIR, "hint_ranker.pkl"),
    }

    for name, path in paths.items():
        if os.path.exists(path):
            try:
                models[name] = joblib.load(path)
            except Exception as e:
                errors.append(f"{name}: {str(e)}")
                models[name] = None
        else:
            errors.append(f"{name}: not found at {path}")
            models[name] = None

    return models, errors


# ── Answer extraction ─────────────────────────────────────────────────────────

def _get_content_words(text):
    words = re.sub(r'[^a-zA-Z\s]', '', text.lower()).split()
    return [w for w in words if w not in _STOPWORDS and len(w) > 3]


def _score_sentence(sentence, position, total):
    """Score a sentence by content density and position."""
    words         = sentence.split()
    content       = _get_content_words(sentence)
    if len(words) == 0:
        return 0.0
    density       = len(content) / len(words)
    pos_bonus     = 1.0 if position == 0 else (0.8 if position == 1 else 0.5)
    length_score  = min(len(words) / 25.0, 1.0)
    return density * pos_bonus + 0.1 * length_score


def _extract_key_phrase(sentence):
    """
    Extract a clean 3–6 word key phrase from a sentence.
    Skips leading stopwords and verb fragments.
    """
    VERB_STARTS = {
        "said","told","asked","thought","felt","wanted","needed","tried",
        "went","came","had","was","were","have","been","is","are","make",
        "made","take","took","give","gave","see","saw","know","knew","get",
        "got","put","let","help","keep","kept","show","find","found","become",
        "became","leave","left","turn","brought","begin","began","start","stop",
        "feel","look","seem","appear","mean","love","like","need","would","could",
        "should","might","must","shall","will"
    }

    # Split into chunks on punctuation boundaries
    chunks = re.split(r'[,;:]', sentence)

    for chunk in chunks:
        words = chunk.strip().split()
        # Skip chunks shorter than 3 words
        if len(words) < 3:
            continue

        # Find first non-stopword, non-verb word
        start = 0
        for i, w in enumerate(words):
            clean = w.lower().rstrip('.,;:!?"\'')
            if clean not in _STOPWORDS and clean not in VERB_STARTS:
                start = i
                break

        phrase_words = words[start:start + 5]
        # Strip trailing stopwords from phrase
        while phrase_words and phrase_words[-1].lower().rstrip('.,;:') in _STOPWORDS:
            phrase_words = phrase_words[:-1]

        phrase = " ".join(phrase_words).rstrip('.,;:!?"\'')
        if len(phrase.split()) >= 2 and len(phrase) > 5:
            return phrase

    # Fallback: take words 1–4 (skip first word which is often article/pronoun)
    words = sentence.split()
    fallback = " ".join(words[1:5]) if len(words) >= 4 else " ".join(words[:4])
    return fallback.rstrip('.,;:!?"\'')


def extract_answer_from_article(article):
    """
    Extract the best answer phrase from an article.
    Much better than taking words from the middle of the text.
    Returns a clean 2-5 word phrase.
    """
    sentences = re.split(r'(?<=[.!?])\s+', article.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

    if not sentences:
        words = article.split()
        return " ".join(words[:5]) if len(words) >= 5 else article

    # Score each sentence
    scored = []
    for i, sent in enumerate(sentences):
        score = _score_sentence(sent, i, len(sentences))
        scored.append((score, sent))

    # Sort by score, take top sentence
    scored.sort(key=lambda x: x[0], reverse=True)
    best_sentence = scored[0][1]

    # Extract key phrase from best sentence
    phrase = _extract_key_phrase(best_sentence)
    return phrase


# ── Answer verification ───────────────────────────────────────────────────────

def verify_answer(article, question, option, models):
    """
    Verify whether `option` is the correct answer to `question` given `article`.
    Returns (prediction, confidence, latency).
    """
    if models.get("vectorizer") is None:
        return 0, 0.5, 0.0

    start = time.time()

    try:
        _add_src_to_path()
        from preprocessing import build_input_text
        combined = build_input_text(article, question, option)
    except Exception:
        combined = (article + " " + question + " " + option).lower()

    vectorizer = models["vectorizer"]
    X          = vectorizer.transform([combined])

    lr  = models.get("lr")
    svm = models.get("svm")
    nb  = models.get("nb")

    probs = []
    if lr is not None:
        try:
            probs.append(lr.predict_proba(X)[0])
        except Exception:
            pass
    if nb is not None:
        try:
            probs.append(nb.predict_proba(X)[0])
        except Exception:
            pass
    if svm is not None:
        try:
            raw = svm.decision_function(X)[0]
            p   = 1 / (1 + np.exp(-raw))
            probs.append([1 - p, p])
        except Exception:
            pass

    if len(probs) == 0:
        return 0, 0.5, time.time() - start

    avg_prob   = np.mean(probs, axis=0)
    pred       = int(np.argmax(avg_prob))
    confidence = float(avg_prob[1])
    latency    = time.time() - start

    return pred, confidence, latency


# ── Full inference pipeline ───────────────────────────────────────────────────

def run_full_inference(article, models):
    """
    Run the complete pipeline:
      1. Extract answer from article
      2. Generate question using Wh-word templates + ML ranker
      3. Generate 3 distractors
      4. Generate 3 graduated hints
      5. Shuffle all 4 options (answer + 3 distractors)
    Returns a results dict.
    """
    start = time.time()

    results = {
        "question":    "",
        "options":     {"A": "", "B": "", "C": "", "D": ""},
        "correct_key": "A",
        "hints":       ["", "", ""],
        "latency":     0.0,
        "error":       None
    }

    try:
        _add_src_to_path()

        from question_generator   import select_best_question
        from distractor_generator import generate_distractors
        from hint_generator       import generate_graduated_hints

        import random
        random.seed()   # fresh seed so each call gives different result

        # ── Step 1: Extract a meaningful answer phrase ────────────────────
        answer = extract_answer_from_article(article)

        # ── Step 2: Generate question ─────────────────────────────────────
        q_ranker = models.get("q_ranker")
        best_q   = select_best_question(article, answer, q_ranker)
        question = best_q["question"]

        # ── Step 3: Generate distractors ──────────────────────────────────
        dist_ranker = models.get("dist_ranker")
        distractors = generate_distractors(
            article, answer, dist_ranker, n_distractors=3
        )

        # Fallback if distractor generation returns less than 3
        fallbacks = ["None of the above", "Cannot be determined", "Not in passage"]
        while len(distractors) < 3:
            fb = fallbacks[len(distractors) % len(fallbacks)]
            distractors.append(fb)

        # ── Step 4: Generate graduated hints ─────────────────────────────
        hint_ranker = models.get("hint_ranker")
        try:
            hints = generate_graduated_hints(article, question, hint_ranker)
        except TypeError:
            # Some versions only take 2 args
            hints = generate_graduated_hints(article, question)

        # Fallback hints if generation fails
        if not hints or len(hints) < 3:
            hints = [
                "Hint 1: Think about the main topic of the passage.",
                "Hint 2: Look for a sentence that directly answers the question.",
                "Hint 3: The answer is stated explicitly somewhere in the passage."
            ]

        # ── Step 5: Shuffle options ───────────────────────────────────────
        option_keys = ["A", "B", "C", "D"]
        all_options = [answer] + distractors[:3]
        random.shuffle(all_options)

        correct_key  = "A"
        options_dict = {}
        for j, key in enumerate(option_keys):
            options_dict[key] = all_options[j]
            if all_options[j] == answer:
                correct_key = key

        results["question"]    = question
        results["options"]     = options_dict
        results["correct_key"] = correct_key
        results["hints"]       = hints
        results["latency"]     = time.time() - start

    except Exception as e:
        results["error"]   = str(e)
        results["latency"] = time.time() - start

    return results


# ── Data loading ──────────────────────────────────────────────────────────────

def load_random_race_sample(base_dir):
    """Load a random row from train.csv and return as a sample dict."""
    import pandas as pd
    import random
    random.seed()   # fresh seed each call

    # Try multiple paths
    candidates = [
        os.path.join(base_dir, DATA_RAW_DIR, "train.csv"),
        "/content/race_rc_project/data/raw/train.csv",
        "/content/drive/MyDrive/race_rc_project/data/raw/train.csv",
    ]

    train_path = None
    for p in candidates:
        if os.path.exists(p):
            train_path = p
            break

    if train_path is None:
        return None, "train.csv not found"

    try:
        df  = pd.read_csv(train_path)
        row = df.sample(1).iloc[0]

        label_map = {"0": "A", "1": "B", "2": "C", "3": "D"}
        answer    = str(row["answer"]).strip()
        answer    = label_map.get(answer, answer)

        sample = {
            "article":  str(row["article"]),
            "question": str(row["question"]),
            "A": str(row["A"]),
            "B": str(row["B"]),
            "C": str(row["C"]),
            "D": str(row["D"]),
            "answer":   answer
        }
        return sample, None
    except Exception as e:
        return None, str(e)


def get_default_article():
    """
    Return a hard-coded example article with question and options.
    Used as the cold-start default so Screen 2 and 3 always have content.
    """
    return {
        "article": (
            "The Amazon rainforest, often referred to as the lungs of the Earth, "
            "produces more than twenty percent of the world's oxygen. It covers over "
            "five and a half million square kilometers across nine countries in South "
            "America, with the majority located in Brazil. The forest is home to an "
            "estimated ten percent of all species on Earth, including more than forty "
            "thousand plant species, thirteen hundred bird species, and three thousand "
            "types of fish. Scientists believe that many species in the Amazon have "
            "not yet been discovered or catalogued by researchers. The rainforest also "
            "plays a critical role in regulating the global climate by absorbing large "
            "amounts of carbon dioxide from the atmosphere. However, deforestation "
            "caused by agriculture, logging, and urban expansion threatens this vital "
            "ecosystem. Studies show that approximately seventeen percent of the Amazon "
            "has been destroyed over the last fifty years. Conservation efforts by "
            "governments and international organizations aim to slow this destruction "
            "and protect the remaining forest for future generations."
        ),
        "question": "What percentage of the world's oxygen does the Amazon produce?",
        "A": "More than twenty percent",
        "B": "Less than five percent",
        "C": "Exactly fifty percent",
        "D": "Around ten percent",
        "answer": "A"
    }


# ── Private helpers ───────────────────────────────────────────────────────────

def _add_src_to_path():
    """Add src/ to sys.path so preprocessing etc. can be imported."""
    here = os.path.dirname(os.path.abspath(__file__))
    src  = os.path.normpath(os.path.join(here, "..", "..", "src"))
    if src not in sys.path:
        sys.path.insert(0, src)
    # Also try common Colab path
    colab_src = "/content/race_rc_project/src"
    if os.path.exists(colab_src) and colab_src not in sys.path:
        sys.path.insert(0, colab_src)


if __name__ == "__main__":
    print("inference_helper.py loaded successfully.")
    d = get_default_article()
    print("Default question:", d["question"])
    print("Default answer:  ", d["answer"])
