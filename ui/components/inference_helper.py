import os
import sys
import joblib
import numpy as np
import time

MODEL_A_DIR   = os.path.join("models", "model_a", "traditional")
MODEL_B_DIR   = os.path.join("models", "model_b", "traditional")
DATA_RAW_DIR  = os.path.join("data", "raw")


def load_all_models(base_dir):
    models = {}
    errors = []

    paths = {
        "vectorizer":    os.path.join(base_dir, MODEL_A_DIR, "vectorizer.pkl"),
        "lr":            os.path.join(base_dir, MODEL_A_DIR, "logistic_regression.pkl"),
        "svm":           os.path.join(base_dir, MODEL_A_DIR, "svm.pkl"),
        "nb":            os.path.join(base_dir, MODEL_A_DIR, "naive_bayes.pkl"),
        "ensemble":      os.path.join(base_dir, MODEL_A_DIR, "ensemble_config.pkl"),
        "q_ranker":      os.path.join(base_dir, MODEL_A_DIR, "question_ranker.pkl"),
        "dist_ranker":   os.path.join(base_dir, MODEL_B_DIR, "distractor_ranker.pkl"),
        "hint_ranker":   os.path.join(base_dir, MODEL_B_DIR, "hint_ranker.pkl"),
    }

    for name, path in paths.items():
        if os.path.exists(path):
            try:
                models[name] = joblib.load(path)
            except Exception as e:
                errors.append(f"{name}: {str(e)}")
                models[name] = None
        else:
            errors.append(f"{name}: file not found at {path}")
            models[name] = None

    return models, errors


def verify_answer(article, question, option, models):
    if models.get("vectorizer") is None:
        return 0, 0.5, 0.0

    start = time.time()

    try:
        sys_path = os.path.join(os.path.dirname(__file__), "..", "..", "src")
        if sys_path not in sys.path:
            sys.path.insert(0, sys_path)

        from preprocessing import build_input_text
        combined = build_input_text(article, question, option)
    except Exception:
        combined = (article + " " + question + " " + option).lower()

    vectorizer = models["vectorizer"]
    X = vectorizer.transform([combined])

    lr  = models.get("lr")
    svm = models.get("svm")
    nb  = models.get("nb")

    probs = []
    if lr is not None:
        probs.append(lr.predict_proba(X)[0])
    if nb is not None:
        probs.append(nb.predict_proba(X)[0])
    if svm is not None:
        raw   = svm.decision_function(X)[0]
        p     = 1 / (1 + np.exp(-raw))
        probs.append([1 - p, p])

    if len(probs) == 0:
        return 0, 0.5, time.time() - start

    avg_prob  = np.mean(probs, axis=0)
    pred      = int(np.argmax(avg_prob))
    confidence = float(avg_prob[1])
    latency   = time.time() - start

    return pred, confidence, latency


def run_full_inference(article, models):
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
        sys_path = os.path.join(os.path.dirname(__file__), "..", "..", "src")
        if sys_path not in sys.path:
            sys.path.insert(0, sys_path)

        from question_generator import select_best_question
        from distractor_generator import generate_distractors
        from hint_generator import generate_graduated_hints

        import random
        random.seed(42)

        words   = article.split()
        mid     = len(words) // 2
        answer  = " ".join(words[mid:mid+5]) if len(words) > 10 else article[:50]

        q_ranker    = models.get("q_ranker")
        best_q      = select_best_question(article, answer, q_ranker)
        question    = best_q["question"]

        dist_ranker = models.get("dist_ranker")
        distractors = generate_distractors(article, answer, dist_ranker, n_distractors=3)

        hint_ranker = models.get("hint_ranker")
        hints       = generate_graduated_hints(article, question, hint_ranker)

        option_keys  = ["A", "B", "C", "D"]
        all_options  = [answer] + distractors[:3]
        random.shuffle(all_options)

        correct_key = "A"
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


def load_random_race_sample(base_dir):
    import pandas as pd
    import random
    random.seed()

    train_path = os.path.join(base_dir, DATA_RAW_DIR, "train.csv")
    if not os.path.exists(train_path):
        return None, None

    df  = pd.read_csv(train_path)
    row = df.sample(1).iloc[0]

    label_map = {"0":"A","1":"B","2":"C","3":"D"}
    answer    = str(row["answer"])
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

def get_default_article():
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