import os
import joblib
import time


def load_model(model_path):
    if not os.path.exists(model_path):
        print("ERROR: Model file not found at", model_path)
        return None
    return joblib.load(model_path)


def verify_answer(article, question, option, vectorizer, model):
    combined = article + " " + question + " " + option
    X = vectorizer.transform([combined])
    start = time.time()
    pred = model.predict(X)[0]
    latency = time.time() - start
    return int(pred), latency


def generate_question(article, vectorizer, model):
    sentences = article.split(".")
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    if len(sentences) == 0:
        return "What is the main topic of this passage?"
    return "What is discussed in: " + sentences[0][:80] + "?"


if __name__ == "__main__":
    print("inference.py loaded successfully.")