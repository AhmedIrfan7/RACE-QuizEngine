import sys
import os
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


SAMPLE_ARTICLE = (
    "The Amazon rainforest produces more than twenty percent of the world's oxygen. "
    "It covers over five million square kilometers across nine countries in South America. "
    "Scientists believe many species in the Amazon have not yet been discovered. "
    "Deforestation caused by agriculture and logging threatens this vital ecosystem. "
    "Conservation efforts aim to protect the remaining forest for future generations."
)

SAMPLE_QUESTION = "What does the Amazon rainforest produce?"
SAMPLE_ANSWER   = "More than twenty percent of the world's oxygen"
SAMPLE_OPTIONS  = {
    "A": "More than twenty percent of the world's oxygen",
    "B": "Less than five percent of global carbon",
    "C": "All of the world's fresh water",
    "D": "Most of the world's timber"
}


def test_clean_text():
    from preprocessing import clean_text
    assert clean_text("Hello, World! 123") == "hello world"
    assert clean_text("") == ""
    assert clean_text("UPPER CASE") == "upper case"
    assert "," not in clean_text("comma, test")
    assert "1" not in clean_text("digit1test")
    print("PASS — test_clean_text")


def test_remove_stopwords():
    from preprocessing import remove_stopwords
    result = remove_stopwords("the cat sat on the mat")
    tokens = result.split()
    assert "the" not in tokens
    assert "on" not in tokens
    assert "cat" in tokens
    assert "mat" in tokens
    print("PASS — test_remove_stopwords")


def test_preprocess_text():
    from preprocessing import preprocess_text
    result = preprocess_text("The Quick Brown Fox, 123!")
    assert result == result.lower()
    assert "," not in result
    assert "123" not in result
    print("PASS — test_preprocess_text")


def test_build_input_text():
    from preprocessing import build_input_text
    result = build_input_text("article text", "question text", "option text")
    assert isinstance(result, str)
    assert len(result) > 0
    print("PASS — test_build_input_text")


def test_build_binary_dataset():
    from preprocessing import build_binary_dataset
    import pandas as pd

    data = pd.DataFrame([{
        "article":  SAMPLE_ARTICLE,
        "question": SAMPLE_QUESTION,
        "A": SAMPLE_OPTIONS["A"],
        "B": SAMPLE_OPTIONS["B"],
        "C": SAMPLE_OPTIONS["C"],
        "D": SAMPLE_OPTIONS["D"],
        "answer": "A"
    }])

    result = build_binary_dataset(data)
    assert len(result) == 4
    assert result["label"].sum() == 1
    assert set(result["label"].unique()) == {0, 1}
    print("PASS — test_build_binary_dataset")


def test_sentence_splitting():
    from hint_generator import split_sentences
    sentences = split_sentences(SAMPLE_ARTICLE)
    assert len(sentences) >= 3
    assert all(isinstance(s, str) for s in sentences)
    assert all(len(s) > 10 for s in sentences)
    print("PASS — test_sentence_splitting")


def test_keyword_overlap():
    from hint_generator import compute_keyword_overlap
    score_high = compute_keyword_overlap(
        "The Amazon rainforest produces oxygen",
        "What does the Amazon produce"
    )
    score_low = compute_keyword_overlap(
        "The weather is nice today",
        "What does the Amazon produce"
    )
    assert score_high > score_low
    assert 0.0 <= score_high <= 1.0
    assert 0.0 <= score_low  <= 1.0
    print("PASS — test_keyword_overlap")


def test_hint_generation():
    from hint_generator import generate_graduated_hints
    hints = generate_graduated_hints(SAMPLE_ARTICLE, SAMPLE_QUESTION)
    assert len(hints) == 3
    assert all(isinstance(h, str) for h in hints)
    assert all(len(h) > 10 for h in hints)
    print("PASS — test_hint_generation")


def test_reveal_gate():
    from hint_generator import check_reveal_answer_allowed
    assert check_reveal_answer_allowed([]) == False
    assert check_reveal_answer_allowed(["Hint 1"]) == False
    assert check_reveal_answer_allowed(["Hint 1","Hint 2"]) == False
    assert check_reveal_answer_allowed(["Hint 1","Hint 2","Hint 3"]) == True
    print("PASS — test_reveal_gate")


def test_candidate_extraction():
    from distractor_generator import extract_candidate_phrases
    candidates = extract_candidate_phrases(SAMPLE_ARTICLE, SAMPLE_ANSWER)
    assert len(candidates) > 0
    assert all("phrase" in c for c in candidates)
    assert all("frequency" in c for c in candidates)
    correct_clean = SAMPLE_ANSWER.lower()
    for c in candidates[:3]:
        assert c["phrase"] != correct_clean
    print("PASS — test_candidate_extraction")


def test_distractor_uniqueness():
    from distractor_generator import extract_candidate_phrases, build_distractor_features

    candidates = extract_candidate_phrases(SAMPLE_ARTICLE, SAMPLE_ANSWER, max_candidates=10)
    assert len(candidates) > 0

    features = build_distractor_features(candidates, SAMPLE_ANSWER, SAMPLE_ARTICLE)
    assert features.shape[0] == len(candidates)
    assert features.shape[1] == 5
    print("PASS — test_distractor_uniqueness")


def test_question_generation():
    from question_generator import generate_question_candidates, select_best_question

    candidates = generate_question_candidates(SAMPLE_ARTICLE, SAMPLE_ANSWER)
    assert len(candidates) > 0
    assert all("question" in c for c in candidates)
    assert all("wh_word" in c for c in candidates)

    best = select_best_question(SAMPLE_ARTICLE, SAMPLE_ANSWER, ranker=None)
    assert isinstance(best["question"], str)
    assert len(best["question"]) > 5
    assert "?" in best["question"]
    print("PASS — test_question_generation")


def test_purity_score():
    from unsupervised_models import compute_purity
    y_true = [0, 0, 1, 1, 0, 0, 1, 1]
    y_pred = [0, 0, 0, 0, 1, 1, 1, 1]
    purity = compute_purity(y_true, y_pred)
    assert 0.0 <= purity <= 1.0
    assert purity == 1.0
    print("PASS — test_purity_score")


def test_ensemble_soft_vote():
    from unittest.mock import MagicMock
    import numpy as np
    from ensemble import soft_vote

    lr_mock = MagicMock()
    nb_mock = MagicMock()
    svm_mock = MagicMock()

    lr_mock.predict_proba.return_value  = np.array([[0.3, 0.7]])
    nb_mock.predict_proba.return_value  = np.array([[0.4, 0.6]])
    svm_mock.decision_function.return_value = np.array([0.5])

    from scipy.sparse import csr_matrix
    X_dummy = csr_matrix(np.zeros((1, 10)))

    preds, proba = soft_vote(lr_mock, svm_mock, nb_mock, X_dummy)
    assert len(preds) == 1
    assert proba.shape == (1, 2)
    assert preds[0] in [0, 1]
    print("PASS — test_ensemble_soft_vote")


def test_evaluate_metrics():
    from evaluate import compute_model_a_metrics, compute_purity

    y_true = [0, 1, 0, 1, 1, 0, 1, 0]
    y_pred = [0, 1, 0, 1, 0, 0, 1, 1]

    metrics = compute_model_a_metrics(y_true, y_pred)
    assert "accuracy"  in metrics
    assert "macro_f1"  in metrics
    assert "precision" in metrics
    assert "recall"    in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    print("PASS — test_evaluate_metrics")


def test_latency_end_to_end():
    from question_generator  import select_best_question
    from distractor_generator import generate_distractors
    from hint_generator       import generate_graduated_hints

    start = time.time()

    best        = select_best_question(SAMPLE_ARTICLE, SAMPLE_ANSWER, ranker=None)
    distractors = generate_distractors(SAMPLE_ARTICLE, SAMPLE_ANSWER, ranker=None)
    hints       = generate_graduated_hints(SAMPLE_ARTICLE, SAMPLE_QUESTION)

    elapsed = time.time() - start

    assert best is not None
    assert len(distractors) == 3
    assert len(hints) == 3
    assert elapsed < 10.0, f"Inference took {elapsed:.2f}s — exceeds 10s limit!"

    print(f"PASS — test_latency_end_to_end ({elapsed:.3f}s < 10s)")
    return elapsed


def test_distractor_not_equal_to_answer():
    from distractor_generator import generate_distractors

    distractors = generate_distractors(
        SAMPLE_ARTICLE, SAMPLE_ANSWER, ranker=None, n_distractors=3
    )

    assert len(distractors) == 3

    answer_lower = SAMPLE_ANSWER.lower()
    for d in distractors:
        assert d.lower() != answer_lower, f"Distractor equals answer: {d}"

    assert len(set(distractors)) == 3, f"Distractors not unique: {distractors}"
    print("PASS — test_distractor_not_equal_to_answer")


def run_all_tests():
    print("=" * 55)
    print("RUNNING COMPLETE TEST SUITE")
    print("=" * 55)
    print("")

    tests = [
        test_clean_text,
        test_remove_stopwords,
        test_preprocess_text,
        test_build_input_text,
        test_build_binary_dataset,
        test_sentence_splitting,
        test_keyword_overlap,
        test_hint_generation,
        test_reveal_gate,
        test_candidate_extraction,
        test_distractor_uniqueness,
        test_question_generation,
        test_purity_score,
        test_ensemble_soft_vote,
        test_evaluate_metrics,
        test_distractor_not_equal_to_answer,
        test_latency_end_to_end,
    ]

    passed  = 0
    failed  = 0
    results = []

    for test_fn in tests:
        try:
            test_fn()
            passed += 1
            results.append(("PASS", test_fn.__name__))
        except Exception as e:
            failed += 1
            results.append(("FAIL", test_fn.__name__, str(e)))
            print(f"FAIL — {test_fn.__name__}: {str(e)}")

    print("")
    print("=" * 55)
    print(f"RESULTS: {passed} passed, {failed} failed out of {len(tests)} tests")
    print("=" * 55)

    if failed == 0:
        print("ALL TESTS PASSED.")
    else:
        print(f"WARNING: {failed} test(s) failed. Check output above.")

    return passed, failed


if __name__ == "__main__":
    run_all_tests()