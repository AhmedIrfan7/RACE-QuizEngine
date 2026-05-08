import os
import numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer


def compute_bleu(reference, hypothesis):
    ref_tokens  = reference.lower().split()
    hyp_tokens  = hypothesis.lower().split()
    smoother    = SmoothingFunction().method1
    score = sentence_bleu([ref_tokens], hyp_tokens, smoothing_function=smoother)
    return round(score, 4)


def compute_rouge(reference, hypothesis):
    scorer  = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores  = scorer.score(reference, hypothesis)
    return {
        "rouge1": round(scores["rouge1"].fmeasure, 4),
        "rouge2": round(scores["rouge2"].fmeasure, 4),
        "rougeL": round(scores["rougeL"].fmeasure, 4)
    }


def compute_meteor(reference, hypothesis):
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()
    score = meteor_score([ref_tokens], hyp_tokens)
    return round(score, 4)


def evaluate_generation(references, hypotheses, label=""):
    bleu_scores   = []
    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []
    meteor_scores = []

    for ref, hyp in zip(references, hypotheses):
        if not ref or not hyp:
            continue
        bleu_scores.append(compute_bleu(ref, hyp))
        rouge = compute_rouge(ref, hyp)
        rouge1_scores.append(rouge["rouge1"])
        rouge2_scores.append(rouge["rouge2"])
        rougeL_scores.append(rouge["rougeL"])
        meteor_scores.append(compute_meteor(ref, hyp))

    results = {
        "label":   label,
        "bleu":    round(np.mean(bleu_scores),   4) if bleu_scores   else 0.0,
        "rouge1":  round(np.mean(rouge1_scores), 4) if rouge1_scores else 0.0,
        "rouge2":  round(np.mean(rouge2_scores), 4) if rouge2_scores else 0.0,
        "rougeL":  round(np.mean(rougeL_scores), 4) if rougeL_scores else 0.0,
        "meteor":  round(np.mean(meteor_scores), 4) if meteor_scores else 0.0,
        "samples": len(bleu_scores)
    }

    print("")
    print("=" * 50)
    print(f"NLG EVALUATION — {label}")
    print("=" * 50)
    print(f"  Samples evaluated : {results['samples']}")
    print(f"  BLEU Score        : {results['bleu']:.4f}")
    print(f"  ROUGE-1           : {results['rouge1']:.4f}")
    print(f"  ROUGE-2           : {results['rouge2']:.4f}")
    print(f"  ROUGE-L           : {results['rougeL']:.4f}")
    print(f"  METEOR Score      : {results['meteor']:.4f}")
    print("=" * 50)

    return results


if __name__ == "__main__":
    print("nlg_evaluation.py loaded successfully.")