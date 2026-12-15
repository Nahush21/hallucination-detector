"""Metrics for binary support classification. Scores are P(supported) in [0, 1];
the unsupported class (label 0) is the positive class for F1."""
import re

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score


def predict(scores, threshold):
    return (np.asarray(scores) >= threshold).astype(int)


def best_threshold(labels, scores):
    """Threshold that maximises balanced accuracy. Tune on dev only."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    candidates = np.unique(np.concatenate([scores, [0.0, 1.0 + 1e-9]]))
    accs = [balanced_accuracy_score(labels, predict(scores, t)) for t in candidates]
    return float(candidates[int(np.argmax(accs))])


def expected_calibration_error(labels, scores, n_bins=10):
    """ECE of P(supported) against the observed supported frequency, equal-width bins."""
    labels, scores = np.asarray(labels, dtype=float), np.asarray(scores, dtype=float)
    bins = np.minimum((scores * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(scores[mask].mean() - labels[mask].mean())
    return float(ece)


def compute_metrics(labels, scores, threshold):
    labels, scores = np.asarray(labels), np.asarray(scores)
    preds = predict(scores, threshold)
    both_classes = len(np.unique(labels)) == 2
    return {
        "n": int(len(labels)),
        "frac_supported": float(labels.mean()),
        "threshold": float(threshold),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        # Some published baselines use a fixed 0.5 cut-off instead of a dev-tuned one.
        "balanced_accuracy_at_0.5": float(balanced_accuracy_score(labels, predict(scores, 0.5))),
        "f1_unsupported": float(f1_score(labels, preds, pos_label=0, zero_division=0)),
        "auroc": float(roc_auc_score(labels, scores)) if both_classes else float("nan"),
        "ece": expected_calibration_error(labels, scores),
    }


def normalize_answer(text):
    """SQuAD-style: lowercase, no punctuation (so "1,832" matches "1832"), no articles."""
    return " ".join(w for w in re.sub(r"[^\w\s]", "", text.lower()).split() if w not in ("a", "an", "the"))


def gold_recall(answer, gold):
    """Answer completeness: the fraction of the gold answer's words found anywhere in the
    answer, after normalisation; 1.0 = the whole gold answer is there. NaN without a gold answer."""
    gold_words = normalize_answer(gold).split()
    if not gold_words:
        return float("nan")
    words = set(normalize_answer(answer).split())
    return sum(w in words for w in gold_words) / len(gold_words)
