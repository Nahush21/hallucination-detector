"""Temperature scaling and threshold selection, fitted on dev scores only."""
import numpy as np
from sklearn.metrics import precision_score

from .eval.metrics import best_threshold

_EPS = 1e-6


def apply_temperature(probs, temperature):
    p = np.clip(np.asarray(probs, dtype=float), _EPS, 1 - _EPS)
    return 1 / (1 + np.exp(-np.log(p / (1 - p)) / temperature))


def fit_temperature(labels, probs):
    """Temperature that minimises log-loss. Doesn't change the ranking, so AUROC is unchanged."""
    labels = np.asarray(labels, dtype=float)

    def log_loss(t):
        q = np.clip(apply_temperature(probs, t), _EPS, 1 - _EPS)
        return -np.mean(labels * np.log(q) + (1 - labels) * np.log(1 - q))

    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 400))
    return float(grid[int(np.argmin([log_loss(t) for t in grid]))])


def threshold_for_precision(labels, probs, target=0.9):
    """Highest threshold (most sentences flagged) whose flags are still right at least
    `target` of the time. Falls back to the best balanced-accuracy threshold."""
    labels, probs = np.asarray(labels), np.asarray(probs)
    for t in sorted(np.unique(probs), reverse=True):
        flagged = probs < t
        if flagged.sum() >= 20 and precision_score(labels == 0, flagged, zero_division=0) >= target:
            return float(t)
    return best_threshold(labels, probs)
