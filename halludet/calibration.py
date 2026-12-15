"""Temperature scaling and threshold selection, fitted on dev scores only."""
from pathlib import Path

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


def reliability_curve(labels, probs, n_bins=10):
    """Per non-empty equal-width bin of P(supported): (mean predicted, observed supported
    rate, count). Same bins as metrics.expected_calibration_error, so the plot and the ECE agree."""
    labels, probs = np.asarray(labels, dtype=float), np.asarray(probs, dtype=float)
    bins = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    return [(float(probs[bins == b].mean()), float(labels[bins == b].mean()), int((bins == b).sum()))
            for b in range(n_bins) if (bins == b).any()]


def plot_reliability(curves, path, title=""):
    """curves: {legend name: (labels, probs)}. Points on the diagonal are perfectly
    calibrated; marker area grows with the number of examples in the bin."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .eval.metrics import expected_calibration_error

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="0.6", linestyle="--", linewidth=1, label="perfect calibration")
    for name, (labels, probs) in curves.items():
        points = reliability_curve(labels, probs)
        n = sum(c for _, _, c in points)
        ax.plot([p for p, _, _ in points], [o for _, o, _ in points], marker="o", linewidth=1.5,
                label=f"{name} (ECE {expected_calibration_error(labels, probs):.3f})")
        ax.scatter([p for p, _, _ in points], [o for _, o, _ in points],
                   s=[600 * c / n for _, _, c in points], alpha=0.25)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="predicted P(supported)", ylabel="observed share supported", title=title)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
