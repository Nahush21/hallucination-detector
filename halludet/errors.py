"""Week-5 error analysis: tag each claim by type and break errors down by tag, to find
where a detector is weakest."""
import re
from collections import defaultdict

import numpy as np
from sklearn.metrics import balanced_accuracy_score

_MONTHS = r"january|february|march|april|may|june|july|august|september|october|november|december"
TAGGERS = {
    "number": lambda c, d: bool(re.search(r"\d", c)),
    "date": lambda c, d: bool(re.search(rf"\b(?:1[89]|20)\d\d\b|\b(?:{_MONTHS})\b", c, re.I)),
    "negation": lambda c, d: bool(re.search(r"\b(?:not|no|never|none|cannot)\b|n't\b", c, re.I)),
    "entity": lambda c, d: bool(re.search(r"(?<!^)(?<![.!?]\s)\b[A-Z][a-z]+", c.strip())),
    "long_document": lambda c, d: len(d.split()) > 1000,
    "long_claim": lambda c, d: len(c.split()) > 30,
}


def tag_claim(claim, document=""):
    return [tag for tag, test in TAGGERS.items() if test(claim, document)]


def error_breakdown(examples, scores, threshold):
    """Per tag: count, share of unsupported claims, balanced accuracy, and how many
    unsupported claims were missed."""
    groups = defaultdict(list)
    for ex, s in zip(examples, scores):
        for tag in ["all"] + tag_claim(ex.claim, ex.document):
            groups[tag].append((ex.label, s))
    rows = {}
    for tag, items in groups.items():
        labels = np.array([l for l, _ in items])
        preds = (np.array([s for _, s in items]) >= threshold).astype(int)
        unsupported = labels == 0
        rows[tag] = {
            "n": len(items),
            "frac_unsupported": float(unsupported.mean()),
            "balanced_accuracy": float(balanced_accuracy_score(labels, preds)) if len(set(labels)) == 2 else float("nan"),
            "missed_unsupported": float((preds[unsupported] == 1).mean()) if unsupported.any() else float("nan"),
        }
    return rows


def format_breakdown(rows):
    lines = [f"{'tag':<15}{'n':>7}{'%unsup':>9}{'BAcc':>8}{'missed':>9}"]
    for tag, r in sorted(rows.items(), key=lambda kv: -kv[1]["n"]):
        lines.append(f"{tag:<15}{r['n']:>7}{100 * r['frac_unsupported']:>8.0f}%"
                     f"{r['balanced_accuracy']:>8.3f}{100 * r['missed_unsupported']:>8.0f}%")
    return "\n".join(lines)
