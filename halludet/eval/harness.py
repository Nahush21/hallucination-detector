"""Run a scorer on dev + test, tune thresholds on dev, report test metrics.

Thresholds are tuned per source dataset on dev and applied unchanged to test,
following the LLM-AggreFact protocol. Each run is saved as JSON with the git
commit, scorer name and seed so results stay reproducible.
"""
import hashlib
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .metrics import best_threshold, compute_metrics


def _by_source(examples, scores):
    groups = defaultdict(lambda: ([], []))
    for ex, s in zip(examples, scores):
        groups[ex.source][0].append(ex.label)
        groups[ex.source][1].append(s)
    return groups


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def score_examples(scorer, examples, batch_size=None):
    batch_size = batch_size or getattr(scorer, "batch_size", 32)
    scores, start = [], time.perf_counter()
    for i in range(0, len(examples), batch_size):
        batch = examples[i:i + batch_size]
        scores.append(scorer.score([ex.document for ex in batch], [ex.claim for ex in batch]))
    scores = np.clip(np.concatenate(scores) if scores else np.array([]), 0.0, 1.0)
    seconds_per_claim = (time.perf_counter() - start) / max(len(examples), 1)
    return scores, seconds_per_claim


def fingerprint(examples):
    """Changes whenever any document, claim or label changes, so a rebuilt dataset of
    the same size never reuses stale scores."""
    h = hashlib.sha256()
    for e in examples:
        h.update(f"{e.document}\x00{e.claim}\x00{e.label}\x01".encode())
    return h.hexdigest()


def cached_scores(scorer, examples, path):
    """Scores are expensive on large sets; keep them so metrics can be recomputed for free."""
    path = Path(path)
    key = fingerprint(examples)
    if path.exists():
        cached = np.load(path)
        if "fingerprint" in cached and str(cached["fingerprint"]) == key:
            return cached["scores"], float(cached["seconds_per_claim"])
    scores, sec = score_examples(scorer, examples)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, scores=scores, seconds_per_claim=sec, fingerprint=key)
    return scores, sec


def evaluate(scorer, dev, test, seed=0, out_dir="results", cache_dir=None):
    if cache_dir:
        dev_scores, _ = cached_scores(scorer, dev, Path(cache_dir) / f"{scorer.name}_dev.npz")
        test_scores, sec_per_claim = cached_scores(scorer, test, Path(cache_dir) / f"{scorer.name}_test.npz")
    else:
        dev_scores, _ = score_examples(scorer, dev)
        test_scores, sec_per_claim = score_examples(scorer, test)

    dev_groups = _by_source(dev, dev_scores)
    per_source = {}
    for source, (labels, scores) in sorted(_by_source(test, test_scores).items()):
        threshold = best_threshold(*dev_groups[source]) if source in dev_groups else 0.5
        per_source[source] = compute_metrics(labels, scores, threshold)

    result = {
        "scorer": scorer.name,
        "seed": seed,
        "git_commit": _git_commit(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seconds_per_claim": sec_per_claim,
        "per_source": per_source,
        "mean_balanced_accuracy": float(np.mean([m["balanced_accuracy"] for m in per_source.values()])),
        "mean_balanced_accuracy_at_0.5": float(np.mean(
            [m["balanced_accuracy_at_0.5"] for m in per_source.values()])),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{scorer.name.replace('/', '_')}_{result['timestamp']}.json").write_text(json.dumps(result, indent=2))
    result["scores"] = {"dev": dev_scores, "test": test_scores}  # for callers; not saved
    return result


def format_table(result):
    cols = ["n", "frac_supported", "balanced_accuracy", "f1_unsupported", "auroc", "ece"]
    lines = [f"scorer: {result['scorer']}   mean BAcc (dev-tuned): {result['mean_balanced_accuracy']:.3f}"
             f"   mean BAcc (@0.5): {result['mean_balanced_accuracy_at_0.5']:.3f}",
             f"{'source':<22}" + "".join(f"{c:>18}" for c in cols)]
    for source, m in result["per_source"].items():
        lines.append(f"{source:<22}" + "".join(
            f"{m[c]:>18}" if c == "n" else f"{m[c]:>18.3f}" for c in cols))
    return "\n".join(lines)
