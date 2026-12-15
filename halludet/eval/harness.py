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


def _cuda():
    try:
        import torch
    except ImportError:
        return None
    return torch.cuda if torch.cuda.is_available() else None


def reset_gpu_peak():
    if cuda := _cuda():
        for d in range(cuda.device_count()):
            cuda.reset_peak_memory_stats(d)


def gpu_peak_mb():
    """Peak memory PyTorch allocated since reset_gpu_peak(), summed over GPUs (a 4-bit
    judge may be split across two), in MB; None without a GPU. Counts the model weights
    already on the GPU, so it is what the scorer needs, not just its activations."""
    if cuda := _cuda():
        return sum(cuda.max_memory_allocated(d) for d in range(cuda.device_count())) / 2**20
    return None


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


def cached_scores(scorer, examples, path=None):
    """(scores, seconds per claim, peak GPU MB or None). Scores are expensive on large
    sets; with a path, keep them so metrics can be recomputed for free."""
    key = fingerprint(examples)
    if path and Path(path).exists():
        cached = np.load(path)
        if "fingerprint" in cached and str(cached["fingerprint"]) == key:
            mb = float(cached["gpu_peak_mb"]) if "gpu_peak_mb" in cached else float("nan")
            return cached["scores"], float(cached["seconds_per_claim"]), None if np.isnan(mb) else mb
    reset_gpu_peak()
    scores, sec = score_examples(scorer, examples)
    mb = gpu_peak_mb()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, scores=scores, seconds_per_claim=sec, fingerprint=key,
                 gpu_peak_mb=float("nan") if mb is None else mb)
    return scores, sec, mb


def evaluate(scorer, dev, test, seed=0, out_dir="results", cache_dir=None):
    path = (lambda split: Path(cache_dir) / f"{scorer.name}_{split}.npz") if cache_dir else (lambda split: None)
    dev_scores, _, dev_mb = cached_scores(scorer, dev, path("dev"))
    test_scores, sec_per_claim, test_mb = cached_scores(scorer, test, path("test"))
    measured = [mb for mb in (dev_mb, test_mb) if mb is not None]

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
        "gpu_peak_mb": max(measured) if measured else None,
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
    gpu = result.get("gpu_peak_mb")
    lines = [f"scorer: {result['scorer']}   mean BAcc (dev-tuned): {result['mean_balanced_accuracy']:.3f}"
             f"   mean BAcc (@0.5): {result['mean_balanced_accuracy_at_0.5']:.3f}"
             f"   {1000 * result['seconds_per_claim']:.1f} ms/claim"
             f"   GPU peak: {'n/a (CPU)' if gpu is None else f'{gpu:.0f} MB'}",
             f"{'source':<22}" + "".join(f"{c:>18}" for c in cols)]
    for source, m in result["per_source"].items():
        lines.append(f"{source:<22}" + "".join(
            f"{m[c]:>18}" if c == "n" else f"{m[c]:>18.3f}" for c in cols))
    return "\n".join(lines)
