"""Fit temperature and threshold on RAGTruth dev sentences; write the verifier config.

    python scripts/calibrate.py --scorer models/verifier-base --out configs/verifier.json
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from halludet.calibration import apply_temperature, fit_temperature, threshold_for_precision
from halludet.eval.harness import score_examples
from halludet.eval.metrics import compute_metrics
from halludet.training_data import read_jsonl, to_eval_examples
from halludet.verifier import Verifier, VerifierConfig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scorer", default="hhem")
    p.add_argument("--data-dir", default="data/train")
    p.add_argument("--target-precision", type=float, default=0.8,
                   help="how often a flagged sentence should really be unsupported")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--aggregate", choices=["max", "top2"], default="max",
                   help="combine chunk scores by max or by the mean of the two best")
    p.add_argument("--limit", type=int)
    p.add_argument("--out", default="configs/verifier.json")
    a = p.parse_args()

    docs = json.loads((Path(a.data_dir) / "docs.json").read_text())
    dev = to_eval_examples(read_jsonl(Path(a.data_dir) / "dev.jsonl"), docs, "dev")
    if a.limit:
        dev = random.Random(0).sample(dev, min(a.limit, len(dev)))

    config = VerifierConfig(scorer=a.scorer, top_k=a.top_k, aggregate=a.aggregate)
    raw, _ = score_examples(Verifier(config).scorer, dev)
    labels = [e.label for e in dev]

    config.temperature = fit_temperature(labels, raw)
    calibrated = apply_temperature(raw, config.temperature)
    config.threshold = threshold_for_precision(labels, calibrated, a.target_precision)

    before = compute_metrics(labels, raw, 0.5)
    after = compute_metrics(labels, calibrated, config.threshold)
    print(f"temperature {config.temperature:.3f}, threshold {config.threshold:.3f}")
    print(f"ECE {before['ece']:.3f} -> {after['ece']:.3f};  AUROC {before['auroc']:.3f} -> {after['auroc']:.3f} (must match)")
    print(f"at the threshold: balanced accuracy {after['balanced_accuracy']:.3f}, "
          f"F1 unsupported {after['f1_unsupported']:.3f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    config.save(a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
