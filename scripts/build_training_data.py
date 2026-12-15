"""Build sentence-level train/dev/test files from RAGTruth (+ rule-based hard negatives).

    python scripts/build_training_data.py --ragtruth data/ragtruth --out data/train

Training documents listed in configs/exclude_train_docs.json (written by
scripts/check_leakage.py: same articles as LLM-AggreFact test documents) are dropped first.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from halludet.eval.datasets import _read_jsonl
from halludet.scorers.base import ClaimOnlyScorer
from halludet.training_data import (balance, describe, hard_negatives, ragtruth_sentences,
                                    split_by_doc, write_jsonl)


def length_only_check(train, dev):
    """If claim length alone predicts the label, the model can cheat with it."""
    x = lambda rows: np.array([[len(r["claim"].split())] for r in rows])
    y = lambda rows: np.array([r["label"] for r in rows])
    clf = LogisticRegression().fit(x(train), y(train))
    return balanced_accuracy_score(y(dev), clf.predict(x(dev)))


def claim_only_check(train, dev):
    """If the claim's wording alone (no premise) predicts the label, the data has a style
    shortcut, e.g. RAGTruth hallucinations or our hard negatives read differently."""
    scorer = ClaimOnlyScorer([r["claim"] for r in train], [r["label"] for r in train])
    pred = scorer.score(None, [r["claim"] for r in dev]) >= 0.5
    return balanced_accuracy_score([r["label"] for r in dev], pred)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ragtruth", default="data/ragtruth")
    p.add_argument("--out", default="data/train")
    p.add_argument("--neg-ratio", type=float, default=0.1,
                   help="synthetic negatives / real examples; 0.1 makes them about a quarter of the balanced set")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exclude-docs", default="configs/exclude_train_docs.json",
                   help="JSON with a doc_ids list of training documents to drop; '' to drop none")
    a = p.parse_args()
    if a.exclude_docs and not Path(a.exclude_docs).exists():
        sys.exit(f"{a.exclude_docs} not found: without it, training keeps documents that leak into "
                 "LLM-AggreFact test (pass --exclude-docs '' to build without exclusions on purpose)")

    responses = _read_jsonl(Path(a.ragtruth) / "response.jsonl")
    sources = _read_jsonl(Path(a.ragtruth) / "source_info.jsonl")
    train_all, train_docs = ragtruth_sentences(responses, sources, "train")
    test, test_docs = ragtruth_sentences(responses, sources, "test")
    if a.exclude_docs:
        excluded = set(json.loads(Path(a.exclude_docs).read_text())["doc_ids"])
        train_all = [r for r in train_all if r["doc_id"] not in excluded]
        train_docs = {d: t for d, t in train_docs.items() if d not in excluded}
        print(f"dropped {len(excluded)} training documents listed in {a.exclude_docs}")

    train, dev = split_by_doc(train_all, dev_fraction=0.1, seed=a.seed)
    train = balance(train + hard_negatives(train, a.neg_ratio, a.seed), a.seed)

    out = Path(a.out)
    write_jsonl(train, out / "train.jsonl")
    write_jsonl(dev, out / "dev.jsonl")  # real sentences only, natural class balance
    write_jsonl(test, out / "test.jsonl")
    (out / "docs.json").write_text(json.dumps({**train_docs, **test_docs}, ensure_ascii=False))

    leaked = {r["doc_id"] for r in train} & {r["doc_id"] for r in test}
    print("train:", describe(train))
    print("dev:  ", describe(dev))
    print("test: ", describe(test))
    print(f"documents shared between train and test: {len(leaked)} (must be 0)")
    print(f"length-only balanced accuracy on dev: {length_only_check(train, dev):.3f} (near 0.5 is good)")
    print(f"claim-only TF-IDF balanced accuracy on dev: {claim_only_check(train, dev):.3f} "
          "(near 0.5 is good; well above means the wording gives the label away)")


if __name__ == "__main__":
    main()
