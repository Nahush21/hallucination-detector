"""Evaluate a scorer with the harness, plus an error breakdown by claim type.

    python scripts/evaluate.py --scorer hhem --data ragtruth
    python scripts/evaluate.py --scorer models/verifier-base --data aggrefact --exclude-ragtruth
    python scripts/evaluate.py --scorer nli --data ragtruth --limit 200      # quick CPU check

--scorer: hhem | nli (off-the-shelf DeBERTa NLI) | minicheck-<variant> | a model id or path.
Every scorer is wrapped in the chunker, so long documents are handled the same way.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from halludet.errors import error_breakdown, format_breakdown
from halludet.eval.datasets import load_aggrefact
from halludet.eval.harness import evaluate, format_table
from halludet.eval.metrics import best_threshold
from halludet.scorers.chunked import ChunkedScorer
from halludet.training_data import read_jsonl, to_eval_examples


def make_scorer(name):
    if name == "hhem":
        from halludet.scorers.hhem import HHEMScorer
        return HHEMScorer(max_doc_words=None)
    if name.startswith("minicheck-"):
        from halludet.scorers.minicheck import MiniCheckScorer
        return MiniCheckScorer(name.removeprefix("minicheck-"))
    from halludet.scorers.nli import DEFAULT_NLI, HFPairScorer
    return HFPairScorer(DEFAULT_NLI if name == "nli" else name)


def load_data(name, data_dir, exclude_ragtruth):
    if name == "aggrefact":
        excl = {"RAGTruth"} if exclude_ragtruth else ()
        return load_aggrefact("dev", excl), load_aggrefact("test", excl)
    docs = json.loads((Path(data_dir) / "docs.json").read_text())
    dev = to_eval_examples(read_jsonl(Path(data_dir) / "dev.jsonl"), docs, "RAGTruth-sentences")
    test = to_eval_examples(read_jsonl(Path(data_dir) / "test.jsonl"), docs, "RAGTruth-sentences")
    return dev, test


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scorer", default="hhem")
    p.add_argument("--data", choices=["ragtruth", "aggrefact"], default="ragtruth")
    p.add_argument("--data-dir", default="data/train")
    p.add_argument("--exclude-ragtruth", action="store_true",
                   help="drop AggreFact's RAGTruth subset (required for models trained on RAGTruth)")
    p.add_argument("--top-k", type=int, default=None, help="score only the k most similar chunks")
    p.add_argument("--limit", type=int, help="random sample of N dev and N test examples")
    p.add_argument("--out", default="results")
    a = p.parse_args()

    dev, test = load_data(a.data, a.data_dir, a.exclude_ragtruth)
    if a.limit:
        rng = random.Random(0)
        dev, test = rng.sample(dev, min(a.limit, len(dev))), rng.sample(test, min(a.limit, len(test)))

    scorer = ChunkedScorer(make_scorer(a.scorer), top_k=a.top_k)
    tag = f"-{a.data}" + (f"-n{a.limit}" if a.limit else "")
    scorer.name += tag
    result = evaluate(scorer, dev, test, out_dir=a.out, cache_dir=f"{a.out}/scores")
    print(format_table(result))

    threshold = best_threshold([e.label for e in dev], result["scores"]["dev"])
    print(f"\nError breakdown on test (single dev-tuned threshold {threshold:.3f}):")
    print(format_breakdown(error_breakdown(test, result["scores"]["test"], threshold)))


if __name__ == "__main__":
    main()
