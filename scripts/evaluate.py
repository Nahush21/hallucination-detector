"""Evaluate a scorer with the harness, plus an error breakdown by claim type.

    python scripts/evaluate.py --scorer hhem --data ragtruth
    python scripts/evaluate.py --scorer models/verifier-base --data aggrefact --exclude-ragtruth
    python scripts/evaluate.py --scorer nli --data ragtruth --limit 200      # quick CPU check
    python scripts/evaluate.py --scorer hhem --limit 200 --balanced --top-k 3  # 200 + 200 per split, for error analysis

--scorer: hhem | nli (off-the-shelf DeBERTa NLI) | minicheck-<variant> | alignscore or alignscore-large
| lettuce (LettuceDetect)
| judge or judge:<model id> (4-bit LLM judge; slow, run once and reuse the cached scores) | a model id or path
| claim-only (reference: TF-IDF on the claim alone, fitted on --data-dir/train.jsonl).
Every model is wrapped in the chunker, so long documents are handled the same way.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from halludet.calibration import apply_temperature, fit_temperature, plot_reliability
from halludet.errors import error_breakdown, format_breakdown
from halludet.eval.datasets import load_aggrefact
from halludet.eval.harness import evaluate, format_table
from halludet.eval.metrics import best_threshold
from halludet.scorers.base import ClaimOnlyScorer
from halludet.scorers.chunked import ChunkedScorer
from halludet.training_data import read_jsonl, to_eval_examples


def make_scorer(name):
    if name == "hhem":
        from halludet.scorers.hhem import HHEMScorer
        return HHEMScorer(max_doc_words=None)
    if name.startswith("minicheck-"):
        from halludet.scorers.minicheck import MiniCheckScorer
        return MiniCheckScorer(name.removeprefix("minicheck-"))
    if name.startswith("alignscore"):
        from halludet.scorers.alignscore import AlignScoreScorer
        return AlignScoreScorer(name.removeprefix("alignscore").removeprefix("-") or "base")
    if name == "lettuce":
        from halludet.scorers.lettuce import LettuceScorer
        return LettuceScorer()
    if name == "judge" or name.startswith("judge:"):
        from halludet.scorers.llm_judge import DEFAULT_JUDGE, LLMJudgeScorer
        return LLMJudgeScorer(name.removeprefix("judge:") if ":" in name else DEFAULT_JUDGE)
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
    p.add_argument("--aggregate", choices=["max", "top2"], default="max",
                   help="combine chunk scores by max or by the mean of the two best")
    p.add_argument("--limit", type=int, help="random sample of N dev and N test examples")
    p.add_argument("--balanced", action="store_true",
                   help="with --limit: N supported + N unsupported per split, so rare errors have enough examples")
    p.add_argument("--out", default="results")
    p.add_argument("--reliability", metavar="PNG",
                   help="also fit temperature on dev and draw test reliability before/after it")
    a = p.parse_args()

    dev, test = load_data(a.data, a.data_dir, a.exclude_ragtruth)
    if a.limit:
        rng = random.Random(0)
        if a.balanced:
            sample = lambda xs: [e for y in (0, 1) for e in rng.sample([e for e in xs if e.label == y],
                                                                        min(a.limit, sum(e.label == y for e in xs)))]
        else:
            sample = lambda xs: rng.sample(xs, min(a.limit, len(xs)))
        dev, test = sample(dev), sample(test)

    if a.scorer == "claim-only":  # never reads the document, so there is nothing to chunk
        train = read_jsonl(Path(a.data_dir) / "train.jsonl")
        scorer = ClaimOnlyScorer([r["claim"] for r in train], [r["label"] for r in train])
    else:
        scorer = ChunkedScorer(make_scorer(a.scorer), top_k=a.top_k, aggregate=a.aggregate)
    tag = f"-{a.data}" + (f"-n{a.limit}" if a.limit else "") + ("-bal" if a.balanced else "")
    scorer.name += tag
    result = evaluate(scorer, dev, test, out_dir=a.out, cache_dir=f"{a.out}/scores")
    print(format_table(result))

    threshold = best_threshold([e.label for e in dev], result["scores"]["dev"])
    print(f"\nError breakdown on test (single dev-tuned threshold {threshold:.3f}):")
    print(format_breakdown(error_breakdown(test, result["scores"]["test"], threshold)))

    if a.reliability:
        t = fit_temperature([e.label for e in dev], result["scores"]["dev"])
        labels, raw = [e.label for e in test], result["scores"]["test"]
        plot_reliability({"raw": (labels, raw), f"temperature {t:.2f} (fit on dev)": (labels, apply_temperature(raw, t))},
                         a.reliability, title=f"{scorer.name}: test reliability")
        print(f"\nwrote {a.reliability}")


if __name__ == "__main__":
    main()
