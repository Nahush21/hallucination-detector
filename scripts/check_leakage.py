"""Leakage check: do training documents or claims reappear in the evaluation sets?

    python scripts/check_leakage.py
    python scripts/check_leakage.py --write-exclusions configs/exclude_train_docs.json

Training side: the documents and claims of data/train/train.jsonl + dev.jsonl (hard
negatives included). Evaluation side: LLM-AggreFact dev and test, per sub-dataset, and our
RAGTruth test sentences (build_training_data.py only compares document ids; the same
article can sit under two ids). See halludet/leakage.py for how documents are matched.
Writes results/leakage.json and exits 1 if a document outside AggreFact's RAGTruth subset
(which is excluded from evaluation anyway) leaks. Claims found in training are reported but
don't fail the check: they are boilerplate like "I hope this helps!" shared across documents.

--write-exclusions adds the leaked training documents to a list that build_training_data.py
drops (merged with what the file already holds, so a clean re-check never empties it).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from halludet.eval.datasets import load_aggrefact
from halludet.leakage import LEAKED, ShingleIndex, leakage_report, normalize
from halludet.training_data import read_jsonl, to_eval_examples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/train")
    p.add_argument("--threshold", type=float, default=LEAKED)
    p.add_argument("--out", default="results/leakage.json")
    p.add_argument("--write-exclusions", help="JSON file of training doc ids for build_training_data.py to drop")
    a = p.parse_args()

    data = Path(a.data_dir)
    docs = json.loads((data / "docs.json").read_text())
    train_rows = read_jsonl(data / "train.jsonl") + read_jsonl(data / "dev.jsonl")
    train_docs = {d: docs[d] for d in {r["doc_id"] for r in train_rows}}
    train_claims = {normalize(r["claim"]) for r in train_rows}
    index = ShingleIndex(train_docs)
    print(f"training side: {len(train_docs)} documents, {len(train_claims)} distinct claims")

    test = to_eval_examples(read_jsonl(data / "test.jsonl"), docs, "RAGTruth-sentences (ours)")
    sets = {"ragtruth-test": test, "aggrefact-dev": load_aggrefact("dev"), "aggrefact-test": load_aggrefact("test")}
    report, failed = {}, False
    for name, examples in sets.items():
        report[name] = leakage_report(index, train_claims, examples, a.threshold)
        print(f"\n{name}")
        print(f"  {'source':<26}{'examples':>9}{'docs':>7}{'leaked docs':>13}{'partly shared':>15}"
              f"{'ex. w/ leaked doc':>19}{'claims in train':>17}")
        for source, r in report[name].items():
            print(f"  {source:<26}{r['examples']:>9}{r['documents']:>7}{r['leaked_documents']:>13}"
                  f"{r['partly_shared_documents']:>15}{r['examples_with_leaked_document']:>19}"
                  f"{r['claims_in_training']:>17}")
            if source != "RAGTruth" and r["leaked_documents"]:
                failed = True

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "threshold": a.threshold,
                               "report": report}, indent=2))
    print(f"\nwrote {out}")
    if a.write_exclusions:
        path = Path(a.write_exclusions)
        old = set(json.loads(path.read_text())["doc_ids"]) if path.exists() else set()
        new = {d for name in ("aggrefact-dev", "aggrefact-test") for source, r in report[name].items()
               if source != "RAGTruth" for d in r["training_doc_ids"]}
        path.write_text(json.dumps({
            "reason": "RAGTruth training documents that reappear in LLM-AggreFact dev/test outside its "
                      "RAGTruth subset (scripts/check_leakage.py); build_training_data.py drops them.",
            "doc_ids": sorted(old | new)}, indent=2) + "\n")
        print(f"{path}: {len(old | new)} training documents excluded ({len(new - old)} new)")
    print("LEAKAGE FOUND outside AggreFact's RAGTruth subset" if failed else "no leakage outside AggreFact's RAGTruth subset")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
