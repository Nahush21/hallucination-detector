"""Converters from benchmark datasets into the common Example schema.

Every converter asserts the fields it relies on, so a schema change upstream
fails loudly instead of silently producing wrong labels.
"""
import json
import random
from pathlib import Path

from .schema import Example, SUPPORTED, UNSUPPORTED

AGGREFACT_HF_ID = "lytang/LLM-AggreFact"
AGGREFACT_FIELDS = {"dataset", "doc", "claim", "label"}

RAGTRUTH_RESPONSE_FIELDS = {"source_id", "response", "labels", "split"}
RAGTRUTH_SOURCE_FIELDS = {"source_id", "task_type", "source_info"}


def aggrefact_rows_to_examples(rows, exclude_sources=()):
    """LLM-AggreFact already uses label 1 = supported."""
    examples = []
    for row in rows:
        missing = AGGREFACT_FIELDS - row.keys()
        assert not missing, f"LLM-AggreFact row missing fields {missing}"
        if row["dataset"] in exclude_sources:
            continue
        examples.append(Example(row["doc"], row["claim"], int(row["label"]), row["dataset"]))
    return examples


def load_aggrefact(split, exclude_sources=()):
    """split is 'dev' or 'test'. exclude_sources drops sub-datasets, e.g. 'RAGTruth'
    once you train on RAGTruth (it would leak into the test set)."""
    from datasets import load_dataset

    rows = load_dataset(AGGREFACT_HF_ID, split=split)
    return aggrefact_rows_to_examples(rows, exclude_sources)


def ragtruth_document(source_row):
    """RAGTruth's source_info is a string (summaries), a dict with passages (QA),
    or structured data (data-to-text). Return the text the response must be grounded in."""
    info = source_row["source_info"]
    if isinstance(info, str):
        return info
    if isinstance(info, dict) and "passages" in info:
        return info["passages"]
    return json.dumps(info, ensure_ascii=False)


def ragtruth_rows_to_examples(response_rows, source_rows, split):
    """Response-level labels: a response is unsupported if it has any hallucination span."""
    sources = {}
    for row in source_rows:
        missing = RAGTRUTH_SOURCE_FIELDS - row.keys()
        assert not missing, f"RAGTruth source row missing fields {missing}"
        sources[row["source_id"]] = row

    examples = []
    for row in response_rows:
        missing = RAGTRUTH_RESPONSE_FIELDS - row.keys()
        assert not missing, f"RAGTruth response row missing fields {missing}"
        if row["split"] != split:
            continue
        src = sources[row["source_id"]]
        label = UNSUPPORTED if row["labels"] else SUPPORTED
        examples.append(Example(ragtruth_document(src), row["response"], label,
                                f"RAGTruth-{src['task_type']}"))
    return examples


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_ragtruth(data_dir, split):
    """data_dir holds response.jsonl and source_info.jsonl from
    github.com/ParticleMedia/RAGTruth (dataset/ folder). split is 'train' or 'test'."""
    data_dir = Path(data_dir)
    return ragtruth_rows_to_examples(_read_jsonl(data_dir / "response.jsonl"),
                                     _read_jsonl(data_dir / "source_info.jsonl"), split)


def split_by_document(examples, dev_fraction, seed=0):
    """Split examples so no document appears on both sides. Used to carve a
    threshold-tuning dev set out of RAGTruth train."""
    docs = sorted({ex.document for ex in examples})
    random.Random(seed).shuffle(docs)
    dev_docs = set(docs[: round(len(docs) * dev_fraction)])
    dev = [ex for ex in examples if ex.document in dev_docs]
    rest = [ex for ex in examples if ex.document not in dev_docs]
    return rest, dev
