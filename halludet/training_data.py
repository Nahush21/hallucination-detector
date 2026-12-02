"""Sentence-level training data from RAGTruth, plus rule-based hard negatives.

Each example is {doc_id, premise, claim, label, edit}: the premise is the document chunk
most similar to the sentence, chosen the same way for supported and unsupported
sentences, so negatives are hard rather than "unrelated text = unsupported".
Documents are stored once in a separate docs file, keyed by doc_id, for evaluation
with the full chunked pipeline."""
import json
import random
import re
from collections import Counter
from pathlib import Path

from .eval.datasets import ragtruth_document
from .eval.schema import Example
from .scorers.chunked import top_chunks
from .text import chunk_words, sentence_spans


def ragtruth_sentences(response_rows, source_rows, split, chunk_size=250, overlap=60):
    """A sentence is unsupported if it overlaps any labelled hallucination span."""
    sources = {r["source_id"]: r for r in source_rows}
    examples, docs = [], {}
    for row in response_rows:
        if row["split"] != split:
            continue
        doc_id = row["source_id"]
        docs[doc_id] = ragtruth_document(sources[doc_id])
        chunks = chunk_words(docs[doc_id], chunk_size, overlap)
        spans = [(l["start"], l["end"]) for l in row["labels"]]
        for start, end, sent in sentence_spans(row["response"]):
            if len(sent.split()) < 3:
                continue
            label = 0 if any(start < e and s < end for s, e in spans) else 1
            premise = chunks[top_chunks(sent, chunks, 1)[0]]
            examples.append({"doc_id": doc_id, "premise": premise, "claim": sent,
                             "label": label, "edit": "none"})
    return examples, docs


# ---------- rule-based hard negatives ----------

_NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")
_AUX = re.compile(r"\b(is|are|was|were|has|have|had|can|will|does|did|should|could)\b(?! not)")
_NOT = re.compile(r"\b(is|are|was|were|has|have|had|can|will|does|did|should|could) not\b")


def change_number(claim, rng):
    matches = list(_NUMBER.finditer(claim))
    if not matches:
        return None
    m = rng.choice(matches)
    value = m.group()
    if "." in value:
        new = f"{float(value) + rng.choice([1, 2, 5]):.{len(value.split('.')[1])}f}"
    elif 1800 <= int(value) <= 2100:  # a year
        new = str(int(value) + rng.choice([-5, -2, -1, 1, 2, 5]))
    else:
        n = int(value)
        new = str(rng.choice([n * 2, n + rng.randint(1, 9), max(n - rng.randint(1, 9), 0)]))
    return None if new == value else claim[:m.start()] + new + claim[m.end():]


def flip_negation(claim, rng):
    if _NOT.search(claim):
        return _NOT.sub(lambda m: m.group(1), claim, count=1)
    if _AUX.search(claim):
        return _AUX.sub(lambda m: m.group(1) + " not", claim, count=1)
    return None


EDITS = {"number": change_number, "negation": flip_negation}


def hard_negatives(examples, ratio, seed=0):
    """Make about ratio * len(examples) unsupported examples by editing supported ones,
    keeping the edit types roughly equal so no single pattern (e.g. "not") dominates."""
    rng = random.Random(seed)
    supported = [ex for ex in examples if ex["label"] == 1]
    rng.shuffle(supported)
    out, target = [], int(ratio * len(examples))
    counts = Counter({edit: 0 for edit in EDITS})
    for ex in supported:
        if len(out) >= target:
            break
        edit = min(counts, key=counts.get)  # the rarest edit type so far
        new = EDITS[edit](ex["claim"], rng)
        if new and new != ex["claim"]:
            out.append({**ex, "claim": new, "label": 0, "edit": edit})
            counts[edit] += 1
    return out


# ---------- balancing, splitting, saving ----------

def balance(examples, seed=0):
    """Downsample the majority class to 50/50."""
    rng = random.Random(seed)
    by_label = {0: [e for e in examples if e["label"] == 0], 1: [e for e in examples if e["label"] == 1]}
    n = min(len(v) for v in by_label.values())
    out = rng.sample(by_label[0], n) + rng.sample(by_label[1], n)
    rng.shuffle(out)
    return out


def split_by_doc(examples, dev_fraction=0.1, seed=0):
    doc_ids = sorted({e["doc_id"] for e in examples})
    random.Random(seed).shuffle(doc_ids)
    dev_ids = set(doc_ids[: round(len(doc_ids) * dev_fraction)])
    return ([e for e in examples if e["doc_id"] not in dev_ids],
            [e for e in examples if e["doc_id"] in dev_ids])


def write_jsonl(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_eval_examples(rows, docs, source):
    """Sentence rows -> harness Examples against the full document (not the premise chunk)."""
    return [Example(docs[r["doc_id"]], r["claim"], r["label"], source) for r in rows]


def describe(rows):
    labels = Counter(r["label"] for r in rows)
    edits = Counter(r["edit"] for r in rows)
    return f"{len(rows)} examples, supported {labels[1]}, unsupported {labels[0]}, edits {dict(edits)}"
