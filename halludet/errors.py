"""Week-5 error analysis: tag each claim by type and break errors down by tag, to find
where a detector is weakest."""
import re
from collections import defaultdict
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import balanced_accuracy_score

from .text import chunk_text

_MONTHS = r"january|february|march|april|may|june|july|august|september|october|november|december"
# Structured data: |-delimited table or infobox rows (ClaimVerify's Wikipedia infoboxes:
# "|Born|| 15 September 1972 |"), tab-separated rows, and JSON "key": value pairs (RAGTruth
# Data2txt). JSON can hold prose too (Yelp review_text), so only short values count.
_TABLE_ROW = re.compile(r"^\s*\|.*\||\t.*\t")
_JSON_PAIR = re.compile(r'"([^"\n]{1,60})"\s*:\s*(?:"([^"\n]*)"|([^,{}\[\]\n]+))')
MAX_VALUE_WORDS = 8


def content_words(text):
    """Lowercased words of 3+ letters that aren't stop words, plus every number."""
    return {w for w in re.findall(r"[a-z]{3,}|\d+(?:[.,:]\d+)*", text.lower()) if w not in ENGLISH_STOP_WORDS}


@lru_cache(maxsize=4096)
def _structured_words(document):
    rows = [line for line in document.splitlines() if _TABLE_ROW.search(line)]
    pairs = _JSON_PAIR.findall(document)
    if len(pairs) >= 3:  # a few "x": y pairs in prose aren't a table
        for key, text, bare in pairs:
            value = text or bare
            key = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", key)  # OutdoorSeating -> Outdoor Seating
            rows.append(key + (" " + value if len(value.split()) <= MAX_VALUE_WORDS else ""))
    return content_words("\n".join(rows))


def table_derived(claim, document):
    """The claim draws on structured data in the document: one of its numbers, or at least
    two of its content words, occur in the document's table / JSON / infobox lines."""
    table = _structured_words(document)
    if not table:
        return False
    hits = content_words(claim) & table
    return any(w[0].isdigit() for w in hits) or len(hits) >= 2


@lru_cache(maxsize=4096)
def _chunk_words(document):
    # Only documents longer than one chunk can need several; 300 words always fit in 400 tokens.
    return [content_words(c) for c in chunk_text(document)] if len(document.split()) > 300 else []


def multi_chunk(claim, document, min_found=0.6, min_outside=0.2):
    """The claim needs more than one of the verifier's chunks (400 tokens, 128 overlap):
    most of its content words are in the document, but at least min_outside of them occur
    only outside the chunk that covers the most of them."""
    chunks, words = _chunk_words(document), content_words(claim)
    if len(chunks) < 2 or not words:
        return False
    found = len(words & set().union(*chunks)) / len(words)
    best = max(len(words & c) for c in chunks) / len(words)
    return found >= min_found and found - best >= min_outside


TAGGERS = {
    "number": lambda c, d: bool(re.search(r"\d", c)),
    "date": lambda c, d: bool(re.search(rf"\b(?:1[89]|20)\d\d\b|\b(?:{_MONTHS})\b", c, re.I)),
    "negation": lambda c, d: bool(re.search(r"\b(?:not|no|never|none|cannot)\b|n't\b", c, re.I)),
    "entity": lambda c, d: bool(re.search(r"(?<!^)(?<![.!?]\s)\b[A-Z][a-z]+", c.strip())),
    "table_derived": table_derived,
    "multi_chunk": multi_chunk,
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
