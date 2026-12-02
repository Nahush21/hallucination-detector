import random

import numpy as np
import pytest

from halludet.calibration import apply_temperature, fit_temperature, threshold_for_precision
from halludet.errors import error_breakdown, tag_claim
from halludet.eval.schema import Example
from halludet.scorers.chunked import ChunkedScorer
from halludet.text import chunk_words, split_sentences
from halludet.training_data import (balance, change_number, flip_negation, hard_negatives,
                                    ragtruth_sentences, split_by_doc)
from halludet.verifier import Verifier, VerifierConfig


class WordOverlapScorer:
    """Fake model: fraction of claim words found in the premise."""
    name = "overlap"
    batch_size = 4

    def score(self, documents, claims):
        out = []
        for d, c in zip(documents, claims):
            words = [w.strip(".,").lower() for w in c.split()]
            out.append(sum(w in d.lower() for w in words) / len(words))
        return np.array(out)


def test_split_sentences_handles_abbreviations_decimals_and_markdown():
    answer = "- **Dr. Smith** paid 3.5% more, e.g. on rent [1].\n2. It rose in 2021.\n"
    assert split_sentences(answer) == ["Dr. Smith paid 3.5% more, e.g. on rent.", "It rose in 2021."]


def test_chunks_cover_every_word():
    words = [f"w{i}" for i in range(1000)]
    chunks = chunk_words(" ".join(words), size=250, overlap=60)
    assert set(words) == {w for c in chunks for w in c.split()}
    assert all(len(c.split()) <= 250 for c in chunks)


def test_chunked_scorer_finds_support_in_a_late_chunk():
    doc = " ".join(["filler"] * 600) + " the bridge opened in 1932 " + " ".join(["filler"] * 100)
    scores, evidence = ChunkedScorer(WordOverlapScorer()).score_with_evidence([doc], ["the bridge opened in 1932"])
    assert scores[0] == pytest.approx(1.0)
    assert "1932" in evidence[0]


def test_verifier_flags_only_the_unsupported_sentence():
    v = Verifier(VerifierConfig(threshold=0.8), base_scorer=WordOverlapScorer())
    r = v.verify(["The tower is 330 metres tall.", "It opened in 1889."],
                 "The tower is 330 metres tall. It is painted bright purple.")
    assert [s["supported"] for s in r["sentences"]] == [True, False]
    assert r["supported"] is False


def test_temperature_keeps_ranking_and_threshold_hits_precision():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 2000)
    probs = np.clip(labels * 0.3 + rng.random(2000) * 0.7, 0, 1)  # informative but overconfident
    t = fit_temperature(labels, probs)
    assert np.array_equal(np.argsort(probs), np.argsort(apply_temperature(probs, t)))
    thr = threshold_for_precision(labels, probs, target=0.9)
    flagged = probs < thr
    assert (labels[flagged] == 0).mean() >= 0.9


def test_ragtruth_sentence_labels_follow_spans():
    sources = [{"source_id": "s1", "task_type": "Summary", "source_info": "The cat sat on the mat today."}]
    responses = [{"source_id": "s1", "split": "train", "response": "The cat sat on the mat. The dog barked loudly.",
                  "labels": [{"start": 24, "end": 46}]}]
    rows, docs = ragtruth_sentences(responses, sources, "train")
    assert [(r["claim"], r["label"]) for r in rows] == [("The cat sat on the mat.", 1), ("The dog barked loudly.", 0)]
    assert docs["s1"] == "The cat sat on the mat today."


def test_hard_negative_edits_change_the_claim():
    rng = random.Random(0)
    assert change_number("It opened in 1889 with 3 lifts.", rng) != "It opened in 1889 with 3 lifts."
    assert flip_negation("The tower is tall.", rng) == "The tower is not tall."
    assert flip_negation("The tower is not tall.", rng) == "The tower is tall."
    assert change_number("No digits here.", rng) is None
    rows = [{"doc_id": str(i), "premise": "p", "claim": f"It was built in {1900 + i}.", "label": 1, "edit": "none"}
            for i in range(40)]
    negs = hard_negatives(rows, ratio=0.25)
    assert len(negs) == 10 and all(n["label"] == 0 and n["edit"] != "none" for n in negs)


def test_balance_and_split_by_doc():
    rows = [{"doc_id": str(i % 30), "label": int(i % 4 != 0)} for i in range(400)]
    balanced = balance(rows)
    assert sum(r["label"] for r in balanced) == len(balanced) / 2
    train, dev = split_by_doc(rows, 0.2)
    assert not {r["doc_id"] for r in train} & {r["doc_id"] for r in dev}


def test_error_tags_and_breakdown():
    assert set(tag_claim("Revenue was not 5 million in March 2020.")) >= {"number", "date", "negation"}
    ex = [Example("d", "It cost 5 dollars.", 0, "s"), Example("d", "It is red.", 1, "s")]
    rows = error_breakdown(ex, [0.9, 0.9], threshold=0.5)
    assert rows["number"]["missed_unsupported"] == 1.0
