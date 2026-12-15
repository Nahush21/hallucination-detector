import json

import numpy as np
import pytest

from halludet.eval.datasets import (aggrefact_rows_to_examples, ragtruth_rows_to_examples,
                                    split_by_document)
from halludet.eval.harness import evaluate, gpu_peak_mb
from halludet.eval.metrics import compute_metrics, expected_calibration_error, gold_recall
from halludet.eval.schema import Example
from halludet.scorers.base import ConstantScorer, OracleScorer, RandomScorer


def make_examples(n, seed, frac_supported=0.7):
    """Imbalanced on purpose: balanced accuracy must still give 0.5 for a constant scorer."""
    rng = np.random.default_rng(seed)
    return [Example(f"doc {seed}-{i}", f"claim {seed}-{i}", int(rng.random() < frac_supported),
                    "A" if i % 2 else "B") for i in range(n)]


@pytest.fixture
def splits():
    return make_examples(2000, seed=1), make_examples(4000, seed=2)


def test_always_supported_gives_half_balanced_accuracy(splits, tmp_path):
    result = evaluate(ConstantScorer(1.0), *splits, out_dir=tmp_path)
    for m in result["per_source"].values():
        assert m["balanced_accuracy"] == pytest.approx(0.5)


def test_oracle_gives_perfect_scores(splits, tmp_path):
    dev, test = splits
    result = evaluate(OracleScorer(dev + test), dev, test, out_dir=tmp_path)
    for m in result["per_source"].values():
        assert m["balanced_accuracy"] == pytest.approx(1.0)
        assert m["auroc"] == pytest.approx(1.0)
        assert m["f1_unsupported"] == pytest.approx(1.0)
        assert m["ece"] == pytest.approx(0.0)


def test_random_scorer_auroc_near_half(splits, tmp_path):
    result = evaluate(RandomScorer(seed=0), *splits, out_dir=tmp_path)
    for m in result["per_source"].values():
        assert abs(m["auroc"] - 0.5) < 0.05


def test_results_json_saved(splits, tmp_path):
    evaluate(ConstantScorer(1.0), *splits, out_dir=tmp_path)
    saved = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert {"scorer", "seed", "git_commit", "per_source"} <= saved.keys()


def test_score_cache_reused(splits, tmp_path):
    dev, test = splits
    first = evaluate(RandomScorer(seed=0), dev, test, out_dir=tmp_path, cache_dir=tmp_path / "c")
    # Same name, different seed: fresh scores would differ, so equal results prove the cache was used.
    other = RandomScorer(seed=1)
    other.name = first["scorer"]
    second = evaluate(other, dev, test, out_dir=tmp_path, cache_dir=tmp_path / "c")
    assert first["per_source"] == second["per_source"]


def test_gpu_peak_is_recorded_and_survives_the_cache(splits, tmp_path):
    dev, test = splits
    first = evaluate(RandomScorer(seed=0), dev, test, out_dir=tmp_path, cache_dir=tmp_path / "c")
    second = evaluate(RandomScorer(seed=0), dev, test, out_dir=tmp_path, cache_dir=tmp_path / "c")
    assert "gpu_peak_mb" in first and first["gpu_peak_mb"] == second["gpu_peak_mb"]
    if gpu_peak_mb() is None:  # CPU machine
        assert first["gpu_peak_mb"] is None


def test_gold_recall_normalises_and_counts_gold_words():
    assert gold_recall("Lincoln was born in 1,809.", "1809") == 1.0
    assert gold_recall("He was the sixteenth president.", "the 16th president") == 0.5
    assert np.isnan(gold_recall("anything", ""))


def test_ece_of_perfectly_calibrated_bins():
    labels = [1] * 7 + [0] * 3
    assert expected_calibration_error(labels, [0.7] * 10) == pytest.approx(0.0)
    assert expected_calibration_error(labels, [1.0] * 10) == pytest.approx(0.3)


def test_f1_uses_unsupported_as_positive_class():
    m = compute_metrics([0, 0, 1, 1], [0.1, 0.9, 0.9, 0.9], threshold=0.5)
    assert m["f1_unsupported"] == pytest.approx(2 / 3)  # precision 1, recall 0.5


def test_aggrefact_converter_and_exclusion():
    rows = [{"dataset": "RAGTruth", "doc": "d", "claim": "c", "label": 0},
            {"dataset": "ExpertQA", "doc": "d", "claim": "c", "label": 1}]
    examples = aggrefact_rows_to_examples(rows, exclude_sources={"RAGTruth"})
    assert [(e.source, e.label) for e in examples] == [("ExpertQA", 1)]
    with pytest.raises(AssertionError):
        aggrefact_rows_to_examples([{"doc": "d", "claim": "c", "label": 1}])


def test_ragtruth_converter_labels_and_documents():
    sources = [{"source_id": "s1", "task_type": "QA",
                "source_info": {"question": "q", "passages": "passage text"}},
               {"source_id": "s2", "task_type": "Summary", "source_info": "article text"}]
    responses = [{"source_id": "s1", "response": "r1", "labels": [], "split": "test"},
                 {"source_id": "s2", "response": "r2", "split": "test",
                  "labels": [{"start": 0, "end": 2, "label_type": "Evident Conflict"}]},
                 {"source_id": "s2", "response": "r3", "labels": [], "split": "train"}]
    examples = ragtruth_rows_to_examples(responses, sources, split="test")
    assert [(e.document, e.label, e.source) for e in examples] == [
        ("passage text", 1, "RAGTruth-QA"), ("article text", 0, "RAGTruth-Summary")]


def test_split_by_document_has_no_overlap():
    examples = [Example(f"doc{i % 50}", f"claim{i}", i % 2, "A") for i in range(500)]
    train, dev = split_by_document(examples, dev_fraction=0.2)
    assert not {e.document for e in train} & {e.document for e in dev}
    assert len(train) + len(dev) == 500
