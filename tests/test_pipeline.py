import random
import sys
from pathlib import Path

import numpy as np
import pytest

from halludet.calibration import apply_temperature, fit_temperature, threshold_for_precision
from halludet.errors import error_breakdown, tag_claim
from halludet.eval.schema import Example
from halludet.scorers.alignscore import chunk_sentences
from halludet.scorers.chunked import ChunkedScorer
from halludet.scorers.lettuce import support_from_tokens
from halludet.scorers.llm_judge import yes_probability
from halludet.text import chunk_text, split_sentences, word_token_counts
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


def test_chunks_cover_every_word_and_fit_the_token_budget():
    words = [f"w{i}" for i in range(1000)] + ['{"name":"Café","stars":4.5,"wifi":"free"}'] * 50
    chunks = chunk_text(" ".join(words), size=400, overlap=128)
    assert set(words) == {w for c in chunks for w in c.split()}
    assert all(sum(word_token_counts(c.split())) <= 400 for c in chunks)
    assert len(chunks) > 1 and chunk_text("") == [""]


def test_chunked_scorer_finds_support_in_a_late_chunk():
    doc = " ".join(["filler"] * 600) + " the bridge opened in 1932 " + " ".join(["filler"] * 100)
    scores, evidence = ChunkedScorer(WordOverlapScorer()).score_with_evidence([doc], ["the bridge opened in 1932"])
    assert scores[0] == pytest.approx(1.0)
    assert "1932" in evidence[0]


def test_chunks_are_sized_in_the_scoring_models_own_tokens():
    t5 = "google/flan-t5-base"  # HHEM's tokenizer
    doc = " ".join(['{"name":"Café","stars":4.5,"wifi":"free","hours":"Mo-Fr 09:00-17:00"}'] * 120
                   + [f"w{i}" for i in range(300)])

    def longest_in_t5(scorer):
        return max(sum(word_token_counts(c.split(), t5)) for c in scorer._chunks(doc))

    class T5Scorer(WordOverlapScorer):
        chunk_tokenizer = t5

    assert longest_in_t5(ChunkedScorer(WordOverlapScorer())) > 400  # DeBERTa-sized: too long for T5
    assert longest_in_t5(ChunkedScorer(T5Scorer())) <= 400


def test_top2_aggregate_averages_the_two_best_chunks():
    doc = " ".join(["filler"] * 600) + " the bridge opened in 1932 " + " ".join(["filler"] * 100)
    claim = ["the bridge opened in 1932"]
    ranked = ChunkedScorer(WordOverlapScorer()).chunk_scores([doc], claim)[0]
    top2 = ChunkedScorer(WordOverlapScorer(), aggregate="top2")
    assert top2.score([doc], claim)[0] == pytest.approx((ranked[0][0] + ranked[1][0]) / 2)
    assert top2.name.endswith("-top2")


def test_alignscore_chunks_follow_the_reference_grouping():
    sentences = [" ".join(["word"] * 79) + "." for _ in range(10)]  # 800 words -> 3 chunks wanted
    chunks = chunk_sentences(" ".join(sentences), sentences)
    # 10 sentences // 3 = 3 per chunk, so the reference ends with a one-sentence chunk
    assert [c.count(".") for c in chunks] == [3, 3, 3, 1]
    assert chunk_sentences("Short.", ["Short."]) == ["Short."]
    assert chunk_sentences("", []) == [""]


def test_chatbot_completeness_views():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from eval_chatbot import answer_completeness

    def row(sentence, in_baseline, in_final, flagged, action="removed"):
        return {"qid": "0", "gold_answer": "1832, Paris", "action": action, "sentence": sentence,
                "in_baseline": in_baseline, "in_final": in_final, "flagged": flagged}

    rows = [row("It opened in 1832.", "1", "1", "0"), row("It is in Paris.", "1", "1", "1"),
            {**row("Unanswerable.", "1", "1", "0"), "qid": "1", "gold_answer": ""}]
    c = answer_completeness(rows)
    assert c["n"] == 1  # unanswerable questions have no gold answer
    assert c["baseline"]["complete"] == 1.0  # chatbot alone said everything
    assert c["shown"]["mean_recall"] == pytest.approx(0.5)  # "Paris" sentence was flagged and removed
    assert c["unflagged"]["mean_recall"] == pytest.approx(0.5)


def test_lettuce_sentence_score_is_one_minus_the_worst_token():
    tokens = [{"token": "Paris", "pred": 0, "prob": 0.1}, {"token": "1999", "pred": 1, "prob": 0.9}]
    assert support_from_tokens(tokens) == pytest.approx(0.1)
    assert support_from_tokens([]) == 1.0


def test_judge_yes_probability_sums_answer_spellings():
    logits = np.full((2, 6), -10.0)
    logits[0, [0, 1]] = 2.0          # "Yes" and " Yes" both likely
    logits[1, 2] = 3.0               # "No"
    p = yes_probability(logits, yes_ids=[0, 1], no_ids=[2, 3])
    assert p[0] > 0.99 and p[1] < 0.01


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


def test_leakage_finds_the_same_article_in_another_format():
    from halludet.leakage import ShingleIndex, leakage_report, normalize

    article = ("Chinese parents are passionate about raising child prodigies, whether they are "
               "10-year-old university entrants or four-year-old Michael Jackson dance-alikes. "
               "Now a new basketball superstar is on the rise in the city of Shanghai.")
    tokenized = article.lower().replace(",", " ,").replace(".", " .")  # AggreFact-CNN style
    index = ShingleIndex({"rt-1": article, "rt-2": "Something else entirely about the weather in Pune today."})
    assert index.best_match(tokenized) == ("rt-1", 1.0)
    assert index.best_match("A completely unrelated sentence about cricket scores and monsoon rain.")[1] == 0.0

    examples = [Example(tokenized, "Parents in China raise prodigies .", 1, "AggreFact-CNN"),
                Example("Unrelated document about rivers and mountains in Nepal.", "It rains.", 0, "Wice")]
    report = leakage_report(index, {normalize("Parents in China raise prodigies.")}, examples)
    assert report["AggreFact-CNN"]["leaked_documents"] == 1 and report["AggreFact-CNN"]["claims_in_training"] == 1
    assert report["Wice"]["leaked_documents"] == 0 and report["Wice"]["claims_in_training"] == 0


def test_trim_unfinished_drops_only_the_cut_off_sentence():
    from halludet.text import trim_unfinished

    assert trim_unfinished("Based on the sources:\n\nSource 1 says X.\nThis further reinforces") == \
        "Based on the sources:\n\nSource 1 says X."
    assert trim_unfinished("Two wars against Finland:\n\n1.") == "Two wars against Finland:"
    assert trim_unfinished("- **Camouflage**: blends in.\n- **Coloration**: As mentioned in Source") == \
        "- **Camouflage**: blends in."
    assert trim_unfinished("It rose 3.5% in 2021, e.g. on rent. Then it fell to") == "It rose 3.5% in 2021, e.g. on rent."
    assert trim_unfinished('He said "yes."') == 'He said "yes."'


def test_label_sheets_are_blind_and_join_back_by_sentence_id(tmp_path, capsys):
    import csv as csvlib
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from eval_chatbot import FIELDS, agree, score, sheets

    run_rows = []
    for qid, kind in enumerate(["answerable"] * 6 + ["numeric"] * 3 + ["unanswerable-related"] * 3):
        for n in range(2):
            run_rows.append({"qid": qid, "kind": kind, "question": f"Q{qid}?", "gold_answer": "x",
                             "action": "accepted", "in_baseline": "1", "in_final": "1", "flagged": str(n),
                             "score": "0.9", "sentence": f"Sentence {n} of {qid}.", "label": "",
                             "verify_seconds": "1.0", "sources": "Source A || Source B"})
    run = tmp_path / "run.csv"
    with open(run, "w", newline="", encoding="utf-8") as f:
        writer = csvlib.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(run_rows)
    sheets(run, tmp_path / "labels", n_second=4, n_practice=2, seed=0)

    def fill(name, value_for):
        path = tmp_path / "labels" / name
        rows = list(csvlib.DictReader(open(path, encoding="utf-8")))
        assert not {"flagged", "score", "gold_answer", "kind"} & rows[0].keys()  # blind
        assert rows[0]["sources"] and not rows[1]["sources"]  # sources once per question
        for r in rows:
            r["label"] = value_for(r["sid"])
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csvlib.DictWriter(f, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        return path

    main = fill("labels_main.csv", lambda sid: "1")
    second = fill("labels_second.csv", lambda sid: "0" if sid.endswith("s1") else "1")
    assert 3 <= len({r["sid"].split("-")[0] for r in csvlib.DictReader(open(second))}) <= 5  # stratified sample
    agree(main, second)
    out = capsys.readouterr().out
    assert "raw agreement: 50.0%" in out
    score(tmp_path / "labels" / "chatbot_run.csv", main)
    assert "unsupported sentences, chatbot alone:          0.0% of 24" in capsys.readouterr().out


def test_table_and_multi_chunk_tags():
    from halludet.errors import multi_chunk, table_derived

    yelp = '{"name": "Finch & Fork", "address": "31 W Carrillo St", "city": "Santa Barbara", "stars": 4.5}'
    assert table_derived("Finch & Fork is located at 31 W Carrillo St.", yelp)
    assert not table_derived("The staff were friendly.", yelp)
    infobox = "Letizia is a queen.\n|Born|| 15 September 1972 |\n|Spouse||Felipe VI|"
    assert table_derived("Letizia was born on 15 September 1972.", infobox)
    assert not table_derived("The bridge opened in 1932.", "The bridge opened in 1932 after years of work.")

    filler = " ".join(f"word{i}" for i in range(500))
    doc = "The bridge opened in 1932. " + filler + " Its architect was Joseph Strauss."
    assert multi_chunk("The bridge, designed by architect Joseph Strauss, opened in 1932.", doc)
    assert not multi_chunk("The bridge opened in 1932.", doc)  # one chunk holds it all
    assert not multi_chunk("The bridge opened in 1932.", "The bridge opened in 1932.")  # one-chunk document


def test_table_tag_ignores_prose_inside_json():
    from halludet.errors import table_derived

    yelp = ('{"name": "Apna Indian Kitchen", "city": "Santa Barbara", "Ambience": {"romantic": "True"}, '
            '"review_info": [{"review_text": "Customers complained about high prices and slow service here."}]}')
    assert table_derived("Apna Indian Kitchen is in Santa Barbara.", yelp)
    assert table_derived("The ambience is romantic, says Apna Indian Kitchen.", yelp)
    assert not table_derived("Customers complained about high prices and slow service.", yelp)
    attrs = '{"OutdoorSeating": "True", "RestaurantsTakeOut": "True", "RestaurantsGoodForGroups": "True"}'
    assert table_derived("It offers outdoor seating and is good for groups.", attrs)


def test_reliability_curve_matches_ece_bins(tmp_path):
    from halludet.calibration import plot_reliability, reliability_curve
    from halludet.eval.metrics import expected_calibration_error

    rng = np.random.default_rng(0)
    probs = rng.random(5000)
    labels = (rng.random(5000) < probs).astype(int)  # calibrated by construction
    points = reliability_curve(labels, probs)
    assert sum(c for _, _, c in points) == 5000 and len(points) == 10
    assert all(abs(p - o) < 0.05 for p, o, _ in points)
    ece = sum(c * abs(p - o) for p, o, c in points) / 5000
    assert ece == pytest.approx(expected_calibration_error(labels, probs))
    plot_reliability({"calibrated": (labels, probs)}, tmp_path / "r.png")
    assert (tmp_path / "r.png").stat().st_size > 0
