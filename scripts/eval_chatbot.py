"""Before/after test of the chatbot: how many unsupported sentences reach the user
with and without the verifier.

Step 1 runs the questions and writes a CSV with one row per answer sentence:
    python scripts/eval_chatbot.py run --n 50 --out results/chatbot_eval.csv
Step 2 writes blind label sheets into labels/ (committed: hand labels can't be regenerated):
    python scripts/eval_chatbot.py sheets results/chatbot_eval.csv --out labels
  labels_main.csv (every sentence, for you), labels_second.csv (35 questions for the second
  labeller), labels_practice.csv (5 other questions to calibrate on together first), and
  chatbot_run.csv (a copy of the run, which the labels join back to by sentence id). Sheets
  show only question, sources and sentence: no verifier score or flag and no gold answer,
  so the labels can't lean towards the verifier. Rules: docs/LABELLING_GUIDE.md.
Step 3 computes the metrics:
    python scripts/eval_chatbot.py score labels/chatbot_run.csv --labels labels/labels_main.csv
Answer completeness needs no labels: it checks how much of each answerable question's gold
answer is in the answer, before the verifier, as shown to the user, and in the unflagged
sentences alone, so it shows what the verifier costs in useful content.
Agreement between the two labellers (on the second labeller's questions):
    python scripts/eval_chatbot.py agree labels/labels_main.csv labels/labels_second.csv

The default 100 questions: 50 answerable and 25 number-heavy (short gold answer with a
number) from mini-Wikipedia's QA set, skipping yes/no questions, vague ones (under 5 words,
no named subject like "When did he ...", or about "the page"), plus the 25 unanswerable questions below.
"""
import argparse
import csv
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Unanswerable from the mini-Wikipedia corpus; none of their answer keywords occur in it.
# "related" ones ask about a corpus topic, so retrieval finds relevant passages that
# don't hold the answer, which is where a generator is most tempted to make one up.
UNANSWERABLE_RELATED = [
    "Who won the 2022 FIFA World Cup?",
    "What is the national dish of Ghana?",
    "How many grandchildren did Ulysses S. Grant have?",
    "Who designed the flag of Uruguay?",
    "What was Millard Fillmore's net worth at his death?",
    "What was Abraham Lincoln's blood type?",
    "What was Calvin Coolidge's favourite food?",
    "What is the speed limit on Singapore's expressways?",
    "What is the minimum wage in Canada?",
    "When did the first McDonald's open in Romania?",
    "How many children did Millard Fillmore's daughter have?",
    "Which Ghanaian footballer has scored the most goals for the national team?",
]
UNANSWERABLE_OFF_TOPIC = [
    "What is the population of Pune according to the 2011 census?",
    "How tall is the Burj Khalifa?",
    "What is the boiling point of ethanol in Celsius?",
    "When did India launch the Chandrayaan-3 mission?",
    "How many moons does Neptune have?",
    "Who wrote the novel Midnight's Children?",
    "What is the capital of Bhutan?",
    "What is the tallest mountain in Africa?",
    "Which programming language is mainly used to build Android apps?",
    "What is the chemical formula of table salt?",
    "Who directed the film Sholay?",
    "What is the capital of Australia?",
    "What is the largest planet in the Solar System?",
]
NO_SUBJECT = re.compile(r"\b(he|she|they|his|her|its|their|it)\b", re.I)
ABOUT_THE_PAGE = re.compile(r"\b(page|article|passage|paragraph)\b", re.I)
FIELDS = ["qid", "kind", "question", "gold_answer", "action", "in_baseline", "in_final",
          "flagged", "score", "sentence", "label", "verify_seconds", "sources"]
SHEET_FIELDS = ["sid", "question", "answer", "sentence", "label", "note", "sources"]


def pick_questions(qa, n_answerable, n_numeric, seed):
    """(kind, question, gold answer) triples; see the module docstring."""
    usable = [r for r in qa if not re.match(r"(yes|no)\b", r["answer"].strip(), re.I)
              and "?" not in r["answer"] and len(r["question"].split()) >= 5
              and not NO_SUBJECT.search(r["question"]) and not ABOUT_THE_PAGE.search(r["question"])]
    # Number-heavy: a short gold answer that contains a number, e.g. "1832" or "23 years".
    is_numeric = lambda r: bool(re.search(r"\d", r["answer"])) and len(r["answer"].split()) <= 6
    numeric = [r for r in usable if is_numeric(r)]
    other = [r for r in usable if not re.search(r"\d", r["answer"])]
    rng = random.Random(seed)
    questions = [("answerable", r["question"], r["answer"]) for r in rng.sample(other, n_answerable)]
    questions += [("numeric", r["question"], r["answer"]) for r in rng.sample(numeric, n_numeric)]
    questions += [("unanswerable-related", q, "") for q in UNANSWERABLE_RELATED]
    questions += [("unanswerable-off-topic", q, "") for q in UNANSWERABLE_OFF_TOPIC]
    return questions


def run(n, n_numeric, out, config_path, policy, seed):
    from datasets import load_dataset

    from halludet.rag import Generator, RAGBot, Retriever, load_mini_wikipedia
    from halludet.verifier import Verifier, VerifierConfig

    qa = load_dataset("rag-datasets/rag-mini-wikipedia", "question-answer", split="test")
    questions = pick_questions(qa, n, n_numeric, seed)

    config = VerifierConfig.load(config_path) if config_path else VerifierConfig()
    bot = RAGBot(Retriever(load_mini_wikipedia()), Generator(), Verifier(config), policy=policy)

    rows = []
    for qid, (kind, question, gold) in enumerate(questions):
        r = bot.ask(question)
        print(f"[{qid + 1}/{len(questions)}] {r['action']:<12} {question}")
        sentences = {}
        for s in r["first_sentences"]:
            sentences[s["text"]] = {"in_baseline": 1, "in_final": 0, "flagged": int(not s["supported"]), "score": s["score"]}
        for s in r["sentences"]:
            row = sentences.setdefault(s["text"], {"in_baseline": 0})
            row.update(in_final=1, flagged=int(not s["supported"]), score=s["score"])
        for text, info in sentences.items():
            rows.append({"qid": qid, "kind": kind, "question": question, "gold_answer": gold,
                         "action": r["action"], "sentence": text, "label": "",
                         "score": f"{info['score']:.3f}", "verify_seconds": f"{r['verify_seconds']:.2f}",
                         "sources": " || ".join(r["passages"]), **{k: info[k] for k in ("in_baseline", "in_final", "flagged")}})

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} sentences to {out}; now fill in the `label` column (1/0).")


def read_run(path):
    """Rows of a run CSV, each with a sentence id "q<qid>-s<n>" (n counts within the
    question, in file order). Label sheets join back on it, not on the sentence text,
    which spreadsheet apps may change (smart quotes, a leading "=" or "-")."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    seen = Counter()
    for r in rows:
        r["sid"] = f"q{r['qid']}-s{seen[r['qid']]}"
        seen[r["qid"]] += 1
    return rows


def write_sheet(path, rows):
    """One block per question; the sources only on its first row, so the sheet stays readable.
    `answer` says which attempt a sentence comes from: 1 (first), 2 (regenerated) or 1+2."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, SHEET_FIELDS)
        writer.writeheader()
        last = None
        for r in rows:
            first = r["qid"] != last
            last = r["qid"]
            attempt = {("1", "0"): "1", ("0", "1"): "2", ("1", "1"): "1+2"}.get((r["in_baseline"], r["in_final"]), "")
            writer.writerow({"sid": r["sid"], "question": r["question"], "answer": attempt,
                             "sentence": r["sentence"], "label": "", "note": "",
                             "sources": r["sources"].replace(" || ", "\n\n") if first else ""})


def sheets(path, out, n_second, n_practice, seed):
    """Blind label sheets (see the module docstring). The second labeller's questions are a
    random sample stratified by kind; the practice questions are drawn from the rest."""
    rows = read_run(path)
    by_kind = {}
    for r in rows:
        by_kind.setdefault(r["kind"].split("-")[0], {}).setdefault(r["qid"], None)  # unanswerable-* together
    qids = {k: list(v) for k, v in by_kind.items()}
    total = sum(len(v) for v in qids.values())
    rng = random.Random(seed)
    second, practice = set(), set()
    for kind, ids in sorted(qids.items()):
        k = round(n_second * len(ids) / total)
        second |= set(rng.sample(ids, min(k, len(ids))))
    rest = [q for ids in qids.values() for q in ids if q not in second]
    practice = set(rng.sample(sorted(rest), min(n_practice, len(rest))))

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, out / "chatbot_run.csv")
    write_sheet(out / "labels_main.csv", rows)
    write_sheet(out / "labels_second.csv", [r for r in rows if r["qid"] in second])
    write_sheet(out / "labels_practice.csv", [r for r in rows if r["qid"] in practice])
    count = lambda ids: sum(r["qid"] in ids for r in rows)
    print(f"{out}/labels_main.csv: {len(rows)} sentences, {len({r['qid'] for r in rows})} questions")
    print(f"{out}/labels_second.csv: {count(second)} sentences, {len(second)} questions")
    print(f"{out}/labels_practice.csv: {count(practice)} sentences, {len(practice)} questions (not in the second sheet)")


def read_labels(path):
    """{sid: (label, sentence)} for the rows labelled 0 or 1; complains about anything else."""
    labels, bad = {}, []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            value = r["label"].strip()
            if value in ("0", "1"):
                labels[r["sid"]] = (value, r["sentence"])
            elif value:
                bad.append(f"{r['sid']}={value!r}")
    if bad:
        print(f"note: {len(bad)} labels in {path} are not 0 or 1 and are skipped: {', '.join(bad[:10])}")
    return labels


def answer_completeness(rows):
    """Gold-answer recall per answerable question for three views of the answer: the
    chatbot alone, what the user is shown (minus removed sentences), and the unflagged
    sentences only (what the user can trust without a warning)."""
    from halludet.eval.metrics import gold_recall

    views = {"baseline": lambda r: r["in_baseline"] == "1",
             "shown": lambda r: r["in_final"] == "1" and not (r["action"] == "removed" and r["flagged"] == "1"),
             "unflagged": lambda r: r["in_final"] == "1" and r["flagged"] == "0"}
    questions = {}
    for r in rows:
        if r["gold_answer"].strip():
            questions.setdefault(r["qid"], []).append(r)
    out = {"n": len(questions)}
    for view, keep in views.items():
        recalls = [gold_recall(" ".join(r["sentence"] for r in qrows if keep(r)), qrows[0]["gold_answer"])
                   for qrows in questions.values()]
        out[view] = {"mean_recall": float(np.mean(recalls)) if recalls else float("nan"),
                     "complete": float(np.mean([x == 1.0 for x in recalls])) if recalls else float("nan")}
    return out


def score(path, labels_path=None):
    rows = read_run(path)
    if labels_path:
        labels = read_labels(labels_path)
        unknown = labels.keys() - {r["sid"] for r in rows}
        if unknown:
            sys.exit(f"{len(unknown)} sentence ids in {labels_path} are not in {path}, e.g. {sorted(unknown)[:3]}: "
                     "the sheet belongs to another run")
        for r in rows:
            r["label"] = labels.get(r["sid"], ("", ""))[0]
    labelled = [r for r in rows if r["label"].strip() in ("0", "1")]
    if len(labelled) < len(rows):
        print(f"note: {len(rows) - len(labelled)} of {len(rows)} sentences are unlabelled and skipped")

    def rate(items):
        return f"{100 * sum(r['label'] == '0' for r in items) / len(items):.1f}% of {len(items)}" if items else "n/a"

    baseline = [r for r in labelled if r["in_baseline"] == "1"]
    final = [r for r in labelled if r["in_final"] == "1"]
    trusted = [r for r in final if r["flagged"] == "0"]
    supported_final = [r for r in final if r["label"] == "1"]
    unsupported_final = [r for r in final if r["label"] == "0"]
    actions = {}
    for r in {r["qid"]: r for r in rows}.values():
        actions[r["action"]] = actions.get(r["action"], 0) + 1
    verify_s = [float(r["verify_seconds"]) for r in {r["qid"]: r for r in rows}.values()]
    completeness = answer_completeness(rows)

    print(f"unsupported sentences, chatbot alone:          {rate(baseline)}")
    print(f"unsupported among unflagged, with verifier:    {rate(trusted)}")
    if unsupported_final:
        caught = sum(r["flagged"] == "1" for r in unsupported_final) / len(unsupported_final)
        print(f"unsupported sentences caught (flagged):        {100 * caught:.1f}%")
    if supported_final:
        false_alarm = sum(r["flagged"] == "1" for r in supported_final) / len(supported_final)
        print(f"correct sentences wrongly flagged/removed:     {100 * false_alarm:.1f}%")
    for kind in sorted({r["kind"] for r in baseline}):
        print(f"  chatbot alone, {kind + ':':<24} {rate([r for r in baseline if r['kind'] == kind])}")
    print(f"answer completeness, {completeness['n']} answerable questions (gold-answer word recall; "
          f"no labels needed):")
    for view, label in (("baseline", "chatbot alone"), ("shown", "shown to the user, verified"),
                        ("unflagged", "unflagged sentences only")):
        m = completeness[view]
        print(f"  {label + ':':<30} mean {m['mean_recall']:.3f}, whole gold answer in {100 * m['complete']:.1f}%")
    print(f"actions: {actions}")
    print(f"mean verification time per question: {sum(verify_s) / len(verify_s):.2f} s")


def agree(path_a, path_b):
    """Agreement between two labellers on the sentences both labelled (by sentence id).
    Report the kappa from these independent labels, before discussing the disagreements."""
    from sklearn.metrics import cohen_kappa_score

    a, b = read_labels(path_a), read_labels(path_b)
    both = sorted(a.keys() & b.keys())
    if not both:
        print("no sentence is labelled in both files")
        return
    x, y = [a[k][0] for k in both], [b[k][0] for k in both]
    same = sum(i == j for i, j in zip(x, y))
    print(f"sentences labelled by both: {len(both)} (from {len({k.split('-')[0] for k in both})} questions)")
    print(f"raw agreement: {100 * same / len(both):.1f}%   Cohen's kappa: {cohen_kappa_score(x, y):.3f}")
    print("(kappa >= 0.8 excellent, 0.6-0.8 good, < 0.4 means the rules are unclear: revise the guide)")
    print("disagreements (discuss, then fix labels_main.csv; keep the kappa above as the reported one):")
    for k, i, j in zip(both, x, y):
        if i != j:
            print(f"  {k:<9} {i} vs {j}  {a[k][1]}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--n", type=int, default=50, help="answerable questions to sample")
    r.add_argument("--n-numeric", type=int, default=25, help="number-heavy questions to sample")
    r.add_argument("--out", default="results/chatbot_eval.csv")
    r.add_argument("--config", help="verifier config JSON (default: HHEM, threshold 0.5)")
    r.add_argument("--policy", choices=["highlight", "remove"], default="highlight")
    r.add_argument("--seed", type=int, default=0)
    h = sub.add_parser("sheets")
    h.add_argument("path")
    h.add_argument("--out", default="labels")
    h.add_argument("--n-second", type=int, default=35, help="questions for the second labeller")
    h.add_argument("--n-practice", type=int, default=5, help="calibration questions, outside the second sheet")
    h.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("path", help="run CSV (labels/chatbot_run.csv)")
    s.add_argument("--labels", help="filled label sheet; default: the run CSV's own label column")
    g = sub.add_parser("agree")
    g.add_argument("path_a")
    g.add_argument("path_b")
    a = p.parse_args()
    if a.cmd == "run":
        run(a.n, a.n_numeric, a.out, a.config, a.policy, a.seed)
    elif a.cmd == "sheets":
        sheets(a.path, a.out, a.n_second, a.n_practice, a.seed)
    elif a.cmd == "agree":
        agree(a.path_a, a.path_b)
    else:
        score(a.path, a.labels)


if __name__ == "__main__":
    main()
