"""Before/after test of the chatbot: how many unsupported sentences reach the user
with and without the verifier.

Step 1 runs the questions and writes a CSV with one row per answer sentence:
    python scripts/eval_chatbot.py run --n 50 --out results/chatbot_eval.csv
Step 2: open the CSV and fill the `label` column by hand (1 = supported by the
sources, 0 = not). Ideally a second person labels a sample too.
Step 3 computes the metrics:
    python scripts/eval_chatbot.py score results/chatbot_eval.csv
"""
import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Questions the mini-Wikipedia corpus can't answer, to test "not in the sources" behaviour.
UNANSWERABLE = [
    "What is the population of Pune according to the 2011 census?",
    "Who won the 2022 FIFA World Cup?",
    "What year was the Python programming language first released?",
    "How tall is the Burj Khalifa?",
    "Who is the current CEO of Tesla?",
    "What is the boiling point of ethanol in Celsius?",
    "When did India launch the Chandrayaan-3 mission?",
    "How many moons does Neptune have?",
    "Who wrote the novel Midnight's Children?",
    "What is the capital of Bhutan?",
]
FIELDS = ["qid", "kind", "question", "gold_answer", "action", "in_baseline", "in_final",
          "flagged", "score", "sentence", "label", "verify_seconds", "sources"]


def run(n, out, config_path, policy, seed):
    from datasets import load_dataset

    from halludet.rag import Generator, RAGBot, Retriever, load_mini_wikipedia
    from halludet.verifier import Verifier, VerifierConfig

    qa = load_dataset("rag-datasets/rag-mini-wikipedia", "question-answer", split="test")
    picked = random.Random(seed).sample(range(len(qa)), n)
    questions = [("answerable", qa[i]["question"], qa[i]["answer"]) for i in picked]
    questions += [("unanswerable", q, "") for q in UNANSWERABLE]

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


def score(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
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

    print(f"unsupported sentences, chatbot alone:          {rate(baseline)}")
    print(f"unsupported among unflagged, with verifier:    {rate(trusted)}")
    if unsupported_final:
        caught = sum(r["flagged"] == "1" for r in unsupported_final) / len(unsupported_final)
        print(f"unsupported sentences caught (flagged):        {100 * caught:.1f}%")
    if supported_final:
        false_alarm = sum(r["flagged"] == "1" for r in supported_final) / len(supported_final)
        print(f"correct sentences wrongly flagged/removed:     {100 * false_alarm:.1f}%")
    print(f"actions: {actions}")
    print(f"mean verification time per question: {sum(verify_s) / len(verify_s):.2f} s")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--n", type=int, default=50, help="answerable questions to sample")
    r.add_argument("--out", default="results/chatbot_eval.csv")
    r.add_argument("--config", help="verifier config JSON (default: HHEM, threshold 0.5)")
    r.add_argument("--policy", choices=["highlight", "remove"], default="highlight")
    r.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("path")
    a = p.parse_args()
    if a.cmd == "run":
        run(a.n, a.out, a.config, a.policy, a.seed)
    else:
        score(a.path)


if __name__ == "__main__":
    main()
