"""Generate notebooks/results.ipynb, the CPU results notebook committed with its outputs.

    python notebooks/build_results_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/results.ipynb

It needs data/train/ from scripts/build_training_data.py. Runs in about 15 minutes on a
laptop CPU because it scores a sample of sentences against their best-matching chunk.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("# Hallucination Detector: results\n\n"
       "Can an off-the-shelf model tell whether a sentence from an LLM's answer is supported by "
       "the source document? This notebook measures two candidates on **RAGTruth** (human-labelled "
       "hallucinations in RAG answers), then uses the better one in the sentence-level verifier "
       "that powers the demo app (`app.py`).\n\n"
       "| Detector | What it is |\n|---|---|\n"
       "| `hhem-2.1-open` | Vectara's hallucination model (Flan-T5-base), built for this task |\n"
       "| `deberta-v3-base-nli` | A general NLI model; P(entailment) used as P(supported) |\n"
       "| constant / random | Floors: a detector must beat these to mean anything |\n\n"
       "**Setup.** Each RAGTruth answer is split into sentences; a sentence is *unsupported* if it "
       "overlaps a human-labelled hallucination span. Each sentence is paired with the document "
       "chunk most similar to it (TF-IDF), the same way for both classes. Thresholds are tuned on "
       "a dev sample and applied unchanged to the test sample; train/dev/test are split by source "
       "document. Sampled sets are class-balanced, so CPU runs stay short. Full-scale runs and the "
       "fine-tuned DeBERTa are in the Kaggle notebooks (`01_baselines_kaggle.ipynb`, "
       "`02_train_kaggle.ipynb`)."),
    code("import sys, random, warnings\n"
         "sys.path.insert(0, '..')\n"
         "warnings.filterwarnings('ignore')\n"
         "import os, torch\ntorch.set_num_threads(os.cpu_count())\nimport numpy as np, pandas as pd, matplotlib.pyplot as plt\n"
         "from sklearn.metrics import roc_curve\n"
         "from transformers.utils import logging as hf_logging\n"
         "hf_logging.set_verbosity_error()\n\n"
         "from halludet.eval.schema import Example\n"
         "from halludet.eval.harness import evaluate, score_examples\n"
         "from halludet.eval.metrics import compute_metrics, expected_calibration_error\n"
         "from halludet.eval.sanity import SANITY_EXAMPLES\n"
         "from halludet.scorers.base import ConstantScorer, RandomScorer\n"
         "from halludet.training_data import read_jsonl, change_number, flip_negation\n"
         "from halludet.errors import error_breakdown, format_breakdown\n"
         "from halludet.calibration import fit_temperature, apply_temperature\n"
         "pd.set_option('display.precision', 3)"),
    md("## 1. Data\nA class-balanced sample of RAGTruth sentences: 60 for dev (threshold tuning, "
       "calibration) and 160 for test."),
    code("N_DEV, N_TEST, SEED = 60, 160, 0\n\n"
         "def sample(path, n, seed=SEED):\n"
         "    rows = [r for r in read_jsonl(path) if r['edit'] == 'none']\n"
         "    rng = random.Random(seed)\n"
         "    picked = []\n"
         "    for label in (0, 1):\n"
         "        picked += rng.sample([r for r in rows if r['label'] == label], n // 2)\n"
         "    rng.shuffle(picked)\n"
         "    return picked\n\n"
         "dev_rows, test_rows = sample('../data/train/dev.jsonl', N_DEV), sample('../data/train/test.jsonl', N_TEST)\n"
         "to_examples = lambda rows: [Example(r['premise'], r['claim'], r['label'], 'ragtruth') for r in rows]\n"
         "dev, test = to_examples(dev_rows), to_examples(test_rows)\n"
         "print(f'dev {len(dev)}, test {len(test)}, test documents {len({r[\"doc_id\"] for r in test_rows})}')\n"
         "ex = next(r for r in test_rows if r['label'] == 0)\n"
         "print('\\nExample unsupported sentence:', ex['claim'])\n"
         "print('Best-matching source chunk:', ex['premise'][:400], '...')"),
    md("## 2. Sanity check\nTen hand-written claims about one paragraph (5 true; 5 false: wrong date, "
       "entity, number, negation, not in source). A working detector should get at least 9."),
    code("from halludet.scorers.hhem import HHEMScorer\n"
         "from halludet.scorers.nli import HFPairScorer\n"
         "hhem = HHEMScorer(max_doc_words=None)\n"
         "nli = HFPairScorer(max_length=320, name='deberta-v3-base-nli')\n"
         "docs, claims = [e.document for e in SANITY_EXAMPLES], [e.claim for e in SANITY_EXAMPLES]\n"
         "sanity = pd.DataFrame({'claim': claims, 'label': [e.label for e in SANITY_EXAMPLES],\n"
         "                       'hhem': hhem.score(docs, claims), 'nli': nli.score(docs, claims)})\n"
         "for m in ('hhem', 'nli'):\n"
         "    print(f'{m}: {((sanity[m] >= 0.5) == sanity.label.astype(bool)).sum()}/10 correct')\n"
         "sanity"),
    md("## 3. Detection results on RAGTruth\nBalanced accuracy (BAcc) is the LLM-AggreFact "
       "leaderboard metric. F1 is for the *unsupported* class, the one we want to catch. "
       "ECE measures how far the scores are from being probabilities."),
    code("results = {}\n"
         "for scorer in [ConstantScorer(1.0), RandomScorer(SEED), nli, hhem]:\n"
         "    results[scorer.name] = evaluate(scorer, dev, test, seed=SEED, out_dir='../results',\n"
         "                                    cache_dir='../results/cache_cpu')\n\n"
         "table = pd.DataFrame({name: {**r['per_source']['ragtruth'],\n"
         "                             'ms_per_sentence': 1000 * r['seconds_per_claim']}\n"
         "                      for name, r in results.items()}).T\n"
         "table = table[['balanced_accuracy', 'balanced_accuracy_at_0.5', 'f1_unsupported', 'auroc',\n"
         "               'ece', 'threshold', 'ms_per_sentence']]\n"
         "table"),
    code("fig, ax = plt.subplots(figsize=(5, 5))\n"
         "labels = np.array([e.label for e in test])\n"
         "for name in ('hhem-2.1-open', 'deberta-v3-base-nli', 'random-seed0'):\n"
         "    r = results[name]\n"
         "    fpr, tpr, _ = roc_curve(1 - labels, 1 - r['scores']['test'])  # positive = unsupported\n"
         "    ax.plot(fpr, tpr, label=f\"{name} (AUROC {r['per_source']['ragtruth']['auroc']:.2f})\")\n"
         "ax.plot([0, 1], [0, 1], 'k:', lw=1)\n"
         "ax.set(xlabel='false alarm rate (supported flagged)', ylabel='hallucinations caught',\n"
         "       title='Catching unsupported sentences (RAGTruth test sample)')\n"
         "ax.legend(loc='lower right'); plt.show()"),
    md("## 4. Where does the best detector fail?\nErrors broken down by claim type. *missed* is the "
       "share of unsupported sentences the detector let through."),
    code("best = max(['hhem-2.1-open', 'deberta-v3-base-nli'], key=lambda n: results[n]['per_source']['ragtruth']['auroc'])\n"
         "r = results[best]\n"
         "print('detector:', best)\n"
         "print(format_breakdown(error_breakdown(test, r['scores']['test'], r['per_source']['ragtruth']['threshold'])))"),
    md("## 5. Stress test: small factual edits\nTake supported test sentences and change one number "
       "or flip one negation. Each edited sentence is now unsupported. How many does each detector "
       "catch at its dev-tuned threshold? This is the kind of subtle error users don't notice."),
    code("rng = random.Random(SEED)\n"
         "edited, per_kind = [], {'number': 0, 'negation': 0}\n"
         "for r in [r for r in test_rows if r['label'] == 1]:\n"
         "    for kind, edit in (('number', change_number), ('negation', flip_negation)):\n"
         "        new = edit(r['claim'], rng)\n"
         "        if new and new != r['claim'] and per_kind[kind] < 30:\n"
         "            per_kind[kind] += 1\n"
         "            edited.append((kind, Example(r['premise'], new, 0, 'edited')))\n"
         "rows = []\n"
         "for name in ('hhem-2.1-open', 'deberta-v3-base-nli'):\n"
         "    scorer = hhem if name == 'hhem-2.1-open' else nli\n"
         "    scores, _ = score_examples(scorer, [e for _, e in edited])\n"
         "    t = results[name]['per_source']['ragtruth']['threshold']\n"
         "    for kind in ('number', 'negation'):\n"
         "        mask = np.array([k == kind for k, _ in edited])\n"
         "        rows.append({'detector': name, 'edit': kind, 'n': int(mask.sum()),\n"
         "                     'caught': float((scores[mask] < t).mean())})\n"
         "pd.DataFrame(rows).pivot(index='detector', columns='edit', values='caught')"),
    md("## 6. Calibration\nThe verifier shows a score per sentence, so the score should mean "
       "something. Temperature scaling is fitted on dev and checked on test."),
    code("dev_labels = np.array([e.label for e in dev])\n"
         "rows = []\n"
         "for name in ('hhem-2.1-open', 'deberta-v3-base-nli'):\n"
         "    s = results[name]['scores']\n"
         "    T = fit_temperature(dev_labels, s['dev'])\n"
         "    rows.append({'detector': name, 'temperature': T,\n"
         "                 'ECE before': expected_calibration_error(labels, s['test']),\n"
         "                 'ECE after': expected_calibration_error(labels, apply_temperature(s['test'], T))})\n"
         "pd.DataFrame(rows).set_index('detector')"),
    md("## 7. The verifier end to end\nThe product: split an answer into sentences, find the best "
       "chunks of the source for each, and flag the ones that aren't supported. This is what the "
       "Gradio app and the RAG chatbot call."),
    code("from halludet.verifier import Verifier, VerifierConfig\n"
         "verifier = Verifier(VerifierConfig(scorer='hhem', threshold=0.5), base_scorer=hhem)\n"
         "source = (\"Marie Curie was born in Warsaw in 1867. She moved to Paris in 1891 to study at the \"\n"
         "          \"Sorbonne. In 1903 she shared the Nobel Prize in Physics with Pierre Curie and Henri \"\n"
         "          \"Becquerel. In 1911 she won a second Nobel Prize, in Chemistry, for discovering polonium \"\n"
         "          \"and radium. She died in 1934.\")\n"
         "answer = (\"Marie Curie was born in Warsaw. She moved to Paris in 1895 to study at the Sorbonne. \"\n"
         "          \"She won the Nobel Prize in Physics in 1903, shared with Pierre Curie and Henri Becquerel. \"\n"
         "          \"She was the first woman to teach at Oxford. Her second Nobel Prize was in Chemistry.\")\n"
         "out = verifier.verify(source, answer)\n"
         "print('answer supported:', out['supported'])\n"
         "pd.DataFrame([{k: s[k] for k in ('text', 'score', 'supported')} for s in out['sentences']])"),
]

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "results.ipynb"
nbf.write(nb, out)
print(f"wrote {out} ({len(cells)} cells)")
