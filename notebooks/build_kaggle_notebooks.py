"""Generate the Kaggle notebooks from the local code.

    python notebooks/build_kaggle_notebooks.py

Each notebook is self-contained: it writes the local halludet package and scripts into
the Kaggle session with %%writefile, so no GitHub repo is needed. Re-run this after
changing the code and upload the regenerated notebooks.

Kaggle settings for both: Accelerator = GPU T4 x1, Internet = on, and an
Add-ons -> Secrets entry named HF_TOKEN (Hugging Face read token).
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def setup_cells(extra_pip=""):
    files = sorted(ROOT.glob("halludet/**/*.py")) + sorted(ROOT.glob("scripts/*.py"))
    dirs = sorted({str(p.relative_to(ROOT).parent) for p in files})
    cells = [code(f"!pip install -q pysbd {extra_pip}".strip()),
             md("## Write the project code (generated from the local repo)"),
             code("!mkdir -p " + " ".join(dirs))]
    for path in files:
        rel, text = path.relative_to(ROOT), path.read_text()
        cells.append(code(f"%%writefile {rel}\n{text}") if text.strip() else code(f"!touch {rel}"))
    cells.append(code("from kaggle_secrets import UserSecretsClient\n"
                      "from huggingface_hub import login\n"
                      "login(UserSecretsClient().get_secret('HF_TOKEN'))"))
    return cells


def baselines_notebook():
    return [
        md("# Step 1–2 check: baselines on LLM-AggreFact\n\n"
           "Runs HHEM-2.1-open and three MiniCheck models through the `halludet` harness "
           "(no extra chunking, so the numbers are comparable with the leaderboard). "
           "**Gate:** each model's mean balanced accuracy should be within about 1 point of "
           "https://llm-aggrefact.github.io. If not, the harness has a bug.\n\n"
           "Scores are cached in `/kaggle/working/scores`, so a crashed run resumes."),
        *setup_cells('"minicheck @ git+https://github.com/Liyan06/MiniCheck.git@main"'),
        md("## Load the data"),
        code("from halludet.eval.datasets import load_aggrefact\n"
             "from halludet.eval.harness import evaluate, format_table\n"
             "dev, test = load_aggrefact('dev'), load_aggrefact('test')\n"
             "print(len(dev), len(test))\n\n"
             "results = {}\n\n"
             "def run(make_scorer):\n"
             "    import gc, torch\n"
             "    scorer = make_scorer()\n"
             "    r = evaluate(scorer, dev, test, out_dir='/kaggle/working/results',\n"
             "                 cache_dir='/kaggle/working/scores')\n"
             "    results[scorer.name] = r\n"
             "    print(format_table(r))\n"
             "    del scorer; gc.collect(); torch.cuda.empty_cache()"),
        md("## Sanity check before spending quota\nHHEM runs its own remote code, which may not "
           "match Kaggle's transformers version. Stop here if fewer than 9 of 10 are right."),
        code("from halludet.eval.sanity import SANITY_EXAMPLES\n"
             "from halludet.scorers.hhem import HHEMScorer\n"
             "_s = HHEMScorer()\n"
             "_p = _s.score([e.document for e in SANITY_EXAMPLES], [e.claim for e in SANITY_EXAMPLES])\n"
             "_ok = sum((p >= 0.5) == bool(e.label) for e, p in zip(SANITY_EXAMPLES, _p))\n"
             "for e, p in zip(SANITY_EXAMPLES, _p): print(f'{p:.3f}  label={e.label}  {e.claim}')\n"
             "assert _ok >= 9, f'only {_ok}/10 sanity examples correct: HHEM is not loading properly'\n"
             "del _s"),
        md("## HHEM-2.1-open\nDocuments are cut to 1,500 words, so expect lower scores on "
           "ClaimVerify, ExpertQA and Wice."),
        code("run(HHEMScorer)"),
        md("## MiniCheck\nRun them one at a time if you're short on quota."),
        code("from halludet.scorers.minicheck import MiniCheckScorer\n"
             "run(lambda: MiniCheckScorer('roberta-large'))"),
        code("run(lambda: MiniCheckScorer('deberta-v3-large'))"),
        code("run(lambda: MiniCheckScorer('flan-t5-large'))"),
        md("## Summary\nDownload `baselines_v0.zip` from the Output panel."),
        code("for name, r in results.items():\n"
             "    print(f\"{name:<28} dev-tuned {r['mean_balanced_accuracy']:.3f}   \"\n"
             "          f\"@0.5 {r['mean_balanced_accuracy_at_0.5']:.3f}   \"\n"
             "          f\"{1000 * r['seconds_per_claim']:.1f} ms/claim\")"),
        code("!cd /kaggle/working && zip -qr baselines_v0.zip results scores && ls -lh baselines_v0.zip"),
    ]


def training_notebook():
    return [
        md("# Train and evaluate the verifier\n\n"
           "1. Build sentence-level training data from RAGTruth (+ rule-based hard negatives).\n"
           "2. Fine-tune DeBERTa-v3-base (from an NLI checkpoint), about 1 hour on a T4.\n"
           "3. Compare it with HHEM and the untuned NLI model on RAGTruth test sentences and "
           "on LLM-AggreFact (RAGTruth subset excluded, since we trained on RAGTruth).\n"
           "4. Calibrate it and download `verifier.zip` (model + config) for the local app.\n\n"
           "**Stop rule from the plan:** if the fine-tuned model doesn't beat the best baseline by "
           "more than seed-to-seed variation, keep the baseline in the app and report that honestly."),
        *setup_cells(),
        md("## 1. Training data"),
        code("!mkdir -p data/ragtruth && cd data/ragtruth && "
             "for f in response.jsonl source_info.jsonl; do "
             "wget -q https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/$f; done\n"
             "!python scripts/build_training_data.py"),
        md("## 2. Fine-tune\nIf the loss becomes NaN, add `--no-fp16`. For the seed-variance check, "
           "rerun with `--seed 1` and `--seed 2` into different `--out` folders."),
        code("!python scripts/train.py --out models/verifier-base --epochs 2 --batch-size 16"),
        md("## 3. Evaluate on RAGTruth test sentences\nSame chunking for every model. The error "
           "breakdown shows which claim types each model misses."),
        code("!python scripts/evaluate.py --scorer models/verifier-base --data ragtruth"),
        code("!python scripts/evaluate.py --scorer hhem --data ragtruth"),
        code("!python scripts/evaluate.py --scorer nli --data ragtruth"),
        md("## 4. Evaluate on LLM-AggreFact (without its RAGTruth subset)\n"
           "`--top-k 5` bounds the cost on very long documents."),
        code("!python scripts/evaluate.py --scorer models/verifier-base --data aggrefact --exclude-ragtruth --top-k 5"),
        code("!python scripts/evaluate.py --scorer hhem --data aggrefact --exclude-ragtruth --top-k 5"),
        md("## 5. Calibrate and package\nThe config's `scorer` path is relative, so unzip "
           "`verifier.zip` in the project root and run `python app.py --config configs/verifier.json`."),
        code("!python scripts/calibrate.py --scorer models/verifier-base --out configs/verifier.json"),
        code("!rm -rf models/verifier-base/checkpoint-* && "
             "zip -qr /kaggle/working/verifier.zip models/verifier-base configs/verifier.json && "
             "zip -qr /kaggle/working/results.zip results && ls -lh /kaggle/working/*.zip"),
    ]


for name, cells in [("01_baselines_kaggle", baselines_notebook()), ("02_train_kaggle", training_notebook())]:
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    out = ROOT / "notebooks" / f"{name}.ipynb"
    nbf.write(nb, out)
    print(f"wrote {out} ({len(cells)} cells)")
