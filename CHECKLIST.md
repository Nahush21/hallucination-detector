# Progress Checklist

Tracks [Revised_Build_Plan.md](Revised_Build_Plan.md). Last updated **15 Dec 2026** (commit `2c3abda`).

**Rating** (how finished and proven each item is):

| | Meaning |
|---|---|
| **5** | Done and verified on real data, or fully covered by tests |
| **4** | Done and tested, but only on a small or CPU sample; needs the full-scale run |
| **3** | Code written, never run on real data |
| **2** | Partly done |
| **1** | Not started |

`[x]` = rating 4–5 · `[ ]` = rating 1–3 · **Who:** *You* = needs your accounts, GPU quota or judgement · *Claude* = Claude can do it in this repo

---

## ▶ Do now, in this order

| # | Task | Who | Unblocks |
|---|---|---|---|
| 1 | Confirm Kaggle / HF Hub / W&B accounts and add `HF_TOKEN` as a Kaggle secret | You | Everything on GPU |
| 2 | Run `notebooks/01_baselines_kaggle.ipynb` on a T4 (HHEM + MiniCheck on LLM-AggreFact) and download the results JSON | You | **Week-1 gate**, table v0 |
| ~~3~~ | ~~Add AlignScore scorer, GPU-memory logging and answer-completeness metric~~ ✅ done 15 Dec | Claude | |
| 4 | Run `scripts/eval_chatbot.py run`, then label all 100 questions in `results/chatbot_eval.csv` | You | Defensible milestone |
| 5 | Find a second labeller for 30–40 questions; run the agreement command | You | Defensible milestone |
| 6 | Run `scripts/evaluate.py` on full baseline scores and look at the error breakdown | Claude + You | **Week-5 gate** |

Don't spend GPU time on `02_train_kaggle.ipynb` until #2 and #6 pass.

---

## Phase summary

| Phase | Avg rating | State |
|---|---|---|
| Week 0 Setup | 2.8 | Repo fine; accounts and licences unconfirmed |
| Phase 1 Weeks 1–4 | 3.3 | Code is mostly there; **no full-scale results yet** |
| Phase 2 Week 5 | 2.0 | Tagging code only |
| Phase 3 Weeks 6–9 | 2.3 | Dataset done; hard negatives off-plan; nothing trained |
| Phase 4 Weeks 10–12 | 1.0 | Not started |

---

## Week 0: Setup

- [x] **5** Git repo inside the project folder, not the home directory
- [x] **4** Disk rule: `data/`, `results/`, `models/` gitignored (raw RAGTruth is still on the laptop, but it's small)
- [ ] **1** Kaggle, HF Hub and W&B accounts *(unverified; tick when confirmed)*
- [ ] **1** Licences checked for RAGTruth, HaluEval, LLM-AggreFact sources, HHEM, MiniCheck

## Week 1: Evaluation harness (S1)

- [x] **4** LLM-AggreFact and RAGTruth converters with field/label asserts (tested; AggreFact never loaded at full size)
- [x] **4** Option to drop AggreFact's RAGTruth subset (`--exclude-ragtruth`)
- [x] **4** Metrics: balanced accuracy, unsupported F1, AUROC, ECE; per dataset; thresholds tuned on dev
- [x] **4** Results JSON with commit, model, seed, timestamp (older runs say `git_commit: unknown`, from before git)
- [x] **5** Dummy-scorer tests: always-supported = 0.5, oracle = 1.0, random AUROC ≈ 0.5
- [ ] **1** **GATE:** HHEM + MiniCheck within ~1 pt of the LLM-AggreFact leaderboard

## Week 2: Baselines (S2)

- [x] **4** HHEM-2.1-open: 0.706 BAcc on 160 RAGTruth sentences (CPU; premises were DeBERTa-sized, before the tokenizer fix)
- [x] **4** DeBERTa NLI: 0.631 BAcc on 160 RAGTruth sentences (CPU)
- [ ] **3** MiniCheck (DeBERTa / RoBERTa / Flan-T5)
- [ ] **3** LettuceDetect (sentence score = 1 − worst token)
- [ ] **3** AlignScore base/large: reference `nli_sp` inference reimplemented (the package no longer installs), official pinned checkpoints; chunking unit-tested, never run on real data
- [ ] **3** LLM judge, Qwen2.5-7B 4-bit: code done, never run, scores not cached to HF Hub
- [ ] **3** Log latency and peak GPU memory per scorer (results JSON, score cache, `format_table`); GPU path runs for the first time on Kaggle
- [ ] **2** Results table **v0**: only the CPU sample table in the README

## Week 3: Splitter and chunker (S3)

- [x] **5** pysbd sentence splitting; tests cover "e.g.", "3.5%", lists, markdown, `[1]` citations
- [x] **5** Chunks of 400 tokens, 128 overlap, in **each scorer's own tokenizer** (`chunk_tokenizer`); coverage + tokenizer tests. HHEM inputs over 512 tokens: 5.4% → 0%
- [x] **4** max vs top2 aggregation (tested; not yet compared on real data)
- [ ] **1** Re-run all baselines through the chunker: results table **v1**
- [ ] **1** Pick the best off-the-shelf scorer for the system

## Week 4: Service, demo and chatbot (S9-lite + S10-lite)

- [x] **5** One shared package used by harness, app and service (`Verifier` is itself a scorer)
- [x] **4** FastAPI `POST /verify`, `POST /score`, `GET /health` (unit tests + real HHEM run)
- [x] **5** Parity test, service vs harness, within 0.001: **PASS** on 200 `/score` + 20 `/verify` examples, max diff 0.0; HTTP overhead +0.04 s/claim (HHEM, CPU)
- [x] **4** Gradio demo: red sentences, best evidence chunk shown
- [x] **4** RAG chatbot, policy: regenerate once, then highlight or remove
- [ ] **3** 100-question test set (50 answerable, 25 number-heavy, 25 unanswerable): script ready, never run
- [ ] **1** You label all 100
- [ ] **2** Second labeller on 30–40 questions + Cohen's kappa (code ✓, no labeller yet)
- [ ] **3** Measure with vs without verifier: unsupported rate, wrongly removed, latency, answer completeness (gold-answer recall: alone / shown / unflagged): all coded, never run
- [ ] **1** ✅ **MILESTONE:** first headline sentence written with real numbers

## Week 5: Error analysis

- [x] **4** Claim tagging: number, date, entity, negation, long document (`halludet/errors.py`, tested)
- [ ] **2** Tags still missing: table-derived, multi-chunk reasoning
- [ ] **2** Baseline errors broken down by tag: only a stress test so far (HHEM catches 44% of number edits vs 83% of negation edits)
- [ ] **1** One-paragraph problem statement: "Off-the-shelf detectors miss X"
- [ ] **1** **GATE:** clear gap → Phase 3; no gap → skip to week 10

## Week 6: Training dataset (S4)

- [x] **5** RAGTruth train → 41.9k train / 10.9k dev / 18.5k test sentences; split by document
- [x] **5** Zero documents shared between train and test
- [x] **5** Shortcut checks: length-only 0.53 (fine), claim-only TF-IDF 0.68 on RAGTruth → AggreFact made the main measure
- [ ] **2** Hash-based overlap check against the **LLM-AggreFact** test set (only checked against RAGTruth test)
- [ ] **1** HaluEval QA, only if it passes the shortcut checks *(optional)*

## Week 7: Targeted hard negatives (S5)

- [ ] **2** Edits for the measured gap type: generic number + negation rules exist (~23% of data), but they weren't chosen from a measured gap
- [ ] **1** Paraphrase positives from the same LLM
- [ ] **1** Verified by a different LLM family + 100 hand checks per edit type; disagreements kept as a hard test set
- [ ] **1** Hard-negative test set from documents never used in training

## Week 8: Fine-tune DeBERTa-v3-base (S6)

- [ ] **3** `finetune.py`: NLI start checkpoint, `truncation="only_first"`, fp16 with NaN guard, `--no-fp16` fallback
- [ ] **1** 6 base runs: ± synthetic data × 3 seeds
- [ ] **1** **STOP RULE:** beats best baseline on the gap slice by more than seed variance, ≤ 1 pt loss overall

## Week 9: Large run + calibration (S6 + S7)

- [ ] **1** DeBERTa-v3-large trained once with the best base config
- [x] **4** Temperature scaling + threshold for target precision (HHEM ECE 0.19 → 0.14 on CPU sample)
- [ ] **2** Aggregation: max / top2 ✓, logistic regression over top-3 ✗
- [ ] **1** Reliability diagram

## Week 10: Swap in the trained model

- [ ] **1** Trained model in the shared package; parity re-run; harness through HTTP (`HTTPScorer` is ready)
- [ ] **1** Chatbot test set re-run → results table **v2**
- [ ] **1** Final table: chatbot alone vs + best off-the-shelf vs + yours vs + LLM judge (quality, latency, cost)

## Week 11: Stretch (pick at most one)

- [ ] **1** Span highlighting (S8)
- [ ] **1** Hinglish evaluation slice
- [ ] **1** HF Hub model card

## Week 12: Report and viva

- [ ] **1** Report: problem → baselines → error analysis → fix → system results → limitations
- [ ] **1** Prepared answers: "Why not HHEM/MiniCheck?", "What's novel?", "How do you know the labels are right?", "What if retrieval was wrong?"
