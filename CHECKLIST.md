# Progress Checklist

Tracks [Revised_Build_Plan.md](Revised_Build_Plan.md). Last updated **15 Dec 2026** (commit `9cb1c72`).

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
| 1 | Kaggle account ✅. Import the **regenerated** `01_baselines_kaggle.ipynb` (pre-flight fixes: punkt_tab, pinned MiniCheck/LettuceDetect, version guard); add `HF_TOKEN` secret + accept LLM-AggreFact terms once the HF limit resets | You | Everything on GPU |
| 2 | Run `notebooks/01_baselines_kaggle.ipynb` on a T4 (HHEM + MiniCheck on LLM-AggreFact) and download the results JSON | You | **Week-1 gate**, table v0 |
| ~~3~~ | ~~Add AlignScore scorer, GPU-memory logging and answer-completeness metric~~ ✅ done 15 Dec | Claude | |
| 4 | Practice round (`labels/labels_practice.csv`) with the second labeller, then label `labels/labels_main.csv` blind, following `docs/LABELLING_GUIDE.md` | You | Defensible milestone |
| 5 | Second labeller: practice round, then `labels/labels_second.csv` (36 questions) alone; then `eval_chatbot.py agree` | You | Defensible milestone |
| 6 | Run `scripts/evaluate.py` on full baseline scores and look at the error breakdown | Claude + You | **Week-5 gate** |

Don't spend GPU time on `02_train_kaggle.ipynb` until #2 and #6 pass.

---

## Phase summary

| Phase | Avg rating | State |
|---|---|---|
| Week 0 Setup | 3.8 | Kaggle account made, licences checked; HF token pending |
| Phase 1 Weeks 1–4 | 3.4 | Code is mostly there; **no full-scale results yet** |
| Phase 2 Week 5 | 2.8 | All 7 claim tags done; breakdown on real baseline scores still to run |
| Phase 3 Weeks 6–9 | 2.6 | Dataset done; hard negatives off-plan; nothing trained |
| Phase 4 Weeks 10–12 | 1.3 | Report skeleton drafted |

---

## Week 0: Setup

- [x] **5** Git repo inside the project folder, not the home directory
- [x] **4** Disk rule: `data/`, `results/`, `models/` gitignored (raw RAGTruth is still on the laptop, but it's small)
- [ ] **2** Accounts: Kaggle ✅; HF Hub token + LLM-AggreFact terms pending (HF daily limit); W&B unconfirmed
- [x] **4** Licences checked (`docs/LICENCES.md`): all fine for non-commercial use; LLM-AggreFact is CC BY-ND (no modified copies), keep RAGTruth-derived data private. *(confirm to make it 5)*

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
- [x] **4** AlignScore base/large: reference `nli_sp` inference reimplemented (the package no longer installs), official pinned checkpoints. Base on CPU: sanity 10/10; 100 RAGTruth sentences AUROC 0.872, BAcc@0.5 0.780, 610 ms/claim. Faithfulness to the reference is checked against the leaderboard on Kaggle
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
- [x] **4** 100-question test set (50 answerable, 25 number-heavy, 25 unanswerable): run on CPU with HHEM, 566 sentences; replies cut at the token limit are trimmed to whole sentences; blind sheets in `labels/`. Re-run with the final verifier later
- [ ] **1** You label all 100
- [ ] **3** Second labeller on 36 questions + Cohen's kappa: blind sheets (`eval_chatbot.py sheets`), `docs/LABELLING_GUIDE.md`, practice round, sid-based `agree`; no labeller yet
- [ ] **3** Measure with vs without verifier: unsupported rate, wrongly removed, latency, answer completeness (gold-answer recall: alone / shown / unflagged): all coded, never run
- [ ] **1** ✅ **MILESTONE:** first headline sentence written with real numbers

## Week 5: Error analysis

- [x] **5** Claim tagging: number, date, entity, negation, long document, long claim (`halludet/errors.py`, tested; all tags run on 31k real test claims in 24 s)
- [x] **5** Table-derived (JSON short values, infobox / table rows) and multi-chunk (≥20% of the claim's words only outside its best 400-token chunk) tags; spot-checked on real claims: 55% of RAGTruth Data2txt and 9% of ClaimVerify are table-derived, 0–8% multi-chunk
- [ ] **2** Baseline errors broken down by tag: only a stress test so far (HHEM catches 44% of number edits vs 83% of negation edits)
- [ ] **1** One-paragraph problem statement: "Off-the-shelf detectors miss X"
- [ ] **1** **GATE:** clear gap → Phase 3; no gap → skip to week 10

## Week 6: Training dataset (S4)

- [x] **5** RAGTruth train → 41.4k train / 11.0k dev / 18.5k test sentences; split by document
- [x] **5** Zero documents shared between train and test
- [x] **5** Shortcut checks: length-only 0.52 (fine), claim-only TF-IDF 0.68 on RAGTruth → AggreFact made the main measure
- [x] **5** Leakage check vs LLM-AggreFact dev/test + RAGTruth test (`scripts/check_leakage.py`, 8-gram overlap): found 19 AggreFact-CNN test docs = RAGTruth CNN/DM training articles; 28 training docs dropped (`configs/exclude_train_docs.json`); re-check: 0 leaked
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
- [ ] **3** Reliability diagram: `calibration.plot_reliability` + `evaluate.py --reliability` (before/after temperature fit on dev), tested; real diagram pending

## Week 10: Swap in the trained model

- [ ] **1** Trained model in the shared package; parity re-run; harness through HTTP (`HTTPScorer` is ready)
- [ ] **1** Chatbot test set re-run → results table **v2**
- [ ] **1** Final table: chatbot alone vs + best off-the-shelf vs + yours vs + LLM judge (quality, latency, cost)

## Week 11: Stretch (pick at most one)

- [ ] **1** Span highlighting (S8)
- [ ] **1** Hinglish evaluation slice
- [ ] **1** HF Hub model card

## Week 12: Report and viva

- [ ] **2** Report: problem → baselines → error analysis → fix → system results → limitations. Skeleton in `docs/REPORT.md` with settled sections written, results as [RESULT] placeholders
- [ ] **2** Prepared answers: "Why not HHEM/MiniCheck?", "What's novel?", "How do you know the labels are right?", "What if retrieval was wrong?" (drafted in the report appendix; need results)
