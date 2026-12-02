# Hallucination Detector — Revised Week-by-Week Plan

Revision of *Hallucination Detector — Step-by-Step Build Guide* (2 Dec 2026), following the LLM Council review.
Step numbers (S1–S10) refer to the original guide; its "how to test" and "merge conflicts" sections still apply.

**Context:** personal portfolio project, no deadline, no grading rules; solo on free Kaggle/Colab T4s. "Weeks" are phases of work, not calendar commitments. The project is already defensible at the end of week 4, and the week-5 and week-8 gates decide whether training is worth doing.

## What changed and why

| Original | Revised | Reason |
|---|---|---|
| Train first (S4–S6), system last (S9–S10) | System first with off-the-shelf scorers, then train | A demo and a before/after number by week 4, even if training never beats existing models |
| Baselines: NLI, HHEM, LLM judge | Add **MiniCheck, AlignScore, LettuceDetect** | Examiners will ask why you didn't compare against these |
| Generic hard negatives | Hard negatives aimed at a gap you've **measured** (week 5) | Fine-tuning has to fix a failure you found, not repeat MiniCheck |
| S5 verified by the S2 baselines | Verified by a model that is **not** a baseline, plus hand checks | The old filter drops exactly the cases the baselines get wrong |
| Every ablation on DeBERTa-large | Ablations on **base**, large trained once | Free-GPU quota |
| S8 span head as "own architecture" | Stretch goal, called "span highlighting" | It's close to LettuceDetect; don't claim novelty |
| p95 < 300 ms, Locust, ONNX int8, Docker | Measured GPU latency + Gradio demo | Not reachable on a free 2-vCPU Space; doesn't prove the idea |
| Hinglish in the S10 test set | Optional evaluation slice only | DeBERTa/HHEM/MiniCheck are English-only; no training data exists |
| You label the S10 set alone | Second labeller on a shared sample, report agreement | A self-labelled number won't hold up |

## The headline claim (fill in the blanks as results arrive)

> A verifier that flags X% of unsupported sentences in RAG answers at 1/N the latency of a 7–8B LLM judge, cutting the chatbot's unsupported-sentence rate from A% to B% while wrongly removing only C% of correct sentences. Fine-tuning targeted at [gap] improves [metric] on that slice by D points over the best off-the-shelf detector.

The second sentence exists only if week 8 passes its gate. Without it, the project still stands on the first sentence plus the error analysis.

---

## Week 0 — Setup (1–2 days)

- `git init` inside `~/AI Model Project` (your home directory is a git repo; don't commit there).
- Accounts: Kaggle (30 GPU-h/week), HF Hub (store datasets, cached scores and checkpoints), W&B.
- **Disk rule:** nothing heavy on the laptop. Data and checkpoints live in Kaggle Datasets / HF Hub repos.
- Check licences for RAGTruth, HaluEval, LLM-AggreFact sources, HHEM and MiniCheck before redistributing anything.

## Phase 1 — Defensible system with off-the-shelf scorers (weeks 1–4)

### Week 1 — Evaluation harness (S1)
- Converters for LLM-AggreFact and the RAGTruth test split into `{document, claim, label, source}`. Assert the label set.
- Exclude or separately report LLM-AggreFact's RAGTruth subset (leakage, since you'll train on RAGTruth later).
- Dev/test split; metrics: balanced accuracy, unsupported-class F1, AUROC, ECE, per dataset. Results JSON with commit hash, model, seed, config id.
- Dummy-scorer tests (always-supported = 0.5 BAcc, oracle = 1.0, random AUROC ≈ 0.5).
- **Gate:** run HHEM-2.1-open and one MiniCheck model; your balanced accuracy is within about 1 point of the published LLM-AggreFact leaderboard. If not, fix the harness before going further.

### Week 2 — Baselines (S2)
- Scorers: DeBERTa NLI, HHEM-2.1-open, MiniCheck (DeBERTa/RoBERTa/Flan-T5 variants), AlignScore, LettuceDetect (sentence score = max over its spans).
- LLM judge: a 7–8B model in 4-bit on a T4. 4-bit changes token probabilities, so state the quantisation in every table. **Run it once over dev+test, cache scores to HF Hub, never run it live.**
- Log latency per claim and GPU memory. Results table **v0**.

### Week 3 — Splitter and chunker (S3)
- pysbd sentences (test "e.g.", "3.5%", lists, quotes, markdown and `[1]` citations, since S10 needs that anyway).
- 400-token chunks, 128 overlap, model's own tokenizer; max vs top-2-mean aggregation; coverage test.
- Re-run the baselines through the chunker: results table **v1**. **Pick the best off-the-shelf scorer** for the system.

### Week 4 — Thin service, demo and chatbot (S9-lite + S10-lite)
- One shared Python package used by harness and service. FastAPI `/verify` + Gradio demo (sentence turns red, with the source chunk shown).
- Parity test: service vs harness on 200 examples, within 0.001.
- RAG chatbot over a fixed document set, small open generator LLM (budget its GPU time; it shares the T4 with the verifier). Policy: regenerate once, then highlight.
- Test set: **100 questions** (answerable, unanswerable, number-heavy). You label all of them; a second person labels 30–40, and you report agreement.
- Measure, with vs without the verifier: unsupported-sentence rate, **correct sentences wrongly removed**, answer completeness, added latency.
- ✅ **Milestone: the project is now defensible.** Write the first headline sentence with real numbers.

## Phase 2 — Find the gap (week 5)

### Week 5 — Error analysis
- Tag every dev/test claim by type: number, date, entity, negation, table-derived, long document (> 2k tokens), multi-chunk reasoning. Rules and regexes are enough.
- Break down the best baselines' errors by tag. Look for a slice where they are clearly worse than average.
- Write a one-paragraph problem statement: "Off-the-shelf detectors miss X; we target X."
- **Gate:**
  - Clear gap found → Phase 3 targets it.
  - No clear gap → skip to week 10, and present the system + error analysis as the contribution (check this against the grading rules from week 0).

## Phase 3 — Targeted training (weeks 6–9)

### Week 6 — Training dataset builder (S4)
- RAGTruth train (+ HaluEval QA only if it passes the shortcut check below). Reuse the week-3 splitter and chunker; most-relevant chunk as premise for both classes.
- Dedupe, balance, split by document, hash-based leakage check against the test sets = zero overlap.
- **Shortcut checks:** length-only logistic regression *and* a claim-only TF-IDF classifier (no premise). If either is well above 0.5, the source has a style shortcut; drop or rebalance it.

### Week 7 — Targeted hard negatives (S5, narrowed)
- Generate edits **only for the gap type** (e.g. numeric/date shifts), plus paraphrase positives from the same LLM.
- Verify with a model that is **not** one of your baselines (a different LLM family), plus hand-check 100 per edit type. Keep the disagreements for a separate hard test set instead of dropping them.
- Build a hard-negative test set from documents never used in training.

### Week 8 — Fine-tune DeBERTa-v3-**base** (S6)
- Start from an NLI checkpoint, merge neutral + contradiction into "unsupported", `truncation="only_first"`.
- T4 has no bf16: use fp16 with loss scaling and watch for NaNs, or fp32 if it overflows.
- Runs: with vs without synthetic data × 3 seeds = 6 base runs.
- **Stop rule:** on the gap slice, does it beat the best off-the-shelf detector by more than seed-to-seed variance, without losing more than about 1 point overall?
  - Yes → week 9.
  - No → report it honestly as a negative result and move to week 10.

### Week 9 — One large run + calibration (S6 + S7)
- Train DeBERTa-v3-large **once** with the best base config (2–3 seeds only if quota allows).
- Aggregation (max / top-k mean / logistic regression over top-3), temperature scaling, thresholds for a target precision on dev, versioned config. ECE before/after, reliability diagram, AUROC unchanged.

## Phase 4 — Integrate and write up (weeks 10–12)

### Week 10 — Swap in the trained model
- Plug it into the shared package, re-run the parity test, the full harness through the HTTP endpoint, and the week-4 chatbot test set: results table **v2** next to all baselines.
- Final headline table: chatbot alone vs + best off-the-shelf verifier vs + your verifier vs + LLM judge (quality, latency, cost).

### Week 11 — Stretch goals (pick at most one) / buffer
- Span highlighting (S8): token head, λ = 0.5, judged against the highlight-every-word baseline; sentence metrics must not drop.
- Hinglish evaluation slice: 50–100 hand-written code-mixed questions, evaluation only, reported as a limitation/finding.
- HF Hub model card for the fine-tuned model.

### Week 12 — Report, demo and viva prep
- Report: problem → baselines → error analysis → targeted fix → system results → limitations (English-only, self-built test set, free-GPU constraints).
- Prepare answers to: "Why not just use HHEM/MiniCheck?", "What is novel?", "How do you know the labels are right?", "What if retrieval was wrong?"

## Compute budget (rough)

| Item | GPU-hours |
|---|---|
| Baselines + chunked runs (weeks 1–3) | 8–12 |
| LLM judge, one cached pass (week 2) | 4–8 |
| Chatbot generation + verification (weeks 4, 10) | 4–6 |
| Synthetic generation (week 7) | 4–8 |
| 6 base runs (week 8) | 10–15 |
| 1–3 large runs + calibration (week 9) | 8–20 |
| **Total** | **≈ 40–70 h, about 2–3 weeks of Kaggle quota** |
