# Catching Unsupported Sentences in RAG Answers

*Draft. Sections marked **[RESULT]** wait for the runs named there; everything else describes
decisions already made and implemented. Structure follows week 12 of `Revised_Build_Plan.md`:
problem → baselines → error analysis → targeted fix → system results → limitations.*

## Headline

> A verifier that flags **[RESULT: X%]** of unsupported sentences in RAG answers at **[RESULT: 1/N]**
> the latency of a 7–8B LLM judge, cutting the chatbot's unsupported-sentence rate from
> **[RESULT: A%]** to **[RESULT: B%]** while wrongly removing only **[RESULT: C%]** of correct sentences.
> *(Second sentence only if the week-8 gate passes:)* Fine-tuning targeted at **[gap]** improves
> **[metric]** on that slice by **[D]** points over the best off-the-shelf detector.

## 1. Problem

A retrieval-augmented (RAG) chatbot answers from documents it retrieved, but it can still state
things those documents don't say. The task here is **grounding verification**: given the
retrieved documents and one sentence of the answer, decide whether the documents support it.
The verifier runs on every answer sentence, so it has to be cheap enough to sit in the
serving path, which rules out calling a large LLM for every sentence.

The system splits an answer into sentences, scores each one against the best-matching document
chunks, calibrates the score to a probability, and flags the sentence when that probability falls
below a threshold. Flagged answers are regenerated once with a stricter prompt; if still flagged,
the unsupported sentences are highlighted (or removed). The UI says "not found in the sources",
not "false", because retrieval can miss a passage that would support a true sentence.

## 2. Data

| Set | Role | Size |
|---|---|---|
| RAGTruth (Niu et al., 2024), sentence level | Training, dev, and a test set | 41.4k train / 11.0k dev / 18.5k test sentences |
| LLM-AggreFact (Tang et al., 2024) | Main benchmark: 11 datasets, dev for thresholds, test for results | 30.4k dev / 29.3k test claims |
| Chatbot test set (ours) | End-to-end before/after test | 100 questions, 566 answer sentences |

**Sentence labels from RAGTruth spans.** A response sentence is unsupported when it overlaps a
hallucination span annotated in RAGTruth.

**Leakage.** Train and dev are split by source document, and models trained on RAGTruth are
evaluated on LLM-AggreFact without its RAGTruth subset. That was not enough: an 8-gram
overlap check (`scripts/check_leakage.py`) found that **19 AggreFact-CNN test documents (25 claims)
are the same CNN articles as RAGTruth CNN/DM training documents**, lowercased and tokenized.
The 28 matching training documents (dev + test matches) are removed from training; the re-check
finds no overlap in any evaluation set. Three AggreFact-CNN documents share 20–28% of their text
with a training article; these are follow-up reports on the same news story, not copies, and stay.

**Shortcut checks.** A logistic regression on claim length alone scores 0.52 balanced accuracy on
dev (no length shortcut). A TF-IDF model that reads only the claim, never the documents, scores
0.68 on RAGTruth test sentences but 0.53 on LLM-AggreFact without RAGTruth: RAGTruth's wording
gives part of the label away (mostly Data2txt, e.g. invented "romantic atmosphere" or "free
wifi"). This is why **LLM-AggreFact, not RAGTruth, is the main yardstick**, and the claim-only
model is reported as a reference row in every table.

## 3. Evaluation method

- **Metrics:** balanced accuracy (main), F1 on the unsupported class, AUROC, expected calibration
  error (ECE), milliseconds per claim, peak GPU memory.
- **Thresholds** are tuned per dataset on dev and applied unchanged to test, following the
  LLM-AggreFact protocol. The mean balanced accuracy averages over datasets, so RAGTruth (56% of
  AggreFact test) doesn't dominate.
- **Long documents** are split into chunks of at most 400 tokens of *each scorer's own
  tokenizer* (128 overlap), leaving room for the claim within 512 tokens; a claim's score is the
  max over chunks. Sizing every model's chunks in DeBERTa tokens put 5.4% of HHEM's inputs over
  its 512-token limit; per-model tokenizers bring this to 0%.
- **Harness check (gate):** HHEM and MiniCheck through our harness must land within about one
  point of their published LLM-AggreFact numbers. **[RESULT: Kaggle run, baselines notebook]**
- **Service parity:** the HTTP service and the harness score 200 RAGTruth test sentences
  identically (max difference 0.0), so system results and benchmark results come from the same code.

## 4. Baselines

| Detector | Type | Notes |
|---|---|---|
| Always "supported", random | Sanity rows | 0.50 balanced accuracy by construction |
| Claim-only TF-IDF | Shortcut reference | Never reads the documents |
| DeBERTa-v3-base NLI | Off-the-shelf NLI | P(entailment) |
| HHEM-2.1-open (Vectara) | Purpose-built detector, Flan-T5-base | Default verifier before fine-tuning |
| MiniCheck: RoBERTa-L, DeBERTa-v3-L, Flan-T5-L | Purpose-built fact checkers | Reference package |
| AlignScore base / large | Alignment model | Reference inference reimplemented (the package no longer installs); official checkpoints |
| LettuceDetect (ModernBERT) | Token-level detector trained on RAGTruth | Compared only without RAGTruth |
| Qwen2.5-7B-Instruct, 4-bit | LLM judge | P("Yes"); run once and cached; quantisation stated in every table |

**Results table v0 (LLM-AggreFact test):** **[RESULT: Kaggle baselines notebook]**

*CPU sanity results so far (not the benchmark):* on 160 class-balanced RAGTruth sentences, HHEM
reaches 0.706 balanced accuracy and 0.785 AUROC; DeBERTa NLI 0.631 and 0.677. AlignScore-base
reaches 0.872 AUROC on a different sample of 100. Temperature scaling lowers HHEM's ECE from 0.19 to 0.14.

## 5. Error analysis

Every claim is tagged by rules (`halludet/errors.py`): number, date, negation, entity,
table-derived (from JSON fields or table / infobox rows), multi-chunk (needs more than one
400-token chunk), long document, long claim. Errors of the best baselines are broken down by tag
to find a slice where they are clearly worse than average.

Early evidence: in a stress test, HHEM catches 83% of flipped negations but only 44% of changed
numbers; and in the chatbot run, HHEM accepted (0.875) an answer that moved a year to the wrong
event (1535 for 1545).

**Breakdown of the best baselines by tag:** **[RESULT: week 5, from the Kaggle scores]**
**Problem statement** ("Off-the-shelf detectors miss X; we target X"): **[RESULT: week 5 gate]**

## 6. Targeted fix (only if week 5 finds a gap)

Plan: fine-tune DeBERTa-v3-base from an NLI checkpoint on RAGTruth sentences plus hard negatives
aimed at the measured gap, verified by a model outside the baseline set and 100 hand checks per
edit type. Stop rule: beat the best off-the-shelf detector on the gap slice by more than
seed-to-seed variance without losing more than about one point overall. **[RESULT: weeks 6–9, or a
reported negative result]**

## 7. System results

**Chatbot:** TF-IDF retrieval over mini-Wikipedia (top 3 passages), Qwen2.5-0.5B-Instruct
generator, verifier on every sentence; replies that hit the token limit are trimmed to whole sentences.

**Test set:** 100 questions: 50 answerable, 25 number-heavy, 25 unanswerable (12 about corpus
topics the corpus doesn't answer, 13 off-topic).

**Labelling:** every sentence labelled 1 (supported by the shown sources) or 0, following
`docs/LABELLING_GUIDE.md`. Sheets are **blind**: no verifier score, flag or gold answer, so labels
can't lean towards the verifier. A second labeller labels 36 questions after a joint practice
round on 5 other questions; Cohen's kappa on the independent labels is reported before
disagreements are discussed. **[RESULT: kappa]**

**Already measured (no labels needed), HHEM verifier on CPU:**

| | Chatbot alone | Shown to the user | Unflagged sentences only |
|---|---|---|---|
| Whole gold answer present (75 answerable questions) | 38.7% | 36.0% | 32.0% |

Verification adds 1.5 s per question on CPU. The 0.5B generator never abstains on the 25
unanswerable questions; it makes an answer up every time. The verifier flags sentences in 23 of
those 25 answers; the other 2 pass (1 after regeneration), and the labels will show whether they
were really supported.

**With labels:** unsupported-sentence rate with vs without the verifier, correct sentences
wrongly flagged, by question type. **[RESULT: after labelling]**

**Final table:** chatbot alone vs + best off-the-shelf verifier vs + our verifier vs + LLM judge
(quality, latency, cost). **[RESULT: week 10]**

## 8. Limitations

- English only: every model in the comparison is English-only; no code-mixed (Hinglish) support.
- The chatbot test set is self-built and small (100 questions), labelled by us with one second labeller.
- Rule-based claim tags are approximate; they are for finding slices, not for exact counts.
- Free-GPU budget: ablations run on DeBERTa-base; the large model is trained once.
- A verifier checks against the retrieved passages only: when retrieval misses the supporting
  passage, a true sentence is flagged, which the UI wording ("not found in the sources") reflects.
- RAGTruth's wording carries a label shortcut (claim-only 0.68), so RAGTruth numbers overstate
  what a model learns about grounding; LLM-AggreFact without RAGTruth is the fair measure.

## 9. Prior work and licences

HHEM (Vectara), MiniCheck (Tang et al., 2024), AlignScore (Zha et al., 2023), LettuceDetect
(Kovács et al., 2025), RAGTruth (Niu et al., 2024), LLM-AggreFact (Tang et al., 2024). The
fine-tuned model is a reproduction in the MiniCheck/HHEM family, not a new architecture; the
contribution is the measured gap, the targeted fix and the end-to-end effect. Licences:
`docs/LICENCES.md` (LLM-AggreFact is CC BY-ND 4.0, so only results are shared, never modified data).

## Appendix: questions to be ready for

- **Why not just use HHEM or MiniCheck?** **[answer from the v0 table and the gap slice]**
- **What is novel?** The measured weakness of off-the-shelf detectors on [gap], a targeted fix
  for it, and the end-to-end effect on a real chatbot, not a new architecture.
- **How do you know the labels are right?** Blind sheets, written rules, a second labeller and
  Cohen's kappa **[RESULT]**; RAGTruth labels come from its human span annotations.
- **What if retrieval was wrong?** The verifier then flags true sentences as "not found in the
  sources"; measured as correct sentences wrongly flagged **[RESULT]**.
