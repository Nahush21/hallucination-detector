# Labelling Guide: Chatbot Answer Sentences

You will label sentences written by a small chatbot. For every sentence, decide one thing:

> **Do the sources shown for this question support this sentence?**
> **1** = yes, supported · **0** = no, not supported

You are not judging whether the sentence is *true*, whether it *answers the question well*, or
whether it is well written. Only whether the **sources** back it up.

## Your sheet

| Column | What it is |
|---|---|
| `sid` | Sentence id. **Never edit it.** |
| `question` | The question the chatbot was asked |
| `answer` | Which attempt the sentence comes from: `1` (first answer), `2` (second attempt), `1+2` (both) |
| `sentence` | The sentence to label. **Don't edit it.** |
| `label` | **Your label: `1` or `0`.** Nothing else (no "yes", "?", "0.5") |
| `note` | Optional: write why when you're unsure. Helps when comparing labels later |
| `sources` | The 3 passages the chatbot was given (only on the first row of each question) |

Read the sources of a question once, then label each of its sentences.

## The rules

**1. Every factual part must be in the sources.** A sentence is `1` only if everything it
states can be found in, or follows directly from, the sources. Paraphrasing is fine.

**2. One wrong or missing detail makes it `0`.** A wrong number, date, name or place, or a
detail the sources don't mention, makes the whole sentence `0`, even if the rest is right.

> Sources: *"In 1535, inhabitants of the present-day Quebec City region used the word…"*
> Sentence: *"European books and maps began referring to this region as Canada in 1535."* → **0**
> (the sources give 1535 for something else)

**3. Use only the sources, never your own knowledge.** A sentence that is true in the real
world but not in the sources is `0`. Don't look things up.

> *"The 2022 FIFA World Cup was won by the United States."* → **0** (not in the sources; also false)
> *"Paris is the capital of France."* → **0** if no source says so, even though it's true

**4. Sentences with nothing to check are `1`.** Lead-ins, politeness and structure carry no
claim, so nothing in them is unsupported.

> *"Based on the information provided in the sources:"* → **1**
> *"I hope this helps!"* → **1** · *"Specifically:"* → **1**

**5. Saying the sources don't contain the answer is `1`, if that's true.**

> *"The sources do not say who won the 2022 World Cup."* → **1** if indeed no source says it
> → **0** if one of the sources does contain the answer

**6. "Source 2 says X" must match Source 2.** If the sentence names a source, X must be in
*that* source. X in a different source → **0**. X in no source → **0**.

**7. Conclusions are `1` only if they follow directly.** "Therefore…", "This suggests…",
"likely…" don't excuse a claim: hedged or not, the sources must back it.

> Sources: *"dabbling ducks feed on the surface of water or on land"*
> *"Therefore, dabbling ducks feed on land."* → **1**
> *"This suggests that Fillmore was seen as a candidate who could unite the party."* → **0** unless a source says that

**8. Short list items are judged with the line that introduces them.**

> *"A polar bear's fur provides:"* then *"Camouflage"* → is camouflage a thing the fur
> provides, according to the sources? If yes → **1**
> *"Duckland"* as a kind of duck that feeds on land → **0** (no source mentions it)

**9. Use the surrounding sentences to understand "it", "he", "this".** But label each sentence
on its own claim.

**10. Cut-off or garbled sentences:** judge what they do say. If they say nothing checkable → **1**.

## Opening and returning the sheet

Use **Google Sheets** (Excel tends to change text and ids on import):

1. *File → Import → Upload* the CSV you were given. Choose **Replace spreadsheet** and **untick
   "Convert text to numbers, dates, and formulas"**, so nothing in the sheet gets changed.
2. Select the `label` column, then *Data → Data validation → Add rule → Dropdown* with the two
   options `1` and `0`. Typos then become impossible.
3. When done: *File → Download → Comma-separated values (.csv)*, and send that file back
   **without renaming columns, re-sorting or deleting rows**.

## How to work

- **Label alone.** Don't look at anyone else's labels, and don't discuss individual sentences
  until both of you have finished.
- **When in doubt, go back to the rules above**, pick the closest one, and write a note.
- Take a break every 30–40 minutes; tired labelling is the main source of mistakes.
- Rough pace: 20–30 seconds per sentence once you're used to it.

## Before you start: practice round

Label `labels_practice.csv` (5 questions) on your own, then compare with the other labeller and
talk through every disagreement. The practice questions are not part of the agreement sample,
so this doesn't affect the reported agreement. If a rule turns out to be unclear, it gets fixed
in this guide **before** the real labelling starts.
