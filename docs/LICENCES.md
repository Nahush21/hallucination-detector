# Licences of Data and Models

Checked 15 Dec 2026. Licences are what each project declares on its Hugging Face card or GitHub
repo. The "upstream terms" notes are about the material those datasets were built from; they
come from those sources' published terms and should be re-read before any commercial use.

**Bottom line:** everything is fine for a non-commercial portfolio/research project. Two
restrictions matter for what you publish: don't redistribute LLM-AggreFact in modified form,
and don't publish the RAGTruth-derived training data.

## Datasets

| Dataset | Licence | How this project uses it | Care needed |
|---|---|---|---|
| RAGTruth (ParticleMedia/RAGTruth) | MIT (repo) | Training data, RAGTruth test sentences | Built from CNN/DailyMail articles, MS MARCO passages and Yelp business data, whose terms limit use to research / non-commercial purposes and restrict redistribution. Responses come from GPT-3.5/4, Llama 2 and Mistral; Llama 2's licence and OpenAI's terms restrict using outputs to build competing LLMs. **Keep `data/train` private** (no public HF dataset repo). |
| LLM-AggreFact (lytang/LLM-AggreFact) | **CC BY-ND 4.0** | Evaluation only | No-derivatives: **don't publish modified copies** (converted, filtered, or with RAGTruth removed). Publishing scores and metrics is fine; our score caches hold numbers only, no text. Each sub-dataset also keeps its own licence. |
| rag-mini-wikipedia | CC BY 3.0 | Chatbot corpus and questions | Credit it (and Wikipedia) wherever the demo shows passages. |
| HaluEval (optional, not used yet) | MIT (repo), Apache-2.0 (HF mirror) | Possibly extra training data | Built on HotpotQA and other datasets with their own licences. |

## Models

| Model | Licence | How this project uses it |
|---|---|---|
| vectara/hallucination_evaluation_model (HHEM-2.1-open) | Apache-2.0 (base Flan-T5-base, Apache-2.0) | Baseline and default verifier |
| MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli | MIT (base microsoft/deberta-v3-base, MIT) | NLI baseline; **starting checkpoint for our fine-tune** |
| lytang/MiniCheck-RoBERTa-Large, -DeBERTa-v3-Large, -Flan-T5-Large | MIT (code: Apache-2.0) | Baselines |
| yzha/AlignScore (base, large) | MIT (code: MIT) | Baseline; our inference code reimplements theirs, so credit the paper |
| KRLabsOrg/lettucedect-base-modernbert-en-v1 | MIT (code: MIT) | Baseline |
| Qwen/Qwen2.5-7B-Instruct | Apache-2.0 | LLM judge |
| Qwen/Qwen2.5-0.5B-Instruct | Apache-2.0 | Chatbot generator |
| FacebookAI/roberta-base, google/flan-t5-base | MIT, Apache-2.0 | Tokenizers / AlignScore backbone |

## What this means for publishing

- **Our fine-tuned verifier:** the base model's MIT licence allows publishing the weights. Because
  it is trained on RAGTruth, say so on the model card and mark it for research / non-commercial use.
- **Code:** all our own; credit HHEM, MiniCheck, AlignScore, LettuceDetect, RAGTruth and
  LLM-AggreFact in the README (already listed under "Prior work").
- **HF Hub:** model and score caches can be public; training data and any modified copy of LLM-AggreFact stay private.
