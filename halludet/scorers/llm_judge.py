"""A 7-8B instruction model as a judge: asked whether the document supports the claim,
P(supported) = P("Yes") / (P("Yes") + P("No")) for its first answer token. No generation,
so one forward pass per claim.

Loaded in 4-bit (NF4) to fit a T4. Quantisation shifts token probabilities, so "4bit" is
part of the scorer name and should be stated in every table. It is far slower than the
encoder scorers: run it once over dev + test, keep the cached scores (the harness's
cache_dir), and never run it live.

Install on Kaggle: pip install bitsandbytes
"""
import numpy as np

DEFAULT_JUDGE = "Qwen/Qwen2.5-7B-Instruct"

PROMPT = """Document:
{document}

Claim: {claim}

Is every part of the claim supported by the document? Treat information that is missing \
from the document as unsupported. Answer with Yes or No only."""


def yes_probability(logits, yes_ids, no_ids):
    """logits: (batch, vocab) for the first answer token. Several token ids can spell the
    same answer ("Yes", " Yes"), so their probabilities are summed."""
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    yes, no = probs[:, yes_ids].sum(axis=1), probs[:, no_ids].sum(axis=1)
    return yes / (yes + no)


class LLMJudgeScorer:
    batch_size = 4

    def __init__(self, model_id=DEFAULT_JUDGE, max_doc_tokens=3000, device_map="auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        self.chunk_tokenizer = model_id
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # T4 has no bf16, so compute in fp16.
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.float16)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=quant,
                                                          device_map=device_map).eval()
        self.max_doc_tokens = max_doc_tokens
        self.name = "judge-" + model_id.rstrip("/").split("/")[-1] + "-4bit"
        self.yes_ids = self._answer_ids("Yes")
        self.no_ids = self._answer_ids("No")

    def _answer_ids(self, word):
        ids = {self.tokenizer.encode(w, add_special_tokens=False)[0] for w in (word, " " + word)}
        return sorted(ids)

    def _prompt(self, document, claim):
        # Cut the document, never the claim, so the question stays intact.
        doc_ids = self.tokenizer.encode(document, add_special_tokens=False)[: self.max_doc_tokens]
        message = PROMPT.format(document=self.tokenizer.decode(doc_ids), claim=claim)
        return self.tokenizer.apply_chat_template([{"role": "user", "content": message}],
                                                  tokenize=False, add_generation_prompt=True)

    def score(self, documents, claims):
        import torch

        prompts = [self._prompt(d, c) for d, c in zip(documents, claims)]
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        with torch.no_grad():
            # Only the last position's logits: the full (batch, length, 152k vocab) tensor
            # would take several GB on a T4.
            logits = self.model(**enc.to(self.model.device), logits_to_keep=1).logits[:, -1, :]
        return yes_probability(logits.float().cpu().numpy(), self.yes_ids, self.no_ids)
