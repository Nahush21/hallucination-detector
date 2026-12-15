"""Any Hugging Face sequence-classification model used as a (premise, claim) scorer:
an off-the-shelf NLI checkpoint (score = P(entailment)) or our fine-tuned 2-class
model (score = P(supported))."""
import numpy as np

DEFAULT_NLI = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


class HFPairScorer:
    batch_size = 16

    def __init__(self, model_id=DEFAULT_NLI, max_length=512, device=None, name=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.chunk_tokenizer = model_id
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.max_length = max_length
        self.name = name or model_id.rstrip("/").split("/")[-1]
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        if "supported" in labels:
            self.support_index = labels["supported"]
        elif "entailment" in labels:
            self.support_index = labels["entailment"]
        else:
            raise ValueError(f"no 'supported' or 'entailment' label in {labels}")

    def score(self, documents, claims):
        import torch

        # Truncate only the premise so the claim is never cut.
        enc = self.tokenizer(list(documents), list(claims), truncation="only_first",
                             max_length=self.max_length, padding=True, return_tensors="pt")
        with torch.no_grad():
            logits = self.model(**enc.to(self.device)).logits
        return torch.softmax(logits.float(), dim=-1)[:, self.support_index].cpu().numpy().astype(float)
