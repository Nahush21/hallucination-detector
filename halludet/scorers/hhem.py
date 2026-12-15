"""Vectara HHEM-2.1-open: a Flan-T5-base classifier returning P(consistent)."""
import numpy as np


class HHEMScorer:
    name = "hhem-2.1-open"
    HF_ID = "vectara/hallucination_evaluation_model"
    # Pinned: the model ships its own predict() via remote code, so an upstream
    # change could silently alter scores.
    REVISION = "de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8"

    batch_size = 8
    # HHEM is Flan-T5 inside and never truncates, so chunks must be sized in its tokens:
    # 400 DeBERTa tokens of structured data can be well over 400 T5 tokens.
    chunk_tokenizer = "google/flan-t5-base"

    def __init__(self, device=None, max_doc_words=1500):
        """HHEM has no length limit, so an 18k-word document would run a T4 out of
        memory. Documents are cut to max_doc_words until the Step 3 chunker exists."""
        import torch

        self.max_doc_words = max_doc_words
        from transformers import AutoModelForSequenceClassification

        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.HF_ID, revision=self.REVISION, trust_remote_code=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()

    def score(self, documents, claims):
        import torch

        if self.max_doc_words:
            documents = [" ".join(d.split()[: self.max_doc_words]) for d in documents]
        with torch.no_grad():
            scores = self.model.predict(list(zip(documents, claims)))
        return np.asarray(scores.cpu() if hasattr(scores, "cpu") else scores, dtype=float)
