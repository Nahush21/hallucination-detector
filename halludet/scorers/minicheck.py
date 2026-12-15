"""MiniCheck (Tang et al., 2024), via its reference package so document chunking
matches the published LLM-AggreFact numbers.

Install on Kaggle: pip install "minicheck @ git+https://github.com/Liyan06/MiniCheck.git@b58b9fa69acbd1015ec970fa65dd752413a053d2"
"""
import numpy as np

# For ChunkedScorer only; the package also chunks internally, in these same tokenizers.
TOKENIZERS = {"roberta-large": "roberta-large", "deberta-v3-large": "microsoft/deberta-v3-large",
              "flan-t5-large": "google/flan-t5-large", "Bespoke-MiniCheck-7B": "bespokelabs/Bespoke-MiniCheck-7B"}


class MiniCheckScorer:
    batch_size = 256  # the package chunks documents and batches internally
    # Choices from the package: roberta-large, deberta-v3-large, flan-t5-large, Bespoke-MiniCheck-7B
    def __init__(self, model_name="roberta-large", cache_dir=None):
        from minicheck.minicheck import MiniCheck

        from .base import ensure_nltk_punkt

        ensure_nltk_punkt()
        self.name = f"minicheck-{model_name}"
        self.chunk_tokenizer = TOKENIZERS[model_name]
        self.model = MiniCheck(model_name=model_name, cache_dir=cache_dir)

    def score(self, documents, claims):
        _, raw_probs, _, _ = self.model.score(docs=list(documents), claims=list(claims))
        return np.asarray(raw_probs, dtype=float)
