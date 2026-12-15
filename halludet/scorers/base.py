"""Scorer interface: score(documents, claims) -> P(supported) per pair, in [0, 1]."""
from typing import Protocol, Sequence

import numpy as np


def ensure_nltk_punkt():
    """nltk >= 3.8.2 needs "punkt_tab" for sent_tokenize; MiniCheck's package only fetches the
    older "punkt", so a fresh Kaggle session fails without this."""
    import nltk

    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)


class Scorer(Protocol):
    name: str

    def score(self, documents: Sequence[str], claims: Sequence[str]) -> np.ndarray: ...


class ConstantScorer:
    """Always returns the same probability. 1.0 = the always-"supported" sanity check."""

    def __init__(self, value=1.0):
        self.value = value
        self.name = f"constant-{value}"

    def score(self, documents, claims):
        return np.full(len(claims), self.value, dtype=float)


class RandomScorer:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.name = f"random-seed{seed}"

    def score(self, documents, claims):
        return self.rng.random(len(claims))


class OracleScorer:
    """Returns the true labels; looked up by (document, claim)."""

    name = "oracle"

    def __init__(self, examples):
        self.lookup = {(ex.document, ex.claim): float(ex.label) for ex in examples}

    def score(self, documents, claims):
        return np.array([self.lookup[(d, c)] for d, c in zip(documents, claims)])


class ClaimOnlyScorer:
    """Reads only the claim, never the document: TF-IDF + logistic regression fitted on
    training claims. A reference row, not a detector. Whatever it scores above 0.5 is
    what the wording alone gives away, and a trained verifier can get that much without
    checking the sources."""

    name = "claim-only-tfidf"

    def __init__(self, claims, labels):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.model = LogisticRegression(max_iter=1000).fit(self.vectorizer.fit_transform(claims), labels)

    def score(self, documents, claims):
        return self.model.predict_proba(self.vectorizer.transform(list(claims)))[:, 1]
