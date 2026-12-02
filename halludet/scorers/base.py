"""Scorer interface: score(documents, claims) -> P(supported) per pair, in [0, 1]."""
from typing import Protocol, Sequence

import numpy as np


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
