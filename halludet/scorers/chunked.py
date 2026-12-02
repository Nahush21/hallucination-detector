"""Wrap any (premise, claim) scorer so it handles long documents: split the document
into chunks, score the claim against each, and keep the best (max) score."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..text import chunk_words


def top_chunks(claim, chunks, k):
    """Indices of the k chunks most similar to the claim (TF-IDF cosine)."""
    if len(chunks) <= k:
        return list(range(len(chunks)))
    vectors = TfidfVectorizer().fit_transform(chunks + [claim])
    sims = cosine_similarity(vectors[-1], vectors[:-1]).ravel()
    return list(np.argsort(-sims)[:k])


class ChunkedScorer:
    def __init__(self, base, chunk_size=250, overlap=60, top_k=None):
        """top_k scores only the k most similar chunks per claim, which bounds the cost
        on long documents; None scores every chunk."""
        self.base, self.chunk_size, self.overlap, self.top_k = base, chunk_size, overlap, top_k
        self.name = f"{base.name}+chunk{chunk_size}" + (f"-top{top_k}" if top_k else "")
        self.batch_size = 8  # claims per call; each claim expands to several chunk pairs
        self._chunk_cache = {}

    def _chunks(self, document):
        if document not in self._chunk_cache:
            if len(self._chunk_cache) > 512:
                self._chunk_cache.clear()
            self._chunk_cache[document] = chunk_words(document, self.chunk_size, self.overlap)
        return self._chunk_cache[document]

    def score_with_evidence(self, documents, claims):
        """Returns (scores, evidence) where evidence is the best-supporting chunk per claim."""
        pairs, owner = [], []
        for i, (doc, claim) in enumerate(zip(documents, claims)):
            chunks = self._chunks(doc)
            idx = top_chunks(claim, chunks, self.top_k) if self.top_k else range(len(chunks))
            for j in idx:
                pairs.append((chunks[j], claim))
                owner.append(i)

        pair_scores = []
        step = getattr(self.base, "batch_size", 16)
        for s in range(0, len(pairs), step):
            batch = pairs[s:s + step]
            pair_scores.append(self.base.score([p for p, _ in batch], [c for _, c in batch]))
        pair_scores = np.concatenate(pair_scores)

        scores = np.full(len(claims), -1.0)
        evidence = [""] * len(claims)
        for (premise, _), i, s in zip(pairs, owner, pair_scores):
            if s > scores[i]:
                scores[i], evidence[i] = s, premise
        return scores, evidence

    def score(self, documents, claims):
        return self.score_with_evidence(documents, claims)[0]
