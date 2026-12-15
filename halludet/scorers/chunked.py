"""Wrap any (premise, claim) scorer so it handles long documents: split the document
into chunks, score the claim against each, and combine the chunk scores: the best (max)
score, or the mean of the two best ("top2"), which is less fooled by one chunk that looks
like support by accident."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..text import CHUNK_TOKENIZER, chunk_text


def top_chunks(claim, chunks, k):
    """Indices of the k chunks most similar to the claim (TF-IDF cosine)."""
    if len(chunks) <= k:
        return list(range(len(chunks)))
    vectors = TfidfVectorizer().fit_transform(chunks + [claim])
    sims = cosine_similarity(vectors[-1], vectors[:-1]).ravel()
    return list(np.argsort(-sims)[:k])


AGGREGATES = {"max": lambda s: s[0], "top2": lambda s: float(np.mean(s[:2]))}  # s sorted high to low


class ChunkedScorer:
    def __init__(self, base, chunk_size=400, overlap=128, top_k=None, aggregate="max"):
        """chunk_size and overlap are in tokens of the base model's own tokenizer
        (base.chunk_tokenizer, default DeBERTa-v3; see text.chunk_text), so a chunk always
        leaves room for the claim within that model's 512 tokens. top_k scores only the k
        most similar chunks per claim, which bounds the cost on long documents; None scores
        every chunk. aggregate is a key of AGGREGATES."""
        assert aggregate in AGGREGATES, aggregate
        self.base, self.chunk_size, self.overlap, self.top_k = base, chunk_size, overlap, top_k
        self.tokenizer = getattr(base, "chunk_tokenizer", CHUNK_TOKENIZER)
        self.aggregate = aggregate
        self.name = (f"{base.name}+chunk{chunk_size}t" + (f"-top{top_k}" if top_k else "")
                     + ("" if aggregate == "max" else f"-{aggregate}"))
        self.batch_size = 8  # claims per call; each claim expands to several chunk pairs
        self._chunk_cache = {}

    def _chunks(self, document):
        if document not in self._chunk_cache:
            if len(self._chunk_cache) > 512:
                self._chunk_cache.clear()
            self._chunk_cache[document] = chunk_text(document, self.chunk_size, self.overlap, self.tokenizer)
        return self._chunk_cache[document]

    def chunk_scores(self, documents, claims):
        """Per claim, a list of (score, chunk) sorted from best to worst support."""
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

        per_claim = [[] for _ in claims]
        for (premise, _), i, s in zip(pairs, owner, pair_scores):
            per_claim[i].append((float(s), premise))
        return [sorted(c, key=lambda x: -x[0]) for c in per_claim]

    def score_with_evidence(self, documents, claims):
        """Returns (scores, evidence) where evidence is the best-supporting chunk per claim."""
        ranked = self.chunk_scores(documents, claims)
        scores = np.array([AGGREGATES[self.aggregate]([s for s, _ in c]) for c in ranked])
        return scores, [c[0][1] for c in ranked]

    def score(self, documents, claims):
        return self.score_with_evidence(documents, claims)[0]
