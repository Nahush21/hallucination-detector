"""The product: check an answer against its source documents, sentence by sentence.

Settings live in a small JSON config (scorer, chunking, temperature, threshold) so the
app, the chatbot and the evaluation scripts all use the same version."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .calibration import apply_temperature
from .scorers.chunked import ChunkedScorer
from .text import split_sentences


@dataclass
class VerifierConfig:
    scorer: str = "hhem"  # "hhem", or a Hugging Face model id / local path for HFPairScorer
    threshold: float = 0.5
    temperature: float = 1.0
    chunk_size: int = 250
    overlap: int = 60
    top_k: int = 3

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))


def build_scorer(name):
    if name == "hhem":
        from .scorers.hhem import HHEMScorer
        return HHEMScorer(max_doc_words=None)  # chunks are already short
    from .scorers.nli import HFPairScorer
    return HFPairScorer(name)


class Verifier:
    def __init__(self, config=None, base_scorer=None):
        self.config = config or VerifierConfig()
        base = base_scorer or build_scorer(self.config.scorer)
        self.scorer = ChunkedScorer(base, self.config.chunk_size, self.config.overlap, self.config.top_k)

    def verify(self, documents, answer):
        """documents: a string or list of strings. Returns per-sentence scores and labels;
        the answer counts as supported only if every sentence is."""
        document = documents if isinstance(documents, str) else "\n\n".join(documents)
        sentences = split_sentences(answer)
        if not sentences:
            return {"supported": True, "score": 1.0, "sentences": []}
        raw, evidence = self.scorer.score_with_evidence([document] * len(sentences), sentences)
        probs = apply_temperature(raw, self.config.temperature)
        results = [{"text": s, "score": float(p), "supported": bool(p >= self.config.threshold),
                    "evidence": e} for s, p, e in zip(sentences, probs, evidence)]
        return {"supported": all(r["supported"] for r in results),
                "score": float(np.min(probs)), "sentences": results}
