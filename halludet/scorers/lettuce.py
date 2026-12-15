"""LettuceDetect (Kovács et al., 2025): a ModernBERT token classifier trained on RAGTruth
that marks hallucinated answer tokens. As a sentence scorer, P(supported) is one minus
the highest hallucination probability of any token in the claim, so one invented word
is enough to flag the sentence.

It was trained on RAGTruth, so only compare it on data without RAGTruth
(AggreFact --exclude-ragtruth), the same rule as for our fine-tuned model.

Install on Kaggle: pip install lettucedetect==0.2.3 (later versions are reworking this API)
"""
import numpy as np


def support_from_tokens(tokens):
    """tokens: LettuceDetect's output_format="tokens" list of {"token", "pred", "prob"}."""
    return 1.0 - max((t["prob"] for t in tokens), default=0.0)


class LettuceScorer:
    batch_size = 8  # the package scores one answer per call; this only groups the progress

    def __init__(self, model_path="KRLabsOrg/lettucedect-base-modernbert-en-v1", max_length=4096):
        from lettucedetect.models.inference import HallucinationDetector

        self.name = "lettucedetect-" + model_path.rstrip("/").split("/")[-1].removeprefix("lettucedect-")
        self.chunk_tokenizer = model_path
        self.detector = HallucinationDetector(method="transformer", model_path=model_path,
                                              max_length=max_length)

    def score(self, documents, claims):
        # The whole document is one passage: split into several, LettuceDetect takes the
        # max hallucination probability over them, which flags a claim that only one
        # part of the document supports.
        return np.array([support_from_tokens(self.detector.predict(context=[d], answer=c))
                         for d, c in zip(documents, claims)], dtype=float)
