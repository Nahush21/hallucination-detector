"""AlignScore (Zha et al., 2023) in its default "nli_sp" mode, reimplemented for inference.

The reference package (github.com/yuh-zha/AlignScore) pins torch<2 and transformers<5 and
imports transformers.AdamW, so it no longer installs or imports on current stacks. This
loads the official checkpoint into RoBERTa + the 3-way head and follows the reference
Inferencer.inference_per_example: split the document into sentences (nltk) and group them
into chunks of about 350 words, split the claim into sentences, take P(aligned) for every
(chunk, claim sentence) pair, the max over chunks, then the mean over claim sentences.
Only difference: batches are padded to their longest pair instead of to 512 tokens, which
changes scores by float noise only.
"""
import numpy as np

HF_REPO = "yzha/AlignScore"
REVISION = "8509e78d25bb914939fc585c626500c9b2944249"  # pinned: the checkpoints are pickles
MAX_LENGTH = 512


def chunk_sentences(premise, sentences):
    """The reference grouping: enough chunks for about 350 words each, then the sentences
    shared out by count, so a document can end with one short extra chunk."""
    sentences = sentences or [""]
    n_chunks = len(premise.strip().split()) // 350 + 1
    per_chunk = max(len(sentences) // n_chunks, 1)
    return [" ".join(sentences[i:i + per_chunk]) for i in range(0, len(sentences), per_chunk)]


class AlignScoreScorer:
    batch_size = 8  # claims per call; each expands to (chunks x claim sentences) pairs

    def __init__(self, size="base", device=None, pair_batch_size=32):
        """size: "base" (2 GB checkpoint) or "large" (4.9 GB)."""
        import nltk
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoConfig, AutoTokenizer, RobertaModel

        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            nltk.download("punkt_tab", quiet=True)
        self.sent_tokenize = nltk.tokenize.sent_tokenize

        backbone = f"roberta-{size}"
        self.name = f"alignscore-{size}"
        self.chunk_tokenizer = backbone
        self.pair_batch_size = pair_batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(backbone)
        self.model = RobertaModel(AutoConfig.from_pretrained(backbone))  # weights come from the checkpoint
        self.tri_layer = torch.nn.Linear(self.model.config.hidden_size, 3)

        path = hf_hub_download(HF_REPO, f"AlignScore-{size}.ckpt", revision=REVISION)
        state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
        base = {k.removeprefix("base_model."): v for k, v in state.items() if k.startswith("base_model.")}
        missing, unexpected = self.model.load_state_dict(base, strict=False)
        unexpected = [k for k in unexpected if not k.endswith("position_ids")]  # buffer older transformers saved
        assert not missing and not unexpected, f"checkpoint mismatch: missing {missing}, unexpected {unexpected}"
        self.tri_layer.load_state_dict({"weight": state["tri_layer.weight"], "bias": state["tri_layer.bias"]})

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.tri_layer.to(self.device).eval()

    def _aligned_probs(self, pairs):
        """P(aligned) from the 3-way head for each (premise, hypothesis) pair."""
        import torch

        out = []
        for s in range(0, len(pairs), self.pair_batch_size):
            premises, hypos = zip(*pairs[s:s + self.pair_batch_size])
            enc = self.tokenizer(list(premises), list(hypos), truncation="only_first",
                                 max_length=MAX_LENGTH, padding=True, return_tensors="pt")
            if enc["input_ids"].shape[1] > MAX_LENGTH:  # a claim sentence alone is too long:
                enc = self.tokenizer(list(premises), list(hypos), truncation=True,  # the reference's fallback
                                     max_length=MAX_LENGTH, padding=True, return_tensors="pt")
            with torch.no_grad():
                pooled = self.model(**enc.to(self.device)).pooler_output
                out.append(torch.softmax(self.tri_layer(pooled), dim=-1)[:, 0].float().cpu().numpy())
        return np.concatenate(out) if out else np.array([])

    def score(self, documents, claims):
        pairs, shapes = [], []
        for doc, claim in zip(documents, claims):
            chunks = chunk_sentences(doc, self.sent_tokenize(doc))
            sentences = self.sent_tokenize(claim) or [claim]
            shapes.append((len(chunks), len(sentences)))
            pairs += [(c, s) for c in chunks for s in sentences]
        probs, scores, k = self._aligned_probs(pairs), [], 0
        for n_chunks, n_sentences in shapes:
            block = probs[k:k + n_chunks * n_sentences].reshape(n_chunks, n_sentences)
            scores.append(block.max(axis=0).mean())
            k += n_chunks * n_sentences
        return np.array(scores, dtype=float)
