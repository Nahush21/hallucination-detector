"""Sentence splitting and document chunking, shared by training, evaluation and the app
so that every path sees text in exactly the same form."""
import re

import pysbd

_SEGMENTER = pysbd.Segmenter(language="en", clean=False, char_span=True)
_CITATION = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_EMPHASIS = re.compile(r"\*\*|__|`|^#+\s*")


def sentence_spans(text):
    """(start, end, sentence) for each sentence, with offsets into the original text."""
    spans = []
    for span in _SEGMENTER.segment(text):
        sent = span.sent.strip()
        if sent:
            start = text.index(sent, span.start)
            spans.append((start, start + len(sent), sent))
    return spans


def clean_line(line):
    """Strip markdown bullets, emphasis and [1]-style citations an LLM adds to its answers."""
    return _EMPHASIS.sub("", _BULLET.sub("", _CITATION.sub("", line))).strip()


def trim_unfinished(text):
    """Cut text that stopped mid-sentence (a reply that hit its token limit) back to its
    last complete sentence, dropping a dangling list marker like "1." too."""
    lines = text.rstrip().split("\n")
    while lines:
        line = lines[-1]
        spans = sentence_spans(line)
        if not spans or not clean_line(line) or _BULLET.fullmatch(line.strip() + " "):
            lines.pop()  # empty line or a bare "1." / "-" marker
            continue
        if re.search(r"[.!?:][\"')\]*]*$", spans[-1][2]):
            break
        lines[-1] = line[:spans[-2][1]] if len(spans) > 1 else ""  # drop the unfinished sentence
        if not lines[-1].strip():
            lines.pop()
    return "\n".join(lines).rstrip()


def split_sentences(answer):
    """Split an LLM answer into claims. Each line (e.g. a bullet) is split separately."""
    sentences = []
    for line in answer.splitlines():
        line = clean_line(line)
        if line:
            sentences += [s for _, _, s in sentence_spans(line) if any(c.isalnum() for c in s)]
    return sentences


# Default for sizing chunks: shared by all DeBERTa-v3 checkpoints (base, large, our fine-tune),
# so training premises use it. A scorer with another tokenizer names it in `chunk_tokenizer`.
CHUNK_TOKENIZER = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
_TOKENIZERS = {}


def word_token_counts(words, tokenizer=CHUNK_TOKENIZER):
    """How many tokens each word becomes. Structured data (Data2txt, tables) can take
    two or three times as many tokens per word as prose, so word counts aren't enough."""
    if tokenizer not in _TOKENIZERS:
        from transformers import AutoTokenizer
        _TOKENIZERS[tokenizer] = AutoTokenizer.from_pretrained(tokenizer)
    # verbose=False: counting a whole document is not a model input, so skip the length warning.
    enc = _TOKENIZERS[tokenizer](words, is_split_into_words=True, add_special_tokens=False, verbose=False)
    counts = [0] * len(words)
    for w in enc.word_ids():
        counts[w] += 1
    return [max(c, 1) for c in counts]


def chunk_text(document, size=400, overlap=128, tokenizer=CHUNK_TOKENIZER):
    """Overlapping windows of whole words, each at most `size` tokens (one word longer
    than that is its own chunk). 400 tokens leaves room for the claim in a 512-token
    encoder; consecutive chunks share about `overlap` tokens."""
    words = document.split()
    if not words:
        return [""]
    counts = word_token_counts(words, tokenizer)
    chunks, start = [], 0
    while True:
        end, total = start, 0
        while end < len(words) and (end == start or total + counts[end] <= size):
            total += counts[end]
            end += 1
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            return chunks
        back, shared = end, 0
        while back - 1 > start and shared + counts[back - 1] <= overlap:
            back -= 1
            shared += counts[back]
        start = back
