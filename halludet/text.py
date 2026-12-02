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


def split_sentences(answer):
    """Split an LLM answer into claims. Each line (e.g. a bullet) is split separately."""
    sentences = []
    for line in answer.splitlines():
        line = clean_line(line)
        if line:
            sentences += [s for _, _, s in sentence_spans(line) if any(c.isalnum() for c in s)]
    return sentences


def chunk_words(document, size=250, overlap=60):
    """Overlapping word windows. 250 words is about 350 tokens, which leaves room for
    the claim inside a 512-token encoder."""
    words = document.split()
    if len(words) <= size:
        return [" ".join(words)]
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - overlap, step)]
