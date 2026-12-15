"""Near-duplicate check between training data and an evaluation set.

Exact hashes miss the same article in another format: LLM-AggreFact's CNN subset is
lowercased and tokenized ("prodigies - whether ... ."), RAGTruth's CNN/DM sources are not.
So documents are compared by word 8-gram shingles after normalisation: an evaluation
document counts as leaked when most of its 8-grams occur in a single training document.
Claims are compared exactly after the same normalisation.
"""
import re
from collections import Counter

SHINGLE = 8
LEAKED = 0.5  # share of an evaluation document's 8-grams found in one training document


def words(text):
    return re.findall(r"\w+", text.lower())


def normalize(text):
    return " ".join(words(text))


def shingles(text, n=SHINGLE):
    w = words(text)
    return {" ".join(w[i:i + n]) for i in range(max(len(w) - n + 1, 1))} if w else set()


class ShingleIndex:
    def __init__(self, docs):
        """docs: {doc_id: text}. Keeps one doc id per shingle, enough to name a match."""
        self.index = {}
        for doc_id, text in docs.items():
            for s in shingles(text):
                self.index.setdefault(s, doc_id)

    def best_match(self, text):
        """(training doc id, share of text's shingles found in it), or (None, 0.0)."""
        own = shingles(text)
        hits = Counter(self.index[s] for s in own if s in self.index)
        if not hits:
            return None, 0.0
        doc_id, n = hits.most_common(1)[0]
        return doc_id, n / len(own)


def leakage_report(index, train_claims, examples, threshold=LEAKED):
    """Per evaluation source: how many documents and examples overlap the training data.
    examples: harness Examples; train_claims: normalised training claims (a set)."""
    matches = {doc: index.best_match(doc) for doc in {e.document for e in examples}}
    report = {}
    for source in sorted({e.source for e in examples}):
        group = [e for e in examples if e.source == source]
        docs = {e.document for e in group}
        leaked_docs = {d for d in docs if matches[d][1] >= threshold}
        report[source] = {
            "examples": len(group),
            "documents": len(docs),
            "leaked_documents": len(leaked_docs),
            "partly_shared_documents": sum(0.2 <= matches[d][1] < threshold for d in docs),
            "examples_with_leaked_document": sum(e.document in leaked_docs for e in group),
            "claims_in_training": sum(normalize(e.claim) in train_claims for e in group),
            "training_doc_ids": sorted({str(matches[d][0]) for d in leaked_docs}),
        }
    return report
