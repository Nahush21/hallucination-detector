"""A small RAG chatbot whose answers pass through the verifier before being shown.

Retrieval is TF-IDF over a fixed corpus (mini-Wikipedia by default); generation uses a
small open instruct model that runs on CPU. Policy for a flagged answer: regenerate
once with a stricter prompt; if it is still flagged, highlight or remove the
unsupported sentences."""
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .text import trim_unfinished

DEFAULT_GENERATOR = "Qwen/Qwen2.5-0.5B-Instruct"
FALLBACK_ACTION = {"highlight": "highlighted", "remove": "removed"}
PROMPT = "Answer the question using the sources below.\n\n{sources}\n\nQuestion: {question}"
STRICT_PROMPT = ("Answer the question using ONLY facts stated in the sources below. If the "
                 "sources don't contain the answer, say so. Do not add anything else.\n\n"
                 "{sources}\n\nQuestion: {question}")


def load_mini_wikipedia():
    from datasets import load_dataset

    corpus = load_dataset("rag-datasets/rag-mini-wikipedia", "text-corpus", split="passages")
    return [p for p in corpus["passage"] if len(p.split()) > 5]


class Retriever:
    def __init__(self, passages):
        self.passages = passages
        self.vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(passages)

    def search(self, query, k=3):
        sims = cosine_similarity(self.vectorizer.transform([query]), self.matrix).ravel()
        return [self.passages[i] for i in sims.argsort()[::-1][:k]]


class Generator:
    def __init__(self, model_id=DEFAULT_GENERATOR, max_new_tokens=160):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def answer(self, question, passages, strict=False):
        import torch

        sources = "\n\n".join(f"Source {i + 1}: {p}" for i, p in enumerate(passages))
        prompt = (STRICT_PROMPT if strict else PROMPT).format(sources=sources, question=question)
        ids = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                 add_generation_prompt=True, return_tensors="pt",
                                                 return_dict=True)
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=False)
        new = out[0, ids["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new, skip_special_tokens=True).strip()
        if len(new) >= self.max_new_tokens:  # cut off, not finished: a half sentence is no claim
            text = trim_unfinished(text)
        return text


class RAGBot:
    def __init__(self, retriever, generator, verifier=None, policy="highlight", k=3):
        assert policy in FALLBACK_ACTION
        self.retriever, self.generator, self.verifier = retriever, generator, verifier
        self.policy, self.k = policy, k

    def ask(self, question, verify=True):
        start = time.perf_counter()
        passages = self.retriever.search(question, self.k)
        answer = self.generator.answer(question, passages)
        result = {"question": question, "passages": passages, "first_answer": answer,
                  "answer": answer, "action": "not verified", "sentences": [],
                  "first_sentences": [], "verify_seconds": 0.0}

        def timed_verify(text):
            t = time.perf_counter()
            check = self.verifier.verify(passages, text)
            result["verify_seconds"] += time.perf_counter() - t
            return check

        if verify and self.verifier:
            check = timed_verify(answer)
            result["first_sentences"] = check["sentences"]
            result["action"] = "accepted"
            if not check["supported"]:
                answer = self.generator.answer(question, passages, strict=True)
                check = timed_verify(answer)
                result["action"] = "regenerated" if check["supported"] else FALLBACK_ACTION[self.policy]
            result["sentences"] = check["sentences"]
            result["answer"] = (" ".join(s["text"] for s in check["sentences"] if s["supported"])
                                if result["action"] == "removed" else answer)
        result["seconds"] = time.perf_counter() - start
        return result
