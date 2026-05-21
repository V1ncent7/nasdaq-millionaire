"""Lightweight BM25 retrieval for episodic memory — no external dependencies."""

import math
import re
from collections import Counter


def tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer with lowercasing."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    """Okapi BM25 index for ranking text documents by relevance."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus: list[list[str]] = []
        self.doc_freqs: Counter = Counter()
        self.doc_lens: list[int] = []
        self.avg_dl: float = 0.0
        self.n_docs: int = 0

    def add_documents(self, documents: list[str]):
        """Index a batch of documents."""
        for doc in documents:
            tokens = tokenize(doc)
            self.corpus.append(tokens)
            self.doc_lens.append(len(tokens))
            unique_terms = set(tokens)
            for term in unique_terms:
                self.doc_freqs[term] += 1
        self.n_docs = len(self.corpus)
        self.avg_dl = sum(self.doc_lens) / max(self.n_docs, 1)

    def query(self, query_text: str, top_k: int = 3) -> list[tuple[int, float]]:
        """Return top-k (doc_index, score) pairs sorted by BM25 score."""
        query_tokens = tokenize(query_text)
        scores: list[float] = []

        for i, doc_tokens in enumerate(self.corpus):
            score = 0.0
            tf_counter = Counter(doc_tokens)
            dl = self.doc_lens[i]

            for term in query_tokens:
                if term not in tf_counter:
                    continue
                tf = tf_counter[term]
                df = self.doc_freqs.get(term, 0)
                idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * dl / max(self.avg_dl, 1))
                score += idf * numerator / denominator

            scores.append(score)

        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
