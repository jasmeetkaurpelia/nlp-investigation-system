"""Okapi BM25, implemented from scratch with an incrementally updatable inverted index.

Mathematical basis (Robertson & Zaragoza, 2009, "The Probabilistic Relevance Framework"):

    score(D, Q) = sum_{t in Q} IDF(t) * tf(t,D) * (k1 + 1) / ( tf(t,D) + k1 * (1 - b + b * |D| / avgdl) )

    IDF(t) = ln( (N - n_t + 0.5) / (n_t + 0.5) + 1 )

  * tf(t,D): frequency of term t in chunk D; N: number of chunks; n_t: chunks containing t;
    |D|: chunk length in tokens; avgdl: average chunk length.
  * IDF comes from the Binary Independence Model (log-odds that a term occurs in a relevant
    vs non-relevant document); the "+1" (Lucene variant) keeps IDF positive for very
    common terms.
  * The tf part is a saturating function: the k1 parameter controls how fast repeated
    occurrences stop adding evidence (tf -> infinity gives the bound k1 + 1).
  * b in [0,1] controls length normalisation: long chunks get more matches by chance.

Incremental addition: N, n_t, the postings and the total length are all additive, so a
new chunk is indexed in O(|D|) and avgdl is recomputed from the running total; no rebuild.
Query time only touches postings of the query terms (sparse), so cost is proportional
to the posting-list lengths, not to N.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from ..text import tokenize


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)  # term -> {chunk_idx: tf}
        self.doc_len: list[int] = []
        self.total_len = 0

    @property
    def N(self) -> int:
        return len(self.doc_len)

    def add(self, text: str) -> int:
        idx = len(self.doc_len)
        toks = tokenize(text)
        for t, c in Counter(toks).items():
            self.postings[t][idx] = c
        self.doc_len.append(len(toks))
        self.total_len += len(toks)
        return idx

    def idf(self, t: str) -> float:
        n = len(self.postings.get(t, {}))
        return math.log((self.N - n + 0.5) / (n + 0.5) + 1.0)

    def search(self, query: str, k: int = 10, allowed: set[int] | None = None) -> list[tuple[int, float]]:
        if not self.N:
            return []
        avgdl = self.total_len / self.N
        scores: dict[int, float] = defaultdict(float)
        for t in set(tokenize(query)):
            post = self.postings.get(t)
            if not post:
                continue
            idf = self.idf(t)
            for i, tf in post.items():
                if allowed is not None and i not in allowed:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / avgdl)
                scores[i] += idf * tf * (self.k1 + 1) / denom
        return sorted(scores.items(), key=lambda x: -x[1])[:k]

    def explain(self, query: str, idx: int) -> dict[str, float]:
        """Per-term contribution for one chunk (used in the UI to show *why* a chunk matched)."""
        avgdl = self.total_len / max(self.N, 1)
        out = {}
        for t in set(tokenize(query)):
            tf = self.postings.get(t, {}).get(idx, 0)
            if tf:
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[idx] / avgdl)
                out[t] = round(self.idf(t) * tf * (self.k1 + 1) / denom, 3)
        return out
