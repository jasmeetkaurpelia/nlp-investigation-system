"""Exact and near-duplicate detection, implemented from scratch.

Exact duplicates: SHA-256 of whitespace/case-normalised text.

Near duplicates: MinHash + Locality Sensitive Hashing (Broder 1997; Leskovec et al.,
Mining of Massive Datasets, ch. 3).
  * A document is represented by its set S of word 5-shingles.
  * Jaccard similarity J(A,B) = |A ∩ B| / |A ∪ B|.
  * For a random permutation (hash) h, P[min h(A) = min h(B)] = J(A,B). With n
    independent hash functions h_i(x) = (a_i * x + b_i) mod p, the fraction of equal
    signature positions is an unbiased estimate of J.
  * LSH: the n-dim signature is cut into b bands of r rows. Two docs become candidates
    if they agree on all rows of at least one band: P = 1 - (1 - J^r)^b. With
    n=128, b=32, r=4 the S-curve threshold (1/b)^(1/r) ≈ 0.42, so pairs with J >= 0.8
    are found with probability > 0.999; candidates are then verified with the
    estimated J against `threshold`.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

_P = (1 << 31) - 1  # Mersenne prime; a*x+b < 2^63 so uint64 arithmetic is exact


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def sha256(text: str) -> str:
    return hashlib.sha256(normalise(text).encode()).hexdigest()


def shingles(text: str, k: int = 5) -> set[int]:
    w = re.findall(r"\w+", text.lower())
    if len(w) < k:
        w = w + [""] * (k - len(w))
    return {int.from_bytes(hashlib.blake2b(" ".join(w[i:i + k]).encode(), digest_size=4).digest(), "big")
            for i in range(len(w) - k + 1)}


class MinHashLSH:
    def __init__(self, num_perm: int = 128, bands: int = 32, shingle_size: int = 5, threshold: float = 0.8, seed: int = 1):
        assert num_perm % bands == 0
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, _P, num_perm, dtype=np.uint64)
        self.b = rng.integers(0, _P, num_perm, dtype=np.uint64)
        self.n, self.bands, self.rows = num_perm, bands, num_perm // bands
        self.k, self.threshold = shingle_size, threshold
        self.signatures: dict[str, np.ndarray] = {}
        self.buckets: list[dict[tuple, list[str]]] = [dict() for _ in range(bands)]
        self.hashes: dict[str, str] = {}

    def signature(self, text: str) -> np.ndarray:
        x = np.fromiter(shingles(text, self.k), dtype=np.uint64) % np.uint64(_P)
        sig = np.full(self.n, np.iinfo(np.uint64).max, dtype=np.uint64)
        for i in range(0, len(x), 20000):  # blockwise to bound memory: (num_perm x block) matrix
            blk = x[i:i + 20000]
            h = (np.outer(self.a, blk) + self.b[:, None]) % np.uint64(_P)
            sig = np.minimum(sig, h.min(axis=1))
        return sig

    @staticmethod
    def jaccard_est(s1: np.ndarray, s2: np.ndarray) -> float:
        return float((s1 == s2).mean())

    def query(self, text: str) -> dict:
        """Return {'exact': id|None, 'near': [(id, est_jaccard), ...]} without inserting."""
        h = sha256(text)
        exact = next((d for d, hh in self.hashes.items() if hh == h), None)
        sig = self.signature(text)
        cands = set()
        for bi in range(self.bands):
            key = tuple(sig[bi * self.rows:(bi + 1) * self.rows].tolist())
            cands.update(self.buckets[bi].get(key, []))
        near = sorted(((c, self.jaccard_est(sig, self.signatures[c])) for c in cands), key=lambda x: -x[1])
        near = [(c, round(j, 3)) for c, j in near if j >= self.threshold and c != exact]
        return {"exact": exact, "near": near, "_sig": sig, "_hash": h}

    def add(self, doc_id: str, text: str, q: dict | None = None) -> dict:
        q = q or self.query(text)
        sig = q["_sig"]
        self.signatures[doc_id] = sig
        self.hashes[doc_id] = q["_hash"]
        for bi in range(self.bands):
            key = tuple(sig[bi * self.rows:(bi + 1) * self.rows].tolist())
            self.buckets[bi].setdefault(key, []).append(doc_id)
        return {"exact": q["exact"], "near": q["near"]}
