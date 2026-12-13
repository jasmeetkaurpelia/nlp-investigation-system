"""Retrieval engine: lexical (BM25), semantic (dense), relational (graph), metadata
filters (company / period), weighted Reciprocal Rank Fusion, and the adaptive router.

Weighted RRF (Cormack, Clarke & Buettcher, 2009):
    RRF(d) = sum_r  w_r / (k + rank_r(d))
Rank-based fusion avoids calibrating incomparable score scales (BM25 is unbounded,
cosine is in [-1,1], graph scores are counts). k=60 damps the influence of the very
top ranks so one retriever cannot dominate; w_r are set per query type by the router.
"""
from __future__ import annotations

import re
import time
from collections import defaultdict

from ..ingestion.entities import _ALIAS_RE, canonical
from ..text import extract_years, tokenize

STRATEGIES = ["bm25", "dense", "graph", "hybrid", "auto"]

# Router policy: intent -> retriever weights + whether metadata filters are applied.
# Rationale (report section B): exact financial look-ups depend on rare tokens (metric names,
# numbers, years) where BM25 is strong; descriptive questions need paraphrase matching (dense);
# relationship questions need explicit entity links (graph).
POLICY = {
    "lookup":       {"weights": {"bm25": 1.0, "dense": 0.6, "graph": 0.2}, "filter_company": True, "filter_year": True},
    "temporal":     {"weights": {"bm25": 1.0, "dense": 0.6, "graph": 0.2}, "filter_company": True, "filter_year": True},
    "semantic":     {"weights": {"bm25": 0.5, "dense": 1.0, "graph": 0.2}, "filter_company": True, "filter_year": False},
    "relationship": {"weights": {"bm25": 0.5, "dense": 0.5, "graph": 1.0}, "filter_company": False, "filter_year": False},
    "multi_hop":    {"weights": {"bm25": 0.8, "dense": 0.8, "graph": 0.5}, "filter_company": False, "filter_year": False},
    "verification": {"weights": {"bm25": 1.0, "dense": 0.7, "graph": 0.3}, "filter_company": True, "filter_year": True},
}
FIXED_HYBRID = {"bm25": 1.0, "dense": 1.0, "graph": 1.0}


def query_entities(q: str) -> list[str]:
    return list(dict.fromkeys(canonical(m.group(1)) for m in _ALIAS_RE.finditer(q)))


def query_features(q: str) -> dict:
    return {
        "entities": query_entities(q),
        "years": extract_years(q),
        "has_quote": bool(re.search(r'"[^"]+"', q)),
        "has_number": bool(re.search(r"\d", re.sub(r"\b20\d{2}\b", "", q))),
        "n_tokens": len(tokenize(q, keep_stop=True)),
    }


class Retriever:
    def __init__(self, kb, cfg: dict, intent_model=None):
        self.kb, self.cfg = kb, cfg
        self.intent_model = intent_model
        self.exclude: set[int] = set()  # chunk ids hidden from retrieval (used by the 'no_xbrl' ablation)
        self.reranker = None
        if cfg["retrieval"].get("reranker"):
            from sentence_transformers import CrossEncoder

            self.reranker = CrossEncoder(cfg["retrieval"]["reranker"], device="cpu")

    # -------------------------------------------------------------- filters
    def allowed(self, companies: list[str], years: list[int]) -> set[int] | None:
        if not companies and not years:
            return None
        ys = set(years)
        # a year window of +-1 keeps comparatives and filings published the following year
        ys |= {y + 1 for y in years} | {y - 1 for y in years} if years else set()
        out = set()
        for c in self.kb.chunks:
            if companies and c["company"] not in companies:
                continue
            if years and not (set(c["years"]) & ys):
                continue
            out.add(c["idx"])
        return out

    # -------------------------------------------------------------- base retrievers
    def bm25(self, q: str, k: int, allowed: set[int] | None = None):
        return self.kb.bm25.search(q, k, allowed)

    def dense(self, q: str, k: int, allowed: set[int] | None = None):
        if self.kb.vindex is None:
            return []
        qv = self.kb.embedder.encode([q], is_query=True)[0]
        if allowed is not None:
            return self.kb.vindex.search_subset(qv, sorted(allowed), k)
        return self.kb.vindex.search(qv, k)

    def graph(self, q: str, k: int, allowed: set[int] | None = None):
        res = self.kb.graph.search(query_entities(q), q, k * 3)
        if allowed is not None:
            res = [r for r in res if r[0] in allowed]
        return res[:k]

    # -------------------------------------------------------------- fusion
    @staticmethod
    def rrf(runs: dict[str, list[tuple[int, float]]], weights: dict[str, float], k_rrf: int = 60):
        fused: dict[int, float] = defaultdict(float)
        for name, run in runs.items():
            w = weights.get(name, 0.0)
            for rank, (idx, _) in enumerate(run, start=1):
                fused[idx] += w / (k_rrf + rank)
        return sorted(fused.items(), key=lambda x: -x[1])

    def _collapse(self, ranked: list[tuple[int, float]], k: int) -> list[tuple[int, float]]:
        """Drop near-duplicate chunks (token Jaccard > 0.85 with a higher-ranked one)."""
        kept, sets = [], []
        for idx, s in ranked:
            toks = set(tokenize(self.kb.chunks[idx]["text"]))
            if any(len(toks & t) / max(1, len(toks | t)) > 0.85 for t in sets):
                continue
            kept.append((idx, s))
            sets.append(toks)
            if len(kept) >= k:
                break
        return kept

    def classify(self, q: str) -> dict:
        if self.intent_model is not None:
            return self.intent_model.predict(q)
        from ..nlu.intent import rule_intent

        return {"label": rule_intent(q), "confidence": None, "method": "rules"}

    def search(self, q: str, strategy: str = "auto", k: int | None = None, use_filters: bool = True) -> dict:
        """Returns {'results': [(idx, score)], 'strategy', 'intent', 'weights', 'filters', 'runs', 'ms'}."""
        t0 = time.perf_counter()
        k = k or self.cfg["retrieval"]["top_k"]
        ck = max(self.cfg["retrieval"]["candidate_k"], k)
        feats = query_features(q)
        intent = self.classify(q) if strategy == "auto" else {"label": None}
        policy = POLICY.get(intent["label"] or "", POLICY["lookup"])
        allowed = None
        filters = {}
        if strategy == "auto" and use_filters:
            comps = feats["entities"] if policy["filter_company"] and len(feats["entities"]) == 1 else []
            comps = [c for c in comps if c in self.kb.companies()]
            yrs = feats["years"] if policy["filter_year"] else []
            allowed = self.allowed(comps, yrs)
            if allowed is not None and len(allowed) < k:  # filter too strict -> relax (soft fallback)
                allowed = self.allowed(comps, [])
                yrs = []
            filters = {"company": comps, "years": yrs, "n_allowed": None if allowed is None else len(allowed)}
        if self.exclude:
            allowed = (allowed if allowed is not None else set(range(len(self.kb.chunks)))) - self.exclude
        runs = {}
        if strategy in ("bm25", "hybrid", "auto"):
            runs["bm25"] = self.bm25(q, ck, allowed)
        if strategy in ("dense", "hybrid", "auto"):
            runs["dense"] = self.dense(q, ck, allowed)
        if strategy in ("graph", "hybrid", "auto"):
            runs["graph"] = self.graph(q, ck, allowed)
        if strategy in ("bm25", "dense", "graph"):
            ranked = runs[strategy]
            weights = {strategy: 1.0}
        else:
            weights = dict(policy["weights"]) if strategy == "auto" else FIXED_HYBRID
            if strategy == "auto":
                if feats["has_quote"] or feats["has_number"]:
                    weights["bm25"] = weights["bm25"] * 1.5   # exact-terminology cue
                if len(feats["entities"]) >= 2:
                    weights["graph"] = max(weights["graph"], 0.6)  # multi-entity cue
            ranked = self.rrf(runs, weights, self.cfg["retrieval"]["rrf_k"])
        if self.reranker is not None and ranked:
            cand = ranked[: max(3 * k, 20)]
            scores = self.reranker.predict([(q, self.kb.chunks[i]["text"]) for i, _ in cand])
            ranked = sorted(zip([i for i, _ in cand], map(float, scores)), key=lambda x: -x[1])
        results = self._collapse(ranked, k)
        return {"results": results, "strategy": strategy, "intent": intent, "weights": weights, "filters": filters,
                "features": feats, "runs": {n: r[:k] for n, r in runs.items()},
                "ms": round(1000 * (time.perf_counter() - t0), 1)}
