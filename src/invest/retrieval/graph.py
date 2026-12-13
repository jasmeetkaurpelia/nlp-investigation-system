"""Entity graph and relationship-oriented retrieval.

Graph (networkx MultiDiGraph):
  * entity nodes (canonical names), with the chunk ids that mention them;
  * directed relation edges subject -[relation]-> object, each carrying its evidence chunk.

Retrieval for a query mentioning entities E_q (and optionally a relation word):
  score(chunk) = 2 * [chunk is evidence of a relation edge touching E_q, matching the
                     asked relation type if one is detected]
               + |entities of E_q mentioned in chunk| / |E_q|
               + 0.5 * [chunk mentions a 1-hop neighbour of E_q]
This favours passages that *connect* entities, which lexical and dense retrieval do not
model explicitly, and supports questions such as "Which companies rely on TSMC?"
(in-edges of a node) or "What did Microsoft acquire?" (out-edges).
"""
from __future__ import annotations

import re
from collections import defaultdict

import networkx as nx

REL_WORDS = {
    "acquired": r"acqui|bought|merg",
    "supplier": r"suppl|rel(y|ies) on|foundr|manufactur|source|depend",
    "customer": r"customer|buy|purchas",
    "partner": r"partner|collaborat|alliance",
    "competitor": r"compet|rival",
    "invested_in": r"invest|stake",
}


class EntityGraph:
    def __init__(self):
        self.g = nx.MultiDiGraph()
        self.mentions: dict[str, set[int]] = defaultdict(set)  # entity -> chunk idx
        self.chunk_entities: dict[int, set[str]] = defaultdict(set)

    def add_chunk(self, idx: int, entities: list[dict], relations: list[dict]):
        for e in entities:
            if e["label"] in ("ORG", "PERSON", "GPE", "PRODUCT"):
                c = e["canonical"]
                self.g.add_node(c, label=e["label"])
                self.mentions[c].add(idx)
                self.chunk_entities[idx].add(c)
        for r in relations:
            self.g.add_edge(r["subject"], r["object"], relation=r["relation"], chunk=idx, evidence=r["evidence"])
            for c in (r["subject"], r["object"]):
                self.mentions[c].add(idx)
                self.chunk_entities[idx].add(c)

    def relation_type(self, query: str) -> str | None:
        for rel, pat in REL_WORDS.items():
            if re.search(pat, query, re.I):
                return rel
        return None

    def search(self, query_entities: list[str], query: str, k: int = 10) -> list[tuple[int, float]]:
        ents = [e for e in dict.fromkeys(query_entities) if e in self.g]
        if not ents:
            return []
        rel = self.relation_type(query)
        scores: dict[int, float] = defaultdict(float)
        for e in ents:
            for _, _, d in list(self.g.out_edges(e, data=True)) + list(self.g.in_edges(e, data=True)):
                if rel is None or d["relation"] == rel:
                    scores[d["chunk"]] += 2.0
            for c in self.mentions[e]:
                scores[c] += 1.0 / len(ents)
            for nb in set(self.g.successors(e)) | set(self.g.predecessors(e)):
                for c in self.mentions[nb]:
                    scores[c] += 0.5 / max(1, len(self.mentions[nb]))
        return sorted(scores.items(), key=lambda x: -x[1])[:k]

    def neighbours(self, entity: str) -> list[dict]:
        out = []
        if entity not in self.g:
            return out
        for s, o, d in list(self.g.out_edges(entity, data=True)) + list(self.g.in_edges(entity, data=True)):
            out.append({"subject": s, "relation": d["relation"], "object": o, "chunk": d["chunk"]})
        return out
