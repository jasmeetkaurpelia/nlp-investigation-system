"""Evaluation utilities shared by scripts/run_eval.py and scripts/run_experiments.py.

Retrieval metrics (binary relevance from the evidence specs in eval/queries.json):
  Hit@k        - at least one relevant chunk in the top k
  EvRecall@k   - fraction of evidence specs (distinct pieces of required evidence) covered in the top k;
                 this is the metric that matters for multi-hop questions (all pieces needed)
  MRR          - 1 / rank of the first relevant chunk
  nDCG@k       - DCG = sum rel_i / log2(i+1), normalised by the ideal DCG

Answer metrics depend on the answer type: numeric match (0.5% tolerance, scale-aware),
entity / winner match, entity-list recall, contradiction-label accuracy, keyword
coverage for descriptive answers, and abstention correctness.
"""
from __future__ import annotations

import math
import re

from .ingestion.entities import _ALIAS_RE, canonical
from .text import matches_number, numbers, split_sentences


def chunk_relevant(chunk: dict, spec: dict) -> bool:
    if not chunk["file_name"].startswith(spec["file_prefix"]):
        return False
    t = chunk["text"]
    return all(c.lower() in t.lower() for c in spec.get("contains", []) if c)


def retrieval_metrics(chunks: list[dict], specs: list[dict], ks=(1, 3, 5, 10)) -> dict:
    rel = [any(chunk_relevant(c, s) for s in specs) for c in chunks]
    out = {}
    first = next((i for i, r in enumerate(rel) if r), None)
    out["mrr"] = 0.0 if first is None else 1.0 / (first + 1)
    n_rel_total = max(1, min(len(specs), max(ks)))
    for k in ks:
        top = chunks[:k]
        out[f"hit@{k}"] = float(any(rel[:k]))
        out[f"evrecall@{k}"] = sum(any(chunk_relevant(c, s) for c in top) for s in specs) / max(1, len(specs))
        dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(rel[:k]) if r)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(k, n_rel_total)))
        out[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    return out


PCT_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s?%")


def _winner_mentioned(answer: str, gold: str) -> bool:
    """The gold entity must be the one named as winner: first entity in the first sentence that
    contains a comparative, else first entity mentioned overall."""
    sents = split_sentences(answer)
    comp = [s for s in sents if re.search(r"\b(higher|highest|larger|largest|better|more|exceed\w*|bigger|greater)\b", s, re.I)]
    for s in comp + [answer]:
        ents = [canonical(m.group(1)) for m in _ALIAS_RE.finditer(s)]
        if ents:
            return ents[0] == gold
    return False


def score_answer(q: dict, res: dict) -> dict:
    """Return {'correct': 0/1, 'abstained': bool, ...} for one query and one pipeline result."""
    ans = res["answer"] or ""
    full = ans + " " + " ".join(c["statement"] for c in res.get("computed", []))
    abst = res["decision"] == "abstain"
    t = q["answer_type"]
    out = {"abstained": abst}
    if t == "abstain":
        out["correct"] = float(abst)
        return out
    if abst:
        out["correct"] = 0.0
        return out
    if t == "number":
        out["correct"] = float(matches_number(float(q["answer_value"]), numbers(full), 0.005))
    elif t == "percent":
        ps = [float(x) for x in PCT_RE.findall(full)]
        out["correct"] = float(any(abs(p - q["answer_value"]) <= 0.15 for p in ps))
    elif t == "entity":
        out["correct"] = float(_winner_mentioned(ans, q["answer_value"]) or _winner_mentioned(
            " ".join(c["statement"] for c in res.get("computed", []) if c["operation"].startswith("compare")) or ans, q["answer_value"]))
    elif t == "entity_list":
        found = {canonical(m.group(1)) for m in _ALIAS_RE.finditer(ans)}
        gold = set(q["answer_value"])
        out["correct"] = len(found & gold) / len(gold)
    elif t == "label":
        out["predicted_label"] = predicted_contradiction_label(q, res)
        g = q["answer_value"]
        p = out["predicted_label"]
        out["correct"] = float(p == g or (g == "supported" and p in ("consistent", "terminology_variant")))
    elif t == "text":
        kws = q.get("keywords", [])
        out["keyword_coverage"] = sum(k.lower() in ans.lower() for k in kws) / max(1, len(kws))
        out["correct"] = float(out["keyword_coverage"] >= 0.5)
    else:
        out["correct"] = 0.0
    return out


def predicted_contradiction_label(q: dict, res: dict) -> str:
    """Find the report item about the planted statement (matched by its stated value) and return its label."""
    rep = res["report"]
    target = None
    from .text import close

    m = re.search(r"\$([\d,]+(?:\.\d+)?) million", q["query"])
    want_val = float(m.group(1).replace(",", "")) * 1e6 if m else None
    items = [(lab, x) for lab, key in (("c", "conflicts"), ("e", "explained_differences"), ("a", "agreements")) for x in rep.get(key, [])]
    cands = []
    for _, x in items:
        sec = x.get("secondary")
        if not sec or sec.get("metric") != q.get("metric"):
            continue
        if sec.get("entity") and q.get("entity") and sec["entity"] != q["entity"]:
            continue
        if want_val is not None and not close(sec["value"], want_val, 0.002):
            continue
        prim_period = x.get("primary", {}).get("period")
        prio = {"genuine_contradiction": 3, "scope_difference": 2, "period_difference": 2, "entity_difference": 2,
                "terminology_variant": 1, "consistent": 0}.get(x["label"], 0)
        cands.append((prim_period == f"FY{q.get('year')}", prio, x["label"]))
    if not cands:
        return "not_detected"
    cands.sort(reverse=True)
    target = cands[0][2]
    return target


def citation_precision(q: dict, res: dict) -> float | None:
    specs = q.get("evidence") or []
    if not specs:
        return None
    cited = {e for v in res["verification"] if v.get("status") in ("supported", "not_verified") for e in v.get("evidence", [])}
    if not cited:
        return None
    ev = res["evidence"]
    rel = [any(chunk_relevant(ev[e], s) for s in specs) for e in cited if e in ev]
    return sum(rel) / len(rel) if rel else None
