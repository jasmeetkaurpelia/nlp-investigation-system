"""Query decomposition for multi-step retrieval (section D).

Rule-based planner (deterministic, explainable, no API cost) with an optional LLM
fallback for multi-hop questions the rules cannot split.

A plan is a list of sub-queries plus the operation that combines their answers:
  compare     "Which had higher revenue in 2024, Apple or Microsoft?"   -> 2 look-ups, argmax
  difference  "How much larger was A's revenue than B's?"                -> 2 look-ups, a - b
  growth      "How did Tesla's net income change from 2023 to 2024?"    -> 2 look-ups, (b - a) / a
  sum         "Combined revenue of A and B in 2024?"                     -> n look-ups, sum
  margin      "Who had the better net margin in 2024, A or B?"           -> 2 x (net income, revenue), ratio, argmax
  relation_then_lookup  "Of the companies that rely on TSMC, which had the highest revenue?"
                         -> relationship retrieval first, then a look-up per entity found (dynamic plan)
  consistency "Do the sources agree on NVIDIA's FY2025 revenue?"        -> retrieve primary + secondary sources
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from ..retrieval.hybrid import query_entities
from ..text import extract_years
from .claims import _METRIC_RES

SCOPE_Q = re.compile(r"\b(segment|division|business unit|region|non-gaap|adjusted|data center|gaming|automotive|"
                     r"iphone|services|intelligent cloud)\b", re.I)

METRIC_TEXT = {"revenue": "total revenue", "net_income": "net income", "operating_income": "operating income",
               "gross_profit": "gross profit", "rd_expense": "research and development expense",
               "eps_diluted": "diluted earnings per share", "total_assets": "total assets", "cash": "cash and cash equivalents"}


@dataclass
class SubQuery:
    text: str
    entity: str | None = None
    metric: str | None = None
    year: int | None = None
    purpose: str = "lookup"
    scope: str = "total"


@dataclass
class Plan:
    query: str
    intent: str
    sub_queries: list[SubQuery] = field(default_factory=list)
    operation: str = "none"
    metric: str | None = None
    entities: list[str] = field(default_factory=list)
    years: list[int] = field(default_factory=list)
    relation_entity: str | None = None
    method: str = "rules"

    def to_dict(self):
        d = asdict(self)
        return d


def detect_metric(q: str) -> str | None:
    if re.search(r"\bnet margin|profit margin\b", q, re.I):
        return "net_margin"
    for metric, rx in _METRIC_RES:
        if rx.search(q):
            return metric
    if re.search(r"\b(earn|made|make)\b", q, re.I):
        return "net_income"
    return None


def _lookup(entity: str, metric: str, year: int | None) -> SubQuery:
    when = f"in fiscal year {year}" if year else "in the most recent fiscal year"
    return SubQuery(f"What was {entity}'s {METRIC_TEXT.get(metric, metric)} {when}?", entity, metric, year)


def detect_operation(q: str, n_ent: int, n_years: int) -> str:
    ql = q.lower()
    if re.search(r"\b(agree|consistent|contradict|conflict|verify|true|confirm|refute|differs?\b)", ql):
        return "consistency"
    if re.search(r"\b(combined|in total|sum of|together)\b", ql):
        return "sum"
    if re.search(r"how much (larger|higher|more|bigger|smaller|lower)|difference between|gap between", ql):
        return "difference"
    if n_years >= 2 and re.search(r"\b(change|grow|growth|increase|decrease|evolve|percentage|from .* to)\b", ql):
        return "growth"
    if n_ent >= 2 or re.search(r"\b(which|higher|larger|more|better|rank|highest|largest)\b", ql):
        return "compare"
    return "none"


def plan_query(q: str, intent: str, companies: list[str], llm=None) -> Plan:
    ents = [e for e in query_entities(q)]
    years = extract_years(q)
    metric = detect_metric(q)
    p = Plan(q, intent, metric=metric, entities=ents, years=years)
    corpus_ents = [e for e in ents if e in companies]

    # relation-then-lookup: "Of the companies that rely on TSMC, which had the highest revenue?"
    rel_hit = re.search(r"\b(rel(y|ies) on|suppl\w+|customers? of|acquired|partner\w*|depend\w* on)\b", q, re.I)
    non_corpus = [e for e in ents if e not in companies]
    if rel_hit and metric and (non_corpus or not corpus_ents) and ents:
        p.operation, p.relation_entity = "relation_then_lookup", ents[0]
        p.sub_queries = [SubQuery(f"Which companies {rel_hit.group(1)} {ents[0]}?", ents[0], None, None, "relationship")]
        return p

    op = detect_operation(q, len(corpus_ents), len(years))
    if op == "consistency" and corpus_ents and metric:
        e, y = corpus_ents[0], (years[0] if years else None)
        m = "revenue" if metric == "net_margin" else metric
        p.operation = "consistency"
        p.sub_queries = [_lookup(e, m, y),
                         SubQuery(f"{e} {METRIC_TEXT.get(m, m)} fiscal {y or ''} investigation memo review".strip(), e, m, y, "secondary_source")]
        return p
    if metric and corpus_ents and (len(corpus_ents) >= 2 or len(years) >= 2 or op in ("compare", "sum", "difference", "growth")):
        p.operation = op if op != "none" else "compare"
        metrics = ["net_income", "revenue"] if metric == "net_margin" else [metric]
        if metric == "net_margin":
            p.operation = "margin"
        ys = years or [None]
        if p.operation == "growth" and len(years) >= 2:
            ys = [min(years), max(years)]
        for e in corpus_ents:
            for y in ys:
                for m in metrics:
                    p.sub_queries.append(_lookup(e, m, y))
        return p
    asks_figure = bool(re.search(r"\bhow much\b|\bwhat (was|were|is|are)\b", q, re.I))
    if metric and corpus_ents and (intent in ("lookup", "temporal", "verification") or years or asks_figure or SCOPE_Q.search(q)):
        p.sub_queries = [_lookup(corpus_ents[0], "revenue" if metric == "net_margin" else metric, years[0] if years else None)]
        p.sub_queries[0].text = q  # keep the user's wording for single look-ups
        sc = SCOPE_Q.search(q)
        if sc:  # a segment/division figure is asked: a company total must NOT answer it
            p.sub_queries[0].scope = sc.group(1).lower()
        return p

    if llm is not None and intent == "multi_hop":
        try:
            sq = llm_decompose(q, llm)
            if len(sq) > 1:
                p.sub_queries = [SubQuery(s, purpose="llm") for s in sq]
                p.method, p.operation = "llm", "synthesis"
                return p
        except Exception:
            pass
    p.sub_queries = [SubQuery(q, corpus_ents[0] if corpus_ents else None, metric, years[0] if years else None,
                              "relationship" if intent == "relationship" else "direct")]
    return p


def llm_decompose(q: str, llm) -> list[str]:
    msg = [{"role": "system", "content": "Split the user's question into at most 4 self-contained sub-questions that can "
            "each be answered from a single document. Reply with a JSON list of strings only."},
           {"role": "user", "content": q}]
    txt = llm.chat(msg)["text"]
    m = re.search(r"\[.*\]", txt, re.S)
    return [s for s in json.loads(m.group(0)) if isinstance(s, str)][:4] if m else []
