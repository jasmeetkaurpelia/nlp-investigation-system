"""Structured financial claim extraction: (entity, metric, period, scope, value).

A claim is the unit the contradiction analysis compares. Two claims can only
contradict if they refer to the SAME entity, metric, period and scope; otherwise any
numeric difference is explained by that dimension (section E of the brief).

Sources of claims:
  * XBRL facts (exact, structured)  -> `claims_from_fact`
  * free text sentences (memos, press releases, MD&A) -> `claims_from_sentence`
    using a metric lexicon (with terminology normalisation: 'net sales', 'turnover',
    'top-line' -> revenue), money parsing with scale words, and period / scope cues.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from ..ingestion.entities import _ALIAS_RE, canonical
from ..text import MONEY_RE, SCALE

METRIC_LEXICON = [  # order matters: more specific first
    ("eps_diluted", r"diluted (?:earnings|net income) per share|diluted eps|earnings per diluted share"),
    ("operating_income", r"operating income|income from operations|operating profit"),
    ("gross_profit", r"gross profit|gross margin dollars"),
    ("net_income", r"net income|net earnings|net profit|profit attributable"),
    ("rd_expense", r"research and development(?: expense)?|r&d expense"),
    ("total_assets", r"total assets"),
    ("cash", r"cash and cash equivalents"),
    ("revenue", r"total net sales|net sales|total revenues?|revenues?|turnover|top-line|sales"),
]
_METRIC_RES = [(m, re.compile(r"\b(" + p + r")\b", re.I)) for m, p in METRIC_LEXICON]
CANONICAL_TERM = {"revenue": "revenue"}

SCOPE_RE = re.compile(r"\b(segment|division|business unit|region|americas|europe|china|greater china|data center|"
                      r"gaming|automotive|energy generation|services|iphone|mac|ipad|wearables|intelligent cloud|"
                      r"productivity and business processes|more personal computing|non-gaap|adjusted)\b", re.I)
FY_RE = re.compile(r"\b(?:fiscal(?:\s+year)?|FY)\s*'?(20\d{2}|\d{2})\b", re.I)
CY_RE = re.compile(r"\bcalendar(?:\s+year)?\s+(20\d{2})\b", re.I)
Q_RE = re.compile(r"\b(first|second|third|fourth|Q[1-4])[\s-]+quarter\b|\bquarter (?:ended|ending)\s+([\w\s,\-]+?\d{4}|\d{4}-\d{2}-\d{2})|\bthree months ended\s+([\w\s,]+?\d{4})", re.I)
PRIOR_RE = re.compile(r"\b(prior|previous|last) (fiscal )?year\b", re.I)


@dataclass
class Claim:
    entity: str | None
    metric: str
    period: str            # e.g. "FY2024", "Q:2025-06-29", "CY2024", "unknown"
    scope: str             # "total" or the scope cue ("segment", "data center", "non-gaap", ...)
    value: float
    unit: str
    text: str
    source: str = ""       # chunk id
    term: str = ""         # surface term used for the metric (terminology analysis)
    rounded: bool = False  # value given with low precision (e.g. "$391.0 billion")

    def key(self):
        return (self.entity, self.metric)

    def to_dict(self):
        return asdict(self)


def claims_from_fact(entity: str, f: dict, source: str = "") -> Claim:
    if f["period_type"] == "annual":
        period = f"FY{f['fiscal_year']}"
    elif f["period_type"] == "quarter":
        period = f"Q:{f['end']}"
    else:
        period = f"BS:{f['end']}"
    from ..ingestion.parsers import fact_sentence

    return Claim(entity, f["metric"], period, "total", float(f["value"]), f["unit"], fact_sentence(entity, f), source,
                 term=f["metric"].replace("_", " "))


def _period_at(sentence: str, pos: int, default_fy: int | None) -> str:
    """Period expression closest to the amount at `pos` (a sentence like 'X was $A in fiscal 2025,
    compared to $B in fiscal 2024' carries two periods). Expressions after the amount are
    preferred ('$A in fiscal 2025'), with a small penalty for ones before it."""
    cands = []
    for m in Q_RE.finditer(sentence):
        date = (m.group(2) or m.group(3) or "").strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            p = f"Q:{date}"
        else:
            fy = FY_RE.search(sentence)
            p = f"Q:{(m.group(1) or '').lower()}-{fy.group(1) if fy else date[-4:]}"
        cands.append((m.start(), p))
    for m in CY_RE.finditer(sentence):
        cands.append((m.start(), f"CY{m.group(1)}"))
    for m in FY_RE.finditer(sentence):
        y = m.group(1)
        cands.append((m.start(), f"FY{y if len(y) == 4 else '20' + y}"))
    if cands:
        def dist(c):
            d = c[0] - pos
            return d if d >= 0 else -d * 1.5
        # quarter expressions win over a fiscal-year mention inside the same phrase
        best = min(cands, key=dist)
        return best[1]
    if PRIOR_RE.search(sentence) and default_fy:
        return f"FY{default_fy - 1}"
    return f"FY{default_fy}" if default_fy else "unknown"


DELTA_RE = re.compile(r"\b(increase[sd]?|decrease[sd]?|grew|grow(?:th|s)?|decline[sd]?|rose|fell|up|down|change[sd]?|"
                      r"improve[sd]?|by|higher|lower|additions?|recogni[sz]ed|includes?|impact|offset|excluding)\b", re.I)
QUALIFIED_RE = re.compile(r"\b(deferred|unearned|cost of|recogni[sz]ed|backlog|remaining performance|per|share of|"
                          r"percentage of|portion of)\s+$", re.I)
LEVEL_RE = re.compile(r"^\s*(?:\([^)]*\)\s*)?(?:for [^$]{0,60})?(?:was|were|of|totaled|totalled|amounted to|reached|came to|"
                      r"is|are|stood at|equal(?:ed|led)? to|:|\|)?\s*(?:approximately|about|roughly|around|nearly)?\s*$", re.I)


def claims_from_sentence(sentence: str, doc_entity: str | None, default_fy: int | None = None,
                         source: str = "") -> list[Claim]:
    if " | " in sentence:  # table rows have no reliable period alignment -> skip
        return []
    monies = list(MONEY_RE.finditer(sentence))
    if not monies:
        return []
    out = []
    ents = [canonical(m.group(1)) for m in _ALIAS_RE.finditer(sentence)]
    entity = ents[0] if ents else doc_entity
    for mm in monies:
        # metric = closest metric mention BEFORE the amount (financial prose: "revenue was $X")
        best = None
        for metric, rx in _METRIC_RES:
            for m in rx.finditer(sentence[: mm.start()]):
                if best is None or m.start() > best[1]:
                    best = (metric, m.start(), m.group(1))
        if not best:
            continue
        # only LEVEL statements ("revenue was $X", "revenue of $X"), never changes ("revenue increased $X")
        # and never qualified metrics ("deferred revenue", "cost of revenue", "revenue recognized")
        between = sentence[best[1] + len(best[2]): mm.start()]
        if out and "$" in between and out[-1].metric == best[0]:
            # second amount of a comparative: "... were $A in fiscal 2024, compared to $B in fiscal 2023"
            tail = between[between.rfind("$"):]
            tail = MONEY_RE.sub("", tail, count=1)
            if re.search(r"(compared (to|with)|versus|vs\.?|and)\s*$", tail, re.I) and not DELTA_RE.search(tail):
                between = ""
        if DELTA_RE.search(between) or QUALIFIED_RE.search(sentence[: best[1]]) or len(between.split()) > 12:
            continue
        if between and not LEVEL_RE.match(re.sub(r"\b(?:fiscal(?: year)?|FY|calendar(?: year)?)\s*'?\d{2,4}|in |the |for |quarter ended [\w\-, ]+|"
                                     r"prior |previous |reportable |company'?s? ", "", between, flags=re.I)):
            continue
        raw = mm.group(1).replace(",", "")
        v = float(raw)
        scale = mm.group(2)
        if scale:
            v *= SCALE[scale.lower()]
        unit = "USD/shares" if best[0] == "eps_diluted" else "USD"
        rounded = bool(scale) and scale.lower() in ("billion", "bn", "b", "trillion") and len(raw.split(".")[-1]) <= 1
        sc = SCOPE_RE.search(sentence)
        scope = sc.group(1).lower() if sc else "total"
        prev = re.findall(r"([A-Za-z][\w&\-]*)\s+$", sentence[: best[1]])
        if scope == "total" and prev and prev[-1][0].isupper() and prev[-1].lower() not in ("total", "net", "the", "our", "its", "gaap", "top-line") \
                and not any(rx.fullmatch(prev[-1]) for _, rx in _METRIC_RES) \
                and not _ALIAS_RE.fullmatch(prev[-1]) and best[1] > 0:
            scope = prev[-1].lower()  # "LinkedIn revenue", "Services revenue", "Automotive revenues" -> narrower scope
        out.append(Claim(entity, best[0], _period_at(sentence, mm.start(), default_fy), scope,
                         v, unit, sentence, source, term=best[2].lower(), rounded=rounded))
    return out
