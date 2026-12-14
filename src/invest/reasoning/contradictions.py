"""Contradiction and evidence intelligence (section E).

Two claims about the same metric are only a GENUINE contradiction if they agree on
entity, period and scope and still disagree on the value beyond tolerance. Otherwise
the difference is explained by one of those dimensions. Decision procedure (ordered,
each step removes one explanation before the next is tested):

    1. different entity                      -> entity_difference     (not a conflict)
    2. different reporting period            -> period_difference     (not a conflict)
    3. different scope (segment, non-GAAP)   -> scope_difference      (not a conflict)
    4. values equal within tolerance / rounding:
         different wording ('net sales' vs 'revenue') -> terminology_variant (agreement)
         same wording                                  -> consistent
    5. otherwise                             -> genuine_contradiction

Textual (non-numeric) conflicts are detected with NLI between evidence sentences about
the same entity, then filtered by the same period check.
Source authority is used to *present* conflicts (SEC filing > company press release >
secondary memo), never to hide them.
"""
from __future__ import annotations

import re

from ..text import close, extract_years, tokenize
from .claims import Claim

AUTHORITY = {"financial_data": 3, "annual_report": 3, "quarterly_report": 3, "earnings_release": 2,
             "investigation_memo": 1, "news_article": 1, "other": 0}
MISSING_RE = re.compile(r"\b(not (been )?(quantified|disclosed|available|determined|reported)|unknown|no figure|"
                        r"could not (be )?determine\w*|unclear|pending)\b", re.I)


def values_agree(a: Claim, b: Claim, tol: float = 0.005) -> bool:
    if close(a.value, b.value, tol):
        return True
    if a.rounded or b.rounded:  # "$391.0 billion" carries +-0.05 bn precision
        return abs(a.value - b.value) <= 0.051e9
    return False


def compare(a: Claim, b: Claim, tol: float = 0.005) -> tuple[str, str]:
    if a.entity != b.entity:
        return "entity_difference", f"different entities ({a.entity} vs {b.entity})"
    if a.period != b.period:
        return "period_difference", f"different reporting periods ({a.period} vs {b.period})"
    if a.scope != b.scope:
        return "scope_difference", f"different scope ({a.scope} vs {b.scope})"
    if values_agree(a, b, tol):
        if a.term != b.term or a.rounded or b.rounded:
            return "terminology_variant", f"same quantity, different wording/precision ('{a.term}' vs '{b.term}')"
        return "consistent", "values agree"
    diff = (a.value - b.value) / max(abs(b.value), 1e-9)
    return "genuine_contradiction", f"same entity, period and scope but values differ by {diff:+.1%}"


def analyse(claims: list[dict], chunk_meta: dict[str, dict], focus_entities: list[str] | None = None,
            focus_metrics: list[str] | None = None, tol: float = 0.005, focus_years: list[int] | None = None) -> dict:
    """Compare every non-authoritative claim (memo, press release, report prose) with its
    authoritative reference claim from structured XBRL data.

    Reference selection for a claim o found in a document about entity D:
      * o names another entity than D        -> reference = D's fact (same metric/period): tests entity attribution
      * a reference with o's period exists   -> compare on equal footing (consistent / terminology / scope / contradiction)
      * otherwise                            -> reference = D's fact for the focus period -> period_difference
    If no structured data exists for the entity, textual claims are compared pairwise.
    """
    C = [Claim(**c) for c in claims]
    if focus_metrics:
        C = [c for c in C if c.metric in focus_metrics]
    typ = lambda c: chunk_meta.get(c.source, {}).get("doc_type", "other")
    prim = [c for c in C if typ(c) == "financial_data"]
    others = [c for c in C if typ(c) != "financial_data"]
    out = {"conflicts": [], "explained_differences": [], "agreements": []}
    seen = set()

    def ref_for(entity, metric, period):
        return next((p for p in prim if p.entity == entity and p.metric == metric and p.period == period), None)

    def emit(o, ref, label, reason):
        key = (o.source, o.metric, o.value, o.period, label)
        if key in seen:
            return
        seen.add(key)
        item = {"label": label, "reason": reason, "metric": o.metric,
                "primary": {**ref.to_dict(), "doc_type": typ(ref)}, "secondary": {**o.to_dict(), "doc_type": typ(o)}}
        if label == "genuine_contradiction":
            out["conflicts"].append(item)
        elif label in ("consistent", "terminology_variant"):
            out["agreements"].append(item)
        else:
            out["explained_differences"].append(item)

    for o in others:
        doc_ent = chunk_meta.get(o.source, {}).get("company") or o.entity
        if focus_entities and not ({o.entity, doc_ent} & set(focus_entities)):
            continue
        fy_focus = [f"FY{y}" for y in (focus_years or [])]
        if o.entity != doc_ent:
            ref = ref_for(doc_ent, o.metric, o.period)
            if ref:
                emit(o, ref, "entity_difference", f"statement is about {o.entity}, inside a document about {doc_ent}")
            continue
        ref = ref_for(o.entity, o.metric, o.period)
        if ref:
            label, reason = compare(o, ref, tol)
            emit(o, ref, label, reason)
            if fy_focus and o.period not in fy_focus and o.period.startswith(("FY", "Q", "CY")):
                fref = ref_for(o.entity, o.metric, fy_focus[0])
                if fref and not values_agree(o, fref, tol):
                    emit(o, fref, "period_difference", f"different reporting periods ({o.period} vs {fref.period})")
            continue
        for fp in fy_focus or sorted({p.period for p in prim if p.entity == o.entity and p.metric == o.metric
                                      and p.period.startswith("FY")}, reverse=True)[:1]:
            fref = ref_for(o.entity, o.metric, fp)
            if fref:
                label, reason = compare(o, fref, tol)
                emit(o, fref, label, reason)
    if not prim:  # no structured data -> pairwise among textual claims
        for i, a in enumerate(others):
            for b in others[i + 1:]:
                if a.metric == b.metric and a.source != b.source and a.entity == b.entity:
                    label, reason = compare(a, b, tol)
                    emit(a, b, label, reason)
    for k in out:
        out[k] = out[k][:25]
    return out


def textual_conflicts(sentences: list[tuple[str, str]], nli, max_pairs: int = 30, threshold: float = 0.85) -> list[dict]:
    """sentences: [(chunk_id, sentence)]. NLI on lexically related QUALITATIVE sentence pairs from different documents.

    The same ordered logic as for numeric claims is applied BEFORE NLI is trusted (added after a false-conflict
    failure: NLI scored 'Tesla revenue was $X' vs 'NVIDIA revenue was $Y' as a contradiction with p=0.99):
      * structured XBRL fact sentences are excluded - numeric facts are handled by the claim analysis;
      * pairs about different entities are never compared;
      * pairs about different years are reported as period differences, not contradictions."""
    from ..ingestion.entities import _ALIAS_RE, canonical

    def ents(t):
        return {canonical(m.group(1)) for m in _ALIAS_RE.finditer(t)}

    sentences = [(c, s) for c, s in sentences if "XBRL concept" not in s]
    # sentences stating money amounts are QUANTITATIVE: they are compared by the claim analysis (entity/period/scope/
    # value), not by NLI, which mis-reads "$97,690 million" vs "$97.69 billion" as a contradiction (p = 0.90)
    from ..text import MONEY_RE

    sentences = [(c, s) for c, s in sentences if not MONEY_RE.search(s)]
    pairs = []
    toks = [set(tokenize(s)) for _, s in sentences]
    E = [ents(s) for _, s in sentences]
    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            if sentences[i][0].split(":")[0] == sentences[j][0].split(":")[0]:
                continue
            if E[i] and E[j] and E[i] != E[j]:
                continue  # different entities: not comparable
            ov = len(toks[i] & toks[j]) / max(1, min(len(toks[i]), len(toks[j])))
            if ov >= 0.5:
                pairs.append((ov, i, j))
    pairs = sorted(pairs, reverse=True)[:max_pairs]
    if not pairs:
        return []
    preds = nli.predict([(sentences[i][1], sentences[j][1]) for _, i, j in pairs])
    out = []
    for (_, i, j), p in zip(pairs, preds):
        if p.get("contradiction", 0) >= threshold:
            ya, yb = extract_years(sentences[i][1]), extract_years(sentences[j][1])
            label = "period_difference" if ya and yb and set(ya) != set(yb) else "textual_contradiction"
            out.append({"label": label, "a": {"source": sentences[i][0], "text": sentences[i][1]},
                        "b": {"source": sentences[j][0], "text": sentences[j][1]},
                        "nli_contradiction": round(p["contradiction"], 3)})
    return out


def missing_information(sentences: list[tuple[str, str]]) -> list[dict]:
    return [{"source": cid, "text": s} for cid, s in sentences if MISSING_RE.search(s)]
