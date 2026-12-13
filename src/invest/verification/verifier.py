"""Self-evaluating response generation: claim-level verification (section F).

The verifier does NOT ask the LLM whether it is right. Each generated claim is checked
against the evidence it cites with independent signals:

  1. citation check    - the claim cites at least one existing evidence id
  2. numeric check     - every number in the claim occurs in the cited evidence (allowing
                         'in millions' scaling and rounding), or is a re-computable result
  2b. period binding - the number co-occurs with the claimed fiscal year in one evidence sentence
  3. entity check      - organisations named in the claim occur in the cited evidence or
                         its document metadata
  4. NLI check         - cross-encoder entailment P(entail | evidence sentence window, claim)

Decision per claim (ordered):
  no citation                        -> unsupported (citation_missing)
  number not found                   -> unsupported (numeric_mismatch)
  entity not found                   -> unsupported (entity_mismatch)
  number not bound to claimed year   -> unsupported (period_mismatch)
  claim contains numbers             -> supported (numeric checks decisive; NLI may not veto, it is weak on numbers)
  P(contradiction) >= 0.7            -> unsupported (nli_contradiction)        [qualitative claims]
  P(entail) >= threshold             -> supported (nli)
  otherwise                          -> uncertain (weak_evidence)
Citation repair: if a number is missing from the cited passage but present in another passage the generator
was given, that passage is added to the citation (recorded in the result).

Answer-level decision: coverage of every sub-query of the plan is checked; gaps or
unsupported claims trigger another retrieval round (different strategy, larger k);
after `max_rounds` the system answers only with supported claims and lists the gaps,
or abstains if nothing is supported.
"""
from __future__ import annotations

import re

from ..ingestion.entities import _ALIAS_RE, canonical
from ..text import YEAR_RE, extract_years, matches_number, numbers, split_sentences, tokenize

_YEARLIKE = re.compile(r"^(19|20)\d{2}$")


def claim_numbers(text: str) -> list[float]:
    """Numbers that carry factual content (drop years, ordinals, small list indices)."""
    out = []
    for m in re.finditer(r"\$?\s?(\d[\d,]*(?:\.\d+)?)\s*(%|percent|million|billion|thousand)?", text):
        raw = m.group(1).replace(",", "")
        if _YEARLIKE.match(raw) and not m.group(2):
            continue
        try:
            v = float(raw)
        except ValueError:
            continue
        unit = (m.group(2) or "").lower()
        if unit in ("%", "percent"):
            continue  # percentages are computed values -> checked via 'computed' list
        if v < 10 and not unit and "." not in raw:
            continue
        v *= {"million": 1e6, "billion": 1e9, "thousand": 1e3}.get(unit, 1)
        out.append(v)
    return out


def fiscal_years(text: str) -> list[int]:
    """Years from explicit period expressions ('fiscal 2025', 'FY2025', 'fiscal year 2025'); bare years only
    if no such expression exists."""
    ys = set()
    for m in YEAR_RE.finditer(text):
        y = m.group(1)
        ys.add(int(y) if len(y) == 4 else 2000 + int(y))
    return sorted(ys) if ys else extract_years(text)


_YEAR4 = re.compile(r"\b(20\d{2})\b")


def table_column_years(lines: list[str], row_idx: int, n: float, tol: float = 0.005):
    """Period of a number found in a table row, from the column header.

    Returns False if n is not in this row, None if the column year cannot be determined, else the list of
    years in the matching header cell(s). Header = nearest preceding row with >= 2 year-bearing cells
    (e.g. '2026 | Change | 2025' or 'September 26, 2026 | September 27, 2025'); header and data cells are
    aligned from the RIGHT, because the row label occupies the left-most column."""
    cells = [c.strip() for c in lines[row_idx].split(" | ")]
    hit_cols = [j for j, c in enumerate(cells) if matches_number(n, numbers(c), tol) and not re.search(r"[a-z]{3}", c, re.I)]
    if not hit_cols:
        return False
    header = None
    for k in range(row_idx - 1, max(-1, row_idx - 15), -1):
        hc = [c.strip() for c in lines[k].split(" | ")]
        if sum(bool(_YEAR4.search(c)) for c in hc) >= 2:
            header = hc
            break
    if header is None:
        return None
    out = []
    for j in hit_cols:
        offset = len(cells) - j          # position counted from the right
        if offset <= len(header):
            out += [int(y) for y in _YEAR4.findall(header[-offset])]
    return out or None


class Verifier:
    def __init__(self, nli, entail_threshold: float = 0.5, tol: float = 0.005):
        self.nli, self.thr, self.tol = nli, entail_threshold, tol

    def _windows(self, claim: str, text: str, n: int = 3) -> list[str]:
        sents = split_sentences(text)
        if not sents:
            return [text[:1500]]
        q = set(tokenize(claim))
        scored = sorted(range(len(sents)), key=lambda i: -len(q & set(tokenize(sents[i]))))[:n]
        return [" ".join(sents[max(0, i - 1): i + 2])[:1500] for i in scored]

    def verify_claim(self, claim: dict, evidence: dict[str, dict], computed: list[dict] | None = None,
                     context_ids: list[str] | None = None) -> dict:
        text = claim["text"]
        computed = computed or []
        comp_by_id = {c["cid"]: c for c in computed}
        cited_ids = list(dict.fromkeys(claim.get("evidence", [])))
        # a claim citing a computed result [C1] is grounded in the evidence that result was computed from
        for cid in [i for i in cited_ids if i in comp_by_id]:
            cited_ids += [e for e in comp_by_id[cid]["evidence"] if e not in cited_ids]
        cited = [evidence[e] for e in cited_ids if e in evidence]
        res = {"claim": text, "type": claim.get("type", "fact"), "evidence": [e for e in cited_ids if e in evidence],
               "checks": {}, "status": None, "reason": None}
        if not cited:
            res.update(status="unsupported", reason="citation_missing")
            return res
        comp_nums = [n for c in computed for n in claim_numbers(c["statement"])]
        nums = claim_numbers(text)

        def missing(ev_list):
            ev_nums = numbers(" ".join(e["text"] for e in ev_list))
            return [n for n in nums if not matches_number(n, ev_nums, self.tol) and not matches_number(n, comp_nums, 0.01)]

        missing_nums = missing(cited)
        repaired = []
        if missing_nums and context_ids:
            # citation repair: the number is in other evidence the generator was given, just not in the cited
            # passage (typical for claims that combine two sources). Add the passages that contain it.
            for eid in context_ids:
                if eid in evidence and eid not in res["evidence"]:
                    ev_n = numbers(evidence[eid]["text"])
                    if any(matches_number(n, ev_n, self.tol) for n in missing_nums):
                        repaired.append(eid)
            if repaired:
                cited = cited + [evidence[e] for e in repaired]
                res["evidence"] = res["evidence"] + repaired
                missing_nums = missing(cited)
        res["checks"]["numbers"] = {"claimed": nums, "not_found": missing_nums, "citation_repaired": repaired}
        # period binding: a number must co-occur with the claimed fiscal year in at least one evidence sentence
        # (prevents 'right number, wrong year' when a passage lists several years). Fiscal-year expressions are
        # preferred over bare years so that filing dates ("filed 2026-11-03") do not count as the period.
        years = fiscal_years(text)
        period_bad = []
        if years and nums and not missing_nums:
            for n in nums:
                binds = []  # one entry per occurrence of n in the evidence: True / False / None (cannot tell)
                for e in cited:
                    lines = e["text"].split("\n")
                    for li, line in enumerate(lines):
                        if " | " in line:
                            ty = table_column_years(lines, li, n, self.tol)
                            if ty is not False:
                                binds.append(None if ty is None else bool(set(ty) & set(years)))
                            continue
                        for sent in split_sentences(line):
                            if matches_number(n, numbers(sent), self.tol):
                                binds.append(bool(set(fiscal_years(sent)) & set(years)))
                if binds and not any(b is True for b in binds) and not any(b is None for b in binds):
                    period_bad.append(n)
        res["checks"]["period_binding_failed"] = period_bad
        ev_text = " ".join(e["text"] for e in cited)
        ents = {canonical(m.group(1)) for m in _ALIAS_RE.finditer(text)}
        ev_ents = {canonical(m.group(1)) for m in _ALIAS_RE.finditer(ev_text)} | {e.get("company") for e in cited}
        missing_ents = sorted(e for e in ents if e not in ev_ents)
        res["checks"]["entities"] = {"claimed": sorted(ents), "not_found": missing_ents}
        windows = [w for e in cited for w in self._windows(text, e["text"])]
        # computed results derived in code from the cited evidence are valid premises for derived claims
        windows += [c["statement"] for c in computed if set(res["evidence"]) & set(c["evidence"])]
        preds = self.nli.predict([(w, text) for w in windows]) if windows else []
        ent = max((p.get("entailment", 0) for p in preds), default=0.0)
        con = max((p.get("contradiction", 0) for p in preds), default=0.0)
        res["checks"]["nli"] = {"entailment": round(ent, 3), "contradiction": round(con, 3)}
        if missing_nums:
            res.update(status="unsupported", reason="numeric_mismatch")
        elif period_bad:
            res.update(status="unsupported", reason="period_mismatch")
        elif missing_ents:
            res.update(status="unsupported", reason="entity_mismatch")
        elif nums:
            # quantitative claim: the explicit numeric + period + entity checks are decisive. NLI is NOT allowed
            # to veto here: MNLI-trained models are unreliable on numbers and on multi-year passages (in our
            # verifier evaluation NLI rejected every true numeric claim), see report section F.
            res.update(status="supported", reason="nli" if ent >= self.thr else ("numeric_match" + ("+citation_repair" if repaired else "")))
        elif con >= 0.7 and ent < self.thr:
            res.update(status="unsupported", reason="nli_contradiction")
        elif ent >= self.thr:
            res.update(status="supported", reason="nli")
        else:
            res.update(status="uncertain", reason="weak_evidence")
        return res

    def verify(self, claims: list[dict], evidence: dict[str, dict], computed: list[dict] | None = None,
               context_ids: list[str] | None = None) -> list[dict]:
        return [self.verify_claim(c, evidence, computed, context_ids) for c in claims]


def coverage(plan, resolved: list[dict], verdicts: list[dict], intent: str) -> list[str]:
    """Return a list of gaps: sub-queries without a supported answer."""
    gaps = []
    supported_text = " ".join(v["claim"] for v in verdicts if v["status"] == "supported")
    for sq, r in zip(plan.sub_queries, resolved):
        if sq.purpose in ("lookup",) and sq.metric:
            if not r.get("claim"):
                gaps.append(sq.text)
        elif sq.purpose in ("direct", "relationship", "llm") and not supported_text:
            gaps.append(sq.text)
    return gaps
