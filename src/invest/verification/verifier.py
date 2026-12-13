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
  P(contradiction) >= 0.7            -> unsupported (nli_contradiction)
  P(entail) >= threshold             -> supported (nli)
  all numbers + entities matched     -> supported (numeric_match)   [NLI is weak on numbers/tables]
  otherwise                          -> uncertain (weak_evidence)

Answer-level decision: coverage of every sub-query of the plan is checked; gaps or
unsupported claims trigger another retrieval round (different strategy, larger k);
after `max_rounds` the system answers only with supported claims and lists the gaps,
or abstains if nothing is supported.
"""
from __future__ import annotations

import re

from ..ingestion.entities import _ALIAS_RE, canonical
from ..text import extract_years, matches_number, numbers, split_sentences, tokenize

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

    def verify_claim(self, claim: dict, evidence: dict[str, dict], computed: list[dict] | None = None) -> dict:
        text = claim["text"]
        cited = [evidence[e] for e in claim.get("evidence", []) if e in evidence]
        res = {"claim": text, "type": claim.get("type", "fact"), "evidence": claim.get("evidence", []),
               "checks": {}, "status": None, "reason": None}
        if not cited:
            res.update(status="unsupported", reason="citation_missing")
            return res
        ev_text = " ".join(e["text"] for e in cited)
        ev_nums = numbers(ev_text)
        comp_nums = [n for c in (computed or []) for n in claim_numbers(c["statement"])]
        nums = claim_numbers(text)
        missing_nums = [n for n in nums if not matches_number(n, ev_nums, self.tol) and not matches_number(n, comp_nums, 0.01)]
        res["checks"]["numbers"] = {"claimed": nums, "not_found": missing_nums}
        # period binding: a number must co-occur with the claimed fiscal year in at least one evidence
        # sentence (prevents 'right number, wrong year' when a chunk lists several years)
        years = extract_years(text)
        period_bad = []
        if years and nums and not missing_nums:
            ev_sents = [s for e in cited for s in split_sentences(e["text"])]
            for n in nums:
                hits = [s for s in ev_sents if matches_number(n, numbers(s), self.tol)]
                prose = [s for s in hits if " | " not in s]
                if prose and not any(set(extract_years(s)) & set(years) for s in prose) and len(prose) == len(hits):
                    period_bad.append(n)
        res["checks"]["period_binding_failed"] = period_bad
        ents = {canonical(m.group(1)) for m in _ALIAS_RE.finditer(text)}
        ev_ents = {canonical(m.group(1)) for m in _ALIAS_RE.finditer(ev_text)} | {e.get("company") for e in cited}
        missing_ents = sorted(e for e in ents if e not in ev_ents)
        res["checks"]["entities"] = {"claimed": sorted(ents), "not_found": missing_ents}
        windows = [w for e in cited for w in self._windows(text, e["text"])]
        # computed results (comparisons, growth, margins) derived in code from the SAME cited evidence are
        # valid premises: they let NLI check comparative/derived claims that no single passage states
        cited_ids = set(claim.get("evidence", []))
        windows += [c["statement"] for c in (computed or []) if cited_ids & set(c["evidence"])]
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
        elif con >= 0.7 and ent < self.thr:
            res.update(status="unsupported", reason="nli_contradiction")
        elif ent >= self.thr:
            res.update(status="supported", reason="nli")
        elif nums:
            res.update(status="supported", reason="numeric_match")
        else:
            res.update(status="uncertain", reason="weak_evidence")
        return res

    def verify(self, claims: list[dict], evidence: dict[str, dict], computed: list[dict] | None = None) -> list[dict]:
        return [self.verify_claim(c, evidence, computed) for c in claims]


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
