"""End-to-end investigation pipeline.

    query -> intent (fine-tuned DistilBERT) -> plan (decomposition)
          -> for each sub-query: adaptive retrieval -> resolve structured claims
          -> (dynamic step for relation_then_lookup plans)
          -> combine (compare / growth / margin / sum ...)          [multi-step, section D]
          -> contradiction analysis over all evidence claims       [section E]
          -> grounded generation with citations (LLM or extractive)
          -> claim verification + coverage check -> re-retrieve / abstain   [section F]
          -> report: supported facts | inferences | conflicts | explained differences | missing | uncertainty
"""
from __future__ import annotations

import time
from collections import Counter

from .config import load_config
from .generation.answer import generate_extractive, generate_llm
from .generation.llm import maybe_llm
from .nlu.intent import IntentClassifier
from .nlu.nli import get_nli
from .reasoning.contradictions import AUTHORITY, analyse, missing_information, textual_conflicts
from .reasoning.decompose import METRIC_TEXT, Plan, SubQuery, plan_query
from .retrieval.hybrid import Retriever
from .store import KnowledgeBase
from .text import split_sentences, tokenize
from .verification.verifier import Verifier, coverage


def fmt_value(v: float, metric: str) -> str:
    return f"${v:.2f} per share" if metric == "eps_diluted" else f"${v / 1e6:,.0f} million"


class Investigator:
    def __init__(self, cfg: dict | None = None, kb: KnowledgeBase | None = None, load_intent: bool = True,
                 llm_model: str | None = None, use_llm: bool = True):
        self.cfg = cfg or load_config()
        self.kb = kb or KnowledgeBase.load(self.cfg)
        self.intent_model = IntentClassifier.maybe_load(self.cfg["intent"]["model_dir"]) if load_intent else None
        self.retriever = Retriever(self.kb, self.cfg, self.intent_model)
        self.llm = maybe_llm(self.cfg, llm_model) if use_llm else None
        self._nli = None

    @property
    def nli(self):
        if self._nli is None:
            self._nli = get_nli(self.cfg["nli"]["model"])
        return self._nli

    @property
    def verifier(self) -> Verifier:
        v = self.cfg["verification"]
        return Verifier(self.nli, v["entail_threshold"], v["numeric_tolerance"])

    # ------------------------------------------------------------------ helpers
    def _add_evidence(self, evidence: dict, c2e: dict, idx: int, score: float, via: str) -> str:
        ch = self.kb.chunks[idx]
        if ch["chunk_id"] in c2e:
            return c2e[ch["chunk_id"]]
        eid = f"E{len(evidence) + 1}"
        c2e[ch["chunk_id"]] = eid
        evidence[eid] = {"eid": eid, "chunk_id": ch["chunk_id"], "idx": idx, "text": ch["text"], "file_name": ch["file_name"],
                         "section": ch["section"], "page": ch["page"], "doc_type": ch["doc_type"], "company": ch["company"],
                         "score": round(score, 4), "retrieved_by": via, "claims": ch["claims"]}
        return eid

    def _resolve(self, sq: SubQuery, eids: list[str], evidence: dict) -> dict:
        """Find the claim answering a look-up sub-query inside ITS retrieved evidence only."""
        if not (sq.metric and sq.entity):
            return {"sub_query": sq.text, "claim": None}
        cands = []
        for rank, eid in enumerate(eids):
            e = evidence[eid]
            for c in e["claims"]:
                if c["entity"] != sq.entity or c["metric"] != sq.metric or c["scope"] != getattr(sq, "scope", "total"):
                    continue
                if not c["period"].startswith("FY"):
                    continue
                if sq.year and c["period"] != f"FY{sq.year}":
                    continue
                cands.append((AUTHORITY.get(e["doc_type"], 0), int(c["period"][2:]), -rank, c, eid))
        if not cands:
            return {"sub_query": sq.text, "claim": None}
        # most authoritative source first; for 'latest' queries prefer the most recent period
        cands.sort(key=lambda x: (x[0], x[1] if not sq.year else 0, x[2]), reverse=True)
        a, _, _, c, eid = cands[0]
        return {"sub_query": sq.text, "claim": c, "eid": eid, "entity": sq.entity, "metric": sq.metric,
                "year": int(c["period"][2:]), "value": c["value"]}

    def _retrieve(self, sq: SubQuery, strategy: str, k: int, evidence: dict, c2e: dict, trace: list, round_: int):
        r = self.retriever.search(sq.text, strategy, k)
        eids = [self._add_evidence(evidence, c2e, i, s, f"{strategy}:{sq.text[:60]}") for i, s in r["results"]]
        trace.append({"round": round_, "sub_query": sq.text, "strategy": strategy, "intent": r["intent"].get("label"),
                      "weights": r["weights"], "filters": r["filters"], "evidence": eids, "ms": r["ms"]})
        return eids

    def _relation_facts(self, plan: Plan, query: str, evidence: dict, c2e: dict) -> list[dict]:
        """Relation triples (from the entity graph) found in retrieved evidence that touch the query
        entities and match the asked relation type -> stated as facts with their evidence sentence."""
        if plan.intent not in ("relationship", "temporal", "semantic") and plan.operation != "relation_then_lookup":
            return []
        from .retrieval.hybrid import query_entities

        ents = set(query_entities(query))
        rel = self.kb.graph.relation_type(query)
        out, seen = [], set()
        for eid, e in evidence.items():
            for r in self.kb.chunks[e["idx"]]["relations"]:
                if ents and not ({r["subject"], r["object"]} & ents):
                    continue
                if rel and r["relation"] != rel:
                    continue
                if r["evidence"] in seen:
                    continue
                seen.add(r["evidence"])
                out.append({"claim": {"text": r["evidence"]}, "eid": eid})
        return out[:5]

    def _compute(self, plan: Plan, resolved: list[dict]) -> list[dict]:
        vals = [r for r in resolved if r.get("claim")]
        out = []

        def add(statement, ev, op, value=None):
            out.append({"cid": f"C{len(out) + 1}", "statement": statement, "evidence": ev, "operation": op, "value": value})

        op = plan.operation
        if op in ("compare", "relation_then_lookup") and len(vals) >= 2:
            by_year = {}
            for r in vals:
                by_year.setdefault((r["metric"], r["year"]), []).append(r)
            groups = [g for g in by_year.values() if len({x["entity"] for x in g}) >= 2] or [vals]
            for g in groups:
                win = max(g, key=lambda r: r["value"])
                detail = "; ".join(f"{r['entity']}: {fmt_value(r['value'], r['metric'])} (FY{r['year']})" for r in g)
                add(f"{win['entity']} had the highest {METRIC_TEXT.get(win['metric'], win['metric'])} ({detail}).",
                    [r["eid"] for r in g], "compare", win["entity"])
        elif op == "difference" and len(vals) >= 2:
            a, b = sorted(vals[:2], key=lambda r: -r["value"])
            d = a["value"] - b["value"]
            add(f"{a['entity']}'s {METRIC_TEXT.get(a['metric'], a['metric'])} exceeded {b['entity']}'s by {fmt_value(d, a['metric'])} "
                f"({fmt_value(a['value'], a['metric'])} vs {fmt_value(b['value'], b['metric'])}).", [a["eid"], b["eid"]], "difference", d)
        elif op == "growth" and len(vals) >= 2:
            by_ent = {}
            for r in vals:
                by_ent.setdefault((r["entity"], r["metric"]), []).append(r)
            for (ent, m), rs in by_ent.items():
                if len(rs) < 2:
                    continue
                rs.sort(key=lambda r: r["year"])
                a, b = rs[0], rs[-1]
                pct = (b["value"] - a["value"]) / abs(a["value"]) * 100
                add(f"{ent}'s {METRIC_TEXT.get(m, m)} changed from {fmt_value(a['value'], m)} in fiscal {a['year']} to "
                    f"{fmt_value(b['value'], m)} in fiscal {b['year']}, a change of {pct:+.1f}% "
                    f"({fmt_value(b['value'] - a['value'], m)}).", [a["eid"], b["eid"]], "growth", round(pct, 2))
            if len(out) >= 2:  # growth comparison across entities
                best = max(out, key=lambda c: c["value"])
                add(f"The fastest growth was recorded by {best['statement'].split(chr(39))[0]} ({best['value']:+.1f}%).",
                    [e for c in out for e in c["evidence"]], "compare_growth", best["value"])
        elif op == "sum" and vals:
            s = sum(r["value"] for r in vals)
            add(f"The combined {METRIC_TEXT.get(vals[0]['metric'], vals[0]['metric'])} is {fmt_value(s, vals[0]['metric'])} "
                f"({' + '.join(fmt_value(r['value'], r['metric']) for r in vals)}).", [r["eid"] for r in vals], "sum", s)
        elif op == "margin":
            by_ent = {}
            for r in vals:
                by_ent.setdefault((r["entity"], r["year"]), {})[r["metric"]] = r
            margins = []
            for (ent, y), d in by_ent.items():
                if "net_income" in d and "revenue" in d:
                    m = d["net_income"]["value"] / d["revenue"]["value"]
                    margins.append((m, ent, y))
                    add(f"{ent}'s net margin in fiscal {y} was {m:.1%} (net income {fmt_value(d['net_income']['value'], 'x')} / "
                        f"revenue {fmt_value(d['revenue']['value'], 'x')}).", [d["net_income"]["eid"], d["revenue"]["eid"]], "margin", m)
            if len(margins) >= 2:
                best = max(margins)
                add(f"{best[1]} had the higher net margin ({best[0]:.1%}).", [e for c in out for e in c["evidence"]], "compare", best[1])
        return out

    # ------------------------------------------------------------------ main
    def ask(self, query: str, strategy: str = "auto", k: int | None = None, decompose: bool = True,
            verify: bool = True, use_llm: bool = True, contradictions: bool = True) -> dict:
        T0 = time.perf_counter()
        timings = {}
        k = k or self.cfg["retrieval"]["top_k"]
        intent = self.retriever.classify(query)
        companies = self.kb.companies()
        if decompose:
            plan = plan_query(query, intent["label"], companies, self.llm if use_llm else None)
        else:
            plan = Plan(query, intent["label"], [SubQuery(query, purpose="direct")])
            from .reasoning.decompose import detect_metric
            from .retrieval.hybrid import query_entities
            ents = [e for e in query_entities(query) if e in companies]
            plan.entities, plan.metric = ents, detect_metric(query)
            if ents and plan.metric and plan.metric != "net_margin":
                from .text import extract_years
                ys = extract_years(query)
                plan.sub_queries[0] = SubQuery(query, ents[0], plan.metric, ys[0] if ys else None, "lookup")
        timings["plan_ms"] = round(1000 * (time.perf_counter() - T0), 1)

        evidence, c2e, trace = {}, {}, []
        t = time.perf_counter()
        per_sq = [self._retrieve(sq, strategy, k, evidence, c2e, trace, 0) for sq in plan.sub_queries]
        resolved = [self._resolve(sq, e, evidence) for sq, e in zip(plan.sub_queries, per_sq)]

        if plan.operation == "relation_then_lookup":  # dynamic second hop
            found = Counter()
            for eid in per_sq[0]:
                for r in self.kb.chunks[evidence[eid]["idx"]]["relations"]:
                    if r["object"] == plan.relation_entity and r["subject"] in companies:
                        found[r["subject"]] += 1
                    if r["subject"] == plan.relation_entity and r["object"] in companies:
                        found[r["object"]] += 1
            plan.entities = list(found)
            for ent in found:
                sq = SubQuery(f"What was {ent}'s {METRIC_TEXT.get(plan.metric, plan.metric)} in "
                              f"{'fiscal year ' + str(plan.years[0]) if plan.years else 'the most recent fiscal year'}?",
                              ent, plan.metric if plan.metric != "net_margin" else "revenue",
                              plan.years[0] if plan.years else None)
                plan.sub_queries.append(sq)
                eids = self._retrieve(sq, strategy, k, evidence, c2e, trace, 0)
                per_sq.append(eids)
                resolved.append(self._resolve(sq, eids, evidence))
        timings["retrieval_ms"] = round(1000 * (time.perf_counter() - t), 1)

        unknown = [e for e in plan.entities if e not in companies and e not in self.kb.graph.g]
        lookup_plan = any(sq.purpose == "lookup" and sq.metric for sq in plan.sub_queries)
        rounds, verdicts, gen, computed, report_c = 0, [], {}, [], {}
        llm_failed = None
        max_rounds = self.cfg["verification"]["max_rounds"] if verify else 0
        while True:
            computed = self._compute(plan, resolved)
            t = time.perf_counter()
            chunk_meta = {e["chunk_id"]: {"doc_type": e["doc_type"], "file_name": e["file_name"], "company": e["company"]}
                          for e in evidence.values()}
            focus_e = plan.entities or [e["company"] for e in evidence.values() if e["company"]][:1]
            focus_m = [plan.metric] if plan.metric and plan.metric != "net_margin" else (["net_income", "revenue"] if plan.metric else None)
            all_claims = [c for e in evidence.values() for c in e["claims"]]
            numeric_q = bool(plan.metric) or intent["label"] == "verification"
            report_c = {} if not numeric_q else analyse(all_claims, chunk_meta, focus_e, focus_m, self.cfg["verification"]["numeric_tolerance"],
                               plan.years or [r["year"] for r in resolved if r.get("year")][:1]) if contradictions else {}
            timings["contradiction_ms"] = round(1000 * (time.perf_counter() - t), 1)
            # context for generation: resolving chunks first, then the rest by retrieval order
            max_ctx = self.cfg["llm"]["max_context_chunks"]
            order = [r["eid"] for r in resolved if r.get("eid")] + [e for eids in per_sq for e in eids]
            ctx_ids = list(dict.fromkeys(order))[:max(max_ctx, len({r.get('eid') for r in resolved if r.get('eid')}))]
            ctx = [evidence[e] for e in ctx_ids]
            note = "\n".join(f"- {c['reason']}: {c['primary']['text'][:150]} VS {c['secondary']['text'][:150]}"
                             for c in report_c.get("conflicts", [])[:3])
            t = time.perf_counter()
            gen = None
            if use_llm and self.llm is not None:
                try:
                    gen = generate_llm(self.llm, query, ctx, computed, note)
                except Exception as e:
                    from .generation.llm import LLMQuotaExceeded

                    if isinstance(e, LLMQuotaExceeded) and getattr(self, "strict_llm", False):
                        raise  # experiments must not silently fall back to extractive answers
                    gen = None
                    trace.append({"llm_error": str(e)[:200]})
                    llm_failed = str(e)[:200]
            if gen is None:
                gen = generate_extractive(query, ctx, resolved + self._relation_facts(plan, query, evidence, c2e), computed,
                                          report_c.get("conflicts", []), c2e, allow_sentences=not lookup_plan)
            timings["generation_ms"] = round(1000 * (time.perf_counter() - t), 1)
            if not verify:
                verdicts = [{"claim": c["text"], "type": c.get("type"), "evidence": c.get("evidence", []), "status": "not_verified"}
                            for c in gen["claims"]]
                gaps = []
                break
            t = time.perf_counter()
            verdicts = self.verifier.verify(gen["claims"], evidence, computed, ctx_ids)
            if use_llm and gen.get("llm") and not any(v["status"] == "supported" for v in verdicts) \
                    and (any(r.get("claim") for r in resolved) or computed):
                # graceful degradation: every LLM claim failed verification, but verified structured results
                # exist -> answer with the deterministic extractive generator instead of abstaining
                ext = generate_extractive(query, ctx, resolved, computed, report_c.get("conflicts", []), c2e,
                                          allow_sentences=not lookup_plan)
                ext_verdicts = self.verifier.verify(ext["claims"], evidence, computed, ctx_ids)
                if any(v["status"] == "supported" for v in ext_verdicts):
                    trace.append({"generator_fallback": "extractive", "rejected_llm_claims": [v["reason"] for v in verdicts]})
                    gen = {**ext, "llm": {**gen["llm"], "fallback_to_extractive": True}}
                    verdicts = ext_verdicts
            timings["verification_ms"] = round(1000 * (time.perf_counter() - t), 1)
            gaps = coverage(plan, resolved, verdicts, intent["label"])
            bad = [v for v in verdicts if v["status"] == "unsupported"]
            if (not gaps and not bad) or rounds >= max_rounds or unknown:
                break
            rounds += 1  # corrective retrieval: switch strategy, widen depth, re-resolve
            alt = "hybrid" if strategy == "auto" else "auto"
            for i, sq in enumerate(plan.sub_queries):
                if resolved[i].get("claim") and not bad:
                    continue
                eids = self._retrieve(sq, alt, k * (2 ** rounds), evidence, c2e, trace, rounds)
                per_sq[i] = list(dict.fromkeys(per_sq[i] + eids))
                resolved[i] = self._resolve(sq, per_sq[i], evidence)

        # textual (non-numeric) conflicts and explicit "missing information" statements
        sents = [(e["chunk_id"], s) for e in list(evidence.values())[:12] for s in split_sentences(e["text"])
                 if 6 <= len(s.split()) <= 60 and " | " not in s]
        text_conf = []
        if contradictions and verify and intent["label"] in ("verification", "semantic", "relationship"):
            try:
                text_conf = textual_conflicts(sents, self.nli)
            except Exception:
                text_conf = []
        focus_ents = set(plan.entities)
        q_toks0 = set(tokenize(query))
        # explicit "not quantified / not disclosed" statements are only reported when they concern the question
        miss_stmt = [m for m in missing_information(sents)
                     if (not focus_ents or self.kb.chunks[evidence[c2e[m["source"]]]["idx"]]["company"] in focus_ents)
                     and len(q_toks0 & set(tokenize(m["text"]))) / max(1, len(q_toks0)) >= 0.2]

        supported = [v for v in verdicts if v["status"] in ("supported", "not_verified")]
        uncertain = [v for v in verdicts if v["status"] == "uncertain"]
        rejected = [v for v in verdicts if v["status"] == "unsupported"]
        any_resolved = any(r.get("claim") for r in resolved)
        q_toks = set(tokenize(query))
        explicit_missing = [m for m in miss_stmt if len(q_toks & set(tokenize(m["text"]))) / max(1, len(q_toks)) >= 0.3]
        foreign = [e for e in plan.entities if e not in companies]
        if (unknown or (plan.metric and foreign and not [e for e in plan.entities if e in companies])) and not any_resolved:
            decision = "abstain"
            unknown = unknown or foreign
        elif lookup_plan and not any_resolved:
            decision = "abstain"   # a specific figure was asked and none was found in the evidence
        elif explicit_missing and not any_resolved and not computed:
            decision = "abstain"   # the documents explicitly state the information is not available
            gaps = gaps + [f"Documents state: {explicit_missing[0]['text']}"]
        elif not supported and not uncertain:
            decision = "abstain"
        elif gaps:
            decision = "partial"
        else:
            decision = "answer"
        if decision == "abstain":
            answer = ("I cannot answer this reliably from the indexed documents. "
                      + (f"Entities not covered by the corpus: {', '.join(unknown)}. " if unknown else "")
                      + (f"Missing: {'; '.join(gaps)}" if gaps else ""))
        elif rejected and verify:
            answer = " ".join(v["claim"] for v in supported) or gen["answer"]
            answer += f" [{len(rejected)} generated claim(s) were removed because the evidence did not support them.]"
        else:
            answer = gen["answer"]

        def src(eid):
            e = evidence.get(eid)
            if not e:
                return eid
            loc = e["file_name"] + (f" | {e['section']}" if e.get("section") else "") + (f" | p.{e['page']}" if e.get("page") else "")
            return f"{eid}: {loc}"

        report = {
            "supported_facts": [{"claim": v["claim"], "sources": [src(e) for e in v["evidence"]], "basis": v.get("reason")}
                                for v in supported if v.get("type") != "inference"],
            "inferences": list({x["claim"]: x for x in
                                [{"claim": v["claim"], "sources": [src(e) for e in v["evidence"]]} for v in supported if v.get("type") == "inference"]
                                + [{"claim": c["statement"], "sources": [src(e) for e in c["evidence"]], "computed": True} for c in computed]}.values()),
            "conflicts": report_c.get("conflicts", []) + [c for c in text_conf if c["label"] == "textual_contradiction"],
            "explained_differences": report_c.get("explained_differences", []) + [c for c in text_conf if c["label"] != "textual_contradiction"],
            "agreements": report_c.get("agreements", []),
            "missing": list(dict.fromkeys(gaps + [m for m in gen.get("missing", []) if isinstance(m, str)]
                                          + [f"Entity not in corpus: {u}" for u in unknown]
                                          + [f"{m['text']} [{evidence[c2e[m['source']]]['file_name']}]" for m in miss_stmt])),
            "uncertainty": [{"claim": v["claim"], "reason": v["reason"]} for v in uncertain]
                           + [{"claim": v["claim"], "reason": f"rejected: {v['reason']}"} for v in rejected]
                           + ([{"claim": "Some evidence comes from synthetic/secondary memos", "reason": "lower source authority"}]
                              if any(evidence[e]["doc_type"] == "investigation_memo" for e in ctx_ids) else [])
                           + ([{"claim": f"Intent classified as '{intent['label']}' with low confidence", "reason": str(intent.get('confidence'))}]
                              if intent.get("confidence") is not None and intent["confidence"] < 0.6 else []),
        }
        timings["total_ms"] = round(1000 * (time.perf_counter() - T0), 1)
        return {"query": query, "decision": decision, "answer": answer, "intent": intent, "plan": plan.to_dict(),
                "resolved": [{k: v for k, v in r.items() if k != "claim"} | ({"claim_text": r["claim"]["text"]} if r.get("claim") else {})
                             for r in resolved],
                "computed": computed, "verification": verdicts, "report": report, "evidence": evidence,
                "context_ids": ctx_ids, "trace": trace, "rounds": rounds,
                "llm": gen.get("llm") or ({"error": llm_failed} if llm_failed else None), "timings": timings}
