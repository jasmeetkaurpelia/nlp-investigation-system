"""Main evaluation: retrieval strategies, end-to-end answers, ablations, contradiction component.

Outputs (results/):
  retrieval_by_strategy.csv      - Hit/EvRecall/MRR/nDCG@k per strategy (+ per query type)
  answers_<config>.jsonl          - every pipeline output (for failure analysis)
  answer_metrics.csv              - accuracy per config and query type, latency, abstention
  contradiction_component.json    - planted statements classified with oracle evidence, vs baselines
  summary.md                      - tables to paste into the technical report

Configs (ablation study isolates one component at a time against `full`):
  full            adaptive router + decomposition + verification (+ LLM if --llm)
  no_router       fixed equal-weight hybrid instead of intent-adaptive routing
  no_decompose    single retrieval pass with the original question
  no_verify       generated claims are not checked / no corrective retrieval / no abstention
  bm25_only       lexical retrieval only
  dense_only      dense retrieval only
  no_xbrl         the structured XBRL JSON documents are hidden: tests extraction from free text and tables
Default generation is extractive so ablations isolate retrieval/reasoning components and are
deterministic; add --llm to also run the full system with the LLM generator.

Usage: python scripts/run_eval.py [--llm] [--configs full no_router ...] [--limit N]
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
from invest.config import ROOT, load_config
from invest.evaluation import citation_precision, retrieval_metrics, score_answer
from invest.pipeline import Investigator

CONFIGS = {
    "full": dict(strategy="auto", decompose=True, verify=True),
    "no_router": dict(strategy="hybrid", decompose=True, verify=True),
    "no_decompose": dict(strategy="auto", decompose=False, verify=True),
    "no_verify": dict(strategy="auto", decompose=True, verify=False),
    "bm25_only": dict(strategy="bm25", decompose=True, verify=True),
    "dense_only": dict(strategy="dense", decompose=True, verify=True),
    # text-only: structured XBRL facts hidden -> answers must come from 10-K / press-release / memo TEXT
    "no_xbrl": dict(strategy="auto", decompose=True, verify=True),
}
TYPE_GROUP = lambda t: "multi_hop" if t.startswith("multi_hop") else ("temporal" if t.startswith("temporal") else t)


def eval_retrieval(inv, Q, out_dir, ks=(1, 3, 5, 10)):
    rows = []
    for strat in ("bm25", "dense", "graph", "hybrid", "auto"):
        per = defaultdict(list)
        for q in Q:
            if not q["evidence"]:
                continue
            r = inv.retriever.search(q["query"], strat, max(ks))
            chunks = [inv.kb.chunks[i] for i, _ in r["results"]]
            m = retrieval_metrics(chunks, q["evidence"], ks)
            m["ms"] = r["ms"]
            per["ALL"].append(m)
            per[TYPE_GROUP(q["type"])].append(m)
        for group, ms in per.items():
            row = {"strategy": strat, "group": group, "n": len(ms)}
            for key in ms[0]:
                row[key] = round(sum(m[key] for m in ms) / len(ms), 4)
            rows.append(row)
    with open(out_dir / "retrieval_by_strategy.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def eval_pipeline(inv, Q, name, kwargs, use_llm, out_dir):
    recs = []
    with open(out_dir / f"answers_{name}.jsonl", "w") as f:
        for q in Q:
            t0 = time.perf_counter()
            try:
                res = inv.ask(q["query"], use_llm=use_llm, **kwargs)
            except Exception as e:  # keep evaluating; failure is recorded
                res = {"answer": f"ERROR {e}", "decision": "error", "computed": [], "report": {}, "verification": [],
                       "evidence": {}, "timings": {}, "llm": None, "intent": {}, "plan": {}, "trace": []}
            sc = score_answer(q, res) if res["decision"] != "error" else {"correct": 0.0, "abstained": False}
            # evidence recall of everything the pipeline retrieved (multi-step), vs. single-pass retrieval
            ev_chunks = list(res.get("evidence", {}).values())
            evrec = None
            if q["evidence"] and ev_chunks:
                from invest.evaluation import chunk_relevant

                evrec = sum(any(chunk_relevant(c, s) for c in ev_chunks) for s in q["evidence"]) / len(q["evidence"])
            rec = {"id": q["id"], "type": q["type"], "group": TYPE_GROUP(q["type"]), "query": q["query"], "gold": q["answer"],
                   "answer": res["answer"], "decision": res["decision"], **sc, "pipeline_evidence_recall": evrec,
                   "citation_precision": citation_precision(q, res) if res["decision"] != "error" else None,
                   "intent_pred": res.get("intent", {}).get("label"), "intent_gold": q["intent"],
                   "operation": res.get("plan", {}).get("operation"), "n_subqueries": len(res.get("plan", {}).get("sub_queries", [])),
                   "rounds": res.get("rounds"), "n_claims": len(res.get("verification", [])),
                   "n_unsupported": sum(v.get("status") == "unsupported" for v in res.get("verification", [])),
                   "latency_ms": round(1000 * (time.perf_counter() - t0), 1), "timings": res.get("timings"), "llm": res.get("llm"),
                   "n_conflicts": len(res.get("report", {}).get("conflicts", [])),
                   "llm_fallback": bool(use_llm and (not res.get("llm") or "error" in (res.get("llm") or {})))}
            f.write(json.dumps(rec, default=str) + "\n")
            recs.append(rec)
            print(f"[{name}] {q['id']} {q['type']:28s} correct={rec['correct']:.2f} decision={rec['decision']:8s} {rec['latency_ms']:.0f}ms")
    return recs


def summarise(recs):
    rows = []
    groups = defaultdict(list)
    for r in recs:
        groups["ALL"].append(r)
        groups[r["group"]].append(r)
    for g, rs in groups.items():
        ans = [r for r in rs if r["type"] != "unanswerable"]
        una = [r for r in rs if r["type"] == "unanswerable"]
        cp = [r["citation_precision"] for r in rs if r["citation_precision"] is not None]
        er = [r["pipeline_evidence_recall"] for r in rs if r["pipeline_evidence_recall"] is not None]
        lat = sorted(r["latency_ms"] for r in rs)
        rows.append({"group": g, "n": len(rs), "accuracy": round(sum(r["correct"] for r in rs) / len(rs), 4),
                     "false_abstention": round(sum(r["abstained"] for r in ans) / len(ans), 4) if ans else None,
                     "abstention_recall": round(sum(r["abstained"] for r in una) / len(una), 4) if una else None,
                     "citation_precision": round(sum(cp) / len(cp), 4) if cp else None,
                     "pipeline_evidence_recall": round(sum(er) / len(er), 4) if er else None,
                     "latency_ms_median": lat[len(lat) // 2], "latency_ms_p90": lat[int(0.9 * (len(lat) - 1))],
                     "llm_fallbacks": sum(bool(r.get("llm_fallback")) for r in rs)})
    return rows


def eval_contradiction_component(inv, out_dir):
    """Oracle-evidence evaluation of section E: each planted memo statement vs its XBRL reference."""
    from invest.reasoning.claims import Claim, claims_from_sentence
    from invest.reasoning.contradictions import compare
    from invest.text import close

    cfg = inv.cfg
    gt = json.loads((Path(cfg["data_dir"]) / "memos_ground_truth.json").read_text())
    labels = {"supported", "genuine_contradiction", "period_difference", "scope_difference", "entity_difference", "terminology_variant"}
    rows = []
    for s in gt["statements"]:
        if s["label"] not in labels:
            continue
        doc_ent = s["entity"]
        fy = s.get("compared_with_fiscal_year") or s.get("fiscal_year")
        if s["label"] == "entity_difference" or s.get("period") == "quarter":
            fy = max(int(c["period"][2:]) for c in inv.kb.facts(doc_ent, "revenue") if c["period"].startswith("FY"))
        ref = next((Claim(**c) for c in inv.kb.facts(doc_ent, s["metric"]) if c["period"] == f"FY{fy}"), None)
        cl = claims_from_sentence(s["text"], doc_ent, fy)
        cl = [c for c in cl if c.metric == s["metric"]] or cl
        if not ref or not cl:
            rows.append({"id": s["id"], "gold": s["label"], "system": "extraction_failed", "naive": "extraction_failed", "nli": "extraction_failed"})
            continue
        c = cl[0]
        sys_label, reason = compare(c, ref, cfg["verification"]["numeric_tolerance"])
        naive = "consistent" if close(c.value, ref.value, 0.005) else "genuine_contradiction"
        try:
            p = inv.nli.predict([(ref.text, s["text"])])[0]
            nli_label = "genuine_contradiction" if p.get("contradiction", 0) > 0.5 else "consistent"
        except Exception:
            nli_label = "n/a"
        rows.append({"id": s["id"], "gold": s["label"], "system": sys_label, "naive": naive, "nli": nli_label,
                     "reason": reason, "extracted": c.to_dict(), "reference": ref.to_dict()})
    norm = lambda l: "consistent" if l in ("supported", "consistent", "terminology_variant") else l
    res = {"n": len(rows), "rows": rows}
    for sysname in ("system", "naive", "nli"):
        fine = sum(norm(r[sysname]) == norm(r["gold"]) for r in rows) / max(1, len(rows))
        tp = sum(r[sysname] == "genuine_contradiction" and r["gold"] == "genuine_contradiction" for r in rows)
        fp = sum(r[sysname] == "genuine_contradiction" and r["gold"] != "genuine_contradiction" for r in rows)
        fn = sum(r[sysname] != "genuine_contradiction" and r["gold"] == "genuine_contradiction" for r in rows)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        res[sysname] = {"fine_grained_accuracy": round(fine, 4), "conflict_precision": round(pr, 4), "conflict_recall": round(rc, 4),
                        "conflict_f1": round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0}
    (out_dir / "contradiction_component.json").write_text(json.dumps(res, indent=1))
    return res


def md_table(rows, cols):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="also evaluate full system with the LLM generator")
    ap.add_argument("--llm-model")
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    Q = json.loads((ROOT / "eval" / "queries.json").read_text())[: a.limit]
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    inv = Investigator(cfg, llm_model=a.llm_model, use_llm=a.llm)
    print("== retrieval")
    rrows = eval_retrieval(inv, Q, out)
    print("== contradiction component")
    crow = eval_contradiction_component(inv, out)
    all_rows = []
    runs = [(c, CONFIGS[c], False) for c in a.configs]
    if a.llm and inv.llm is not None:
        runs.insert(0, (f"full_llm_{inv.llm.model.split('/')[-1]}", CONFIGS["full"], True))
    for name, kw, use_llm in runs:
        inv.retriever.exclude = {c["idx"] for c in inv.kb.chunks if c["doc_type"] == "financial_data"} if name == "no_xbrl" else set()
        recs = eval_pipeline(inv, Q, name, kw, use_llm, out)
        for r in summarise(recs):
            all_rows.append({"config": name, **r})
    with open(out / "answer_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    md = ["# Evaluation summary (auto-generated by scripts/run_eval.py)", "",
          f"Queries: {len(Q)}; index: {len(inv.kb.docs)} documents, {len(inv.kb.chunks)} chunks; "
          f"embedding: {cfg['embedding']['model']} ({cfg['embedding']['index_type']}); intent model: "
          f"{'fine-tuned' if inv.intent_model else 'rules (no trained model found)'}", "",
          "## Retrieval (single pass with the original query)", "",
          md_table([r for r in rrows if r["group"] == "ALL"], ["strategy", "n", "hit@1", "hit@5", "evrecall@5", "evrecall@10", "mrr", "ndcg@10", "ms"]),
          "", "### Retrieval by query type (EvRecall@10)", "",
          md_table(sorted([r for r in rrows if r["group"] != "ALL"], key=lambda r: (r["group"], r["strategy"])),
                   ["group", "strategy", "n", "evrecall@10", "mrr"]),
          "", "## End-to-end answers and ablations", "",
          md_table([r for r in all_rows if r["group"] == "ALL"], ["config", "n", "accuracy", "false_abstention", "abstention_recall",
                                                                  "citation_precision", "pipeline_evidence_recall", "latency_ms_median"]),
          "", "### Accuracy by query type", "",
          md_table(sorted([r for r in all_rows if r["group"] != "ALL"], key=lambda r: (r["group"], r["config"])),
                   ["group", "config", "n", "accuracy", "pipeline_evidence_recall"]),
          "", "## Contradiction analysis (oracle evidence, planted memo statements)", "",
          md_table([{"system": s, **crow[s]} for s in ("system", "naive", "nli")],
                   ["system", "fine_grained_accuracy", "conflict_precision", "conflict_recall", "conflict_f1"])]
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
