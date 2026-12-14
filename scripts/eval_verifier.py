"""Independent evaluation of the verification mechanism (section F).

A labelled claim-verification set is built from the evaluation ground truth, NOT from
system outputs, so the verifier is tested on its own:
  supported   : reference claim + its gold evidence chunk
  number      : value perturbed by +-3..15%            (numeric hallucination)
  period      : correct entity/metric but value of another fiscal year (temporal mix-up)
  entity      : value of another company                (entity mix-up)
  wrong_cite  : correct claim but citing an unrelated chunk (citation error)
  fabricated  : qualitative statement absent from evidence ("... announced a merger with ...")
Systems compared:
  full verifier (citation + numeric + entity + NLI), NLI-only, numeric-only, and
  (with --llm) an LLM self-check baseline ("Is the claim supported? yes/no").
Metric focus: detecting UNSUPPORTED claims (positive class = unsupported):
precision, recall, F1, plus accuracy per perturbation type.

Usage: python scripts/eval_verifier.py [--llm]
"""
import argparse
import json
import random
import re

import _bootstrap  # noqa: F401
from invest.config import ROOT, load_config
from invest.evaluation import chunk_relevant
from invest.nlu.nli import get_nli
from invest.pipeline import fmt_value
from invest.store import KnowledgeBase
from invest.verification.verifier import Verifier, claim_numbers, fiscal_years
from invest.text import matches_number, numbers

METRIC_TXT = {"revenue": "total revenue", "net_income": "net income", "operating_income": "operating income",
              "eps_diluted": "diluted earnings per share"}


def build_set(kb, Q, rng):
    items = []
    lookups = [q for q in Q if q["type"] == "lookup"]
    by_key = {}
    for c in kb.chunks:
        if c["fmt"] == "json":
            for cl in c["claims"]:
                by_key[(cl["entity"], cl["metric"], cl["period"])] = cl["value"]
    for q in lookups:
        gold_chunks = [c for c in kb.chunks if any(chunk_relevant(c, s) for s in q["evidence"])]
        if not gold_chunks:
            continue
        ev = gold_chunks[0]
        ent, m, y, v = q["entity"], q["metric"], q["year"], float(q["answer_value"])
        mk = lambda val, yy=y, e=ent: f"{e}'s {METRIC_TXT[m]} for fiscal {yy} was {fmt_value(val, m)}."
        items.append({"claim": mk(v), "evidence": ev, "label": "supported", "kind": "supported"})
        f = rng.choice([1.03, 1.07, 1.15, 0.9, 0.95])
        items.append({"claim": mk(v * f), "evidence": ev, "label": "unsupported", "kind": "number"})
        other_y = by_key.get((ent, m, f"FY{y - 1}"))
        if other_y and not matches_number(other_y, [v]):
            items.append({"claim": mk(other_y), "evidence": ev, "label": "unsupported", "kind": "period"})
        others = [k for k in by_key if k[1] == m and k[2] == f"FY{y}" and k[0] != ent]
        if others:
            k = rng.choice(others)
            items.append({"claim": mk(by_key[k]), "evidence": ev, "label": "unsupported", "kind": "entity"})
        unrelated = rng.choice([c for c in kb.chunks if c["company"] != ent and c["fmt"] != "json"])
        items.append({"claim": mk(v), "evidence": unrelated, "label": "unsupported", "kind": "wrong_cite"})
        partner = rng.choice(["Intel Corporation", "Samsung", "Alphabet Inc."])
        items.append({"claim": f"{ent} announced a merger with {partner} in fiscal {y}.", "evidence": ev,
                      "label": "unsupported", "kind": "fabricated"})
    return items


def run(items, decide):
    rows = []
    for it in items:
        pred = decide(it)
        rows.append({**{k: it[k] for k in ("claim", "label", "kind")}, "evidence_file": it["evidence"]["file_name"], "pred": pred})
    tp = sum(r["pred"] == "unsupported" and r["label"] == "unsupported" for r in rows)
    fp = sum(r["pred"] == "unsupported" and r["label"] == "supported" for r in rows)
    fn = sum(r["pred"] != "unsupported" and r["label"] == "unsupported" for r in rows)
    p = tp / (tp + fp) if tp + fp else 0.0
    r_ = tp / (tp + fn) if tp + fn else 0.0
    kinds = sorted({r["kind"] for r in rows})
    per_kind = {k: round(sum((r["pred"] == "unsupported") == (r["label"] == "unsupported") for r in rows if r["kind"] == k)
                         / max(1, sum(r["kind"] == k for r in rows)), 4) for k in kinds}
    acc = sum((r["pred"] == "unsupported") == (r["label"] == "unsupported") for r in rows) / len(rows)
    return {"n": len(rows), "accuracy": round(acc, 4), "unsupported_precision": round(p, 4), "unsupported_recall": round(r_, 4),
            "unsupported_f1": round(2 * p * r_ / (p + r_), 4) if p + r_ else 0.0, "accuracy_by_kind": per_kind}, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--llm-model", help="model for the self-check baseline (default: config llm.model)")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    kb = KnowledgeBase.load(cfg)
    Q = json.loads((ROOT / "eval" / "queries.json").read_text())
    items = build_set(kb, Q, random.Random(3))
    nli = get_nli(cfg["nli"]["model"])
    ver = Verifier(nli, cfg["verification"]["entail_threshold"], cfg["verification"]["numeric_tolerance"])
    ev = lambda it: {"E1": {**it["evidence"], "eid": "E1"}}

    def full(it):
        v = ver.verify_claim({"text": it["claim"], "evidence": ["E1"]}, ev(it))
        return "unsupported" if v["status"] != "supported" else "supported"

    def nli_only(it):
        windows = ver._windows(it["claim"], it["evidence"]["text"])
        p = max((x["entailment"] for x in nli.predict([(w, it["claim"]) for w in windows])), default=0)
        return "supported" if p >= cfg["verification"]["entail_threshold"] else "unsupported"

    def numeric_only(it):
        nums = claim_numbers(it["claim"])
        evn = numbers(it["evidence"]["text"])
        ok = all(matches_number(n, evn) for n in nums)
        return "supported" if ok else "unsupported"

    systems = {"full_verifier": full, "nli_only": nli_only, "numeric_only": numeric_only}
    if a.llm:
        from invest.generation.llm import maybe_llm

        llm = maybe_llm(cfg, a.llm_model)
        if llm:
            def self_check(it):
                r = llm.chat([{"role": "system", "content": "Answer only 'yes' or 'no'."},
                              {"role": "user", "content": f"Evidence:\n{it['evidence']['text'][:2500]}\n\nClaim: {it['claim']}\n"
                                                          "Is the claim fully supported by the evidence?"}], max_tokens=200)
                return "supported" if r["text"].strip().lower().startswith("yes") else "unsupported"
            systems[f"llm_self_check ({llm.model})"] = self_check
    out = {"n_items": len(items), "kinds": {k: sum(i["kind"] == k for i in items) for k in sorted({i["kind"] for i in items})}}
    for name, fn in systems.items():
        print("running", name)
        res, rows = run(items, fn)
        out[name] = res
        safe = re.sub(r"[^\w.-]+", "_", name).strip("_")  # model ids contain ':' and '/' (invalid in Windows file names)
        (ROOT / "results" / f"verifier_rows_{safe}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (ROOT / "results" / "verifier_eval.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
