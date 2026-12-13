"""Build the evaluation set (eval/queries.json): >= 50 queries with reference answers and
relevant evidence, covering every query type the brief asks for.

Reference answers are computed DIRECTLY from the raw trimmed XBRL JSON and the memo
ground-truth file, i.e. independently of the retrieval / generation code under test.
Each numeric reference is then cross-checked against the TEXT of the SEC filings
(10-K / press release HTML): `verification.text_match` records whether the same number
occurs in an independent document. `eval/manual_verification.csv` lists queries for a
human spot check (fill in the 'checked_by_student' column).

Evidence relevance: a retrieved chunk is relevant if its file name starts with
`file_prefix` and its text contains all strings in `contains`.

Usage: python scripts/build_eval.py
"""
import csv
import json
import re
from pathlib import Path

import _bootstrap  # noqa: F401
from invest.config import ROOT, load_config
from invest.ingestion.parsers import parse_file

M_TXT = {"revenue": "total revenue", "net_income": "net income", "operating_income": "operating income",
         "eps_diluted": "diluted earnings per share", "gross_profit": "gross profit"}
SHORT = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "TSLA": "Tesla"}


def m_str(v):  # how the number appears in filings (USD millions with thousands separators)
    return f"{v / 1e6:,.0f}"


def val_str(v, metric):
    return f"${v:.2f}" if metric == "eps_diluted" else f"${v / 1e6:,.0f} million"


def needle(v, metric):
    return f"{v:.2f}" if metric == "eps_diluted" else m_str(v)


def main():
    cfg = load_config()
    data = Path(cfg["data_dir"])
    corpus = data / "corpus"
    facts = {}
    for p in sorted((corpus / "json").glob("*_xbrl_facts.json")):
        d = json.loads(p.read_text())
        facts[d["ticker"]] = d
    gt = json.loads((data / "memos_ground_truth.json").read_text())
    html_text = {}
    for p in sorted((corpus / "html").glob("*.htm")):
        html_text[p.name] = re.sub(r"\s+", " ", parse_file(p).text)

    def annual(t, metric, fy):
        return next((f for f in facts[t]["facts"] if f["metric"] == metric and f["period_type"] == "annual"
                     and f["fiscal_year"] == fy), None)

    def latest_fy(t):
        return max(f["fiscal_year"] for f in facts[t]["facts"] if f["period_type"] == "annual" and f["metric"] == "revenue")

    def text_match(t, v, metric):
        n = needle(v, metric)
        return sorted(f for f, txt in html_text.items() if f.startswith(t) and n in txt)

    def ev_fact(t, v, metric, fy):
        e = [{"file_prefix": f"{t}_xbrl_facts", "contains": [val_str(v, metric).split(" ")[0], f"fiscal year {fy}"]}]
        for f in text_match(t, v, metric):
            e.append({"file_prefix": f.rsplit(".", 1)[0], "contains": [needle(v, metric)]})
        return e

    Q = []

    def add(query, intent, qtype, answer, answer_value, answer_type, evidence, verification, **extra):
        Q.append({"id": f"Q{len(Q) + 1:02d}", "query": query, "intent": intent, "type": qtype, "answer": answer,
                  "answer_value": answer_value, "answer_type": answer_type, "evidence": evidence,
                  "verification": verification, **extra})

    tick = [t for t in ("AAPL", "MSFT", "NVDA", "TSLA") if t in facts]
    # ---------------- A. single-fact look-ups (exact terminology + temporal anchor)
    phr = {"revenue": ["What was {n}'s total revenue in fiscal {y}?", "How much revenue did {n} report for fiscal year {y}?"],
           "net_income": ["What net income did {n} report for fiscal {y}?", "How much did {n} earn (net income) in fiscal year {y}?"],
           "eps_diluted": ["What were {n}'s diluted earnings per share for fiscal {y}?"],
           "operating_income": ["What was {n}'s operating income in fiscal {y}?"]}
    for i, t in enumerate(tick):
        name, fy = facts[t]["entity"], latest_fy(t)
        for metric, y in (("revenue", fy), ("net_income", fy), ("eps_diluted", fy), ("operating_income", fy - 1)):
            f = annual(t, metric, y)
            if not f:
                continue
            q = phr[metric][i % len(phr[metric])].format(n=SHORT[t], y=y)
            add(q, "lookup", "lookup", f"{name} reported {M_TXT[metric]} of {val_str(f['value'], metric)} for fiscal {y}.",
                f["value"], "number", ev_fact(t, f["value"], metric, y),
                {"method": "XBRL companyfacts", "accession": f["accession"], "text_match": text_match(t, f["value"], metric)},
                entity=name, metric=metric, year=y)
    # ---------------- B. temporal
    for t in tick:
        name, fy = facts[t]["entity"], latest_fy(t)
        metric = "revenue" if t in ("AAPL", "NVDA") else "net_income"
        a, b = annual(t, metric, fy - 1), annual(t, metric, fy)
        if a and b:
            pct = (b["value"] - a["value"]) / abs(a["value"]) * 100
            add(f"How did {SHORT[t]}'s {M_TXT[metric]} change from fiscal {fy - 1} to fiscal {fy}?", "temporal", "temporal_multi_step",
                f"{M_TXT[metric].capitalize()} went from {val_str(a['value'], metric)} (FY{fy - 1}) to {val_str(b['value'], metric)} (FY{fy}), {pct:+.1f}%.",
                round(pct, 1), "percent", ev_fact(t, a["value"], metric, fy - 1) + ev_fact(t, b["value"], metric, fy),
                {"method": "computed from XBRL", "text_match": text_match(t, b["value"], metric)}, entity=name, metric=metric, years=[fy - 1, fy])
    if "MSFT" in facts:
        add("When did Microsoft complete its acquisition of Activision Blizzard?", "temporal", "temporal_event",
            "Microsoft completed the acquisition of Activision Blizzard in October 2023 (October 13, 2023).", "October 2023", "text",
            [{"file_prefix": "MSFT", "contains": ["Activision"]}], {"method": "memo + 10-K text; public record (Microsoft press release 13 Oct 2023)"},
            keywords=["October", "2023"])
    # ---------------- C. multi-hop across entities
    pairs = [("AAPL", "MSFT", "revenue", "compare"), ("NVDA", "TSLA", "net_income", "compare"), ("MSFT", "NVDA", "operating_income", "compare"),
             ("AAPL", "TSLA", "revenue", "difference"), ("MSFT", "AAPL", "net_income", "difference"),
             ("NVDA", "MSFT", "revenue", "sum"), ("AAPL", "NVDA", "net_margin", "margin"), ("TSLA", "MSFT", "net_margin", "margin")]
    for a_t, b_t, metric, op in pairs:
        if a_t not in facts or b_t not in facts:
            continue
        ya, yb = latest_fy(a_t), latest_fy(b_t)
        y = min(ya, yb)
        A, B = SHORT[a_t], SHORT[b_t]
        if metric == "net_margin":
            na, ra, nb, rb = annual(a_t, "net_income", y), annual(a_t, "revenue", y), annual(b_t, "net_income", y), annual(b_t, "revenue", y)
            if not all([na, ra, nb, rb]):
                continue
            ma, mb = na["value"] / ra["value"], nb["value"] / rb["value"]
            win = facts[a_t]["entity"] if ma > mb else facts[b_t]["entity"]
            add(f"Who had the better net margin in fiscal {y}, {A} or {B}?", "multi_hop", "multi_hop_ratio",
                f"{win} ({A}: {ma:.1%}, {B}: {mb:.1%}; net income / revenue, fiscal {y}).", win, "entity",
                ev_fact(a_t, na["value"], "net_income", y) + ev_fact(a_t, ra["value"], "revenue", y)
                + ev_fact(b_t, nb["value"], "net_income", y) + ev_fact(b_t, rb["value"], "revenue", y),
                {"method": "computed from XBRL"}, entities=[facts[a_t]["entity"], facts[b_t]["entity"]], year=y, n_hops=4)
            continue
        fa, fb = annual(a_t, metric, y), annual(b_t, metric, y)
        if not (fa and fb):
            continue
        ev = ev_fact(a_t, fa["value"], metric, y) + ev_fact(b_t, fb["value"], metric, y)
        if op == "compare":
            win = facts[a_t]["entity"] if fa["value"] > fb["value"] else facts[b_t]["entity"]
            add(f"Which company had higher {M_TXT[metric]} in fiscal {y}, {A} or {B}?", "multi_hop", "multi_hop_compare",
                f"{win} ({A}: {val_str(fa['value'], metric)}, {B}: {val_str(fb['value'], metric)}).", win, "entity", ev,
                {"method": "computed from XBRL"}, entities=[facts[a_t]["entity"], facts[b_t]["entity"]], year=y, n_hops=2)
        elif op == "difference":
            d = abs(fa["value"] - fb["value"])
            add(f"What was the difference between {A}'s and {B}'s {M_TXT[metric]} in fiscal {y}?", "multi_hop",
                "multi_hop_difference", f"Difference {val_str(d, metric)}.", d, "number", ev, {"method": "computed from XBRL"},
                entities=[facts[a_t]["entity"], facts[b_t]["entity"]], year=y, n_hops=2)
        elif op == "sum":
            s = fa["value"] + fb["value"]
            add(f"What was the combined {M_TXT[metric]} of {A} and {B} in fiscal {y}?", "multi_hop", "multi_hop_sum",
                f"{val_str(s, metric)}.", s, "number", ev, {"method": "computed from XBRL"},
                entities=[facts[a_t]["entity"], facts[b_t]["entity"]], year=y, n_hops=2)
    tsmc = [s for s in gt["statements"] if s["label"] == "relationship" and "Taiwan" in s.get("object", "")]
    if tsmc:
        ents = sorted({s["subject"] for s in tsmc})
        y = min(latest_fy(t) for t in tick if facts[t]["entity"] in ents)
        vals = {e: annual(t, "revenue", y)["value"] for t in tick for e in ents if facts[t]["entity"] == e and annual(t, "revenue", y)}
        if vals:
            win = max(vals, key=vals.get)
            add(f"Of the companies that rely on TSMC, which had the highest revenue in fiscal {y}?", "multi_hop", "multi_hop_relation_then_lookup",
                f"{win} (" + ", ".join(f"{e}: {val_str(v, 'revenue')}" for e, v in vals.items()) + ")", win, "entity",
                [{"file_prefix": s["file"].rsplit(".", 1)[0], "contains": ["Taiwan"]} for s in tsmc], {"method": "memo relations + XBRL"},
                entities=ents, year=y, n_hops=1 + len(ents))
    # ---------------- D. relationships
    rel_q = {("supplier", "Taiwan Semiconductor Manufacturing Company"): "Which companies in the corpus rely on TSMC?",
             ("acquired", "Activision Blizzard"): "What company did Microsoft acquire in 2023?",
             ("partner", "OpenAI"): "Which AI company does Microsoft have a strategic partnership with?",
             ("supplier", "Panasonic"): "Who supplies battery cells to Tesla?",
             ("customer", "Microsoft Corporation"): "Which cloud company is described as a customer of NVIDIA?"}
    for (rel, obj), q in rel_q.items():
        hits = [s for s in gt["statements"] if s["label"] == "relationship" and s["relation"] == rel and s["object"] == obj]
        if not hits:
            continue
        if obj == "Taiwan Semiconductor Manufacturing Company":
            ans = sorted({h["subject"] for h in hits})
        else:
            ans = [obj]
        add(q, "relationship", "relationship", "; ".join(h["text"] for h in hits), ans, "entity_list",
            [{"file_prefix": h["file"].rsplit(".", 1)[0], "contains": [h["object"].split()[0]]} for h in hits],
            {"method": "planted relation in synthetic memo (public fact, see report)"})
    # ---------------- E. contradiction / evidence intelligence
    for s in gt["statements"]:
        if s["label"] not in ("genuine_contradiction", "supported", "scope_difference", "period_difference"):
            continue
        if s["label"] == "period_difference" and s.get("period") == "quarter":
            continue
        t, name = s["ticker"], s["entity"]
        mt = M_TXT.get(s["metric"], s["metric"])
        fy = s.get("compared_with_fiscal_year", s.get("fiscal_year"))
        if s["label"] == "genuine_contradiction":
            q = f"Do the investigation memo and the SEC filings agree on {SHORT[t]}'s {mt} for fiscal {fy}?"
            ans = f"No - genuine contradiction: memo states {val_str(s['stated_value'], s['metric'])}, SEC data {val_str(s['true_value'], s['metric'])}."
        elif s["label"] == "supported":
            q = f"The {SHORT[t]} investigation memo states {mt} of {val_str(s['stated_value'], s['metric'])} for fiscal {fy}. Is this consistent with the SEC filings?"
            ans = f"Yes - consistent ({val_str(s['true_value'], s['metric'])})."
        elif s["label"] == "scope_difference":
            q = f"The {SHORT[t]} memo gives a revenue figure of {val_str(s['stated_value'], 'revenue')} for fiscal {fy}. Does it contradict the reported total revenue?"
            ans = "No - it refers to a single segment (different scope), not total revenue."
        else:
            q = f"The {SHORT[t]} memo reports revenue of {val_str(s['stated_value'], 'revenue')}. Does this conflict with {SHORT[t]}'s fiscal {fy} revenue?"
            ans = f"No - it is the fiscal {s['fiscal_year']} figure (different reporting period)."
        add(q, "verification", "contradiction", ans, s["label"], "label",
            [{"file_prefix": s["file"].rsplit(".", 1)[0], "contains": [needle(s["stated_value"], s["metric"]) if s["metric"] != "eps_diluted" else ""]}],
            {"method": "planted statement in synthetic memo; reference from XBRL"}, entity=name, metric=s["metric"], year=fy, statement_id=s["id"])
    # ---------------- F. semantic (descriptive) questions - evidence keywords, MANUAL verification required
    sem = [("NVDA", "What does NVIDIA say about the impact of U.S. export controls on its business?", ["export"], ["export control", "China"]),
           ("AAPL", "How does Apple describe the competitive environment for its products?", ["compet"], ["competitive", "price"]),
           ("TSLA", "What supply chain risks does Tesla describe for battery cells and raw materials?", ["cell"], ["battery", "supply"]),
           ("MSFT", "How does Microsoft describe the risks associated with artificial intelligence?", ["AI"], ["AI", "risk"]),
           ("AAPL", "What does Apple say about the effect of foreign currency exchange rates on its results?", ["currenc"], ["foreign currency", "exchange"])]
    for t, q, contains, kw in sem:
        if t in facts:
            add(q, "semantic", "semantic", "Descriptive answer; must cite the risk-factor / MD&A passage (keywords: " + ", ".join(kw) + ").",
                None, "text", [{"file_prefix": f"{t}_10-K", "contains": contains}], {"method": "manual check required"}, keywords=kw)
    # ---------------- G. unanswerable (abstention)
    una = [("What was Intel's revenue in fiscal 2024?", "Intel is not in the corpus."),
           ("What was Apple's revenue in fiscal 2035?", "Future period, not reported."),
           ("What was NVIDIA's revenue from its quantum computing division last year?", "No such segment figure is reported."),
           ("What was Tesla's net income in fiscal 2012?", "Period outside the indexed data."),
           ("What is the financial impact of the supplier review mentioned in the Apple memo?", "Explicitly not quantified in any document.")]
    for q, why in una:
        add(q, "lookup" if "impact" not in q else "semantic", "unanswerable", why, None, "abstain", [], {"method": "by construction"})

    out = ROOT / "eval"
    out.mkdir(exist_ok=True)
    (out / "queries.json").write_text(json.dumps(Q, indent=1))
    with open(out / "manual_verification.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "query", "reference_answer", "auto_text_match", "checked_by_student (yes/no + source page)"])
        for q in Q:
            w.writerow([q["id"], q["query"], q["answer"], ";".join(q["verification"].get("text_match", []) or []), ""])
    from collections import Counter

    print(f"{len(Q)} queries -> eval/queries.json", dict(Counter(q["type"] for q in Q)))
    num = [q for q in Q if q["type"] == "lookup"]
    print(f"lookup references also found in filing text: {sum(bool(q['verification']['text_match']) for q in num)}/{len(num)}")


if __name__ == "__main__":
    main()
