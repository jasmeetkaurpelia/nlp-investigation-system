"""Generate SYNTHETIC investigation memos (PDF) with planted, labelled test cases.

Why: real filings rarely contradict each other, but section E of the brief requires
distinguishing genuine contradictions from period / entity / scope / terminology
differences. We therefore create analyst-style memos whose figures are DERIVED FROM
THE REAL XBRL VALUES (data/corpus/json/*_xbrl_facts.json) and then deliberately
(a) repeated correctly, (b) perturbed (genuine contradiction), (c) stated for another
period, (d) stated for a narrower scope, (e) attributed to another entity,
(f) re-worded / rounded (terminology), (g) left unquantified (missing information).

Every planted statement is written to data/memos_ground_truth.json with its label.
All memos carry a 'SYNTHETIC TEST DOCUMENT' banner; this is documented in the report.
The relationship sentences are public, widely reported facts (cited in the report).
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("INVEST_DATA", ROOT / "data"))
CORPUS = DATA / "corpus"

# Which metric gets the planted contradiction, the multiplier, and the company's own
# revenue term (terminology). Varied per company so memos are not identical templates.
PLAN = {
    "AAPL": {"contra": ("net_income", 1.08), "supported": "revenue", "term": "total net sales"},
    "MSFT": {"contra": ("operating_income", 0.93), "supported": "revenue", "term": "revenue"},
    "NVDA": {"contra": ("revenue", 1.06), "supported": "gross_profit", "term": "revenue"},
    "TSLA": {"contra": ("net_income", 0.90), "supported": "revenue", "term": "total revenues"},
}
OTHER = {"AAPL": "MSFT", "MSFT": "NVDA", "NVDA": "TSLA", "TSLA": "AAPL"}
METRIC_TEXT = {"revenue": "revenue", "net_income": "net income", "operating_income": "operating income",
               "gross_profit": "gross profit", "eps_diluted": "diluted earnings per share"}
RELATIONS = {  # (subject, relation, object, sentence) -- public facts, see report for sources
    "AAPL": [("Apple Inc.", "supplier", "Taiwan Semiconductor Manufacturing Company",
              "Apple Inc. relies on Taiwan Semiconductor Manufacturing Company (TSMC) as the foundry for its in-house designed processors.")],
    "MSFT": [("Microsoft Corporation", "acquired", "Activision Blizzard",
              "Microsoft Corporation completed its acquisition of Activision Blizzard in October 2023."),
             ("Microsoft Corporation", "partner", "OpenAI",
              "Microsoft Corporation maintains a strategic partnership with OpenAI and provides cloud infrastructure through Azure.")],
    "NVDA": [("NVIDIA Corporation", "supplier", "Taiwan Semiconductor Manufacturing Company",
              "NVIDIA Corporation relies on Taiwan Semiconductor Manufacturing Company (TSMC) to manufacture its GPUs."),
             ("NVIDIA Corporation", "customer", "Microsoft Corporation",
              "Microsoft Corporation is one of the large cloud customers purchasing NVIDIA Corporation data center GPUs.")],
    "TSLA": [("Tesla, Inc.", "supplier", "Panasonic",
              "Tesla, Inc. sources lithium-ion battery cells from Panasonic, among other suppliers.")],
}


def load_facts() -> dict:
    out = {}
    for p in sorted((CORPUS / "json").glob("*_xbrl_facts.json")):
        d = json.loads(p.read_text())
        out[d["ticker"]] = d
    if not out:
        raise SystemExit("No XBRL facts found. Run scripts/download_sec.py first.")
    return out


def annual(d: dict, metric: str, fy: int) -> dict | None:
    for f in d["facts"]:
        if f["metric"] == metric and f["period_type"] == "annual" and f["fiscal_year"] == fy:
            return f
    return None


def money_m(v: float) -> str:
    return f"${v / 1e6:,.0f} million"


def build_statements(t: str, facts: dict) -> tuple[list[dict], int]:
    d = facts[t]
    name = d["entity"]
    fy = max(f["fiscal_year"] for f in d["facts"] if f["period_type"] == "annual" and f["metric"] == "revenue")
    plan = PLAN[t]
    S: list[dict] = []

    def add(kind, text, **gt):
        S.append({"id": f"{t}-S{len(S)+1}", "ticker": t, "entity": name, "label": kind, "text": text, **gt})

    sup = annual(d, plan["supported"], fy)
    if sup:
        term = plan["term"] if plan["supported"] == "revenue" else METRIC_TEXT[plan["supported"]]
        add("supported", f"According to the company's annual report, {term} for fiscal {fy} amounted to {money_m(sup['value'])}.",
            metric=plan["supported"], fiscal_year=fy, stated_value=sup["value"], true_value=sup["value"])

    m, mult = plan["contra"]
    c = annual(d, m, fy)
    if c:
        wrong = round(c["value"] * mult / 1e6) * 1e6
        add("genuine_contradiction", f"Our review of internal management accounts indicates that {METRIC_TEXT[m]} for fiscal {fy} was {money_m(wrong)}.",
            metric=m, fiscal_year=fy, stated_value=wrong, true_value=c["value"])

    prev = annual(d, "revenue", fy - 1)
    if prev:
        add("period_difference", f"In the prior fiscal year (fiscal {fy - 1}) revenue was {money_m(prev['value'])}.",
            metric="revenue", fiscal_year=fy - 1, stated_value=prev["value"], true_value=prev["value"],
            compared_with_fiscal_year=fy)

    q = sorted([f for f in d["facts"] if f["metric"] == "revenue" and f["period_type"] == "quarter"],
               key=lambda f: f["end"])
    if q:
        qf = q[-1]
        add("period_difference", f"Revenue for the quarter ended {qf['end']} was {money_m(qf['value'])}.",
            metric="revenue", period="quarter", period_end=qf["end"], stated_value=qf["value"], true_value=qf["value"])

    rev = annual(d, "revenue", fy)
    if rev:
        rounded = round(rev["value"] / 1e9, 1)
        add("terminology_variant", f"Top-line turnover came to roughly ${rounded} billion in fiscal {fy}.",
            metric="revenue", fiscal_year=fy, stated_value=rounded * 1e9, true_value=rev["value"])
        seg = round(rev["value"] * 0.58 / 1e6) * 1e6
        add("scope_difference", f"The largest reportable segment alone generated revenue of about {money_m(seg)} in fiscal {fy}.",
            metric="revenue", fiscal_year=fy, scope="segment", stated_value=seg, true_value=None)

    o = facts.get(OTHER[t])
    if o:
        ofy = max(f["fiscal_year"] for f in o["facts"] if f["period_type"] == "annual" and f["metric"] == "net_income")
        on = annual(o, "net_income", ofy)
        if on:
            add("entity_difference", f"For comparison, {o['entity']} reported net income of {money_m(on['value'])} for fiscal {ofy}.",
                metric="net_income", fiscal_year=ofy, about_entity=o["entity"], stated_value=on["value"], true_value=on["value"])

    add("missing_information", "The financial impact of the supplier review raised by the client has not been quantified in any document available to us.",
        topic="supplier review impact")
    for subj, rel, obj, sent in RELATIONS[t]:
        add("relationship", sent, subject=subj, relation=rel, object=obj)
    return S, fy


def write_pdf(path: Path, title: str, statements: list[dict], date: str, extra: list[str] | None = None) -> None:
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4, title=title)
    story = [Paragraph(title, styles["Title"]),
             Paragraph("SYNTHETIC TEST DOCUMENT - generated by scripts/make_memos.py for NLP evaluation. "
                       "Figures are derived from SEC XBRL data and partly perturbed on purpose.", styles["Italic"]),
             Paragraph(f"Date: {date} &nbsp;&nbsp; Prepared by: Investigation Desk (synthetic)", styles["Normal"]),
             Spacer(1, 12), Paragraph("Findings", styles["Heading2"])]
    for s in statements:
        story.append(Paragraph(s["text"], styles["BodyText"]))
        story.append(Spacer(1, 6))
    for e in extra or []:
        story.append(Paragraph(e, styles["BodyText"]))
    doc.build(story)


def main() -> None:
    facts = load_facts()
    out_dir = CORPUS / "pdf"
    out_dir.mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    gt = {"generated": today, "memos": [], "statements": [], "near_duplicates": []}
    for t in facts:
        if t not in PLAN:
            continue
        S, fy = build_statements(t, facts)
        name = facts[t]["entity"]
        path = out_dir / f"{t}_investigation_memo.pdf"
        write_pdf(path, f"Investigation Memo: {name}", S, today)
        meta = {"company": name, "ticker": t, "doc_type": "investigation_memo", "synthetic": True,
                "source": "generated by scripts/make_memos.py", "memo_date": today, "fiscal_year_focus": fy}
        Path(str(path) + ".meta.json").write_text(json.dumps(meta, indent=2))
        gt["memos"].append({"file": path.name, "ticker": t})
        for s in S:
            s["file"] = path.name
        gt["statements"].extend(S)
        print("wrote", path.name, len(S), "statements")

    # one near-duplicate (re-issued memo with small edits) to demonstrate near-duplicate detection
    if "MSFT" in facts:
        S, _ = build_statements("MSFT", facts)
        S[0] = {**S[0], "text": S[0]["text"].replace("According to", "As stated in")}
        dup = out_dir / "MSFT_investigation_memo_reissued.pdf"
        write_pdf(dup, f"Investigation Memo: {facts['MSFT']['entity']}", S, today,
                  extra=["Re-issued with minor editorial corrections."])
        Path(str(dup) + ".meta.json").write_text(json.dumps(
            {"company": facts["MSFT"]["entity"], "ticker": "MSFT", "doc_type": "investigation_memo",
             "synthetic": True, "source": "generated by scripts/make_memos.py (near-duplicate test)"}, indent=2))
        gt["near_duplicates"].append(["MSFT_investigation_memo.pdf", dup.name])
    (DATA / "memos_ground_truth.json").write_text(json.dumps(gt, indent=2))
    print("ground truth -> data/memos_ground_truth.json")


if __name__ == "__main__":
    main()
