"""Create a tiny FICTIONAL corpus in the same layout as the real one, for smoke tests.

Values are invented; this is only used by tests (INVEST_DATA=tests/fixture_data).
Usage: python tests/make_fixture_corpus.py && INVEST_DATA=tests/fixture_data python scripts/make_memos.py
"""
import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent / "fixture_data"
random.seed(0)
CO = {"AAPL": ("Apple Inc.", "09-28", 380e9), "MSFT": ("Microsoft Corporation", "06-30", 240e9),
      "NVDA": ("NVIDIA Corporation", "01-26", 120e9), "TSLA": ("Tesla, Inc.", "12-31", 95e9)}
FILLER = [
    "The Company designs, manufactures and markets products and related services worldwide.",
    "Competition in the markets in which the Company operates is intense and characterized by rapid technological change.",
    "The Company depends on component suppliers, many of which are located outside the United States.",
    "Export controls imposed by the U.S. government may restrict sales of certain products to customers in China.",
    "Foreign currency fluctuations could adversely affect the Company's results of operations.",
    "The Company is subject to legal proceedings and claims in the ordinary course of business.",
    "Gross margin was affected by product mix, pricing and component costs.",
    "Research and development expense increased primarily due to headcount-related costs.",
]


def facts_for(t, name, mmdd, base):
    facts = []
    for i, fy in enumerate([2022, 2023, 2024, 2025]):
        g = base * (0.85 + 0.05 * i)
        end = f"{fy}-{mmdd}"
        start = f"{fy-1}-{mmdd}"
        for metric, mult in [("revenue", 1.0), ("net_income", 0.22), ("operating_income", 0.3), ("gross_profit", 0.45),
                             ("rd_expense", 0.08)]:
            facts.append({"metric": metric, "concept": "X", "value": round(g * mult / 1e6) * 1e6, "unit": "USD",
                          "period_type": "annual", "start": start, "end": end, "fiscal_year": fy, "form": "10-K",
                          "filed": f"{fy}-11-01", "accession": f"0000-{fy}-{t}"})
        facts.append({"metric": "eps_diluted", "concept": "X", "value": round(1.5 + i * 0.4, 2), "unit": "USD/shares",
                      "period_type": "annual", "start": start, "end": end, "fiscal_year": fy, "form": "10-K",
                      "filed": f"{fy}-11-01", "accession": f"0000-{fy}-{t}"})
    facts.append({"metric": "revenue", "concept": "X", "value": round(base * 0.24 / 1e6) * 1e6, "unit": "USD",
                  "period_type": "quarter", "start": "2025-04-01", "end": "2025-06-29", "fiscal_year": 2025,
                  "form": "10-Q", "filed": "2025-08-01", "accession": f"0000-q-{t}"})
    return {"entity": name, "ticker": t, "cik": 1, "source": "FIXTURE", "facts": facts}


def tenk_html(t, name, d, fy):
    rev = {f["fiscal_year"]: f["value"] for f in d["facts"] if f["metric"] == "revenue" and f["period_type"] == "annual"}
    ni = {f["fiscal_year"]: f["value"] for f in d["facts"] if f["metric"] == "net_income" and f["period_type"] == "annual"}
    paras = [f"<p>{random.choice(FILLER)} {random.choice(FILLER)} {random.choice(FILLER)}</p>" for _ in range(40)]
    rel = {"MSFT": "On October 13, 2023, we completed our acquisition of Activision Blizzard, Inc.",
           "NVDA": "We utilize foundries, such as Taiwan Semiconductor Manufacturing Company Limited, to produce our semiconductor wafers.",
           "AAPL": "The Company relies on outsourcing partners, including Foxconn, for final assembly.",
           "TSLA": "Tesla sources battery cells from Panasonic and other suppliers."}[t]
    return f"""<html><body><div style="display:none"><ix:header>hidden xbrl junk</ix:header></div>
<p>UNITED STATES SECURITIES AND EXCHANGE COMMISSION</p><p>FORM 10-K</p><p>{name}</p>
<p>For the fiscal year ended {d['facts'][0]['end'][5:]} {fy}</p>
<h2>Item 1. Business</h2>{''.join(paras[:10])}<p>{rel}</p>
<h2>Item 1A. Risk Factors</h2>{''.join(paras[10:25])}
<h2>Item 7. Management's Discussion and Analysis</h2>
<p>Total net sales were ${rev[fy]/1e6:,.0f} million in fiscal {fy}, compared to ${rev[fy-1]/1e6:,.0f} million in fiscal {fy-1}.</p>
<p>Net income was ${ni[fy]/1e6:,.0f} million in fiscal {fy}.</p>
<table><tr><td>Total net sales</td><td>$</td><td>{rev[fy]/1e6:,.0f}</td><td>$</td><td>{rev[fy-1]/1e6:,.0f}</td></tr>
<tr><td>Net income</td><td>$</td><td>{ni[fy]/1e6:,.0f}</td><td>$</td><td>{ni[fy-1]/1e6:,.0f}</td></tr></table>
{''.join(paras[25:])}</body></html>"""


def main():
    for sub in ["corpus/html", "corpus/json", "corpus/pdf"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    for t, (name, mmdd, base) in CO.items():
        d = facts_for(t, name, mmdd, base)
        p = OUT / "corpus/json" / f"{t}_xbrl_facts.json"
        p.write_text(json.dumps(d, indent=1))
        Path(str(p) + ".meta.json").write_text(json.dumps({"company": name, "ticker": t, "doc_type": "financial_data", "source": "FIXTURE"}))
        for fy in (2024, 2025):
            h = OUT / "corpus/html" / f"{t}_10-K_{fy}.htm"
            h.write_text(tenk_html(t, name, d, fy))
            Path(str(h) + ".meta.json").write_text(json.dumps({"company": name, "ticker": t, "doc_type": "annual_report",
                                                                "form": "10-K", "period_end": f"{fy}-{mmdd}", "source": "FIXTURE"}))
    print("fixture corpus at", OUT)


if __name__ == "__main__":
    main()
