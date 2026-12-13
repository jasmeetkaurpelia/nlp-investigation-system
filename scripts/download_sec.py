"""Download the financial corpus from SEC EDGAR (public, free, no licence restrictions).

What is downloaded (per company):
  * the N most recent annual reports (Form 10-K, primary HTML document)
  * the M most recent earnings press releases (Form 8-K, Item 2.02, Exhibit 99.x HTML)
  * the XBRL "companyfacts" JSON (structured financial statement data)

The raw companyfacts JSON is several MB and contains thousands of concepts; we keep
it under data/raw/ and write a *trimmed* JSON document (key metrics only) into the
corpus. Every downloaded file gets a sidecar `<file>.meta.json` with its provenance
(source URL, accession number, filing date) -> required for traceable answers.

SEC fair-access policy: every request must declare a User-Agent with a contact
e-mail and stay below 10 requests/second. We sleep 0.2 s between requests.

Usage:
    python scripts/download_sec.py --user-agent "Firstname Lastname you@uni.de"
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import time
from pathlib import Path

import requests

COMPANIES = {  # ticker -> (CIK, legal name)
    "AAPL": (320193, "Apple Inc."),
    "MSFT": (789019, "Microsoft Corporation"),
    "NVDA": (1045810, "NVIDIA Corporation"),
    "TSLA": (1318605, "Tesla, Inc."),
}

# metric -> candidate us-gaap concepts. For flow metrics several concepts can hold the
# total (companies tag differently); we take the MAX across candidates per period,
# because the total is always >= any component.
METRICS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
    "net_income": ["NetIncomeLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "gross_profit": ["GrossProfit"],
    "rd_expense": ["ResearchAndDevelopmentExpense"],
    "eps_diluted": ["EarningsPerShareDiluted"],
    "total_assets": ["Assets"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
}
INSTANT_METRICS = {"total_assets", "cash"}

ROOT = Path(__file__).resolve().parents[1]
SLEEP = 0.2


class Sec:
    def __init__(self, user_agent: str):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})

    def get(self, url: str, as_json: bool = False):
        for attempt in range(4):
            time.sleep(SLEEP)
            r = self.s.get(url, timeout=60)
            if r.status_code == 200:
                return r.json() if as_json else r.content
            if r.status_code in (429, 503):
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
        raise RuntimeError(f"Failed after retries: {url}")


def save(path: Path, content: bytes, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    Path(str(path) + ".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"  saved {path.relative_to(ROOT)} ({len(content)/1e3:.0f} kB)")


def recent_filings(sub: dict) -> list[dict]:
    r = sub["filings"]["recent"]
    keys = ["accessionNumber", "filingDate", "reportDate", "form", "primaryDocument", "items"]
    return [dict(zip(keys, vals)) for vals in zip(*(r.get(k, [""] * len(r["form"])) for k in keys))]


def days(a: str, b: str) -> int:
    return (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days


def trim_companyfacts(cf: dict, ticker: str, name: str, keep_years: int = 4) -> dict:
    """Reduce companyfacts to key metrics; one canonical value per (metric, period).

    Pitfall handled here: the `fy` field in companyfacts is the fiscal year of the
    *filing*, not of the fact (a FY2024 10-K also reports FY2023 and FY2022 numbers).
    We therefore derive the fiscal year from the period END date (true for these four
    companies, e.g. NVIDIA FY2025 ends 2025-01-26).
    """
    gaap = cf.get("facts", {}).get("us-gaap", {})
    out: dict[tuple, dict] = {}
    all_reports: dict[tuple, set] = {}
    for metric, concepts in METRICS.items():
        for concept in concepts:
            if concept not in gaap:
                continue
            for unit, facts in gaap[concept]["units"].items():
                for f in facts:
                    form = f.get("form", "")
                    if not form.startswith(("10-K", "10-Q")):
                        continue
                    end, start = f["end"], f.get("start")
                    if metric in INSTANT_METRICS:
                        if not form.startswith("10-K") or f.get("fp") != "FY":
                            continue
                        ptype = "instant"
                    else:
                        if not start:
                            continue
                        d = days(start, end)
                        if 340 <= d <= 380 and form.startswith("10-K"):
                            ptype = "annual"
                        elif 80 <= d <= 100:
                            ptype = "quarter"
                        else:
                            continue
                    key = (metric, ptype, start, end)
                    all_reports.setdefault(key, set()).add(float(f["val"]))
                    cand = {
                        "metric": metric, "concept": concept, "value": float(f["val"]), "unit": unit,
                        "period_type": ptype, "start": start, "end": end,
                        "fiscal_year": int(end[:4]), "form": form, "filed": f.get("filed"),
                        "accession": f.get("accn"), "calendar_frame": f.get("frame"),
                    }
                    prev = out.get(key)
                    # max across candidate concepts (totals), latest filing for same concept
                    if prev is None or cand["value"] > prev["value"] or (
                        cand["concept"] == prev["concept"] and cand["filed"] > prev["filed"]
                    ):
                        out[key] = cand
    facts = list(out.values())
    if facts:
        last_fy = max(f["fiscal_year"] for f in facts if f["period_type"] == "annual")
        facts = [f for f in facts if f["fiscal_year"] > last_fy - keep_years]
    for f in facts:  # record restatements / differing reported values (useful for section E)
        vals = all_reports[(f["metric"], f["period_type"], f["start"], f["end"])]
        others = sorted(v for v in vals if abs(v - f["value"]) > 1e-6)
        if others and f["metric"] != "revenue":  # revenue max-rule makes components look like "others"
            f["other_reported_values"] = others
    facts.sort(key=lambda f: (f["metric"], f["period_type"], f["end"]))
    return {"entity": name, "ticker": ticker, "cik": cf.get("cik"),
            "source": "SEC EDGAR XBRL companyfacts API (data.sec.gov)",
            "retrieved": dt.date.today().isoformat(), "facts": facts}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user-agent", default=os.environ.get("SEC_USER_AGENT"),
                    help='e.g. "Jane Doe jane.doe@uni.de" (required by SEC)')
    ap.add_argument("--n-10k", type=int, default=2)
    ap.add_argument("--n-8k", type=int, default=3)
    ap.add_argument("--tickers", nargs="*", default=list(COMPANIES))
    args = ap.parse_args()
    if not args.user_agent or "@" not in args.user_agent:
        raise SystemExit("Provide --user-agent 'Name email@domain' (SEC fair-access policy).")
    sec = Sec(args.user_agent)
    corpus = ROOT / "data" / "corpus"
    for ticker in args.tickers:
        cik, name = COMPANIES[ticker]
        print(f"== {ticker} ({name})")
        sub = sec.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", as_json=True)
        filings = recent_filings(sub)
        base_meta = {"company": name, "ticker": ticker, "cik": cik, "source": "SEC EDGAR"}

        tenks = [f for f in filings if f["form"] == "10-K"][: args.n_10k]
        for f in tenks:
            acc = f["accessionNumber"].replace("-", "")
            url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{f['primaryDocument']}"
            meta = {**base_meta, "form": "10-K", "doc_type": "annual_report", "url": url,
                    "accession": f["accessionNumber"], "filing_date": f["filingDate"],
                    "period_end": f["reportDate"]}
            save(corpus / "html" / f"{ticker}_10-K_{f['reportDate']}.htm", sec.get(url), meta)

        eightks = [f for f in filings if f["form"] == "8-K" and "2.02" in (f.get("items") or "")]
        got = 0
        for f in eightks:
            if got >= args.n_8k:
                break
            acc = f["accessionNumber"].replace("-", "")
            idx = sec.get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/index.json", as_json=True)
            htm = [i["name"] for i in idx["directory"]["item"] if i["name"].lower().endswith((".htm", ".html"))
                   and i["name"] != f["primaryDocument"] and "index" not in i["name"].lower()]
            # exhibit naming differs per filer (Apple: ...ex991..., NVIDIA: q3fy26pr.htm) -> prefer '99'/'pr' names
            ex = [n for n in htm if "99" in n.lower()] or [n for n in htm if re.search(r"pr\b|press|release", n.lower())] or htm
            if not ex:
                continue
            url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{sorted(ex)[0]}"
            meta = {**base_meta, "form": "8-K EX-99", "doc_type": "earnings_release", "url": url,
                    "accession": f["accessionNumber"], "filing_date": f["filingDate"]}
            save(corpus / "html" / f"{ticker}_8-K_{f['filingDate']}_ex99.htm", sec.get(url), meta)
            got += 1

        cf = sec.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json", as_json=True)
        raw = ROOT / "data" / "raw" / "xbrl" / f"{ticker}_companyfacts.json"
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(json.dumps(cf))
        trimmed = trim_companyfacts(cf, ticker, name)
        meta = {**base_meta, "form": "XBRL companyfacts", "doc_type": "financial_data",
                "url": f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"}
        save(corpus / "json" / f"{ticker}_xbrl_facts.json", json.dumps(trimmed, indent=1).encode(), meta)
    print("Done. Next: python scripts/make_memos.py")


if __name__ == "__main__":
    main()
