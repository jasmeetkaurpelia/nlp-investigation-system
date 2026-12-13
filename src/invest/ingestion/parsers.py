"""Format-specific parsers -> a common `Document` made of `Block`s.

Supported formats: HTML (SEC filings, iXBRL), PDF, JSON (SEC XBRL facts or generic),
DOCX, TXT/MD, CSV. Each parser keeps structure that matters for traceability:
section headings (10-K "Item 7."), page numbers (PDF), and structured facts (JSON).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED = {".htm": "html", ".html": "html", ".pdf": "pdf", ".json": "json", ".docx": "docx",
             ".txt": "txt", ".md": "txt", ".csv": "csv"}


@dataclass
class Block:
    text: str
    section: str = ""
    page: int | None = None


@dataclass
class Document:
    doc_id: str
    path: str
    fmt: str
    title: str
    blocks: list[Block]
    metadata: dict = field(default_factory=dict)
    facts: list[dict] = field(default_factory=list)   # structured facts (XBRL JSON only)

    @property
    def text(self) -> str:
        return "\n".join(b.text for b in self.blocks)


def _clean(s: str) -> str:
    s = s.replace("\xa0", " ").replace("’", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    return s.strip()


ITEM_RE = re.compile(r"^(item\s+\d{1,2}[a-c]?\.?)\s*(.{0,80})$", re.I)


def _sectionize(lines: list[str], page: int | None = None) -> list[Block]:
    """Group lines into blocks, starting a new section at 10-K style 'Item N.' headings."""
    blocks, cur, section = [], [], ""
    for ln in lines:
        m = ITEM_RE.match(ln)
        if m and len(ln) < 100:
            if cur:
                blocks.append(Block("\n".join(cur), section, page))
                cur = []
            section = _clean(m.group(1) + " " + m.group(2))
            continue
        cur.append(ln)
    if cur:
        blocks.append(Block("\n".join(cur), section, page))
    return blocks


def parse_html(raw: bytes) -> tuple[str, list[Block]]:
    import warnings

    from bs4 import BeautifulSoup, NavigableString, XMLParsedAsHTMLWarning

    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

    soup = BeautifulSoup(raw, "lxml")
    for t in soup(["script", "style", "head"]):
        t.decompose()
    # inline-XBRL filings hide a machine-readable header in display:none blocks
    for t in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        t.decompose()
    for t in soup.find_all(re.compile(r"^ix:header$")):
        t.decompose()
    # tables -> one line per row, cells separated by ' | ' (keeps numbers aligned with labels)
    for tr in soup.find_all("tr"):
        cells = [_clean(td.get_text(" ")) for td in tr.find_all(["td", "th"])]
        cells = [c for c in cells if c and c not in ("$", "%", ")")]
        tr.replace_with(NavigableString("\n" + " | ".join(cells) + "\n" if cells else "\n"))
    for t in soup.find_all(["p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table"]):
        t.insert_after(NavigableString("\n"))
    text = soup.get_text(" ")
    lines = [_clean(l) for l in text.split("\n")]
    lines = [l for l in lines if l and not re.fullmatch(r"[\d\s|]{0,4}", l)]
    title = _clean(soup.title.get_text()) if soup.title else (lines[0][:120] if lines else "")
    return title, _sectionize(lines)


def parse_pdf(raw: bytes) -> tuple[str, list[Block]]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw))
    blocks = []
    for i, page in enumerate(reader.pages, start=1):
        lines = [_clean(l) for l in (page.extract_text() or "").split("\n")]
        lines = [l for l in lines if l]
        # re-join hard-wrapped lines inside paragraphs (PDF extraction breaks lines at layout width)
        merged: list[str] = []
        for l in lines:
            if merged and len(merged[-1]) > 60 and not re.search(r"[.:;!?]$", merged[-1]):
                merged[-1] += " " + l
            else:
                merged.append(l)
        blocks.extend(_sectionize(merged, page=i))
    meta_title = (reader.metadata.title if reader.metadata else None) or ""
    title = meta_title or (blocks[0].text.split("\n")[0][:120] if blocks else "")
    return title, blocks


def _fmt_money(v: float, unit: str) -> str:
    if unit == "USD":
        return f"${v / 1e6:,.0f} million"
    if unit == "USD/shares":
        return f"${v:.2f} per share"
    return f"{v:,.0f} {unit}"


METRIC_LABEL = {"revenue": "total revenue", "net_income": "net income", "operating_income": "operating income",
                "gross_profit": "gross profit", "rd_expense": "research and development expense",
                "eps_diluted": "diluted earnings per share", "total_assets": "total assets",
                "cash": "cash and cash equivalents"}


def fact_sentence(entity: str, f: dict) -> str:
    """Render one XBRL fact as a self-contained, citable sentence."""
    label = METRIC_LABEL.get(f["metric"], f["metric"])
    val = _fmt_money(f["value"], f["unit"])
    if f["period_type"] == "annual":
        period = f"fiscal year {f['fiscal_year']} (period {f['start']} to {f['end']})"
    elif f["period_type"] == "quarter":
        period = f"the quarter {f['start']} to {f['end']}"
    else:
        period = f"the fiscal year-end balance sheet date {f['end']} (fiscal year {f['fiscal_year']})"
    s = f"{entity} reported {label} of {val} for {period}, per {f['form']} filed {f['filed']} (accession {f['accession']}, XBRL concept {f['concept']})."
    if f.get("other_reported_values"):
        others = ", ".join(_fmt_money(v, f["unit"]) for v in f["other_reported_values"])
        s += f" Other filings reported different values for the same period: {others}."
    return s


def parse_json(raw: bytes) -> tuple[str, list[Block], list[dict], dict]:
    data = json.loads(raw)
    if isinstance(data, dict) and isinstance(data.get("facts"), list) and data.get("entity"):
        ent = data["entity"]
        blocks: list[Block] = []
        by_metric: dict[str, list[str]] = {}
        for f in data["facts"]:
            by_metric.setdefault(f["metric"], []).append(fact_sentence(ent, f))
        for metric, sents in by_metric.items():
            blocks.append(Block("\n".join(sents), section=f"XBRL {metric}"))
        meta = {"company": ent, "ticker": data.get("ticker")}
        return f"{ent} XBRL financial facts", blocks, data["facts"], meta
    # generic JSON: flatten to "path: value" lines
    lines: list[str] = []

    def walk(x, p=""):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, f"{p}.{k}" if p else k)
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{p}[{i}]")
        else:
            lines.append(f"{p}: {x}")

    walk(data)
    return "JSON document", _sectionize(lines), [], {}


def parse_docx(raw: bytes) -> tuple[str, list[Block]]:
    import docx

    d = docx.Document(io.BytesIO(raw))
    lines = [_clean(p.text) for p in d.paragraphs if _clean(p.text)]
    for t in d.tables:
        for row in t.rows:
            lines.append(" | ".join(_clean(c.text) for c in row.cells))
    return (lines[0][:120] if lines else ""), _sectionize(lines)


def parse_txt(raw: bytes) -> tuple[str, list[Block]]:
    lines = [_clean(l) for l in raw.decode("utf-8", errors="replace").split("\n")]
    lines = [l for l in lines if l]
    return (lines[0][:120] if lines else ""), _sectionize(lines)


def parse_csv(raw: bytes) -> tuple[str, list[Block]]:
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8", errors="replace"))))
    if not rows:
        return "", []
    header = rows[0]
    lines = ["; ".join(f"{h}: {v}" for h, v in zip(header, r)) for r in rows[1:]]
    return "CSV table", [Block("\n".join(lines), "table")]


def parse_file(path: str | Path, raw: bytes | None = None, name: str | None = None) -> Document:
    path = Path(path)
    name = name or path.name
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported format: {ext}")
    raw = raw if raw is not None else path.read_bytes()
    fmt = SUPPORTED[ext]
    facts, meta = [], {}
    if fmt == "html":
        title, blocks = parse_html(raw)
    elif fmt == "pdf":
        title, blocks = parse_pdf(raw)
    elif fmt == "json":
        title, blocks, facts, meta = parse_json(raw)
    elif fmt == "docx":
        title, blocks = parse_docx(raw)
    elif fmt == "csv":
        title, blocks = parse_csv(raw)
    else:
        title, blocks = parse_txt(raw)
    side = Path(str(path) + ".meta.json")
    if side.exists():  # provenance written by the download / generation scripts
        side_meta = json.loads(side.read_text())
        # keep the source label separate: the classifier must not see it (it is only used to evaluate it)
        if "doc_type" in side_meta:
            side_meta["doc_type_label"] = side_meta.pop("doc_type")
        meta = {**meta, **side_meta}
    doc_id = hashlib.sha1(raw).hexdigest()[:12]
    return Document(doc_id=doc_id, path=str(path), fmt=fmt, title=title or name, blocks=blocks,
                    metadata={"file_name": name, **meta}, facts=facts)
