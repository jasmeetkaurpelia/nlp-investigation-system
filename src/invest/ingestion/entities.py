"""Named entity recognition, entity linking (canonicalisation) and relation extraction.

NER: spaCy `en_core_web_sm` (CNN, trained on OntoNotes: ORG, PERSON, GPE, DATE, MONEY,
PERCENT ...). Chosen for speed on CPU at ingestion time (thousands of chunks); if the
model is missing we fall back to a gazetteer + capitalisation heuristic so the system
still runs.

Entity linking: surface forms are mapped to a canonical name through an alias table
("Apple", "Apple Inc.", "AAPL", "the Company" in an Apple filing -> "Apple Inc."),
which is what lets the graph retriever connect evidence across documents.

Relation extraction: sentence-level trigger patterns between two organisations
(acquisition, supplier, customer, partner, competitor, investment). Precision-oriented
by design: a triple is only emitted when both arguments are recognised organisations
(or the filer itself, for first-person sentences such as "we acquired ...").
"""
from __future__ import annotations

import re
from functools import lru_cache

ALIASES = {
    "Apple Inc.": ["apple inc.", "apple inc", "apple", "aapl"],
    "Microsoft Corporation": ["microsoft corporation", "microsoft corp.", "microsoft", "msft"],
    "NVIDIA Corporation": ["nvidia corporation", "nvidia corp.", "nvidia", "nvda"],
    "Tesla, Inc.": ["tesla, inc.", "tesla inc.", "tesla inc", "tesla", "tsla"],
    "Taiwan Semiconductor Manufacturing Company": ["taiwan semiconductor manufacturing company limited",
                                                   "taiwan semiconductor manufacturing company",
                                                   "taiwan semiconductor", "tsmc"],
    "Activision Blizzard": ["activision blizzard, inc.", "activision blizzard", "activision"],
    "OpenAI": ["openai"],
    "Panasonic": ["panasonic corporation", "panasonic"],
    "Foxconn": ["hon hai precision", "foxconn"],
    "Samsung": ["samsung electronics", "samsung"],
    "Intel Corporation": ["intel corporation", "intel"],
    "Alphabet Inc.": ["alphabet inc.", "alphabet", "google"],
    "Amazon.com, Inc.": ["amazon.com, inc.", "amazon.com", "amazon", "aws"],
}
TICKER_TO_NAME = {"AAPL": "Apple Inc.", "MSFT": "Microsoft Corporation", "NVDA": "NVIDIA Corporation",
                  "TSLA": "Tesla, Inc."}
_ALIAS_LIST = sorted(((a, c) for c, al in ALIASES.items() for a in al), key=lambda x: -len(x[0]))
_ALIAS_RE = re.compile(r"\b(" + "|".join(re.escape(a) for a, _ in _ALIAS_LIST) + r")\b", re.I)
_ALIAS_MAP = {a: c for a, c in _ALIAS_LIST}
_SUFFIX = re.compile(r",?\s+(inc\.?|corp\.?|corporation|ltd\.?|limited|llc|plc|co\.?|company)$", re.I)


def canonical(name: str) -> str:
    n = name.strip().strip(".,'\"")
    hit = _ALIAS_MAP.get(n.lower())
    if hit:
        return hit
    base = _SUFFIX.sub("", n).strip()
    return _ALIAS_MAP.get(base.lower(), n)


@lru_cache(maxsize=1)
def _nlp(model: str = "en_core_web_sm"):
    try:
        import spacy

        return spacy.load(model, disable=["lemmatizer"])
    except Exception:  # model not installed -> gazetteer fallback
        return None


KEEP = {"ORG", "PERSON", "GPE", "DATE", "MONEY", "PERCENT", "PRODUCT", "LAW"}


def extract_entities(text: str, model: str = "en_core_web_sm") -> list[dict]:
    ents: dict[tuple, dict] = {}
    for m in _ALIAS_RE.finditer(text):  # gazetteer (high precision for known companies)
        c = canonical(m.group(1))
        ents[("ORG", c)] = {"text": m.group(1), "label": "ORG", "canonical": c}
    nlp = _nlp(model)
    if nlp is not None:
        doc = nlp(text[:100000])
        for e in doc.ents:
            if e.label_ not in KEEP or len(e.text) < 2:
                continue
            c = canonical(e.text) if e.label_ == "ORG" else e.text.strip()
            if e.label_ == "ORG" and (c.lower() in {"the company", "company", "board", "sec"} or c.isupper() and len(c) <= 2):
                continue
            ents.setdefault((e.label_, c), {"text": e.text, "label": e.label_, "canonical": c})
    return list(ents.values())


REL_PATTERNS = [
    ("acquired", re.compile(r"\b(acquired|completed (?:our|its|the) acquisition of|acquisition of|merged? with)\b", re.I)),
    ("invested_in", re.compile(r"\b(invest(?:ed|ment|ments)? in|stake in|preferred stock of)\b", re.I)),
    ("supplier", re.compile(r"\b(relies? on|rely on|depends? on|sources? [\w\s-]{0,40} from|foundr(?:y|ies)|suppliers? (?:include|such as)|"
                             r"manufactured by|to manufacture|to produce|outsourcing partners?)\b", re.I)),
    ("customer", re.compile(r"\b(customers? (?:include|including|such as|purchasing)|is (?:one of )?(?:our|its|the) [\w\s]{0,30}customers?)\b", re.I)),
    ("partner", re.compile(r"\b(partnership with|partner(?:ed)? with|collaborat\w+ with|strategic partnership)\b", re.I)),
    ("competitor", re.compile(r"\b(compet(?:e|es|itor|itors|ition) (?:with|include|such as))\b", re.I)),
]
# Argument-type filter (added after error analysis of the first run: ~20% precision, spaCy labelled products,
# programmes and acronyms such as 'ESPP', 'FSD', 'Siri AI', 'Standing General Order' as ORG).
ORG_SUFFIX = re.compile(r"\b(inc|corp|corporation|company|co|ltd|limited|llc|plc|group|holdings|technologies|systems|"
                        r"electronics|semiconductor|motors|labs?|ag|sa|nv)\.?$", re.I)
NON_ORG = re.compile(r"\b(stock|share|plan|program|programme|agreement|order|committee|segment|information|data|"
                     r"inventory|contracts?|service|roof|powerwall|supercharger|robotaxi|iso|standard|act|rule|eps|espp|"
                     r"office|xbox|siri|cortex|and/or|commission|organization for)\b", re.I)


def valid_org(name: str) -> bool:
    """Precision filter for relation arguments: known (gazetteer) organisations, or names that look like
    companies (legal suffix, or 2-4 capitalised words) and contain no product/programme/document words."""
    if name in ALIASES:
        return True
    if NON_ORG.search(name) or name.lower().startswith("the ") or len(name) < 3:
        return False
    if ORG_SUFFIX.search(name):
        return True
    words = name.split()
    return 2 <= len(words) <= 4 and all(w[:1].isupper() for w in words)


FIRST_PERSON = re.compile(r"^(we|our|the company)\b", re.I)


def extract_relations(sentence: str, doc_company: str | None, ents: list[dict] | None = None) -> list[dict]:
    """Return triples {subject, relation, object, evidence}. Subject = first org before the
    trigger (or the filer for first-person sentences); object = first org after it.
    For 'customer'/'supplier' the direction follows the sentence: 'X relies on Y' -> (X, supplier, Y)
    meaning Y is a supplier of X."""
    orgs = [(m.start(), canonical(m.group(1))) for m in _ALIAS_RE.finditer(sentence)]
    if ents:
        for e in ents:
            if e["label"] == "ORG":
                i = sentence.find(e["text"])
                if i >= 0 and all(abs(i - p) > 2 for p, _ in orgs):
                    orgs.append((i, e["canonical"]))
    orgs.sort()
    out = []
    for rel, pat in REL_PATTERNS:
        m = pat.search(sentence)
        if not m:
            continue
        before = [c for p, c in orgs if p < m.start()]
        after = [c for p, c in orgs if p >= m.end()]
        first_person = re.search(r"\b(we|our|the company)\b", sentence[: m.start()], re.I)
        subj = before[-1] if before else (doc_company if doc_company and first_person else None)
        obj = next((c for c in after if c != subj), None)
        if rel == "customer" and subj and obj:  # "X is a customer purchasing Y's GPUs" -> Y has customer X
            subj, obj = obj, subj
        if subj and obj and subj != obj and valid_org(subj) and valid_org(obj):
            out.append({"subject": subj, "relation": rel, "object": obj, "evidence": sentence[:400]})
    return out
