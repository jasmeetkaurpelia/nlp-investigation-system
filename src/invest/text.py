"""Shared text utilities: sentence splitting, tokenisation, numbers, periods."""
from __future__ import annotations

import re

ABBREV = ["Inc.", "Corp.", "Co.", "Ltd.", "U.S.", "No.", "e.g.", "i.e.", "Mr.", "Ms.", "Dr.", "vs.", "approx.", "Jan.",
          "Feb.", "Aug.", "Sept.", "Oct.", "Nov.", "Dec.", "St."]
_PROTECT = {a: a.replace(".", "<DOT>") for a in ABBREV}
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'$])")


def split_sentences(text: str) -> list[str]:
    out = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if " | " in line:  # table rows are atomic units
            out.append(line)
            continue
        for a, p in _PROTECT.items():
            line = line.replace(a, p)
        for s in _SENT_RE.split(line):
            s = s.replace("<DOT>", ".").strip()
            if s:
                out.append(s)
    return out


STOP = set("""a an the of and or in on at to for by with from as is are was were be been being this that these those
it its into than then there their they we our you your he she his her them which who whom what when where why how
do does did has have had not no but if so such can could would should may might will shall also about over under
""".split())
TOKEN_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?|[a-z][a-z0-9\-']*", re.I)


def tokenize(text: str, keep_stop: bool = False) -> list[str]:
    """Lower-cased word tokens; numbers are kept intact ('391,035' stays one token,
    and a comma-free twin is added so '391035' and '391,035' match)."""
    toks = []
    for t in TOKEN_RE.findall(text.lower()):
        t = t.strip("'").lstrip("$")
        if not t or (not keep_stop and t in STOP):
            continue
        toks.append(t)
        if "," in t:
            toks.append(t.replace(",", ""))
    return toks


YEAR_RE = re.compile(r"\b(?:fiscal(?:\s+year)?|FY|calendar(?:\s+year)?|year)\s*'?(20\d{2}|\d{2})\b", re.I)
BARE_YEAR_RE = re.compile(r"\b(20[0-3]\d)\b")


def extract_years(text: str) -> list[int]:
    years = set()
    for m in YEAR_RE.finditer(text):
        y = m.group(1)
        years.add(int(y) if len(y) == 4 else 2000 + int(y))
    for m in BARE_YEAR_RE.finditer(text):
        years.add(int(m.group(1)))
    return sorted(years)


SCALE = {"thousand": 1e3, "million": 1e6, "mn": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9, "b": 1e9, "trillion": 1e12}
MONEY_RE = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)\s*(thousand|million|billion|trillion|mn|bn|m|b)?\b", re.I)
NUM_RE = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?!\d)")


def money_values(text: str) -> list[float]:
    vals = []
    for m in MONEY_RE.finditer(text):
        v = float(m.group(1).replace(",", ""))
        if m.group(2):
            v *= SCALE[m.group(2).lower()]
        vals.append(v)
    return vals


def numbers(text: str) -> list[float]:
    """All numbers incl. bare table numbers, money scaled to absolute USD where a scale word is present."""
    out = money_values(text)
    for m in NUM_RE.finditer(text):
        s = m.group(1).replace(",", "")
        try:
            out.append(float(s))
        except ValueError:
            pass
    return out


def close(a: float, b: float, rel: float = 0.005) -> bool:
    if a == b:
        return True
    return abs(a - b) <= rel * max(abs(a), abs(b))


def matches_number(target: float, candidates: list[float], rel: float = 0.005) -> bool:
    """True if `target` (absolute value) appears among candidates, allowing for the
    'in millions' / 'in billions' convention of financial tables and rounding."""
    for c in candidates:
        for scale in (1, 1e3, 1e6, 1e9):
            if close(target, c * scale, rel):
                return True
    return False
