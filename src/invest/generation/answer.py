"""Answer generation: grounded LLM generation with citations, or an extractive fallback.

The LLM never sees the whole corpus: only numbered evidence [E1..En] and the computed
intermediate results [C1..Cm] from the multi-step plan. It must return JSON claims that
each cite evidence ids and are typed as 'fact' (stated in evidence) or 'inference'
(derived). Every claim is then checked by the verifier, independently of the LLM.
"""
from __future__ import annotations

import json
import re

from ..text import split_sentences, tokenize

SYSTEM = """You are a financial investigation analyst. Answer ONLY from the numbered evidence and computed results.
Rules:
- Every factual claim must cite evidence ids like ["E2"]. Computed results [C1..] count as inferences and must cite the evidence they were computed from.
- Copy numbers exactly as they appear in the evidence (do not convert units).
- If the evidence is insufficient, say so and list what is missing. Never use outside knowledge.
- Mention conflicting evidence explicitly.
Reply with JSON only:
{"answer": "<2-5 sentence answer>",
 "claims": [{"text": "<one atomic claim>", "evidence": ["E1"], "type": "fact|inference"}],
 "missing": ["<information that would be needed but is not in the evidence>"]}"""


def _focus(text: str, query: str, max_words: int) -> str:
    """Query-focused excerpt: keep the sentences that overlap most with the question (in original order)
    until `max_words` is reached. Chunks can be longer than the prompt budget per chunk, and the relevant
    fact is not necessarily at the start of the chunk."""
    sents = split_sentences(text)
    if sum(len(s.split()) for s in sents) <= max_words:
        return " ".join(sents)
    q = set(tokenize(query))
    order = sorted(range(len(sents)), key=lambda i: -len(q & set(tokenize(sents[i]))))
    keep, n = set(), 0
    for i in order:
        w = len(sents[i].split())
        if n + w > max_words and keep:
            continue
        keep.add(i)
        n += w
        if n >= max_words:
            break
    out, prev = [], -2
    for i in sorted(keep):
        out.append(("... " if i != prev + 1 else "") + sents[i])
        prev = i
    return " ".join(out)


def evidence_block(evidence: list[dict], query: str = "", max_words: int = 170) -> str:
    lines = []
    for e in evidence:
        txt = _focus(e["text"], query, max_words)
        src = f"{e['file_name']}" + (f", {e['section']}" if e.get("section") else "") + (f", p.{e['page']}" if e.get("page") else "")
        lines.append(f"[{e['eid']}] ({e['doc_type']}; {src})\n{txt}")
    return "\n\n".join(lines)


def computed_block(computed: list[dict]) -> str:
    return "\n".join(f"[{c['cid']}] {c['statement']} (from {', '.join(c['evidence'])})" for c in computed)


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {"answer": text.strip(), "claims": [], "missing": []}
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"answer": text.strip(), "claims": [], "missing": []}
    d.setdefault("claims", [])
    d.setdefault("missing", [])
    d["claims"] = [c for c in d["claims"] if isinstance(c, dict) and c.get("text")]
    return d


def generate_llm(llm, query: str, evidence: list[dict], computed: list[dict], conflicts_note: str = "") -> dict:
    user = f"Question: {query}\n\nEvidence:\n{evidence_block(evidence, query)}"
    if computed:
        user += f"\n\nComputed results:\n{computed_block(computed)}"
    if conflicts_note:
        user += f"\n\nDetected conflicts:\n{conflicts_note}"
    r = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
    d = parse_json(r["text"])
    if not d["claims"] and d.get("answer"):
        # small models often ignore the JSON format: fall back to one claim per answer sentence, citing the
        # evidence ids mentioned in it (or all evidence) so the verifier can still check every sentence
        d["json_ok"] = False
        all_ids = [e["eid"] for e in evidence] + [c["cid"] for c in computed]
        for s in split_sentences(re.sub(r"[{}\[\]\"]", " ", d["answer"]) if d["answer"].lstrip().startswith("{") else d["answer"]):
            ids = re.findall(r"\b[EC]\d+\b", s) or all_ids
            d["claims"].append({"text": re.sub(r"\s*\[?\b[EC]\d+\b\]?", "", s).strip(), "evidence": [i for i in ids if i.startswith("E")],
                                "type": "fact"})
    else:
        d["json_ok"] = True
    d["llm"] = {k: r.get(k) for k in ("latency_s", "prompt_tokens", "completion_tokens", "model", "cached")}
    d["llm"]["json_ok"] = d["json_ok"]
    return d


def generate_extractive(query: str, evidence: list[dict], resolved: list[dict], computed: list[dict],
                        conflicts: list[dict] | None = None, c2e: dict | None = None, allow_sentences: bool = True) -> dict:
    """No-LLM fallback: state resolved facts, computed results and detected conflicts verbatim;
    otherwise return the best-matching evidence sentences."""
    claims, seen = [], set()

    def add(text, ev, typ):
        if text not in seen:
            seen.add(text)
            claims.append({"text": text, "evidence": ev, "type": typ})

    for r in resolved:
        if r.get("claim"):
            add(r["claim"]["text"].split(" Other filings")[0], [r["eid"]], "fact")
    for c in computed:
        add(c["statement"], c["evidence"], "inference")
    for c in (conflicts or [])[:3]:
        ids = [c2e.get(c["primary"]["source"]), c2e.get(c["secondary"]["source"])] if c2e else []
        ids = [i for i in ids if i]
        if len(ids) == 2:
            add(f"A {c['secondary'].get('doc_type') or 'secondary'} source states a conflicting figure: {c['secondary']['text'].strip()}", [ids[1]], "fact")
    if not claims and allow_sentences:
        q = set(tokenize(query))
        scored = []
        for e in evidence:
            for s in split_sentences(e["text"]):
                if " | " in s or len(s.split()) < 5:
                    continue
                ov = len(q & set(tokenize(s))) / max(1, len(q))
                scored.append((ov, s, e["eid"]))
        for ov, s, eid in sorted(scored, key=lambda x: -x[0]):
            if ov > 0.2 and s not in seen and len(claims) < 3:
                add(s, [eid], "fact")
    answer = " ".join(c["text"] for c in claims[:5]) if claims else "The available evidence does not answer the question."
    return {"answer": answer, "claims": claims, "missing": [], "llm": None}
