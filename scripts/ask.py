"""Ask one question from the command line (quick test / demo without the UI).

Usage:  python scripts/ask.py "Which company had higher net income in fiscal 2025, NVIDIA or Tesla?" [--no-llm] [--strategy auto]
Loads GROQ_API_KEY from .env automatically.
"""
import argparse
import json

import _bootstrap  # noqa: F401
from invest.pipeline import Investigator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--strategy", default="auto")
    ap.add_argument("--json", action="store_true", help="print the full result object")
    a = ap.parse_args()
    inv = Investigator(use_llm=not a.no_llm)
    r = inv.ask(a.question, strategy=a.strategy, use_llm=not a.no_llm)
    if a.json:
        print(json.dumps({k: v for k, v in r.items() if k != "evidence"}, indent=1, default=str))
        return
    print(f"\nINTENT: {r['intent']['label']} ({r['intent'].get('confidence')})   PLAN: {r['plan']['operation']} "
          f"({len(r['plan']['sub_queries'])} sub-queries)   DECISION: {r['decision']}   ROUNDS: {r['rounds']}")
    print(f"\nANSWER:\n{r['answer']}\n")
    rep = r["report"]
    for title, key in (("SUPPORTED FACTS", "supported_facts"), ("INFERENCES", "inferences")):
        print(title)
        for f in rep[key]:
            print(f"  - {f['claim']}\n      [{'; '.join(f['sources'])}]")
    print("CONFLICTS")
    for c in rep["conflicts"]:
        print(f"  - {c.get('reason')}: {c.get('secondary', c.get('a', {})).get('text', '')[:160]}")
    print("EXPLAINED DIFFERENCES")
    for c in rep["explained_differences"][:6]:
        print(f"  - {c.get('label')}: {c.get('reason')}")
    print("MISSING:", rep["missing"][:5])
    print("UNCERTAINTY:", [u["claim"][:80] + " (" + u["reason"] + ")" for u in rep["uncertainty"]][:5])
    print("VERIFICATION:", [(v["status"], v.get("reason")) for v in r["verification"]])
    print("LLM:", r["llm"], "\nTIMINGS (ms):", r["timings"])


if __name__ == "__main__":
    main()
