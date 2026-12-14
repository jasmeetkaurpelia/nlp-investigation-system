"""Examiner interface: upload documents, ask unseen questions, inspect evidence,
compare retrieval strategies.  Run:  streamlit run app/streamlit_app.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from invest.config import load_config  # noqa: E402
from invest.pipeline import Investigator  # noqa: E402

st.set_page_config(page_title="Financial Investigation System", layout="wide")


def _load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


@st.cache_resource(show_spinner="Loading index and models ...")
def get_investigator(llm_model: str):
    _load_env()
    cfg = load_config()
    return Investigator(cfg, llm_model=llm_model or None)


with st.sidebar:
    st.header("Settings")
    llm_model = st.selectbox("LLM", ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "ollama:qwen2.5:3b"], index=0,
                             help="Groq cloud models need GROQ_API_KEY in .env; 'ollama:' models run locally (Ollama must be running)")
    inv = get_investigator(llm_model)
    use_llm = st.toggle("Use LLM for answer writing", value=inv.llm is not None, disabled=inv.llm is None,
                        help="Off = extractive answers (no API). Retrieval, reasoning and verification are local either way.")
    strategy = st.selectbox("Retrieval strategy", ["auto", "hybrid", "bm25", "dense", "graph"],
                            help="auto = intent-adaptive router (fine-tuned classifier + query features)")
    k = st.slider("Top-k per retrieval", 3, 20, inv.cfg["retrieval"]["top_k"])
    decompose = st.toggle("Multi-step decomposition", value=True)
    verify = st.toggle("Claim verification", value=True)
    st.caption(f"Index: {len(inv.kb.docs)} documents, {len(inv.kb.chunks)} chunks · "
               f"embedding {inv.cfg['embedding']['model'].split('/')[-1]} ({inv.cfg['embedding']['index_type']}) · "
               f"intent model: {'fine-tuned' if inv.intent_model else 'rules'}")

tab_ask, tab_cmp, tab_up, tab_corpus = st.tabs(["Ask", "Compare retrieval strategies", "Upload documents", "Corpus"])

EXAMPLES = ["What was NVIDIA's total revenue in its most recent fiscal year?",
            "Which company had higher net income in the latest fiscal year, Apple or Microsoft?",
            "Do the investigation memo and the SEC filings agree on Tesla's net income?",
            "Of the companies that rely on TSMC, which had the highest revenue?",
            "What does NVIDIA say about export controls?"]


def src_label(e):
    return e["file_name"] + (f" · {e['section']}" if e.get("section") else "") + (f" · p.{e['page']}" if e.get("page") else "")


with tab_ask:
    ex = st.selectbox("Example questions (or type your own below)", [""] + EXAMPLES)
    q = st.text_input("Question", value=ex)
    if st.button("Investigate", type="primary") and q.strip():
        with st.spinner("Retrieving, reasoning, verifying ..."):
            r = inv.ask(q, strategy=strategy, k=k, decompose=decompose, verify=verify, use_llm=use_llm)
        badge = {"answer": "✅ answered", "partial": "⚠️ partial answer", "abstain": "⛔ abstained"}[r["decision"]]
        st.subheader(badge)
        st.write(r["answer"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Intent", r["intent"]["label"], f"{r['intent'].get('confidence') or ''}")
        c2.metric("Plan", r["plan"]["operation"], f"{len(r['plan']['sub_queries'])} sub-queries")
        c3.metric("Verification rounds", r["rounds"])
        c4.metric("Total time", f"{r['timings']['total_ms'] / 1000:.2f}s")
        rep = r["report"]
        a, b = st.columns(2)
        with a:
            st.markdown("#### ✔ Supported facts")
            for f in rep["supported_facts"] or [{"claim": "—", "sources": []}]:
                st.markdown(f"- {f['claim']}  \n  <small>{' ; '.join(f['sources'])}</small>", unsafe_allow_html=True)
            st.markdown("#### ➜ Inferences (derived)")
            for f in rep["inferences"] or [{"claim": "—", "sources": []}]:
                st.markdown(f"- {f['claim']}  \n  <small>{' ; '.join(f['sources'])}</small>", unsafe_allow_html=True)
            st.markdown("#### ? Missing information")
            for m in rep["missing"] or ["—"]:
                st.markdown(f"- {m}")
        with b:
            st.markdown("#### ✖ Conflicting evidence")
            for c in rep["conflicts"] or []:
                if "primary" in c:
                    st.error(f"**{c['reason']}**  \n{c['primary']['doc_type']}: {c['primary']['text'][:220]}  \n"
                             f"**vs** {c['secondary']['doc_type']}: {c['secondary']['text'][:220]}")
                else:
                    st.error(f"Textual contradiction (NLI {c['nli_contradiction']}): {c['a']['text'][:200]} **vs** {c['b']['text'][:200]}")
            if not rep["conflicts"]:
                st.write("No genuine contradiction detected.")
            st.markdown("#### ≈ Differences explained (not contradictions)")
            for c in rep["explained_differences"][:8]:
                if "primary" in c:
                    st.info(f"**{c['label']}** – {c['reason']}  \n{c['secondary']['text'][:200]}")
            st.markdown("#### ~ Uncertainty")
            for u in rep["uncertainty"] or [{"claim": "—", "reason": ""}]:
                st.markdown(f"- {u['claim']} <small>({u['reason']})</small>", unsafe_allow_html=True)
        with st.expander("Claim verification details"):
            st.dataframe(pd.DataFrame([{"claim": v["claim"], "status": v["status"], "reason": v.get("reason"),
                                        "evidence": ", ".join(v.get("evidence", [])),
                                        "NLI entail": v.get("checks", {}).get("nli", {}).get("entailment"),
                                        "numbers not found": v.get("checks", {}).get("numbers", {}).get("not_found")}
                                       for v in r["verification"]]), width="stretch")
        with st.expander(f"Evidence ({len(r['evidence'])} chunks)"):
            for eid, e in r["evidence"].items():
                used = "🟢 in context" if eid in r["context_ids"] else ""
                st.markdown(f"**[{eid}]** {src_label(e)} · {e['doc_type']} · score {e['score']} {used}  \n<small>via {e['retrieved_by']}</small>",
                            unsafe_allow_html=True)
                st.text(e["text"][:1200])
        with st.expander("Reasoning trace (plan, sub-queries, routing)"):
            st.json({"plan": r["plan"], "resolved": r["resolved"], "computed": r["computed"], "trace": r["trace"],
                     "timings": r["timings"], "llm": r["llm"]})

with tab_cmp:
    q2 = st.text_input("Question to compare across strategies", value=EXAMPLES[1], key="cmp")
    if st.button("Compare") and q2.strip():
        cols = st.columns(5)
        for col, s in zip(cols, ["bm25", "dense", "graph", "hybrid", "auto"]):
            res = inv.retriever.search(q2, s, k)
            with col:
                st.markdown(f"### {s}")
                st.caption(f"{res['ms']} ms" + (f" · intent {res['intent'].get('label')}" if s == "auto" else ""))
                if s == "auto":
                    st.caption(f"weights {json.dumps({a: round(b, 2) for a, b in res['weights'].items()})} · filters {res['filters']}")
                for rank, (i, sc) in enumerate(res["results"], 1):
                    ch = inv.kb.chunks[i]
                    with st.container(border=True):
                        st.markdown(f"**{rank}.** {ch['file_name']}  \n<small>{ch['section']} · {sc:.4f}</small>", unsafe_allow_html=True)
                        st.caption(ch["text"][:260])
                        if s == "bm25":
                            st.caption(f"term weights: {inv.kb.bm25.explain(q2, i)}")

with tab_up:
    st.write("Upload HTML, PDF, JSON, DOCX, TXT/MD or CSV. Documents are added **incrementally** (no index rebuild).")
    files = st.file_uploader("Documents", accept_multiple_files=True,
                             type=["htm", "html", "pdf", "json", "docx", "txt", "md", "csv"])
    persist = st.checkbox("Save updated index to disk", value=False)
    if st.button("Ingest") and files:
        for f in files:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / f.name
                p.write_bytes(f.getvalue())
                rep = inv.kb.add_file(p, raw=f.getvalue(), name=f.name)
            if rep["status"] == "added":
                st.success(f"{f.name}: added as **{rep['classification']['label']}** "
                           f"({rep['classification']['method']}, conf {rep['classification']['confidence']}) · company {rep['company']} · "
                           f"{rep['n_chunks']} chunks · {rep['n_relations']} relations · {rep['seconds']}s")
                if rep["near_duplicates"]:
                    st.warning(f"Near-duplicate of {rep['near_duplicates']} (MinHash Jaccard estimate)")
                st.caption(f"Top entities: {rep['top_entities']}")
            elif rep["status"] == "error":
                st.error(f"{f.name}: {rep['error']} - not added")
            else:
                st.warning(f"{f.name}: {rep['status']} (duplicate of {rep.get('duplicate_of')}) - not added")
        if persist:
            inv.kb.save(inv.cfg["index_dir"])
            st.info("Index saved.")

with tab_corpus:
    df = pd.DataFrame([{k: d.get(k) for k in ("file_name", "format", "doc_type", "classifier_method", "company", "fiscal_year",
                                               "n_chunks", "n_words", "added_at")} | {"near_duplicate_of": str(d.get("near_duplicate_of") or "")}
                       for d in inv.kb.docs.values()])
    st.dataframe(df, width="stretch")
    st.caption(f"Entity graph: {inv.kb.graph.g.number_of_nodes()} entities, {inv.kb.graph.g.number_of_edges()} relation edges")
    ent = st.selectbox("Inspect entity relations", sorted(n for n in inv.kb.graph.g.nodes if inv.kb.graph.g.degree(n) > 0))
    if ent:
        st.dataframe(pd.DataFrame(inv.kb.graph.neighbours(ent)), width="stretch")
    summ = ROOT / "results" / "summary.md"
    if summ.exists():
        with st.expander("Evaluation summary (results/summary.md)"):
            st.markdown(summ.read_text())
