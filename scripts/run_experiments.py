"""Resource-constrained optimisation experiments (section G). Every number in the report's
configuration table comes from one of these runs.

Sub-commands (run all with `all`):
  chunk      chunk size 150/250/400/600 words    -> retrieval quality, #chunks, build time, answer accuracy
  embedding  lsa / MiniLM-L6 / bge-small / mpnet  -> dense retrieval quality, encode time, dimension
  depth      top-k 1..20                          -> evidence recall@k and answer accuracy vs k
  index      exact (flat) vs approximate (HNSW)   -> recall vs exact, latency, build time; efSearch sweep; scale test
  context    LLM context 2/4/8/12 chunks          -> accuracy, prompt tokens, latency        (needs LLM)
  llm        gpt-oss-20b vs gpt-oss-120b vs extractive -> accuracy, latency, tokens        (needs LLM)

Usage: python scripts/run_experiments.py all [--quick]      (quick = subset of queries for the LLM runs)
"""
import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from invest.config import ROOT, load_config
from invest.evaluation import retrieval_metrics, score_answer
from invest.pipeline import Investigator
from invest.retrieval.dense import Embedder, VectorIndex
from invest.store import KnowledgeBase

OUT = ROOT / "results"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # validated categorical slots, fixed order
Q = None


def save_csv(name, rows):
    OUT.mkdir(exist_ok=True)
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))  # union: LLM rows have extra columns
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"-> results/{name}.csv")
    for r in rows:
        print("  ", r)


def plot(name, x, series: dict, xlabel, ylabel, title, logx=False):
    """One y-axis, thin 2px lines, markers, direct end labels + legend, recessive grid."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    ends = sorted(v[-1] for v in series.values())
    allv = [y for v in series.values() for y in v]
    rng_y = (max(allv) - min(allv)) or 1
    label_ends = all(b - a > 0.06 * rng_y for a, b in zip(ends, ends[1:]))  # only if end labels cannot collide
    for i, (lab, ys) in enumerate(series.items()):
        ax.plot(x, ys, color=SERIES[i % 4], lw=2, marker="o", ms=5, label=lab)
        if label_ends:
            ax.annotate(lab, (x[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color="#333333")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10, loc="left")
    ax.grid(True, color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if len(series) >= 2:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print(f"-> results/{name}.png")


def retrieval_scores(inv, strategy, k=10):
    ms, lat = [], []
    for q in Q:
        if not q["evidence"]:
            continue
        r = inv.retriever.search(q["query"], strategy, k)
        ms.append(retrieval_metrics([inv.kb.chunks[i] for i, _ in r["results"]], q["evidence"], (1, 5, 10)))
        lat.append(r["ms"])
    avg = {key: round(float(np.mean([m[key] for m in ms])), 4) for key in ("evrecall@5", "evrecall@10", "mrr", "hit@1")}
    avg["query_ms"] = round(float(np.median(lat)), 2)
    return avg


def answer_accuracy(inv, use_llm=False, subset=None, **kw):
    qs = subset or Q
    inv.strict_llm = use_llm  # a quota error aborts the experiment instead of silently using extractive answers
    acc, lat, ptoks, llm_s, json_ok, n_cached = [], [], [], [], [], 0
    for q in qs:
        t0 = time.perf_counter()
        res = inv.ask(q["query"], use_llm=use_llm, **kw)
        lat.append(1000 * (time.perf_counter() - t0))
        acc.append(score_answer(q, res)["correct"])
        L = res.get("llm") or {}
        if L.get("prompt_tokens"):
            ptoks.append(L["prompt_tokens"])
        if L.get("latency_s") is not None:
            llm_s.append(L["latency_s"])   # latency of the ORIGINAL API/local call (kept in the cache)
            n_cached += bool(L.get("cached"))
        if "json_ok" in L:
            json_ok.append(L["json_ok"])
    out = {"answer_accuracy": round(float(np.mean(acc)), 4),
           "pipeline_ms_median": round(float(np.median(lat)), 1), "pipeline_ms_p90": round(float(np.percentile(lat, 90)), 1),
           "prompt_tokens_mean": round(float(np.mean(ptoks)), 1) if ptoks else None}
    if llm_s:
        out.update({"llm_call_s_median": round(float(np.median(llm_s)), 2), "llm_call_s_p90": round(float(np.percentile(llm_s, 90)), 2),
                    "json_format_ok": round(float(np.mean(json_ok)), 3) if json_ok else None, "n_llm_calls": len(llm_s),
                    "served_from_cache": n_cached})
    return out


def exp_chunk(cfg, args):
    rows = []
    for size in (150, 250, 400, 600):
        c = copy.deepcopy(cfg)
        c["chunking"] = {"size_words": size, "overlap_words": max(10, size // 6)}
        t0 = time.perf_counter()
        kb = KnowledgeBase(c)
        kb.build(Path(c["data_dir"]) / "corpus", verbose=False)
        bt = time.perf_counter() - t0
        inv = Investigator(c, kb=kb, use_llm=False)
        row = {"chunk_size": size, "n_chunks": len(kb.chunks), "build_s": round(bt, 1)}
        for s in ("bm25", "dense", "auto"):
            r = retrieval_scores(inv, s)
            row[f"{s}_evrecall@10"], row[f"{s}_mrr"] = r["evrecall@10"], r["mrr"]
        row.update(answer_accuracy(inv))
        rows.append(row)
    save_csv("exp_chunk_size", rows)
    plot("exp_chunk_size", [r["chunk_size"] for r in rows],
         {"BM25": [r["bm25_evrecall@10"] for r in rows], "Dense": [r["dense_evrecall@10"] for r in rows],
          "Adaptive": [r["auto_evrecall@10"] for r in rows]}, "chunk size (words)", "evidence recall@10", "Retrieval quality vs chunk size")


def exp_embedding(cfg, args):
    base = KnowledgeBase.load(cfg)
    texts = [c["text"] for c in base.chunks]
    rows = []
    for model in ("lsa", "sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5", "sentence-transformers/all-mpnet-base-v2"):
        c = copy.deepcopy(cfg)
        c["embedding"]["model"] = model
        c["embedding"]["index_type"] = "flat"  # isolate the embedding effect from ANN error
        emb = Embedder(model, c["embedding"]["batch_size"])
        try:
            t0 = time.perf_counter()
            if model == "lsa":
                emb.fit_lsa(texts)
            X = emb.encode(texts)
            et = time.perf_counter() - t0
        except Exception as e:
            print("skip", model, e)
            continue
        kb = copy.copy(base)
        kb.cfg, kb.embedder = c, emb
        kb.vindex = VectorIndex.from_vectors(X, "flat")
        inv = Investigator(c, kb=kb, use_llm=False)
        d = retrieval_scores(inv, "dense")
        a = retrieval_scores(inv, "auto")
        params = None
        if emb._m is not None:
            params = sum(p.numel() for p in emb._m.parameters())
        rows.append({"model": model.split("/")[-1], "dim": X.shape[1], "params_M": round(params / 1e6, 1) if params else 0,
                     "encode_s_per_1k_chunks": round(1000 * et / len(texts), 2), "dense_evrecall@10": d["evrecall@10"],
                     "dense_mrr": d["mrr"], "dense_query_ms": d["query_ms"], "auto_evrecall@10": a["evrecall@10"], "auto_mrr": a["mrr"]})
    save_csv("exp_embedding", rows)


def exp_depth(cfg, args):
    inv = Investigator(cfg, use_llm=False)
    rows = []
    for k in (1, 3, 5, 8, 10, 15, 20):
        ms = []
        for q in Q:
            if q["evidence"]:
                r = inv.retriever.search(q["query"], "auto", k)
                ms.append(retrieval_metrics([inv.kb.chunks[i] for i, _ in r["results"]], q["evidence"], (k,))[f"evrecall@{k}"])
        row = {"k": k, "auto_evrecall@k": round(float(np.mean(ms)), 4)}
        row.update(answer_accuracy(inv, k=k))
        rows.append(row)
    save_csv("exp_retrieval_depth", rows)
    plot("exp_retrieval_depth", [r["k"] for r in rows], {"Evidence recall@k": [r["auto_evrecall@k"] for r in rows],
                                                          "Answer accuracy": [r["answer_accuracy"] for r in rows]},
         "retrieval depth k", "score", "Retrieval depth trade-off")


def exp_index(cfg, args):
    kb = KnowledgeBase.load(cfg)
    X = kb.vindex.vectors
    qs = kb.embedder.encode([q["query"] for q in Q], is_query=True)
    rows = []

    def bench(base, queries, kind, ef=64, k=10):
        t0 = time.perf_counter()
        vi = VectorIndex.from_vectors(base, kind, cfg["embedding"]["hnsw_m"], ef)
        build = time.perf_counter() - t0
        exact = VectorIndex.from_vectors(base, "flat")
        rec, lat = [], []
        for qv in queries:
            t1 = time.perf_counter()
            got = {i for i, _ in vi.search(qv, k)}
            lat.append(1000 * (time.perf_counter() - t1))
            ref = {i for i, _ in exact.search(qv, k)}
            rec.append(len(got & ref) / k)
        return {"index": kind if kind == "flat" else f"hnsw(ef={ef})", "n_vectors": len(base), "build_s": round(build, 3),
                "recall@10_vs_exact": round(float(np.mean(rec)), 4), "query_ms_median": round(float(np.median(lat)), 3),
                "memory_MB": round(base.nbytes / 1e6, 1)}

    rows.append(bench(X, qs, "flat"))
    for ef in (8, 16, 32, 64, 128):
        rows.append(bench(X, qs, "hnsw", ef))
    # scale test: corpus vectors + perturbed copies (synthetic, labelled as such) to see where ANN pays off
    rng = np.random.default_rng(0)
    for n in ((20000, 100000) if not args.quick else (20000,)):
        reps = int(np.ceil(n / len(X)))
        big = np.vstack([X + rng.normal(0, 0.05, X.shape).astype(np.float32) for _ in range(reps)])[:n]
        big /= np.linalg.norm(big, axis=1, keepdims=True)
        for kind in ("flat", "hnsw"):
            r = bench(big, qs[:30], kind)
            r["n_vectors"] = f"{n} (synthetic scale-up)"
            rows.append(r)
    save_csv("exp_index_flat_vs_hnsw", rows)


def llm_subset():
    keep = ("lookup", "multi_hop", "contradiction", "temporal", "unanswerable", "relationship", "semantic")
    return [q for q in Q if any(q["type"].startswith(k) for k in keep)]


def exp_context(cfg, args):
    rows = []
    sub = llm_subset()[: (15 if args.quick else None)]
    for n in (2, 4, 8, 12):
        c = copy.deepcopy(cfg)
        c["llm"]["max_context_chunks"] = n
        inv = Investigator(c, llm_model=args.context_model)
        if inv.llm is None:
            print("context experiment needs the LLM (set GROQ_API_KEY)")
            return
        rows.append({"max_context_chunks": n, **answer_accuracy(inv, use_llm=True, subset=sub)})
    save_csv("exp_context_length", rows)


def exp_llm(cfg, args):
    rows = []
    sub = llm_subset()[: (20 if args.quick else None)]
    inv = Investigator(cfg, use_llm=False)
    rows.append({"generator": "extractive (no LLM)", **answer_accuracy(inv, use_llm=False, subset=sub)})
    for model in args.models:
        inv = Investigator(cfg, llm_model=model)
        if inv.llm is None:
            print(f"skipping {model}: LLM not available (key missing / server not running)")
            continue
        acc = answer_accuracy(inv, use_llm=True, subset=sub)
        rows.append({"generator": model, **acc})
        save_csv("exp_llm_size", rows)  # save after each model (long local runs)
    save_csv("exp_llm_size", rows)


def main():
    global Q
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["chunk", "embedding", "depth", "index", "context", "llm", "all"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--config")
    ap.add_argument("--models", nargs="*", default=["openai/gpt-oss-120b", "ollama:qwen2.5:3b"],
                    help="generators for the 'llm' experiment, e.g. openai/gpt-oss-20b ollama:qwen2.5:3b cerebras:gpt-oss-120b")
    ap.add_argument("--context-model", help="model for the 'context' experiment (default: config llm.model)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    Q = json.loads((ROOT / "eval" / "queries.json").read_text())
    exps = {"chunk": exp_chunk, "embedding": exp_embedding, "depth": exp_depth, "index": exp_index, "context": exp_context, "llm": exp_llm}
    from invest.generation.llm import LLMQuotaExceeded

    for name, fn in exps.items():
        if args.which in (name, "all"):
            print(f"===== experiment: {name}")
            t0 = time.perf_counter()
            try:
                fn(cfg, args)
            except LLMQuotaExceeded as e:
                print(f"!!!!! {name} ABORTED: LLM daily quota exhausted ({str(e)[:120]}). Re-run later: "
                      f"python scripts/run_experiments.py {name} --quick")
                continue
            print(f"===== {name} done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
