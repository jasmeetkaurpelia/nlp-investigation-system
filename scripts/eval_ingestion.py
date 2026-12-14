"""Evaluate section A components: document classification, (near-)duplicate detection,
relation extraction, and incremental ingestion cost.

  * classification: predicted doc_type vs provenance label from the download/generation
    scripts (the classifier never sees that label)
  * dedup: for every corpus document create copies with p% of words replaced
    (p = 1, 5, 10, 20, 40) -> should be near-duplicates for small p; plus pairs of
    different documents -> must not be flagged. Compared with exact hashing.
  * relations: recall of the planted relations (memo ground truth) in the entity graph
  * incremental: time to add one new document to a loaded index vs. full rebuild time

Usage: python scripts/eval_ingestion.py
"""
import json
import random
import time
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
from invest.config import ROOT, load_config
from invest.ingestion.dedup import MinHashLSH, sha256
from invest.ingestion.parsers import parse_file
from invest.store import KnowledgeBase


def perturb(text, p, rng):
    w = text.split()
    for i in rng.sample(range(len(w)), int(p * len(w))):
        w[i] = rng.choice(["alpha", "omega", "lorem", "ipsum", "delta"])
    return " ".join(w)


def main():
    import sys
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    kb = KnowledgeBase.load(cfg)
    out = {}
    # classification
    rows = [(d["doc_type_label"], d["doc_type"], d["classifier_method"]) for d in kb.docs.values() if d.get("doc_type_label")]
    acc = sum(g == p for g, p, _ in rows) / max(1, len(rows))
    out["classification"] = {"n": len(rows), "accuracy": round(acc, 4), "by_method": dict(Counter(m for *_, m in rows)),
                             "confusion": dict(Counter(f"{g}->{p}" for g, p, _ in rows))}
    # centroid fallback alone (rules switched off) to show what the rules contribute
    from invest.ingestion.classifier import DESCRIPTIONS, DocumentClassifier
    from sklearn.metrics.pairwise import cosine_similarity

    clf = DocumentClassifier()
    corpus = Path(cfg["data_dir"]) / "corpus"
    files = sorted(p for p in corpus.rglob("*") if p.suffix in (".htm", ".pdf", ".json") and not p.name.endswith(".meta.json"))
    docs = [parse_file(p) for p in files]
    cen = []
    for d in docs:
        if d.metadata.get("doc_type_label"):
            sims = cosine_similarity(clf.vec.transform([d.text[:20000]]), clf.centroids)[0]
            cen.append(list(DESCRIPTIONS)[int(sims.argmax())] == d.metadata["doc_type_label"])
    out["classification"]["centroid_only_accuracy"] = round(sum(cen) / max(1, len(cen)), 4)
    # dedup
    rng = random.Random(0)
    texts = [d.text for d in docs if len(d.text.split()) > 200]
    res = {}
    for p in (0.01, 0.05, 0.10, 0.20, 0.40):
        lsh = MinHashLSH(**{k: cfg["dedup"][k] for k in ("num_perm", "bands", "shingle_size")}, threshold=cfg["dedup"]["near_dup_threshold"])
        hits, exact_hits = 0, 0
        for i, t in enumerate(texts):
            lsh.add(str(i), t)
        t0 = time.perf_counter()
        for i, t in enumerate(texts):
            pt = perturb(t, p, rng)
            q = lsh.query(pt)
            hits += any(c == str(i) for c, _ in q["near"])
            exact_hits += sha256(pt) == sha256(t)
        res[f"replace_{int(p * 100)}pct"] = {"minhash_recall": round(hits / len(texts), 4), "exact_hash_recall": round(exact_hits / len(texts), 4),
                                              "ms_per_query": round(1000 * (time.perf_counter() - t0) / len(texts), 1)}
    lsh = MinHashLSH(**{k: cfg["dedup"][k] for k in ("num_perm", "bands", "shingle_size")}, threshold=cfg["dedup"]["near_dup_threshold"])
    fp = 0
    for i, t in enumerate(texts):
        q = lsh.query(t)
        fp += len(q["near"])
        lsh.add(str(i), t)
    res["false_positive_pairs_among_distinct_docs"] = fp
    # estimated Jaccard by perturbation level vs. the most similar DISTINCT pair -> justifies the threshold
    sigs = [lsh.signature(t) for t in texts]
    jd = [MinHashLSH.jaccard_est(sigs[i], sigs[j]) for i in range(len(sigs)) for j in range(i + 1, len(sigs))]
    res["jaccard_distinct_docs"] = {"max": round(max(jd), 3), "p99": round(sorted(jd)[int(0.99 * (len(jd) - 1))], 3)} if jd else {}
    res["jaccard_by_perturbation"] = {}
    for p in (0.01, 0.02, 0.05, 0.10, 0.20):
        js = [MinHashLSH.jaccard_est(sigs[i], lsh.signature(perturb(t, p, rng))) for i, t in enumerate(texts[:10])]
        res["jaccard_by_perturbation"][f"{int(p * 100)}pct"] = round(sum(js) / len(js), 3)
    res["corpus_near_duplicates_found"] = {d["file_name"]: d["near_duplicate_of"] for d in kb.docs.values() if d["near_duplicate_of"]}
    out["dedup"] = res
    # relations
    gtf = Path(cfg["data_dir"]) / "memos_ground_truth.json"
    if gtf.exists():
        gt = json.loads(gtf.read_text())
        planted = {(s["subject"], s["relation"], s["object"]) for s in gt["statements"] if s["label"] == "relationship"}
        edges = {(u, d["relation"], v) for u, v, d in kb.graph.g.edges(data=True)}
        out["relations"] = {"planted": len(planted), "recovered": len(planted & edges),
                            "recall": round(len(planted & edges) / max(1, len(planted)), 4),
                            "total_edges": len(edges), "missed": sorted(map(list, planted - edges)),
                            "edge_types": dict(Counter(r for _, r, _ in edges))}
        out["relations"]["sample_extracted_edges_for_manual_precision_check"] = sorted(map(list, edges))[:40]
    # incremental ingestion
    newdoc = next(p for p in files if p.suffix == ".htm")
    # genuinely NEW content (an HTML comment would be stripped by the parser -> exact duplicate, which the
    # dedup correctly rejects); here one new paragraph is appended so the document is new but near-duplicate
    para = b"<p>Incremental ingestion test: this paragraph was added to create a new document version.</p>"
    orig = newdoc.read_bytes()
    i = orig.lower().rfind(b"</body>")
    raw = orig[:i] + para + orig[i:] if i >= 0 else orig + para   # inside <body>, so the parser keeps it
    t0 = time.perf_counter()
    r = kb.add_file(newdoc, raw=raw, name="incremental_test_" + newdoc.name)
    out["incremental"] = {"add_one_document_s": round(time.perf_counter() - t0, 2), "result_status": r["status"],
                          "near_duplicates": r.get("near_duplicates"),
                          "note": "compare with full build time printed by build_index.py"}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "ingestion_eval.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
