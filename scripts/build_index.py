"""Build the knowledge base from data/corpus (parse, dedup, classify, chunk, NER, index).

Usage: python scripts/build_index.py [--embedding MODEL] [--chunk-size N] [--index-type flat|hnsw] [--out DIR]
"""
import argparse
import json
import time
from pathlib import Path

import _bootstrap  # noqa: F401
from invest.config import load_config
from invest.store import KnowledgeBase


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedding")
    ap.add_argument("--chunk-size", type=int)
    ap.add_argument("--index-type")
    ap.add_argument("--out")
    ap.add_argument("--config")
    a = ap.parse_args()
    ov = {}
    if a.embedding:
        ov.setdefault("embedding", {})["model"] = a.embedding
    if a.index_type:
        ov.setdefault("embedding", {})["index_type"] = a.index_type
    if a.chunk_size:
        ov["chunking"] = {"size_words": a.chunk_size, "overlap_words": max(10, a.chunk_size // 6)}
    cfg = load_config(a.config, overrides=ov)
    t = time.perf_counter()
    kb = KnowledgeBase(cfg)
    reports = kb.build(Path(cfg["data_dir"]) / "corpus")
    out = a.out or cfg["index_dir"]
    kb.save(out)
    print(f"Indexed {len(kb.docs)} documents / {len(kb.chunks)} chunks in {time.perf_counter() - t:.1f}s -> {out}")
    Path(out, "ingestion_report.json").write_text(json.dumps(reports, indent=1, default=str))


if __name__ == "__main__":
    main()
