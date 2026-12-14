"""KnowledgeBase: document store + metadata + all indexes, with incremental ingestion.

Adding a document = parse -> deduplicate -> classify -> chunk -> NER/relations/claims ->
append to BM25 postings, vector index and entity graph. Nothing is rebuilt; every
structure supports appends (see bm25.py, dense.py, graph.py).
"""
from __future__ import annotations

import datetime as dt
import json
import pickle
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .ingestion.chunker import chunk_document
from .ingestion.classifier import DocumentClassifier
from .ingestion.dedup import MinHashLSH
from .ingestion.entities import TICKER_TO_NAME, _ALIAS_RE, canonical, extract_entities, extract_relations
from .ingestion.parsers import SUPPORTED, Document, parse_file
from .reasoning.claims import claims_from_fact, claims_from_sentence
from .retrieval.bm25 import BM25
from .retrieval.dense import Embedder, VectorIndex
from .retrieval.graph import EntityGraph
from .text import extract_years, split_sentences


class KnowledgeBase:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.docs: dict[str, dict] = {}
        self.chunks: list[dict] = []
        self.bm25 = BM25(cfg["retrieval"]["bm25_k1"], cfg["retrieval"]["bm25_b"])
        self.graph = EntityGraph()
        d = cfg["dedup"]
        self.dedup = MinHashLSH(d["num_perm"], d["bands"], d["shingle_size"], d["near_dup_threshold"])
        self.classifier = DocumentClassifier()
        self.embedder = Embedder(cfg["embedding"]["model"], cfg["embedding"]["batch_size"])
        self.vindex: VectorIndex | None = None
        self._pending: list[int] = []

    # ------------------------------------------------------------------ ingestion
    @staticmethod
    def _doc_company(doc: Document) -> str | None:
        if doc.metadata.get("ticker") in TICKER_TO_NAME:
            return TICKER_TO_NAME[doc.metadata["ticker"]]
        if doc.metadata.get("company"):
            return canonical(doc.metadata["company"])
        counts = Counter(canonical(m.group(1)) for m in _ALIAS_RE.finditer(doc.text[:8000]))
        return counts.most_common(1)[0][0] if counts else None

    @staticmethod
    def _doc_fy(doc: Document) -> int | None:
        m = doc.metadata
        if m.get("fiscal_year_focus"):
            return int(m["fiscal_year_focus"])
        if m.get("period_end"):
            return int(str(m["period_end"])[:4])
        hit = re.search(r"fiscal year ended\s+\w+\s+\d{1,2},\s+(20\d{2})", doc.text[:6000], re.I)
        if hit:
            return int(hit.group(1))
        ys = extract_years(doc.title)
        return ys[-1] if ys else None

    def add_file(self, path: str | Path, raw: bytes | None = None, name: str | None = None, embed: bool = True) -> dict:
        t0 = time.perf_counter()
        try:
            doc = parse_file(path, raw, name)
        except Exception as e:  # corrupt / mislabelled file (e.g. a .txt renamed to .docx): report, never crash
            return {"file": name or Path(path).name, "status": "error",
                    "error": f"could not parse file ({type(e).__name__}: {str(e)[:150]})"}
        if doc.doc_id in self.docs:
            return {"file": doc.metadata["file_name"], "status": "exact_duplicate", "duplicate_of": doc.doc_id}
        dd = self.dedup.query(doc.text)
        if dd["exact"]:
            return {"file": doc.metadata["file_name"], "status": "exact_duplicate", "duplicate_of": dd["exact"]}
        self.dedup.add(doc.doc_id, doc.text, dd)
        cls = self.classifier.predict(doc)
        company = self._doc_company(doc)
        fy = self._doc_fy(doc)
        cc = self.cfg["chunking"]
        chunks = chunk_document(doc, cc["size_words"], cc["overlap_words"])
        doc_years = sorted({f["fiscal_year"] for f in doc.facts}) or ([fy] if fy else [])
        rel_count, ent_counter = 0, Counter()
        for ch in chunks:
            idx = len(self.chunks)
            ents = extract_entities(ch.text, self.cfg["ner"]["spacy_model"])
            rels = []
            for s in split_sentences(ch.text):
                rels.extend(extract_relations(s, company, ents))
            claims = []
            if doc.facts:  # structured facts belonging to this chunk (match by rendered sentence)
                for f in doc.facts:
                    c = claims_from_fact(company or doc.metadata.get("company"), f, ch.chunk_id)
                    if c.text[:150] in ch.text:
                        claims.append(c.to_dict())
            else:
                for s in split_sentences(ch.text):
                    claims.extend(c.to_dict() for c in claims_from_sentence(s, company, fy, ch.chunk_id))
            years = extract_years(ch.text) or doc_years
            rec = {"idx": idx, "chunk_id": ch.chunk_id, "doc_id": doc.doc_id, "text": ch.text, "section": ch.section,
                   "page": ch.page, "company": company, "doc_type": cls["label"], "file_name": doc.metadata["file_name"],
                   "fmt": doc.fmt, "years": years, "entities": sorted({e["canonical"] for e in ents if e["label"] == "ORG"}),
                   "claims": claims, "relations": rels}
            self.chunks.append(rec)
            self.bm25.add(ch.text + " " + (company or "") + " " + ch.section)
            self.graph.add_chunk(idx, ents, rels)
            self._pending.append(idx)
            rel_count += len(rels)
            ent_counter.update(e["canonical"] for e in ents if e["label"] == "ORG")
        self.docs[doc.doc_id] = {
            "doc_id": doc.doc_id, "file_name": doc.metadata["file_name"], "path": str(path), "format": doc.fmt,
            "title": doc.title[:200], "company": company, "fiscal_year": fy, "doc_type": cls["label"],
            "doc_type_confidence": cls["confidence"], "classifier_method": cls["method"],
            "doc_type_label": doc.metadata.get("doc_type_label"), "near_duplicate_of": dd["near"],
            "n_chunks": len(chunks), "n_words": len(doc.text.split()), "added_at": dt.datetime.now().isoformat(timespec="seconds"),
            "provenance": {k: v for k, v in doc.metadata.items() if k in ("url", "accession", "filing_date", "source",
                                                                          "form", "synthetic", "memo_date", "period_end")},
            "n_facts": len(doc.facts),
        }
        if embed:
            self.flush_embeddings()
        return {"file": doc.metadata["file_name"], "status": "added", "doc_id": doc.doc_id, "classification": cls,
                "company": company, "fiscal_year": fy, "near_duplicates": dd["near"], "n_chunks": len(chunks),
                "n_relations": rel_count, "top_entities": ent_counter.most_common(8),
                "seconds": round(time.perf_counter() - t0, 2)}

    def flush_embeddings(self):
        if not self._pending:
            return
        texts = [self.chunks[i]["text"] for i in self._pending]
        if self.embedder.name == "lsa" and self.embedder._lsa is None:
            self.embedder.fit_lsa([c["text"] for c in self.chunks])
        X = self.embedder.encode(texts)
        if self.vindex is None:
            e = self.cfg["embedding"]
            self.vindex = VectorIndex(X.shape[1], e["index_type"], e["hnsw_m"], e["ef_search"])
        self.vindex.add(X)
        self._pending = []

    def build(self, corpus_dir: str | Path, verbose: bool = True) -> list[dict]:
        files = sorted(p for p in Path(corpus_dir).rglob("*") if p.suffix.lower() in SUPPORTED and not p.name.endswith(".meta.json"))
        reports = []
        for p in files:
            r = self.add_file(p, embed=False)
            reports.append(r)
            if verbose:
                print(f"  {r['status']:16s} {p.name:55s} chunks={r.get('n_chunks', 0):4d} "
                      f"type={r.get('classification', {}).get('label', '-')} near_dup={r.get('near_duplicates', [])}")
        t = time.perf_counter()
        self.flush_embeddings()
        if verbose:
            print(f"  embedded {len(self.chunks)} chunks in {time.perf_counter() - t:.1f}s with {self.embedder.name}")
        return reports

    # ------------------------------------------------------------------ persistence
    def save(self, out_dir: str | Path):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.flush_embeddings()
        np.save(out / "vectors.npy", self.vindex.vectors if self.vindex else np.zeros((0, 1), np.float32))
        state = {k: getattr(self, k) for k in ("docs", "chunks", "bm25", "graph", "dedup")}
        state["embedder_name"] = self.embedder.name
        state["lsa"] = self.embedder._lsa
        with open(out / "kb.pkl", "wb") as f:
            pickle.dump(state, f)
        (out / "docs.json").write_text(json.dumps(list(self.docs.values()), indent=1, default=str))

    @classmethod
    def load(cls, cfg: dict, in_dir: str | Path | None = None) -> "KnowledgeBase":
        d = Path(in_dir or cfg["index_dir"])
        kb = cls(cfg)
        with open(d / "kb.pkl", "rb") as f:
            state = pickle.load(f)
        for k in ("docs", "chunks", "bm25", "graph", "dedup"):
            setattr(kb, k, state[k])
        kb.embedder = Embedder(state["embedder_name"], cfg["embedding"]["batch_size"])
        kb.embedder._lsa = state.get("lsa")
        X = np.load(d / "vectors.npy")
        e = cfg["embedding"]
        kb.vindex = VectorIndex.from_vectors(X, e["index_type"], e["hnsw_m"], e["ef_search"]) if len(X) else None
        return kb

    # ------------------------------------------------------------------ helpers
    def companies(self) -> list[str]:
        return sorted({d["company"] for d in self.docs.values() if d["company"]})

    def facts(self, entity: str | None = None, metric: str | None = None) -> list[dict]:
        out = []
        for c in self.chunks:
            if c["fmt"] != "json":
                continue
            for cl in c["claims"]:
                if (entity is None or cl["entity"] == entity) and (metric is None or cl["metric"] == metric):
                    out.append(cl)
        return out
