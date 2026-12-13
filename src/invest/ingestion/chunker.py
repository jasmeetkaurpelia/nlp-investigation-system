"""Sentence-aware sliding-window chunking.

Design: chunks are built from whole sentences (never cut mid-sentence, so NLI and claim
extraction see complete statements), up to `size_words`, with `overlap_words` of
trailing sentences repeated in the next chunk so a fact on a boundary is retrievable
from both sides. Chunks never cross section boundaries (10-K items, PDF pages,
XBRL metric groups), which keeps the section/page reference of each chunk exact.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..text import split_sentences
from .parsers import Document


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    section: str = ""
    page: int | None = None
    meta: dict = field(default_factory=dict)


def chunk_document(doc: Document, size_words: int = 250, overlap_words: int = 40) -> list[Chunk]:
    chunks: list[Chunk] = []

    def emit(sents, block):
        text = "\n".join(sents).strip()  # newline-joined: keeps table rows / sentences separable
        if len(text.split()) >= 5:
            chunks.append(Chunk(f"{doc.doc_id}:{len(chunks)}", doc.doc_id, text, block.section, block.page))

    for block in doc.blocks:
        sents = split_sentences(block.text)
        if doc.fmt == "json":
            # XBRL fact sentences are self-contained; pack them without overlap
            cur, n = [], 0
            for s in sents:
                w = len(s.split())
                if cur and n + w > size_words:
                    emit(cur, block)
                    cur, n = [], 0
                cur.append(s)
                n += w
            if cur:
                emit(cur, block)
            continue
        cur, n = [], 0
        for s in sents:
            w = len(s.split())
            if w > size_words:  # pathological very long "sentence" (e.g. huge table row): hard split
                words = s.split()
                for i in range(0, len(words), size_words):
                    piece = " ".join(words[i:i + size_words])
                    if cur:
                        emit(cur, block)
                        cur, n = [], 0
                    emit([piece], block)
                continue
            if cur and n + w > size_words:
                emit(cur, block)
                # overlap: keep trailing sentences up to overlap_words
                keep, k = [], 0
                for prev in reversed(cur):
                    pw = len(prev.split())
                    if k + pw > overlap_words:
                        break
                    keep.insert(0, prev)
                    k += pw
                cur, n = keep, k
            cur.append(s)
            n += w
        if cur:
            emit(cur, block)
    return chunks
