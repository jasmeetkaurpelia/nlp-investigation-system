"""Automatic document classification.

Two stages:
 1. High-precision structural rules (SEC form headers, JSON fact schema, memo markers).
    Regulatory documents carry explicit form identifiers, so rules are both accurate and
    explainable here.
 2. Fallback for anything the rules do not cover (e.g. an uploaded document of unknown
    type): a Rocchio / nearest-centroid classifier in TF-IDF space against short class
    descriptions. Cheap, needs no training data, and returns a similarity score that we
    report as (low) confidence.
The classifier never reads the `doc_type_label` provenance field; that field is only
used to evaluate classification accuracy (scripts/eval_ingestion.py).
"""
from __future__ import annotations

import re

from .parsers import Document

LABELS = ["annual_report", "quarterly_report", "earnings_release", "financial_data", "investigation_memo",
          "news_article", "other"]

DESCRIPTIONS = {
    "annual_report": "annual report form 10-K fiscal year business risk factors management discussion analysis "
                     "financial statements auditor balance sheet",
    "quarterly_report": "quarterly report form 10-Q three months ended condensed consolidated unaudited",
    "earnings_release": "press release reports results quarter fiscal revenue earnings per share outlook guidance "
                        "conference call webcast record",
    "financial_data": "reported value period concept xbrl fact unit usd",
    "investigation_memo": "memo findings review investigation analyst indicates our review client",
    "news_article": "reported said according to sources analysts shares rose fell market reuters journalist",
    "other": "document text information general",
}


class DocumentClassifier:
    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(sublinear_tf=True, stop_words="english")
        self.vec.fit(list(DESCRIPTIONS.values()))
        self.centroids = self.vec.transform(list(DESCRIPTIONS.values()))

    @staticmethod
    def rules(doc: Document) -> str | None:
        head = doc.text[:6000]
        if doc.fmt == "json" and doc.facts:
            return "financial_data"
        # form identifiers must appear on the cover page (press releases mention "Form 10-K" later in the text)
        if re.search(r"\bFORM\s+10-K\b|ANNUAL REPORT PURSUANT TO SECTION 13", head[:1500], re.I):
            return "annual_report"
        if re.search(r"\bFORM\s+10-Q\b|QUARTERLY REPORT PURSUANT TO SECTION 13", head[:1500], re.I):
            return "quarterly_report"
        if re.search(r"investigation memo|memorandum", head[:600], re.I):
            return "investigation_memo"
        if re.search(r"(reports?|announces?)\s.{0,60}(quarter|fiscal|annual)\s.{0,40}results|press release|"
                     r"financial results for|quarter results|\bQ[1-4] 20\d\d update|production, deliveries",
                     head[:3000], re.I) or re.search(r"\bEX-99|exhibit 99", head[:400], re.I):
            return "earnings_release"
        return None

    def predict(self, doc: Document) -> dict:
        r = self.rules(doc)
        if r:
            return {"label": r, "confidence": 0.95, "method": "rule"}
        from sklearn.metrics.pairwise import cosine_similarity

        sims = cosine_similarity(self.vec.transform([doc.text[:20000]]), self.centroids)[0]
        i = int(sims.argmax())
        return {"label": list(DESCRIPTIONS)[i], "confidence": round(float(sims[i]), 3), "method": "centroid"}
