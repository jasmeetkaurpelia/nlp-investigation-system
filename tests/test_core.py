"""Unit tests for the from-scratch components and the evidence logic (run: python -m pytest tests -q)."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from invest.ingestion.dedup import MinHashLSH  # noqa: E402
from invest.reasoning.claims import Claim, claims_from_sentence  # noqa: E402
from invest.reasoning.contradictions import compare  # noqa: E402
from invest.retrieval.bm25 import BM25  # noqa: E402
from invest.text import matches_number  # noqa: E402


def test_bm25_matches_formula():
    bm = BM25(k1=1.5, b=0.75)
    docs = ["apple revenue grew", "apple apple iphone sales", "tesla revenue fell sharply this year"]
    for d in docs:
        bm.add(d)
    N, avgdl = 3, (3 + 4 + 5) / 3  # "this" is a stop word
    n_t = 2  # 'revenue' occurs in 2 docs
    idf = math.log((N - n_t + 0.5) / (n_t + 0.5) + 1)
    expected = idf * 1 * 2.5 / (1 + 1.5 * (1 - 0.75 + 0.75 * 3 / avgdl))
    score = dict(bm.search("revenue", 3))[0]
    assert abs(score - expected) < 1e-9


def test_bm25_incremental_equals_batch():
    a, b = BM25(), BM25()
    docs = ["x y z", "y z", "z w q r"]
    for d in docs:
        a.add(d)
    for d in docs[:2]:
        b.add(d)
    b.add(docs[2])  # added later = incremental
    assert a.search("z q", 3) == b.search("z q", 3)


def test_minhash_near_duplicate():
    lsh = MinHashLSH()
    base = " ".join(f"word{i % 97} token{i % 13}" for i in range(3000))
    lsh.add("a", base)
    near = base.replace("word5 ", "changed ", 3)
    assert lsh.query(near)["near"][0][0] == "a"
    assert lsh.query(" ".join(f"other{i}" for i in range(3000)))["near"] == []


def test_claim_period_per_amount():
    cl = claims_from_sentence("Total net sales were $391,035 million in fiscal 2024, compared to $383,285 million in fiscal 2023.",
                              "Apple Inc.", 2024)
    assert [(c.period, c.value) for c in cl] == [("FY2024", 391035e6), ("FY2023", 383285e6)]
    assert cl[0].metric == "revenue"


def test_contradiction_types():
    ref = Claim("Apple Inc.", "revenue", "FY2024", "total", 391035e6, "USD", "", term="revenue")
    mk = lambda **kw: Claim(**{**ref.__dict__, **kw})
    assert compare(mk(value=420000e6), ref)[0] == "genuine_contradiction"
    assert compare(mk(period="FY2023", value=383285e6), ref)[0] == "period_difference"
    assert compare(mk(scope="segment", value=200000e6), ref)[0] == "scope_difference"
    assert compare(mk(entity="Microsoft Corporation"), ref)[0] == "entity_difference"
    assert compare(mk(value=391.0e9, term="turnover", rounded=True), ref)[0] == "terminology_variant"
    assert compare(mk(), ref)[0] == "consistent"


def test_number_matching_scales():
    assert matches_number(391035e6, [391035.0])     # table 'in millions'
    assert matches_number(391.0e9, [391.035e9], 0.005)
    assert not matches_number(391035e6, [383285.0])


def test_verifier_numeric_claims_not_vetoed_by_nli_and_period_binding():
    from invest.verification.verifier import Verifier

    class AlwaysContradict:  # simulates the observed NLI failure mode on number-heavy passages
        def predict(self, pairs):
            return [{"entailment": 0.05, "contradiction": 0.9, "neutral": 0.05} for _ in pairs]

    ev = {"E1": {"text": "Apple Inc. reported total revenue of $416,161 million for fiscal year 2025 (period 2024-09-29 to "
                         "2025-09-27), per 10-K filed 2026-10-31.\nApple Inc. reported total revenue of $391,035 million for "
                         "fiscal year 2024 (period 2023-10-01 to 2024-09-28), per 10-K filed 2025-10-31.", "company": "Apple Inc."}}
    v = Verifier(AlwaysContradict())
    ok = v.verify_claim({"text": "Apple's total revenue for fiscal 2025 was $416,161 million.", "evidence": ["E1"]}, ev)
    assert ok["status"] == "supported"
    wrong_year = v.verify_claim({"text": "Apple's total revenue for fiscal 2026 was $416,161 million.", "evidence": ["E1"]}, ev)
    assert wrong_year["status"] == "unsupported" and wrong_year["reason"] == "period_mismatch"
    wrong_num = v.verify_claim({"text": "Apple's total revenue for fiscal 2025 was $440,000 million.", "evidence": ["E1"]}, ev)
    assert wrong_num["reason"] == "numeric_mismatch"
    ev["E2"] = {"text": "Microsoft Corporation reported net income of $101,832 million for fiscal year 2025.", "company": "Microsoft Corporation"}
    rep = v.verify_claim({"text": "Microsoft's net income was $101,832 million in fiscal 2025.", "evidence": ["E1"]}, ev, context_ids=["E1", "E2"])
    assert rep["status"] == "supported" and rep["checks"]["numbers"]["citation_repaired"] == ["E2"]


def test_table_column_period_binding():
    from invest.verification.verifier import Verifier, table_column_years

    text = "Years Ended\nSeptember 26, 2026 | September 27, 2025 | September 28, 2024\nNet sales:\nTotal net sales | 478,834 | 416,161 | 391,035"
    lines = text.split("\n")
    assert table_column_years(lines, 3, 416161e6) == [2025]
    t2 = "2026 | Change | 2025 | Change | 2024\nTotal net sales | 478,834 | 15 | 416,161 | 6 | 391,035".split("\n")
    assert table_column_years(t2, 1, 391035e6) == [2024]

    class Neutral:
        def predict(self, pairs):
            return [{"entailment": 0.1, "contradiction": 0.1, "neutral": 0.8} for _ in pairs]

    ev = {"E1": {"text": text, "company": "Apple Inc."}}
    v = Verifier(Neutral())
    assert v.verify_claim({"text": "Apple's total net sales for fiscal 2025 were $416,161 million.", "evidence": ["E1"]}, ev)["status"] == "supported"
    assert v.verify_claim({"text": "Apple's total net sales for fiscal 2026 were $416,161 million.", "evidence": ["E1"]}, ev)["reason"] == "period_mismatch"


def test_textual_conflicts_respect_entity_and_structured_facts():
    from invest.reasoning.contradictions import textual_conflicts

    class AlwaysContradict:
        def predict(self, pairs):
            return [{"contradiction": 0.99, "entailment": 0.0, "neutral": 0.01} for _ in pairs]

    sents = [("a:1", "Tesla, Inc. reported total revenue of $94,827 million for fiscal year 2025, per 10-K (XBRL concept Revenues)."),
             ("b:1", "NVIDIA Corporation reported total revenue of $215,938 million for fiscal year 2026, per 10-K (XBRL concept Revenues)."),
             ("c:1", "Tesla, Inc. expects production capacity to expand significantly next year."),
             ("d:1", "NVIDIA Corporation expects production capacity to expand significantly next year.")]
    assert textual_conflicts(sents, AlwaysContradict()) == []      # different entities / structured facts never compared
    money = [("a:1", "In the prior fiscal year (fiscal 2024) revenue was $97,690 million."),
             ("b:1", "In 2024, we recognized total revenues of $97.69 billion, an increase compared to the prior year.")]
    assert textual_conflicts(money, AlwaysContradict()) == []      # quantitative sentences are left to the claim analysis
    same = [("c:1", "Tesla, Inc. expects production capacity to expand next year."),
            ("e:1", "Tesla, Inc. does not expect production capacity to expand next year.")]
    assert textual_conflicts(same, AlwaysContradict())[0]["label"] == "textual_contradiction"


def test_corrupt_upload_does_not_crash(tmp_path):
    from invest.config import load_config
    from invest.store import KnowledgeBase

    cfg = load_config(Path(__file__).resolve().parent / "test_config.yaml")
    kb = KnowledgeBase(cfg)
    fake = tmp_path / "note.docx"
    fake.write_bytes(b"plain text renamed to .docx")
    assert kb.add_file(fake, embed=False)["status"] == "error"
