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
