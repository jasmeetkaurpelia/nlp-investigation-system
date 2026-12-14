# Technical Report: Intelligent Multi-Document Investigation System for Financial Filings

**Author:** Jasmeet Kaur, 100008047 · **Course:** Natural Language Processing, WS 2026 · **Repository:** https://github.com/jasmeetkaurpelia/nlp-investigation-system

All numbers in this report come from runs on the author's laptop (CPU only), stored in `results/`.
Earlier runs are kept in `results_history/` (run 1: initial configuration; run 2: before the verifier fix). Development was AI-assisted; see `docs/AI_USAGE.md`.

---

## 1. Problem and scope

An investigator wants to ask questions across heterogeneous financial documents. The answers must be
**traceable** (every fact cites a source document and section), must keep **facts, inferences, conflicts
and gaps** apart, and the system must **abstain** when the evidence is insufficient.

**Domain:** financial intelligence on four large US technology companies: Apple, Microsoft, NVIDIA and Tesla.
**Corpus (29 documents, 4 formats of origin):**

| Source | Format | Count | Notes |
|---|---|---|---|
| Annual reports (Form 10-K), 2 latest per company | HTML (inline XBRL) | 8 | SEC EDGAR |
| Earnings / production press releases (Form 8-K, Exhibit 99) | HTML | 12 | SEC EDGAR |
| Structured financial facts (XBRL `companyfacts`, 8 key metrics) | JSON | 4 | SEC XBRL API |
| Investigation memos with planted test cases (1 re-issued copy) | PDF | 5 | **synthetic**, generated from XBRL values |

SEC filings are public U.S. government records, so there are no licensing restrictions. Provenance
(URL, accession number, filing date) is stored for every file in a `.meta.json` sidecar.
`docs/DATASET.md` describes the preprocessing and limitations.

**Why this domain:**
1. **Independent ground truth.** XBRL facts are structured values tagged by the companies themselves. All 16
   look-up reference values were also found verbatim in the 10-K text (`build_eval.py`: 16/16).
2. **Natural non-contradictory differences.** The four companies have different fiscal year ends (Sep, Jun, Jan, Dec),
   numbers appear as levels, changes, segments and rounded values, and real restatements exist (NVIDIA's FY2024
   diluted EPS is $11.93 in one filing and $1.19 in another, because of the 10-for-1 stock split of 2024).
   This is exactly the problem in requirement E.

---

## 2. Architecture

```
            ┌──────────── A. Ingestion (incremental) ────────────┐
 files ──►  │ parse (HTML/PDF/JSON/DOCX/TXT/CSV) → SHA-256 + MinHash-LSH dedup → classify
            │ → sentence-aware chunks → NER + entity linking + relations + financial claims │
            └────────────┬───────────────┬──────────────┬───────┘
                         ▼               ▼              ▼
                  BM25 index       dense index     entity graph     (+ metadata: company, years, type, section, page)
                  (from scratch)   MiniLM + HNSW   networkx
 question ─► intent classifier (fine-tuned DistilBERT) ─► planner (decomposition)
          ─► per sub-query: adaptive router (weighted RRF + metadata filters) ─► resolve claims from that evidence
          ─► combine in code (compare / difference / growth / sum / margin / relation→lookup)
          ─► contradiction analysis (entity → period → scope → value)
          ─► grounded generation (gpt-oss-120b with citations, or extractive)
          ─► claim verification (citation, numbers, period binding, entities, NLI) ─► re-retrieve / fallback / abstain
          ─► report: supported facts | inferences | conflicts | explained differences | missing | uncertainty
```

**Design principle: the LLM writes sentences, but code computes everything that must be trusted**
(numbers, comparisons, contradiction labels, verification decisions). Three reasons:
- **Auditability.** A computed comparison shows its inputs and formula.
- **Reproducibility.** Plans and values are deterministic, so ablations are meaningful.
- **Cost.** One LLM call per question fits a free API tier; Section 9 shows that free-tier rate limits were in fact the binding constraint.

The LLM is optional: an extractive generator answers from the same resolved evidence.

---

## 3. Document processing (Requirement A)

**Parsing and representation.**
- **HTML:** hidden inline-XBRL headers (`display:none`, `ix:header`) are removed. Every table row becomes one line,
  `label | value | value`, so numbers stay attached to their row label, and 10-K `Item N.` headings become sections.
- **PDF:** text is extracted per page, and page numbers are kept for citations.
- **XBRL facts:** each fact is rendered as a self-contained sentence (*"Apple Inc. reported total revenue of $416,161 million
  for fiscal year 2025 (period …), per 10-K filed … (accession …)"*), so that BM25, the embeddings and NLI can all use it.
- **Chunking:** chunks are sentence-aware, never cut mid-sentence, and never cross a section or page boundary.
  The final size is **400 words with 66 words of overlap**, chosen experimentally (Section 9).

**Classification.** Structural rules (form identifiers on the cover page, the JSON fact schema, memo markers) decide
first. A TF-IDF nearest-centroid classifier over short class descriptions is the fallback for unknown uploads.
The classifier never sees the provenance label, which is used only for evaluation.

| | Accuracy (29 docs) |
|---|---|
| Rules + fallback (system) | **1.000** (29/29, all decided by rules) |
| Centroid fallback alone | 0.931 |

A first version misclassified press releases as annual reports, because they mention "Form 10-K" in their body.
Restricting form identifiers to the cover page (first 1,500 characters) fixed it.

**Exact and near-duplicate detection (implemented from scratch).** Exact duplicates are detected with SHA-256 over
whitespace- and case-normalised text. Near duplicates use MinHash over word 5-shingles with 128 hash functions
h(x) = (a·x + b) mod p. The fraction of equal signature positions is an unbiased estimate of the Jaccard similarity J,
because P[min h(A) = min h(B)] = J. LSH with 32 bands × 4 rows makes two documents candidates with probability
1 − (1 − J⁴)³²; at J = 0.8 this is above 0.999.

| Estimated Jaccard | value |
|---|---|
| Most similar pair of *distinct* corpus documents | **0.594** (99th percentile 0.508) |
| Document with 1% / 2% / 5% / 10% of words replaced | 0.894 / 0.816 / 0.628 / 0.409 |
| Re-issued memo vs. original (planted near-duplicate) | **0.891**, detected |

The threshold of 0.8 sits clearly above the most similar distinct pair (0.594), so there were **0 false positives**,
and it catches edits up to about 2% of words (recall 1.0 at 1% replacement, 0.0 at 5%). Lowering it to 0.6 would
catch heavier edits but would come within 0.01 of real distinct document pairs. Exact hashing alone catches none of
the perturbed copies.

**NER, entity linking, relations.** spaCy `en_core_web_sm` provides NER. An alias gazetteer canonicalises surface
forms ("Apple", "AAPL", "Apple Inc." → *Apple Inc.*), which connects evidence across documents in the graph.
Relations (acquired, invested_in, supplier, customer, partner, competitor) are extracted with trigger patterns
between two organisations, or between the filer and an organisation in first-person sentences ("we acquired …").
- **First version:** all 6 planted relations recovered, but on manual inspection only **8 of 40 sampled edges (20%)** were correct, out of 54 extracted.
  spaCy labelled products, programmes and acronyms as organisations ("ESPP", "FSD", "Siri AI", "Standing General
  Order"), and the word "customers" alone triggered relations.
- **Fix:** an argument-type filter (gazetteer, legal suffix, or 2–4 capitalised words without
  product/plan/document words) plus stricter triggers.
- **After the fix:** 11 edges, still 6/6 planted relations recovered, **9/11 (82%)** correct on manual inspection (wrong: *NVIDIA acquired Hugging Face*, which was an investment, and *Activision Blizzard partner OpenAI*).
  This trades recall (single-word unknown companies such as "Lenovo" are now dropped) for precision.

**Metadata and incremental ingestion.**
- Every chunk stores file, section, page, company, document type, fiscal years, entities, structured claims and relations.
- All indexes are append-only: BM25 statistics are sums, FAISS supports `add`, and the graph supports new edges.
  A new version of a 10-K (~180 chunks) was added without rebuilding in **24.1 s**, most of it a cold start (loading the
  embedding and NER models) plus NER on one long filing. A full build of all 29 documents takes 58.9 s. The new version
  was also correctly flagged as a near-duplicate of the original (estimated Jaccard 1.0).
- **Live test in the app:** re-uploading an existing memo PDF was rejected as an exact duplicate; a new TXT analyst note
  stating Apple's FY2026 net income as $150,000 million was added incrementally, and the next question immediately
  reported it as a +13.5% conflict with the SEC value, next to the planted memo conflict (+8.0%).
- An earlier test appended only an HTML comment to an existing file. The parser strips comments, so the system
  correctly rejected the copy as an **exact duplicate**: the deduplication compares content, not bytes.

---

## 4. Adaptive retrieval (Requirement B)

**BM25 (from scratch, `retrieval/bm25.py`).**

  score(D,Q) = Σ_{t∈Q} IDF(t) · tf(t,D)·(k1+1) / ( tf(t,D) + k1·(1 − b + b·|D|/avgdl) ), IDF(t) = ln((N − n_t + 0.5)/(n_t + 0.5) + 1)

- **IDF** comes from the Binary Independence Model: the log-odds of a term occurring in relevant versus non-relevant documents.
- **k1 = 1.5** controls term-frequency saturation; **b = 0.75** controls length normalisation. Both are standard
  defaults and were not tuned.
- **Postings** are sparse dictionaries, so query cost depends on posting-list length, not on N.
- **Tokeniser:** keeps financial numbers intact ("391,035", plus a comma-free twin), because the number is often the
  most discriminative token.
- **Unit tests:** one checks a score against a hand calculation, one checks that incremental indexing equals batch indexing.

**Dense.** The `all-MiniLM-L6-v2` bi-encoder (22.7M parameters, 384 dimensions) produces normalised embeddings,
compared by cosine similarity. A FAISS HNSW index (M = 32, efSearch = 64) stores them, with exact search available.

**Graph.** Score relation edges touching the query entities (weighted by the asked relation type), plus entity mentions,
plus 1-hop neighbours.

**Metadata filters.** Company and fiscal year (±1 year, to keep comparatives) for look-up, temporal and verification
questions. The filter is relaxed automatically when fewer than k chunks survive.

**Router.** The intent classifier (Section 5) selects retriever weights; query features adjust them (numbers or quotes
→ BM25 ×1.5; two or more entities → graph weight ≥ 0.6). Runs are fused with **weighted Reciprocal Rank Fusion**,
Σ w_r / (60 + rank_r). Ranks are used because BM25, cosine and graph scores are on incomparable scales; k = 60
follows Cormack et al. (2009). **Limitation:** the weights are set by reasoning, not learned. Tuning them on the
evaluation set would leak test data, and no separate development set exists.

**Results** (single retrieval pass with the original question, 56 answerable queries, `results/retrieval_by_strategy.csv`):

| Strategy | Hit@1 | Hit@5 | EvRecall@10 | MRR | nDCG@10 | ms |
|---|---|---|---|---|---|---|
| BM25 | 0.446 | 0.714 | 0.595 | 0.544 | 0.730 | 2.0 |
| Dense | **0.661** | 0.911 | 0.672 | **0.767** | 0.871 | 14.6 |
| Graph | 0.268 | 0.375 | 0.464 | 0.309 | 0.506 | 2.0 |
| Fixed hybrid (equal weights) | 0.464 | 0.804 | 0.737 | 0.622 | 0.877 | 8.7 |
| **Adaptive (router)** | 0.518 | **0.946** | **0.766** | 0.676 | **0.968** | 21.4 |

*EvRecall@k:* the fraction of required pieces of evidence found in the top k. It matters for multi-hop questions,
where every piece is needed.

**Interpretation.**
- The adaptive router gives the **best coverage** (Hit@5, EvRecall, nDCG), which is what the later stages need.
- Dense retrieval alone puts the single best chunk first more often (Hit@1 0.661, MRR 0.767). Fusion trades
  first-rank precision for coverage.
- By query type (EvRecall@10): **graph retrieval is useless for look-ups (0.0) but the best ranker for relationship
  questions (MRR 0.84 vs. 0.10 for BM25 and dense)**. BM25 is weakest on look-ups (0.43), because 10-K tables repeat
  the same metric names across years.
- No single method wins everywhere, which justifies routing.

---

## 5. Transformer-based language understanding (Requirement C)

| Task | Model | Training |
|---|---|---|
| **Query-intent classification** (6 classes: lookup, temporal, semantic, relationship, multi_hop, verification) | DistilBERT (`distilbert-base-uncased`, 67M) | **fine-tuned** |
| Natural language inference (claim verification, textual contradictions) | `cross-encoder/nli-deberta-v3-xsmall` | pretrained (SNLI + MNLI) |
| Semantic similarity (dense retrieval) | `all-MiniLM-L6-v2` bi-encoder | pretrained |
| NER (+ rule-based relation and claim extraction) | spaCy `en_core_web_sm` | pretrained |

**Why fine-tune the intent classifier.** It drives the router and the planner, so its errors propagate. Intent
depends on word order and function words ("which … or …", "compared with"), which bag-of-words models capture
poorly. DistilBERT is a distilled BERT, about 40% smaller and 60% faster while keeping about 97% of BERT's GLUE
score (Sanh et al., 2019), so it trains on a laptop CPU.

**Data and protocol.**
- Template-generated queries with **fictional** company names (Contoso, Fabrikam, …), so there is no entity overlap with the evaluation questions.
- **The split is by template:** the last 3 templates of every intent are held out (720 training / 216 test queries), so the test measures generalisation to unseen phrasings.
- **Training:** a plain PyTorch loop (AdamW, lr 5e-5, linear warm-up, 4 epochs, batch 16).
- Development accuracy (same templates as training) reached 1.0 at epoch 2, which shows why template hold-out is necessary.

| Model | Held-out templates: Acc / macro-F1 | Real eval queries (61): Acc / macro-F1 | Cost |
|---|---|---|---|
| Keyword rules | 0.690 / 0.689 | 0.918 / 0.874 | 0.009 ms/query |
| TF-IDF + logistic regression | 0.704 / 0.695 | **0.951** / 0.936 | 0.012 ms/query |
| **DistilBERT (fine-tuned)** | **0.907 / 0.906** | 0.934 / 0.927 | 8.9 ms/query, trained in 97.5 s |

- **DistilBERT generalises much better to unseen phrasings (+20 points).**
- On the 61 real queries, TF-IDF is ahead by **one query** (0.951 vs 0.934), which is within noise at n = 61. The
  evaluation questions are keyword-explicit; the remaining errors are genuinely ambiguous (e.g. *"What company did
  Microsoft acquire in 2023?"*: relationship or look-up?).
- A wrong intent is softened downstream: the planner uses explicit query features, and the router still fuses all three retrievers.

**NLI.** A cross-encoder reads premise and hypothesis jointly, so attention can align the two texts token by token,
unlike a bi-encoder. It is used for claim verification and for textual contradictions between evidence sentences.
**Its weakness on numbers is measured in Section 8.**

---

## 6. Multi-step retrieval (Requirement D)

The rule-based planner decomposes a question into sub-queries plus a combination operation:

| Operation | Example | Steps |
|---|---|---|
| compare / difference / sum | "Which company had higher net income in fiscal 2025, NVIDIA or Tesla?" | one look-up per entity → compare in code |
| growth | "How did Tesla's net income change from fiscal 2024 to fiscal 2025?" | two periods → (b − a)/a |
| margin | "Who had the better net margin, Tesla or Microsoft?" | 4 look-ups (net income and revenue for both) → ratio → compare |
| relation → look-up (dynamic) | "Of the companies that rely on TSMC, which had the highest revenue?" | graph step finds Apple and NVIDIA → **then** a revenue look-up for each |
| consistency | "Do the memo and the SEC filings agree on …?" | primary source + secondary source |

Every sub-query is retrieved separately with the adaptive router. **Its answer value is resolved only from its own
retrieved evidence** (the most authoritative claim matching entity, metric, period and scope), never from a global
lookup, so the multi-step retrieval is genuine. The combination is computed in Python and reported as an *inference*
with its formula and evidence ids. The LLM is a fallback planner only when the rules produce a single sub-question
for a multi-hop intent.

**Evidence that the answer depends on combined evidence (ablation `no_decompose`, single retrieval pass):**

| Query type | Full system | Without decomposition |
|---|---|---|
| Multi-hop (9) | **1.000** | 0.333 |
| Temporal (5) | **1.000** | 0.200 |
| Unanswerable, correct abstention (5) | **1.000** | 0.600 |
| Evidence recall of all retrieved evidence (all queries) | **0.784** | 0.737 |

Without decomposition, one retrieval pass mixes companies and years. Two out-of-scope questions were then wrongly
"answered" with a figure from a neighbouring period or company.

---

## 7. Contradiction and evidence intelligence (Requirement E)

**Claims.** A claim is a tuple (entity, metric, period, scope, value, term).
- **Sources:** structured XBRL facts (exact), and sentences parsed with a metric lexicon that normalises terminology
  ("net sales", "turnover", "top-line" → revenue), money parsing with scale words, the period expression closest to each
  amount, and scope cues ("segment", "LinkedIn revenue", "non-GAAP").
- **Only level statements** ("revenue was $X") become claims. Change statements ("revenue increased $19.2 billion")
  and qualified metrics ("deferred revenue", "cost of revenue") are excluded. The first version did not do this, and it
  produced false contradictions on the Microsoft 10-K.

**Decision procedure.** Each non-authoritative claim is compared with its authoritative XBRL reference, in this order:

1. different **entity** → *entity difference* (e.g. a Tesla figure inside an NVIDIA memo)
2. different **reporting period** → *period difference*
3. different **scope** → *scope difference*
4. values agree within 0.5% (or within rounding, for "$416.2 billion") → *consistent* / *terminology variant*
5. otherwise → **genuine contradiction**

The order mirrors an auditor's reasoning: first establish that two statements are about the same thing, then ask
which one is wrong. Source authority (SEC filing > press release > memo) is used to **present** a conflict, never to
hide it. The final report separates supported facts, inferences, conflicts, explained differences, missing
information (gaps, plus explicit "not quantified" statements relevant to the question) and uncertainty
(low-authority sources, weak evidence, low-confidence intent).

**Evaluation (28 planted memo statements, evidence given; `results/contradiction_component.json`):**

| Method | Fine-grained accuracy | Conflict precision | Conflict recall | Conflict F1 |
|---|---|---|---|---|
| **Ordered procedure (system)** | **1.000** | **1.000** | **1.000** | **1.000** |
| Naive: "values differ → contradiction" | 0.429 | 0.200 | 1.000 | 0.333 |
| NLI only (DeBERTa, reference vs. statement) | 0.250 | 0.273 | 0.750 | 0.400 |

- The naive method flags every period, scope and entity difference as a conflict (precision 0.20).
- NLI cannot tell "different year" from "wrong number".
- **End to end**, all 16 contradiction questions were answered correctly in the full system (1.0); text-only, 0.5 (Section 10).
- **Caveat:** the planted cases are synthetic, so their difficulty is controlled. A perfect score here demonstrates
  the logic, not robustness to natural conflicting sources (Section 12).

---

## 8. Self-evaluating response generation (Requirement F)

**Generation.** `gpt-oss-120b` (via the Groq API, temperature 0) receives numbered evidence [E1..En] as
query-focused excerpts, computed results [C1..], and detected conflicts. It must return JSON claims that cite
evidence and are typed as *fact* or *inference*. Responses are cached on disk for reproducibility.

**Verification is independent of the LLM.** Each claim is checked with:
1. **citation** (citing a computed result [C1] counts as citing the evidence it was computed from)
2. **numeric presence** (scale-aware: "$416,161 million" = "416,161" in a table "in millions")
3. **period binding:** the number must co-occur with the claimed fiscal year, in a sentence or, for tables, in the
   column whose header holds that year
4. **entity presence**
5. **NLI entailment**

**Citation repair:** if a number is missing from the cited passage but present in another passage the LLM was given,
that passage is added and the repair is recorded.

**Decision:**
- Quantitative claims are decided by checks 2–4. NLI may not veto them (see the evaluation below).
- Qualitative claims are decided by NLI.
- Unsupported claims are removed. Uncovered sub-queries trigger **corrective retrieval** (strategy switch, doubled k,
  up to 2 rounds).
- If every LLM claim fails but verified structured results exist, the system **falls back to the extractive answer**.
- If nothing is supported, it **abstains**.

**Independent evaluation (`scripts/eval_verifier.py`).** 96 claim–evidence pairs built from the ground truth, not
from system outputs: 16 supported claims and 80 corrupted ones (16 each: number changed ±3–15%, value of another
fiscal year, value of another company, wrong citation, fabricated event). Positive class = *unsupported*.

| Verifier | Accuracy | Precision | Recall | F1 | True claims kept | Wrong-year caught | Fabrication caught |
|---|---|---|---|---|---|---|---|
| **Ours (all checks)** | 0.917 | **1.000** | 0.900 | 0.947 | **16/16** | 8/16 | 16/16 |
| NLI only | 0.833 | 0.833 | 1.000 | 0.909 | **0/16** | 16/16 | 16/16 |
| Numeric only | 0.667 | 1.000 | 0.600 | 0.750 | 16/16 | 0/16 | 0/16 |
| LLM judge (`qwen2.5:3b`, local) | **0.969** | 0.964 | 1.000 | **0.982** | 13/16 | 16/16 | 16/16 |

**Findings.**
1. **NLI alone rejects every true claim.** XBRL passages list several years, and the MNLI-trained model reads the
   neighbouring year's number as a contradiction. This is why NLI cannot veto quantitative claims.
2. **Each signal alone fails differently:** numeric checks miss fabrications, NLI rejects truths. Only the combination
   is usable.
3. **Unexpected result: a small LLM judge scores higher overall.** It catches all wrong-year claims but **rejects
   3 of 16 true claims (19%)**, which in an investigation means losing correct answers. It also costs one model call
   per claim (seconds, versus milliseconds for our checks). It is a *different* model from the generator, so it does not
   share the generator's blind spots; the brief's warning concerns *self*-assessment. The test is also easy for an LLM
   (one short claim, one passage). The natural improvement is a hybrid: use the LLM judge only for claims that pass the
   numeric checks but carry a year (future work).
4. **Remaining weakness:** half of the wrong-year claims pass, when the table header that names the year sits in the
   previous chunk.

**The verifier's own failure, found and fixed (`results_history/run2_before_verifier_fix/`).** The first verifier let
NLI veto numeric claims, ignored citations of computed results, and required every number to be in the single cited
passage. In the final configuration with the LLM, it rejected correct answers:

| | Before fix | After fix |
|---|---|---|
| Full system with `gpt-oss-120b`: accuracy | 0.869 | **1.000** |
| …false abstention on answerable questions | 14.3% | **0.0%** |
| Full system, extractive | 0.951 | **1.000** |
| Verifier evaluation accuracy | 0.833 (wrong year: 0/16) | **0.917** (8/16) |

**In the final LLM run**, the generator produced 137 claims, of which **15 (11%) were rejected** as unsupported, and the
remaining answer was still correct for all 61 questions. No extractive fallback was needed. Abstention is
correct for 5/5 unanswerable questions (company not in the corpus, future period, non-existent segment, period
outside the data, and an impact the memo explicitly says is not quantified).

---

## 9. Resource-constrained optimisation (Requirement G)

**Protocol.** One factor was varied at a time, starting from the initial configuration (250-word chunks, MiniLM, k = 8,
extractive generator). The final configuration combines the winners and was then evaluated as a whole (Section 10).

**Chunk size** (`results/exp_chunk_size.csv`):

| Words | Chunks | Build (s) | EvRecall@10 BM25 / dense / adaptive | Answer accuracy |
|---|---|---|---|---|
| 150 | 3,792 | 99.6 | 0.630 / 0.632 / 0.712 | 0.902 |
| 250 | 2,340 | 69.0 | 0.552 / 0.646 / 0.745 | 0.902 |
| **400** | 1,533 | 58.9 | 0.595 / 0.672 / 0.768 | **0.934** |
| 600 | 1,082 | 53.8 | 0.607 / 0.671 / 0.792 | 0.934 |

Larger chunks score higher partly because 10 chunks of 600 words contain **4× more text** than 10 chunks of 150 words.
The comparison is not at an equal text budget. 400 ties with 600 on accuracy at about 30% less context per chunk, so
**400 was chosen**. Note that MiniLM truncates input at 256 word pieces, so the dense retriever embeds only the first
~190 words of a 400-word chunk; BM25 indexes the whole chunk.

**Embedding model** (flat index; `results/exp_embedding.csv`):

| Model | Params | Dim | Encode s / 1k chunks | Dense EvRecall@10 | Dense MRR | Adaptive MRR |
|---|---|---|---|---|---|---|
| LSA (TF-IDF + SVD) | – | 256 | 0.9 | 0.535 | 0.523 | 0.633 |
| **all-MiniLM-L6-v2** | 22.7M | 384 | 12.5 | 0.643 | 0.716 | 0.695 |
| bge-small-en-v1.5 | 33.4M | 384 | 52.5 | 0.646 | **0.803** | 0.740 |
| all-mpnet-base-v2 | 109.5M | 768 | 176.6 | 0.572 | 0.634 | **0.805** |

- **MiniLM was kept for efficiency.** bge-small gives +0.09 dense MRR at 4.2× the encoding cost, and is the
  recommended upgrade if the index is built offline.
- **Unexpected result:** the 5× larger mpnet is *worse* at dense retrieval. It is trained for general sentence
  similarity, while bge is trained for retrieval. Model size does not substitute for training objective.

**Retrieval depth** (`results/exp_retrieval_depth.csv`): answer accuracy rises from k = 1 (0.50) to k = 5 (0.90) and is
flat afterwards, while evidence recall keeps rising (0.68 at k = 5, 0.72 at k = 8, 0.80 at k = 20) and latency grows.
**The evaluated configuration uses k = 8.** It gives the same answer accuracy as k = 5 with higher evidence recall,
which the verifier and the contradiction analysis profit from, at about +0.1 s median latency (0.39 → 0.50 s).
k = 5 would be the latency-optimal choice. A planned switch to k = 5 was not applied, because the key was placed in
the wrong section of `config.yaml`; this was found in the final repository review (AI usage, #20), and all reported
results use k = 8.

**Exact vs. approximate index** (`results/exp_index_flat_vs_hnsw.csv`):

| Index | Vectors | Recall@10 vs exact | Query ms | Build s |
|---|---|---|---|---|
| Flat (exact) | 2,331 | 1.000 | 0.109 | 0.002 |
| HNSW ef = 8 / 16 / 64 | 2,331 | 0.951 / 0.989 / **1.000** | 0.024 / 0.029 / 0.059 | ~0.2–0.7 |
| Flat | 20,000 (synthetic scale-up) | 1.000 | 1.407 | 0.013 |
| HNSW ef = 64 | 20,000 (synthetic scale-up) | 1.000 | 0.172 | 0.55 |

At ef = 64, HNSW returns exactly the exact neighbours and is faster, even at this size; at 20k vectors it is 8× faster.
At this corpus size, both take well under a millisecond, so the choice barely matters; HNSW is kept because it scales.
Lower ef loses recall (0.95 at ef = 8).

**Generator and model size** (20 questions; `results/exp_llm_size.csv`; latency = the original call, stored in the cache):

| Generator | Accuracy | Median LLM call | Valid JSON | Where it runs |
|---|---|---|---|---|
| Extractive (no LLM) | 1.00 | – (whole pipeline 0.19 s) | – | local |
| **gpt-oss-120b** | 1.00 | 20.9 s | 100% | Groq cloud, free tier |
| qwen2.5:3b (4-bit, Ollama) | 0.75 | 2.5 s | 90% | author's laptop |

**Unexpected result: the 3B local model answers 8× faster than the 120B cloud model.** The free tier throttles
requests, and gpt-oss is a reasoning model that generates hidden reasoning tokens. Locally there is no queue.
The 3B model is private and free, but answers 1 in 4 questions wrongly and sometimes ignores the JSON format.
The final system uses gpt-oss-120b for fluent answers, keeps the extractive generator as the guaranteed fallback,
and supports local models for confidential data.

**Context length** (3B local model, 15 questions; `results/exp_context_length.csv`): 2/4/8/12 chunks gave accuracy
0.53/0.60/0.53/0.60 at 1.3k–3.2k prompt tokens, so there is no trend at this sample size. For a 3B model, extra context
did not help, while the 90th-percentile latency grew to minutes. Running this experiment with the 120B model was not
possible within the free daily token quota (200k tokens/model/day; one full evaluation uses ~180k).

**Latency (final configuration):** the median end-to-end time of the extractive pipeline is 0.50 s per question
(90th percentile about 2 s, for multi-hop plans with up to 4 sub-queries and verification). With the LLM, the median
call adds ~21 s on the free tier. Per-stage timings (plan, retrieval, contradiction analysis, generation, verification)
are logged in every answer's `timings` field and shown in the app.

**Final configuration (`config.yaml`, as evaluated)**: chunk size 400 / overlap 66 · MiniLM-L6 · HNSW (M 32, ef 64) · top-k 8 ·
RRF k 60 · gpt-oss-120b, temperature 0 · NLI deberta-v3-xsmall · MinHash 128/32 bands, threshold 0.8.

---

## 10. Evaluation

**Evaluation set** (`eval/queries.json`, built by `scripts/build_eval.py`, separate from all training and tuning data):

| Type | n |
|---|---|
| Look-up (exact terminology, temporal anchor) | 16 |
| Temporal (4 multi-step changes, 1 event date) | 5 |
| Multi-hop (compare, difference, sum, net margin, relation→look-up) | 9 |
| Relationship | 5 |
| Contradiction / evidence intelligence | 16 |
| Semantic (descriptive) | 5 |
| Unanswerable (abstention) | 5 |
| **Total** | **61** |

**Reference answers** are computed directly from the XBRL JSON and the memo ground-truth file, independently of
the system. All 16 numeric look-up references were found verbatim in the 10-K text (automatic cross-check).
**10 references, covering every question type (look-ups for all four companies, EPS, growth, comparison, net margin,
two contradictions), were checked by hand against the original SEC filings: 10/10 confirmed** (`eval/manual_verification.csv`,
with the table and row for each value). The manual check found that NVIDIA's own 10-K states net income as 55.6% of
revenue, matching the system's computed margin independently.
Relevant evidence is defined per query as (file prefix, required strings), and a retrieved chunk is relevant if it matches.

**Metrics:**
- **retrieval:** Hit@k, evidence recall@k, MRR, nDCG@10
- **answers:** numeric match (0.5% tolerance, scale-aware), winner entity for comparisons, entity-list recall,
  contradiction label, keyword coverage (semantic), correct abstention
- **also:** citation precision, false-abstention rate, latency

**End-to-end results and ablation** (`results/summary.md`; extractive generator unless stated):

| Configuration | Accuracy | False abstention | Correct abstention | Citation precision | Evidence recall |
|---|---|---|---|---|---|
| **Full + gpt-oss-120b** | **1.000** | 0.000 | 1.0 | **0.724** | **0.790** |
| Full (extractive) | 1.000 | 0.000 | 1.0 | 0.584 | 0.784 |
| − adaptive router (fixed hybrid) | 0.951 | 0.000 | 1.0 | 0.522 | 0.735 |
| − decomposition | 0.803 | 0.000 | **0.6** | 0.563 | 0.737 |
| − verification | 1.000 | 0.000 | 1.0 | 0.578 | 0.784 |
| BM25 only | 0.951 | 0.000 | 1.0 | 0.572 | 0.674 |
| Dense only | 0.943 | 0.000 | 1.0 | 0.571 | 0.669 |
| **Text only (XBRL hidden)** | **0.557** | 0.143 | 1.0 | 0.363 | 0.660 |

Accuracy by type (selected): without the router, relationship accuracy is 0.8, semantic 0.8 and look-up 0.94. BM25
only scores 0.6 on relationship; dense only scores 0.7 on relationship and 0.89 on multi-hop. Text only: look-ups 0.31,
multi-hop 0.44, temporal 0.4, contradiction 0.5.

**How to read the perfect scores.** High scores alone do not demonstrate reliability:
1. **Structured data makes look-ups easy.** The realistic measure of language understanding is the *text-only*
   configuration: **0.557**, and only 0.31 on look-ups. Extracting numbers from 10-K prose and tables is the
   system's main weakness.
2. **61 questions cannot resolve small differences.** One question is 1.6 points.
3. **The same author** (AI-assisted) wrote the evaluation questions, the templates and the system, and the
   contradiction cases are synthetic.
4. **"− verification" also scores 1.0** on extractive answers, because extractive answers contain only resolved facts.
   The verifier's value shows in the LLM setting (15 of 137 claims rejected, Section 8) and in its independent
   evaluation, not in this column.
5. **The ablations are the meaningful result.** Decomposition, routing and structured claims each produce measurable
   drops when removed.

---

## 11. Failure analysis

| # | Failure (where observed) | Root cause | Status |
|---|---|---|---|
| 1 | Correct LLM answers rejected; 14% false abstention (run 2) | NLI vetoed numeric claims on multi-year passages; [C1] citations ignored; numbers from a second source cited only once | **Fixed** (Section 8) |
| 2 | False contradictions on the Microsoft 10-K ("Revenue increased $19.2 billion") | change amounts parsed as revenue levels | **Fixed** (level-statement filter) |
| 3 | 3 correct look-ups rejected (extractive, run 2) | same NLI veto as #1 | **Fixed** |
| 4 | Text only: 11/16 look-ups wrong or abstained | 10-K tables have no period in the row; MD&A states changes, not levels; chunks cut tables from their headers | **Open**: needs table-structure parsing |
| 5 | Relations like "ESPP customer NVIDIA" (≈20% precision) | spaCy ORG on products and acronyms; broad trigger words | **Improved** (argument-type filter), recall cost |
| 6 | "NVIDIA acquired Hugging Face" (it was an investment) | trigger "acquisition of" matched an investment context | Open: relation typing needs a classifier |
| 7 | Wrong-year claims pass the verifier (8/16) | table header in the previous chunk, so the column year is unknown | Open: carry table headers into every chunk |
| 8 | NVIDIA press releases not downloaded initially | exhibit file naming differs per filer | **Fixed** (download script) |
| 9 | LLM context experiment only on the 3B model | free-tier daily token quota (HTTP 429, "tokens per day") | Constraint documented; a quota error now aborts the experiment instead of silently degrading |
| 10 | Intent errors, e.g. "What company did Microsoft acquire in 2023?" → multi_hop | genuinely ambiguous between relationship and look-up | Softened by feature-based planning |
| 11 | False textual contradictions between *different* companies' revenue sentences (NLI p = 0.99), found in an app test with the false-premise question "Why does Tesla have more revenue than NVIDIA?" (the answer itself correctly rejected the premise) | textual NLI check lacked the entity rule used for numeric claims | **Fixed**: structured facts excluded, different entities never compared (scored metrics unaffected) |
| 12 | Remaining false textual contradiction between "$97,690 million" and "$97.69 billion" (same value) | NLI mis-reads number formats | **Fixed**: quantitative sentences are only compared by the claim analysis |
| 13 | App crashed on a `.txt` file renamed `.docx` | no error handling around parsing | **Fixed**: reported as an error, not added |

**Example of a corrected failure (#2).** Question: *"How much revenue did Microsoft report for fiscal year 2026?"*
In the first version, the sentence "Revenue increased $19.2 billion or 16%" yielded the claim
(Microsoft, revenue, FY2026, $19.2B). Compared with the XBRL value, this produced a "genuine contradiction" of −94%.
The fix accepts amounts only after level verbs ("was", "of", "totaled", "compared to" for comparatives) and rejects
change verbs and qualified metrics.

---

## 12. Limitations
- **Synthetic contradictions.** Their difficulty is controlled; natural conflicts (news vs. filings) would be harder.
- **Small corpus.** Four US technology companies, two fiscal years, and US-GAAP only. Fiscal years are compared as
  reported and not calendarised (Apple's FY2025 ends in September 2025; NVIDIA's ends in January 2025).
- **Free-text numeric extraction is weak** (text-only accuracy 0.557). Table understanding is limited to header-column
  alignment within a chunk.
- **Rule-based components** (planner, claim and relation extraction) are precise but brittle for unseen phrasings.
- **Hand-set router weights** (not learned) and untuned BM25 parameters.
- **Evaluation scale.** 61 questions, written by the same (AI-assisted) author as the system.
- **LLM non-determinism** is reduced by temperature 0 and response caching. Free-tier quotas limited the LLM experiments.

## 13. Conclusions and recommendations
The system meets all seven requirements with measured evidence:
- **Adaptive routing** gives the best retrieval coverage (Hit@5 0.946, nDCG@10 0.968).
- **Decomposition** is essential for multi-hop and temporal questions (0.33 and 0.20 without it).
- **The ordered contradiction procedure** separates genuine conflicts from period, scope, entity and terminology
  differences, where naive and NLI-based methods fail (F1 1.0 vs 0.33 and 0.40).
- **The verifier combines independent checks** and never rejected a true claim.

The most valuable lesson was negative: **an NLI model used as the main verifier silently rejected correct answers.**
The problem was only visible because verification was evaluated independently.

**Recommendations:**
1. Parse filing tables structurally (rows × period columns) to close the text-only gap.
2. Add the LLM judge as a second signal for claims that carry a year.
3. Learn the router weights on a separate development set.
4. Use bge-small embeddings when indexing offline.
5. Use a local model when the data is confidential.

## References
Robertson & Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*. · Broder (1997), *On the
resemblance and containment of documents*. · Leskovec, Rajaraman & Ullman, *Mining of Massive Datasets*, ch. 3. ·
Cormack, Clarke & Büttcher (2009), *Reciprocal Rank Fusion*, SIGIR. · Malkov & Yashunin (2018), *HNSW*, IEEE TPAMI. ·
Sanh et al. (2019), *DistilBERT*. · He et al. (2021), *DeBERTaV3*. · Reimers & Gurevych (2019), *Sentence-BERT*. ·
Wang et al. (2020), *MiniLM*. · Xiao et al. (2023), *C-Pack / BGE*. · SEC EDGAR APIs (data.sec.gov). · Model cards on
huggingface.co for every model used.
