# Technical Report: Intelligent Multi-Document Investigation System (Financial Intelligence)

*Author: [name], [matriculation no.]. Course: NLP, WS 2026.*
*Status: method sections drafted; every `[RESULT]` placeholder is filled from `results/` after running the pipeline.*

## 1. Problem and scope
An investigator asks questions across heterogeneous financial documents and needs answers that are
**traceable** (every fact cites a source), that separate supported facts from inferences, conflicts and
gaps, and that **abstain** when the evidence is insufficient. Domain: financial intelligence on SEC
filings of Apple, Microsoft, NVIDIA and Tesla. The data is described in `docs/DATASET.md`.

## 2. Architecture overview
(see diagram in README) Ingestion → three indexes (BM25, dense, entity graph) → intent-adaptive
router → planner (decomposition) → claim resolution → combination → contradiction analysis →
grounded generation → claim verification with corrective retrieval → structured report.

**Design principle:** use the LLM only where language generation is needed. Everything an examiner
must be able to trust is deterministic and inspectable: numbers, comparisons, contradiction labels
and verification decisions. This keeps the system auditable, cheap, and runnable offline.

## 3. Document processing (A)
- **Formats:** HTML/iXBRL, PDF, JSON (structured XBRL and generic), DOCX, TXT/MD, CSV.
- **Text representation:** sentence-aware chunks (250 words, 40 overlap). Table rows are kept as
  atomic `label | value | value` lines because financial facts live in tables. XBRL facts are
  rendered as self-contained sentences so lexical, dense and NLI components can all consume them.
  [RESULT: chunk-size experiment]
- **Classification:** structural rules (form identifiers), with a TF-IDF nearest-centroid fallback
  for unknown uploads. Rationale: SEC documents carry explicit form markers, so rules are exact and
  explainable; the fallback needs no training data. [RESULT: accuracy, rules vs centroid-only, from ingestion_eval.json]
- **Duplicates:** SHA-256 on normalised text (exact), plus MinHash (128 permutations) with LSH
  (32 bands × 4 rows). Derivation: P(candidate) = 1 − (1 − J^r)^b. [RESULT: recall per perturbation
  level, Jaccard of the most similar distinct pair → threshold justification]
- **NER / linking / relations:** spaCy NER plus an alias gazetteer for canonicalisation;
  trigger-pattern relation extraction (acquired, supplier, customer, partner, competitor, invested_in).
  [RESULT: planted relation recall, manual precision on 40 edges]
- **Metadata & incremental ingestion:** every chunk stores file, section, page, company, document
  type, years, entities, claims and relations. BM25 statistics, FAISS indexes and the graph are all
  append-only. [RESULT: time to add one document vs full build]

## 4. Adaptive retrieval (B)
- **BM25 (from scratch)**: formula, IDF derivation from the Binary Independence Model, tf
  saturation (k1), length normalisation (b); incremental statistics. Unit-tested against a
  hand-computed score.
- **Dense:** MiniLM bi-encoder, cosine similarity, FAISS HNSW (or flat).
- **Graph:** entity-relation graph scoring (relation edges touching the query entities, mentions,
  1-hop neighbours).
- **Metadata filters:** company and fiscal year (temporal queries), relaxed automatically when
  too strict.
- **Router:** a fine-tuned intent classifier selects the weights of the three retrievers. Query
  features adjust them: numbers or quotes → BM25 ×1.5; ≥2 entities → graph weight ≥0.6. Fusion
  uses weighted Reciprocal Rank Fusion, Σ w_r/(60 + rank).
- [RESULT: retrieval table per strategy and per query type; discuss where each strategy wins]

## 5. Transformer-based language understanding (C)
| Task | Model | Trained? |
|---|---|---|
| Intent classification (6 classes) | DistilBERT, fine-tuned | **yes**: template data with fictional companies, held-out templates |
| NLI / contradiction | DeBERTa-v3-xsmall cross-encoder | pretrained (MNLI/SNLI) |
| Semantic similarity | MiniLM bi-encoder | pretrained |
| NER / relations | spaCy + patterns | pretrained / rules |
Architecture justification and baselines (rules, TF-IDF+LR). [RESULT: held-out-template accuracy and
macro-F1, accuracy on real eval queries, training time, ms/query, confusion matrix]

## 6. Multi-step retrieval (D)
Planner operations: compare, difference, growth, sum, margin, relation→lookup (dynamic second hop),
consistency. Each sub-query is retrieved separately, the answer value is resolved *only from that
sub-query's evidence*, and the combination is computed in code (formula shown in the answer).
**Evidence that the answer depends on combined evidence:** [RESULT: no_decompose ablation on multi-hop
and temporal questions; pipeline evidence recall vs single pass; example trace]

## 7. Contradiction and evidence intelligence (E)
Claim = (entity, metric, period, scope, value, term). Ordered decision procedure: entity → period →
scope → value agreement (tolerance / rounding) → genuine contradiction. Source authority (filing >
press release > memo) is used for presentation only. Output sections: supported facts, inferences,
conflicts, explained differences, missing information, uncertainty.
[RESULT: contradiction_component.json, system vs naive numeric comparison vs NLI-only; end-to-end
accuracy on the 16 contradiction queries]

## 8. Self-evaluating generation (F)
Claim-level checks: citation, numeric presence (scale-aware), **period binding**, entity, NLI
entailment. Coverage of sub-queries → corrective retrieval (strategy switch, doubled k) → answer only
supported claims or abstain. Evaluated **independently** on a perturbation set built from the ground
truth. [RESULT: verifier_eval.json: full vs NLI-only vs numeric-only vs LLM self-check, per error type;
abstention recall / false-abstention rate from run_eval]

## 9. Resource-constrained optimisation (G)
[RESULT tables + plots: chunk size, embedding model, retrieval depth, flat vs HNSW (+ scale-up),
context length, LLM 20B vs 120B vs extractive, latency breakdown] → **final configuration** table with
the measured justification for each value.

## 10. Evaluation
- 61 queries: 16 look-ups, 5 temporal, 9 multi-hop, 5 relationship, 16 contradiction, 5 semantic,
  5 unanswerable. References are computed from XBRL and memo ground truth (independent of the system),
  numeric references are cross-checked against filing text, and [N] were checked by hand.
  Evaluation queries share no templates or entities with the intent training data.
- Metrics: Hit@k, evidence recall@k, MRR, nDCG@10; answer accuracy per type; citation precision;
  abstention recall / false-abstention; latency.
- [RESULT: main table, baselines, ablation table]

## 11. Failure analysis
[From results/answers_*.jsonl: categorise every wrong answer (retrieval miss / resolution / intent
error / generation / verification), with 3–5 concrete examples and root causes. Explain unexpected
results, e.g. where a "worse" configuration wins.]

## 12. Limitations
Synthetic contradiction cases; 4 companies; the table-row period limitation in claim extraction;
NLI weakness on numbers; regex relation extraction (precision over recall); fiscal years not
calendarised; LLM non-determinism mitigated by temperature 0 and caching.

## 13. Conclusions and recommendations
[Final configuration and what to do next: segment-level XBRL facts, a learned reranker, NLI fine-tuned
on financial claims, a calibrated abstention threshold.]

## References
See `docs/AI_USAGE.md` → External resources.
