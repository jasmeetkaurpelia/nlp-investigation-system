# AI usage declaration

> Fill in the bracketed parts truthfully. The examiner can see the commit history. This file should
> describe exactly what happened, and the declared verification steps should match what you really did.

## Tools used
| Tool | Purpose |
|---|---|
| Claude (Anthropic), chat-based assistant | tutoring, architecture discussion, generation of most of the initial source code, scripts and documentation drafts |
| [others, e.g. GitHub Copilot, ChatGPT, or "none"] | [...] |
| Groq API: `openai/gpt-oss-20b`, `openai/gpt-oss-120b` | **runtime component** of the system (answer writing, optional query decomposition), not a development aid |

## Significant prompts (chronological)
| # | Date | Prompt (summary or verbatim) | What was generated |
|---|---|---|---|
| 1 | 2026-12-13 | Shared the examination brief and asked for tutoring and a plan; chose financial domain, Groq API, laptop + Colab | plan, repository structure, technology choices with arguments |
| 2 | 2026-12-13 | "lets go fintech ..." (deadline, hardware, API constraints) | data download script, memo generator, full `src/invest` package, evaluation and experiment scripts, Streamlit app, README/report drafts |
| 3 | [..] | [your follow-up prompts, e.g. error messages you pasted, changes you asked for] | [..] |

## AI-generated components
Most of the initial code in `src/invest/`, `scripts/`, `app/` and `tests/` was generated with AI
assistance and then run, tested and modified by me. Component by component:
- [ ] Ingestion (parsers, chunker, classifier, MinHash dedup, NER/relations)
- [ ] Retrieval (BM25, dense/FAISS, graph, router/RRF)
- [ ] NLU (intent fine-tuning loop, NLI wrapper)
- [ ] Reasoning (claims, decomposition, contradiction typing)
- [ ] Verification
- [ ] Evaluation + experiment scripts, app
- [ ] Documentation drafts (README, DATASET, report structure)

## Verification steps I performed
- Ran the complete pipeline end to end on my machine. All reported numbers come from these runs
  (`results/`), none were written by hand or by AI.
- Unit tests (`tests/test_core.py`) check the BM25 implementation against a hand-calculated value,
  incremental vs batch indexing, MinHash near-duplicate detection, period extraction, contradiction
  typing and number matching.
- Spot-checked [N] reference answers in `eval/manual_verification.csv` against the original SEC
  filings (page/section noted in the file).
- [Read and can explain: BM25 derivation, MinHash/LSH probability, RRF, DistilBERT fine-tuning loop,
  cross-encoder NLI, verifier decision logic.]
- [Checked AI-written claims in the report against the code and the results; removed/changed: ...]

## Corrections and modifications made to AI output
| What | Problem found | How fixed |
|---|---|---|
| [e.g. XBRL fiscal-year handling] | [...] | [...] |
| [e.g. errors when running on my machine] | [...] | [...] |

## External resources cited
SEC EDGAR APIs; Robertson & Zaragoza (2009) BM25; Broder (1997) MinHash; Leskovec, Rajaraman &
Ullman, *Mining of Massive Datasets*, ch. 3 (LSH); Cormack et al. (2009) RRF; Malkov & Yashunin (2018)
HNSW; Sanh et al. (2019) DistilBERT; He et al. (2021) DeBERTa-v3; Reimers & Gurevych (2019)
Sentence-BERT; Hugging Face model cards for every model used.
