# Intelligent Multi-Document Investigation System (Financial Intelligence)

An NLP application that investigates heterogeneous financial documents (SEC 10-K annual reports,
earnings press releases, XBRL financial data, and investigation memos). It connects evidence across
sources, answers multi-step questions with source references, detects contradictions, and tells
them apart from differences in period, entity, scope or terminology. Before answering, it checks
its own claims against the evidence.

> Domain: **financial intelligence**. Data: public SEC EDGAR filings (Apple, Microsoft, NVIDIA, Tesla)
> plus clearly labelled **synthetic** investigation memos with planted test cases.

## Architecture

```mermaid
flowchart LR
  subgraph Ingestion [A. Document processing - incremental]
    P[Parsers: HTML / PDF / JSON / DOCX / TXT / CSV] --> D[Exact + MinHash-LSH near-dup]
    D --> C[Classifier: rules + TF-IDF centroid]
    C --> K[Sentence-aware chunking]
    K --> N[NER spaCy + entity linking + relation & claim extraction]
  end
  N --> I1[(BM25 inverted index - from scratch)]
  N --> I2[(Dense index: MiniLM + FAISS HNSW)]
  N --> I3[(Entity graph)]
  Q[Question] --> IC[Intent classifier: fine-tuned DistilBERT]
  IC --> PL[Planner: decomposition]
  PL --> R[Adaptive router: weighted RRF + metadata filters]
  I1 & I2 & I3 --> R
  R --> RS[Resolve structured claims per sub-query]
  RS --> CB[Combine: compare / growth / margin / sum]
  RS --> CA[Contradiction analysis: entity/period/scope/terminology]
  CB & CA --> G[Grounded generation: LLM with citations or extractive]
  G --> V[Verifier: citation + numeric + period + entity + NLI]
  V -- gaps / unsupported --> R
  V --> OUT[Report: facts / inferences / conflicts / explained differences / missing / uncertainty]
```

| Requirement | Where |
|---|---|
| A. ≥3 formats, classification, dedup, NER + relations, metadata, incremental | `src/invest/ingestion/*`, `src/invest/store.py` |
| B. lexical + semantic + graph retrieval, adaptive routing, BM25 from scratch | `src/invest/retrieval/*` |
| C. intent classification (fine-tuned), NLI/contradiction, semantic similarity, NER, relations | `src/invest/nlu/*`, `scripts/train_intent.py` |
| D. decomposition, multi-retrieval, combination | `src/invest/reasoning/decompose.py`, `src/invest/pipeline.py` |
| E. contradiction typing and the separated report | `src/invest/reasoning/contradictions.py`, `claims.py` |
| F. claim verification, corrective retrieval, abstention, independent evaluation | `src/invest/verification/verifier.py`, `scripts/eval_verifier.py` |
| G. chunk size, embedding model, depth, flat vs HNSW, context length, LLM size, latency | `scripts/run_experiments.py` |
| Evaluation (≥50 queries, baselines, ablation, failure analysis) | `scripts/build_eval.py`, `scripts/run_eval.py`, `eval/`, `results/` |

## Installation

Requires Python 3.11 (3.10–3.12 work). CPU only; about 3 GB disk for models and packages.

```bash
git clone <this repo> && cd nlp-investigation-system
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.example .env      # then put your GROQ_API_KEY (free at console.groq.com) and SEC user agent in it
```

The LLM is optional. Without `GROQ_API_KEY`, the system runs fully locally and writes extractive
answers. Retrieval, reasoning, contradiction analysis and verification never need the API.

## Run everything (reproducible order)

```bash
# 1. data (≈2 min). The SEC requires a User-Agent with a contact e-mail.
python scripts/download_sec.py --user-agent "Firstname Lastname you@uni.de"
python scripts/make_memos.py                 # synthetic memos + data/memos_ground_truth.json

# 2. evaluation set (built from XBRL + memo ground truth, cross-checked against filing text)
python scripts/build_eval.py                 # -> eval/queries.json, eval/manual_verification.csv

# 3. index + intent model
python scripts/build_index.py                # -> data/index/
python scripts/train_intent.py               # -> models/intent-distilbert, results/intent_results_*.json

# 4. evaluation
set -a; source .env; set +a                  # load the API key (Windows: set GROQ_API_KEY=...)
python scripts/run_eval.py --llm             # retrieval, answers, ablations -> results/summary.md
python scripts/eval_verifier.py --llm        # independent verifier evaluation
python scripts/eval_ingestion.py             # classification, dedup, relations, incremental cost
python scripts/run_experiments.py all        # section G experiments (+ plots)
python -m pytest tests -q                    # unit tests (BM25 formula, MinHash, claims, contradiction logic)

# 5. application
streamlit run app/streamlit_app.py
```

## Using the application
- **Ask**: type any question. The answer comes with separate panels for supported facts, inferences,
  conflicts, explained differences, missing information and uncertainty. Every fact cites its source
  file, section or page. Expanders show claim verification, the evidence chunks and the reasoning trace.
- **Compare retrieval strategies**: BM25, dense, graph, fixed hybrid and adaptive results side by side,
  including the BM25 per-term contributions and the router's weights and filters.
- **Upload documents**: add HTML/PDF/JSON/DOCX/TXT/CSV files incrementally. The app shows the
  classification, near-duplicate warnings and extracted entities.
- **Corpus**: document metadata and entity-graph relations.

## Configuration
All settings live in `config.yaml`. The chosen values are justified by the experiments in `results/`
(see `docs/technical_report.md`). Models used:

| Component | Model | Why |
|---|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (22M) | best quality/latency on CPU in our comparison |
| Intent classifier | `distilbert-base-uncased`, fine-tuned | see report; baselines: rules, TF-IDF+LR |
| NLI | `cross-encoder/nli-deberta-v3-xsmall` | cross-encoder, small, MNLI-trained |
| NER | spaCy `en_core_web_sm` | fast CPU NER at ingestion time |
| LLM (optional) | Groq `openai/gpt-oss-20b` (vs `gpt-oss-120b`) | answer writing only; size compared in experiment G |

## Repository layout
```
src/invest/      ingestion/ retrieval/ nlu/ reasoning/ generation/ verification/ pipeline.py store.py evaluation.py
scripts/         download_sec, make_memos, build_index, train_intent, build_eval, run_eval, eval_verifier, eval_ingestion, run_experiments
app/             streamlit_app.py
data/corpus/     html/ json/ pdf/  (+ .meta.json provenance sidecars)      docs/DATASET.md describes the data
eval/            queries.json (61 queries), manual_verification.csv
results/         all metrics, CSVs, plots, per-query outputs
docs/            technical_report.md, AI_USAGE.md, DATASET.md
tests/           unit tests + fictional fixture corpus generator
```
