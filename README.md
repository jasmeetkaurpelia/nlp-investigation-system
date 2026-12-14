# Intelligent Multi-Document Investigation System (Financial Intelligence)

An NLP system for investigating heterogeneous financial documents: SEC 10-K annual reports, earnings press
releases, XBRL financial data and investigation memos. It answers multi-step questions with source references,
separates **supported facts, inferences, conflicts, explained differences, missing information and uncertainty**,
tells genuine contradictions apart from differences in period, entity, scope or terminology, and verifies its own
claims before answering, abstaining when the evidence is insufficient.

> Corpus: public SEC EDGAR filings of Apple, Microsoft, NVIDIA and Tesla (29 documents), plus clearly labelled
> **synthetic** investigation memos with planted test cases. See `docs/DATASET.md`.
> Technical report: **`docs/technical_report.md`** · AI usage: **`docs/AI_USAGE.md`**

## Key results (61 evaluation questions, `results/summary.md`)

| | Result |
|---|---|
| Retrieval: adaptive router vs best single method | Hit@5 **0.946** vs 0.911 (dense); nDCG@10 **0.968** vs 0.871 |
| End-to-end accuracy, full system (gpt-oss-120b / extractive) | **1.000 / 1.000**; correct abstention 5/5 |
| Text only (structured XBRL data hidden), the honest difficulty | **0.557** |
| Without decomposition: multi-hop / temporal | 0.333 / 0.200 (vs 1.0) |
| Contradiction typing F1 (system / naive / NLI-only) | **1.00** / 0.33 / 0.40 |
| Claim verifier F1 for unsupported claims (system / NLI-only / numeric-only) | **0.947** / 0.909 / 0.750; never rejects a true claim |
| Intent classifier, unseen phrasings (DistilBERT / TF-IDF / rules) | **0.907** / 0.704 / 0.690 |

The report explains why perfect scores need careful interpretation: structured data, a small evaluation set, and
synthetic contradictions.

## Architecture

```mermaid
flowchart LR
  subgraph Ingestion [A. Document processing - incremental]
    P[Parsers: HTML / PDF / JSON / DOCX / TXT / CSV] --> D[SHA-256 + MinHash-LSH dedup]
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
  RS --> CB[Combine in code: compare / growth / margin / sum]
  RS --> CA[Contradiction analysis: entity → period → scope → value]
  CB & CA --> G[Generation: gpt-oss-120b with citations, or extractive]
  G --> V[Verifier: citation + numbers + period binding + entity + NLI]
  V -- gaps / unsupported --> R
  V --> OUT[Report: facts / inferences / conflicts / explained differences / missing / uncertainty]
```

| Requirement | Code | Evidence |
|---|---|---|
| A. ≥3 formats, classification, dedup, NER + relations, metadata, incremental | `src/invest/ingestion/*`, `src/invest/store.py` | `results/ingestion_eval.json` |
| B. lexical + semantic + graph retrieval, adaptive routing, **BM25 from scratch** | `src/invest/retrieval/*` | `results/retrieval_by_strategy.csv` |
| C. fine-tuned intent classifier, NLI, semantic similarity, NER, relations | `src/invest/nlu/*`, `scripts/train_intent.py` | `results/intent_results_*.json` |
| D. decomposition, multi-retrieval, combination | `src/invest/reasoning/decompose.py`, `src/invest/pipeline.py` | `no_decompose` ablation |
| E. contradiction typing, separated report | `src/invest/reasoning/contradictions.py`, `claims.py` | `results/contradiction_component.json` |
| F. claim verification, corrective retrieval, abstention, independent evaluation | `src/invest/verification/verifier.py`, `scripts/eval_verifier.py` | `results/verifier_eval.json` |
| G. chunk size, embeddings, depth, flat vs HNSW, context, LLM size, latency | `scripts/run_experiments.py` | `results/exp_*.csv` |

## Installation

Python 3.11 or 3.12, CPU only, about 3 GB of disk for packages and models.

**Windows (PowerShell)**
```powershell
git clone https://github.com/jasmeetkaurpelia/nlp-investigation-system.git
cd nlp-investigation-system
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
Copy-Item .env.example .env      # optional: put your free Groq key (console.groq.com) into .env
```
**Linux / macOS:** the same, with `source .venv/bin/activate` and `cp .env.example .env`.

**The LLM is optional.** Without a key, the system writes extractive answers. Retrieval, reasoning, contradiction
analysis and verification always run locally. `.env` is read automatically. For a **local** LLM instead of Groq,
install [Ollama](https://ollama.com), run `ollama pull qwen2.5:3b`, and pass `--llm-model ollama:qwen2.5:3b`
(scripts) or select a model in the app.

## Quick start (the corpus is included in the repository)

```powershell
python scripts/build_index.py        # ~1-2 min: parse, dedup, classify, chunk, NER, embed -> data/index/
python scripts/train_intent.py       # ~2 min on CPU: fine-tunes DistilBERT -> models/intent-distilbert/
streamlit run app/streamlit_app.py   # open http://localhost:8501
```
Ask a single question from the command line:
```powershell
python scripts/ask.py "Which company had higher net income in fiscal 2025, NVIDIA or Tesla?"
python scripts/ask.py "Do the investigation memo and the SEC filings agree on Tesla's net income?" --no-llm
```

## Reproduce everything

```powershell
# data (only needed to rebuild the corpus; the SEC requires a User-Agent with a contact e-mail)
python scripts/download_sec.py --user-agent "Firstname Lastname you@uni.de"
python scripts/make_memos.py                 # synthetic memos + data/memos_ground_truth.json
python scripts/build_eval.py                 # eval/queries.json (61 questions) + manual_verification.csv

python scripts/build_index.py
python scripts/train_intent.py
python -m pytest tests -q                    # 8 unit tests

python scripts/run_eval.py --llm             # retrieval, end-to-end, ablations -> results/summary.md
python scripts/eval_verifier.py --llm --llm-model ollama:qwen2.5:3b
python scripts/eval_ingestion.py
python scripts/run_experiments.py chunk       # also: embedding, depth, index, context, llm (see --help)
```
LLM responses are cached in `.cache/llm/`, so re-runs cost no API tokens. On Groq's free tier, one full LLM
evaluation uses about 180k of the 200k daily tokens per model. Set `$env:HF_HUB_OFFLINE = "1"` to skip
Hugging Face update checks once the models are downloaded.

## Using the application
- **Ask:** any question. The answer is followed by panels for supported facts (with file, section or page),
  inferences (with formula), conflicting evidence, differences explained (period / scope / entity / terminology),
  missing information and uncertainty. Expanders show the claim verification, every evidence chunk, and the
  reasoning trace (intent, plan, sub-queries, router weights and filters, timings).
- **Compare retrieval strategies:** BM25 (with per-term score contributions), dense, graph, fixed hybrid and adaptive,
  side by side.
- **Upload documents:** HTML, PDF, JSON, DOCX, TXT/MD or CSV, added **incrementally**, showing the classification,
  near-duplicate warnings and extracted entities.
- **Corpus:** document metadata and entity-graph relations.

Example questions: *"How did Tesla's net income change from fiscal 2024 to fiscal 2025?"* · *"Of the companies that
rely on TSMC, which had the highest revenue in fiscal 2026?"* · *"Who had the better net margin in fiscal 2025,
Tesla or Microsoft?"* · *"What does NVIDIA say about export controls?"* · *"What was Intel's revenue in fiscal 2024?"*
(should abstain).

## Configuration (`config.yaml`)
The final values were chosen by experiments (report, Section 9): chunks of **400 words / 66 overlap**,
**all-MiniLM-L6-v2** embeddings, **HNSW** (M 32, ef 64), **top-k 8**, RRF k 60, LLM **openai/gpt-oss-120b**
(temperature 0), NLI `cross-encoder/nli-deberta-v3-xsmall`, MinHash 128 permutations / 32 bands / threshold 0.8.

| Component | Model | Trained here? |
|---|---|---|
| Intent classifier | `distilbert-base-uncased` | **fine-tuned** (`scripts/train_intent.py`) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | pretrained |
| NLI | `cross-encoder/nli-deberta-v3-xsmall` | pretrained |
| NER | spaCy `en_core_web_sm` | pretrained |
| Generator (optional) | Groq `openai/gpt-oss-120b`, or local `ollama:qwen2.5:3b` | API / local |

**Implemented from scratch:** BM25 with an incremental inverted index, MinHash + LSH, weighted RRF and the router,
claim extraction and contradiction typing, the planner and the computed combinations, the verifier logic (including
table-column period binding), the fine-tuning loop (plain PyTorch), and all evaluation metrics.

## Repository layout
```
src/invest/        ingestion/ retrieval/ nlu/ reasoning/ generation/ verification/  pipeline.py store.py evaluation.py config.py
scripts/           download_sec, make_memos, build_eval, build_index, train_intent, ask,
                   run_eval, eval_verifier, eval_ingestion, run_experiments
app/               streamlit_app.py
data/corpus/       html/ json/ pdf/   (+ .meta.json provenance per file)    data/memos_ground_truth.json
eval/              queries.json (61 questions, references, evidence), manual_verification.csv
results/           final metrics, per-question outputs, experiment CSVs and plots
results_history/   run1_initial_config (250-word chunks, gpt-oss-20b, first verifier) and run2_before_verifier_fix
docs/              technical_report.md, DATASET.md, AI_USAGE.md
tests/             unit tests + generator for a fictional fixture corpus
```
Not in the repository (rebuilt by the commands above): `data/index/`, `models/`, `data/raw/`, `.cache/`.
