# Run 1: initial configuration (2026-12-13, ~19:00–21:00)

The first complete evaluation: 250-word chunks (2,331 chunks), MiniLM, HNSW, k = 8, generator `openai/gpt-oss-20b`,
and the first verifier version (NLI could veto numeric claims). The single-factor experiments (chunk size, embedding
model, retrieval depth, flat vs HNSW) were run from this configuration.

Main numbers (`summary.md`): full system with gpt-oss-20b 0.853 (false abstention 14.3%; 60 of 61 answers generated
by the LLM, one fell back because the daily Groq token quota ran out); full extractive 0.902.

Superseded by the final configuration (400-word chunks, gpt-oss-120b, fixed verifier): see ../../results/.
