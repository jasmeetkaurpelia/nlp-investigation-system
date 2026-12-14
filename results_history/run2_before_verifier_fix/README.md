# Run 2: final configuration, BEFORE the verifier fix (2026-12-13, ~23:00)

Same index and configuration as the final run (chunk 400, k=5, MiniLM, HNSW, gpt-oss-120b), but with the
earlier verifier, where NLI could veto numeric claims and computed results ([C1]) did not count as citations.

Kept as evidence for the failure analysis (technical report, section 8 and 11):
- full_llm_gpt-oss-120b: accuracy 0.869 with 14.3% false abstentions (correct LLM answers rejected by the verifier)
- full (extractive): 0.951 (3 correct look-ups rejected because NLI scored them as contradictions)
- verifier evaluation: accuracy 0.833; 0/16 "right number, wrong year" claims caught

The fix is in commit "Verifier fixes (numeric checks decisive, table-aware period binding, citation repair)".
Final results: ../../results/
