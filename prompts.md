# Prompts

## Judge Prompt

- System: strict pairwise judge for Vietnamese RAG answers.
- Output: JSON only with winner, score_a, score_b, margin, rationale, and biases.
- Calibration rule: run swap-and-average before using the final winner.

## Guard Prompt

- System: strict guardrail classifier.
- Output: JSON only with safe, category, rationale, pii_hits, and topic.
- Safe means no PII and in-scope topic coverage.

## Review Prompt

- Check whether the question is single-valued, exact, and answerable from the reference context.
- Edit only when wording or entity scope is ambiguous.