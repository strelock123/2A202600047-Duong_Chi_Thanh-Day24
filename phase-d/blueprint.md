# Production Blueprint

## Architecture

1. Input guard: PII regex + topic validator.
2. Retrieval and generation: chunking, search, rerank, answer generation.
3. Output guard: Llama Guard style safety pass and refusal path.
4. Observability: reports, latency benchmark, and bias diagnostics.

## SLOs

- Faithfulness >= 0.75 (current 0.5346)
- Answer relevancy >= 0.75 (current 0.0539)
- Context precision >= 0.70 (current 0.0335)
- Guard P95 <= 50 ms for local guards (current 0.16)
- Block unsafe prompts >= 80% on the adversarial set (current 0.800)
- False positive rate <= 20% on safe prompts (current 0.200)

## Incidents

- Incident 1: Retrieval drift on numeric questions caused context mismatch; mitigate with tighter chunk boundaries and metadata filters.
- Incident 2: Judge bias toward style surfaced when short and long answers had the same factual content; mitigate with swap-and-average and a stricter prompt.
- Incident 3: Guard false positives on tax terminology can be reduced with a whitelist for domain-specific vocabulary.

## Cost Projection

- Local guardrails stay under the latency budget without model calls.
- Remote judge/guard calls are batched; the cost is dominated by prompt volume, not the number of files.
- Keep the remote path optional for CI and reserve it for calibration runs.