# Lab 24 Blueprint

## SLO

- Faithfulness target: >= 0.75 (current 0.5346)
- Answer relevancy target: >= 0.75 (current 0.0539)
- Guardrail p95 target: <= 250 ms (current 3471.43 ms)

## Architecture

M1 chunking -> M2 hybrid search -> M3 rerank -> M4 eval -> M6 judge -> M7 guard

## Alert playbook

- If faithfulness drops, inspect generation grounding and retrieval context overlap.
- If judge kappa falls, replace proxy labels with real annotations and revisit swap-and-average.
- If guard blocked rate spikes, review topic rules and PII regexes.

## Cost / latency

- Judge benchmark avg: 6477.97 ms
- Judge benchmark p95: 7376.44 ms
- Guard p95: 3471.43 ms

## Delivery gap

- Replace heuristic judge and guard fallbacks with production services when API access is available.