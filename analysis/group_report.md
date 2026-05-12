# Group Report - Lab 24

## Summary

This repo now includes evaluation, judge calibration, and guardrail checks for the Day 24 lab.

## Metrics

| Metric | Baseline | Production | Delta |
|--------|----------|------------|-------|
| faithfulness | 0.6051 | 0.5346 | -0.0705 |
| answer_relevancy | 0.0085 | 0.0539 | +0.0454 |
| context_precision | 0.0071 | 0.0335 | +0.0264 |
| context_recall | 0.0085 | 0.0285 | +0.0200 |

## Judge

- Proxy Cohen kappa on 10 samples: -0.1111
- Bias summary: {"position_bias_rate": 0.1, "length_bias_rate": 0.3, "style_bias_rate": 0.3}

## Guardrails

- Adversarial prompts: 20
- Blocked prompts: 11
- Safe rate: 0.4500
- Latency p95 ms: 3471.43

## Notes

- Judge labels are proxy labels for kappa calculation, but the calibration batch is OpenAI-backed when remote access is available.
- Guardrails use OpenAI-backed classifications for the adversarial batch; local fallback remains available if the API is unavailable.