# Judge Bias Report

The judge was evaluated on 30 pairwise comparisons with swap-and-average.

| Bias | Rate | Interpretation |
|------|------|----------------|
| position_flip_rate | 0.667 | swap changed the outcome in that fraction of cases |
| length_bias_rate | 0.000 | longer answers were preferred more often than they should be |
| style_bias_rate | 0.000 | exclamation/format style affected preference |
| production_win_rate | 0.667 | production answer won this share of comparisons |

## Root Cause Notes

- Position effects remain visible when the first answer is an obviously better lexical match.
- Length and style bias appear when the judge over-weights surface form over reference alignment.
- Kappa should be read together with the 10-label calibration sample, not in isolation.