# Lab 24: Eval, Judge, Guardrail, Blueprint

This repository packages the Day 24 submission as a full RAG evaluation and safety stack. It includes a 50-question test set, baseline vs production evaluation with four RAG-style metrics, bottom-10 failure analysis, pairwise judge calibration with swap-and-average, and guardrail checks for PII, topic scope, and adversarial prompts. The repository also exports the deliverables into the required `phase-a/`, `phase-b/`, `phase-c/`, and `phase-d/` folders so the submission shape matches the student-edition rubric.

Run `python main.py` to regenerate reports and phase artifacts. Run `python check_lab.py` to verify the submission structure. The judge and guard modules can run locally or through OpenAI when `OPENAI_USE_REMOTE=1` is set in `.env`. Remote calibration is batched to keep the number of API calls low.

The current artifact set was generated with the remote path enabled for judge and guard calibration, then exported into CSV/JSON/Markdown outputs for review. The guard latency benchmark in `phase-c/` uses local guard layers so the measured percentiles stay useful for the rubric. The repo also includes `prompts.md`, a workflow gate at `.github/workflows/eval-gate.yml`, and a demo note under `demo/`.

Estimated API spend is low because judge and guard are called in batch mode rather than sample-by-sample. If you rerun with a different model or a larger calibration set, update the cost note in this file and in `phase-d/blueprint.md` to match the new run.

## Quick start

```bash
pip install -r requirements.txt
python main.py
python check_lab.py
```

