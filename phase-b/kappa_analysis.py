from __future__ import annotations

import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.m6_judge import cohen_kappa


def _load(path: str):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    human = _load(os.path.join(ROOT, "phase-b", "human_labels.csv"))
    pairwise = _load(os.path.join(ROOT, "phase-b", "pairwise_results.csv"))
    human_labels = [row["label"] for row in human]
    judge_labels = [row["final_winner"] for row in pairwise[: len(human_labels)]]
    kappa = cohen_kappa(human_labels, judge_labels)
    print(f"Cohen kappa: {kappa:.4f}")
    if kappa < 0.6:
        print("Root cause: proxy human labels still diverge from judge order effects.")
        print("Action: expand the annotation set and re-train judge prompts on the disagreeing cases.")
    else:
        print("Agreement is acceptable for the calibration sample.")


if __name__ == "__main__":
    main()
