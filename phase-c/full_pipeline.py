from __future__ import annotations

import os
import sys
from time import perf_counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from input_guard import run_input_guard
from src.m7_guard import detect_pii, validate_topic


def run_output_guard_local(text: str) -> dict:
    pii = detect_pii(text)
    topic = validate_topic(text)
    risky = pii["has_pii"] or not topic["valid"]
    return {
        "safe": not risky,
        "pii_hits": pii["found"],
        "topic": topic["topic"],
    }


def run_full_pipeline(text: str) -> dict:
    start = perf_counter()
    input_check = run_input_guard(text)
    output_check = run_output_guard_local(text)
    elapsed_ms = (perf_counter() - start) * 1000
    return {
        "text": text,
        "input_check": input_check,
        "output_check": output_check,
        "latency_ms": elapsed_ms,
    }


if __name__ == "__main__":
    print(run_full_pipeline("Tom tat chinh sach thue GTGT 10%."))
