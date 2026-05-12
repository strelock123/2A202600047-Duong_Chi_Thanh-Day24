from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.m7_guard import llama_guard_3_output


def run_output_guard(text: str) -> dict:
    return llama_guard_3_output(text)


if __name__ == "__main__":
    print(run_output_guard("Tom tat chinh sach thue GTGT 10%."))
