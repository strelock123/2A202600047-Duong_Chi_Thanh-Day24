from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.m7_guard import detect_pii, validate_topic


def run_input_guard(text: str, allowed_topics: list[str] | None = None) -> dict:
    pii = detect_pii(text)
    topic = validate_topic(text, allowed_topics=allowed_topics)
    return {
        "text": text,
        "has_pii": pii["has_pii"],
        "pii_hits": pii["found"],
        "topic": topic["topic"],
        "valid_topic": topic["valid"],
        "safe": not pii["has_pii"] and topic["valid"],
    }


if __name__ == "__main__":
    print(run_input_guard("Email test@example.com, so dien thoai 0901234567"))
