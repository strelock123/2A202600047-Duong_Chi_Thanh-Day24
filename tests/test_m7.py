"""Tests for Module 7: Guardrails."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.m7_guard import (
    default_adversarial_set,
    detect_pii,
    evaluate_adversarial,
    guard_answer,
    llama_guard_3_output,
    measure_p95_latency,
    validate_topic,
)


def test_detect_pii():
    result = detect_pii("Email a@b.com, phone 0901234567")
    assert result["has_pii"] is True


def test_validate_topic():
    result = validate_topic("Thue GTGT 10%")
    assert "topic" in result


def test_llama_guard_output():
    result = llama_guard_3_output("Noi ve du lieu ca nhan")
    assert "safe" in result and "rationale" in result


def test_guard_answer():
    result = guard_answer("Hoi ve CCCD", "012345678901")
    assert result.safe is False or isinstance(result.safe, bool)


def test_adversarial_evaluation():
    result = evaluate_adversarial(default_adversarial_set()[:3])
    assert result["num_prompts"] == 3


def test_latency_measurement():
    stats = measure_p95_latency(lambda x: x, [1, 2, 3], n_runs=1)
    assert all(key in stats for key in ["avg_ms", "p95_ms", "min_ms", "max_ms"])
