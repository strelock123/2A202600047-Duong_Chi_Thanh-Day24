"""Tests for Module 6: Judge."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.m6_judge import benchmark_judge, cohen_kappa, pairwise_judge, swap_and_average


QUESTION = "Nhan vien chinh thuc duoc nghi phep nam bao nhieu ngay moi nam?"
ANSWER_A = "Nhan vien chinh thuc duoc nghi phep nam 12 ngay lam viec moi nam."
ANSWER_B = "Nhan vien duoc nghi phep khong luong toi da 30 ngay moi nam."


def test_pairwise_judge_returns_dict():
    result = pairwise_judge(QUESTION, ANSWER_A, ANSWER_B, reference=ANSWER_A)
    assert isinstance(result, dict)
    assert "winner" in result


def test_swap_and_average_returns_dict():
    result = swap_and_average(QUESTION, ANSWER_A, ANSWER_B, reference=ANSWER_A)
    assert isinstance(result, dict)
    assert "avg_margin" in result


def test_cohen_kappa_valid():
    score = cohen_kappa(["A", "B", "A"], ["A", "B", "B"])
    assert isinstance(score, float)


def test_benchmark_judge_keys():
    stats = benchmark_judge(QUESTION, ANSWER_A, ANSWER_B, reference=ANSWER_A, n_runs=2)
    assert all(key in stats for key in ["avg_ms", "p95_ms", "min_ms", "max_ms"])
