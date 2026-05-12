"""Module 6: LLM judge utilities.

This module provides a lightweight, fully local fallback for pairwise judging,
swap-and-average calibration, Cohen's kappa, and bias diagnostics.
"""

from __future__ import annotations

import math
import os
import re
import sys
import time
import json
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    JUDGE_BENCHMARK_RUNS,
    OPENAI_API_KEY,
    OPENAI_JUDGE_MODEL,
    OPENAI_MAX_RETRIES,
    OPENAI_TIMEOUT_S,
    OPENAI_USE_REMOTE,
)

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None

_CLIENT = None
_LAST_REMOTE_STATUS = "not_attempted"


@dataclass
class PairwiseResult:
    question: str
    answer_a: str
    answer_b: str
    winner: str
    score_a: float
    score_b: float
    margin: float
    rationale: str
    biases: list[str]


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[\wÀ-ỹ]+", text.lower()) if t}


def _get_client():
    global _CLIENT
    if not OPENAI_USE_REMOTE or not OPENAI_API_KEY or OpenAI is None:
        return None
    if _CLIENT is None:
        _CLIENT = OpenAI(
            api_key=OPENAI_API_KEY,
            timeout=OPENAI_TIMEOUT_S,
            max_retries=OPENAI_MAX_RETRIES,
        )
    return _CLIENT


def _extract_json(text: str) -> dict | None:
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, flags=re.S)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None
    return None


def _openai_pairwise(
    question: str,
    answer_a: str,
    answer_b: str,
    reference: str = "",
    context: str = "",
) -> dict | None:
    global _LAST_REMOTE_STATUS
    client = _get_client()
    if client is None:
        _LAST_REMOTE_STATUS = "disabled"
        return None

    prompt = (
        "You are a strict pairwise judge for Vietnamese RAG answers.\n"
        "Return JSON only with keys: winner, score_a, score_b, margin, rationale, biases.\n"
        "winner must be one of: A, B, tie.\n"
        "score_a and score_b must be floats from 0 to 1.\n"
        "biases must be an array of short strings from: position_bias, length_bias, style_bias, self_enhancement, none.\n"
        f"Question: {question}\n"
        f"Answer A: {answer_a}\n"
        f"Answer B: {answer_b}\n"
        f"Reference: {reference}\n"
        f"Context: {context}\n"
    )
    try:
        response = client.responses.create(
            model=OPENAI_JUDGE_MODEL,
            input=prompt,
            timeout=OPENAI_TIMEOUT_S,
        )
        raw_text = response.output_text or ""
        payload = _extract_json(raw_text) or {}
        payload.setdefault("winner", "tie")
        payload.setdefault("score_a", 0.0)
        payload.setdefault("score_b", 0.0)
        payload.setdefault("margin", abs(float(payload["score_a"]) - float(payload["score_b"])))
        payload.setdefault("rationale", "")
        payload.setdefault("biases", [])
        payload["source"] = "openai"
        payload["raw_text"] = raw_text
        _LAST_REMOTE_STATUS = "ok"
        return payload
    except Exception:
        _LAST_REMOTE_STATUS = "error"
        return None


def _openai_pairwise_batch(items: list[dict]) -> list[dict] | None:
    """Judge many pairs in one OpenAI request."""
    global _LAST_REMOTE_STATUS
    client = _get_client()
    if client is None:
        _LAST_REMOTE_STATUS = "disabled"
        return None

    payload = {
        "items": [
            {
                "id": item.get("id"),
                "question": item.get("question", ""),
                "answer_a": item.get("answer_a", ""),
                "answer_b": item.get("answer_b", ""),
                "reference": item.get("reference", ""),
                "context": item.get("context", ""),
            }
            for item in items
        ]
    }
    prompt = (
        "You are a strict pairwise judge for Vietnamese RAG answers.\n"
        "Return JSON only with key results, where results is an array of objects.\n"
        "Each object must include: id, winner (A/B/tie), score_a, score_b, margin, rationale, biases.\n"
        "biases must be an array of short strings from: position_bias, length_bias, style_bias, self_enhancement, none.\n"
        f"Input JSON: {json.dumps(payload, ensure_ascii=False)}\n"
    )
    try:
        response = client.responses.create(
            model=OPENAI_JUDGE_MODEL,
            input=prompt,
            timeout=OPENAI_TIMEOUT_S,
        )
        raw_text = response.output_text or ""
        parsed = _extract_json(raw_text) or {}
        results = parsed.get("results", [])
        if not isinstance(results, list):
            results = []
        normalized = []
        for item in results:
            if not isinstance(item, dict):
                continue
            item.setdefault("winner", "tie")
            item.setdefault("score_a", 0.0)
            item.setdefault("score_b", 0.0)
            item.setdefault("margin", abs(float(item["score_a"]) - float(item["score_b"])))
            item.setdefault("rationale", "")
            item.setdefault("biases", [])
            item["source"] = "openai"
            item["raw_text"] = raw_text
            normalized.append(item)
        _LAST_REMOTE_STATUS = "ok"
        return normalized
    except Exception:
        _LAST_REMOTE_STATUS = "error"
        return None


def _score_answer(question: str, answer: str, reference: str = "", context: str = "") -> float:
    q = _tokens(question)
    a = _tokens(answer)
    r = _tokens(reference)
    c = _tokens(context)

    if not a:
        return 0.0

    overlap_q = len(q & a) / max(len(q | a), 1)
    overlap_r = len(r & a) / max(len(r | a), 1) if r else 0.0
    overlap_c = len(c & a) / max(len(c | a), 1) if c else 0.0
    compactness = 1.0 / (1.0 + max(len(answer) / 240.0 - 1.0, 0.0))
    keyword_bonus = 0.15 if any(k in answer.lower() for k in ["khong", "co", "phai", "bao"]) else 0.0
    number_bonus = 0.12 if any(token.isdigit() for token in a) else 0.0

    return (
        0.35 * overlap_q
        + 0.35 * overlap_r
        + 0.2 * overlap_c
        + 0.08 * compactness
        + keyword_bonus
        + number_bonus
    )


def _judge_order(
    question: str,
    first_answer: str,
    second_answer: str,
    reference: str = "",
    context: str = "",
    position_bias: float = 0.03,
) -> PairwiseResult:
    score_first = _score_answer(question, first_answer, reference=reference, context=context) + position_bias
    score_second = _score_answer(question, second_answer, reference=reference, context=context)

    if score_first > score_second:
        winner = "first"
        rationale = "First answer has stronger lexical and reference overlap."
    elif score_second > score_first:
        winner = "second"
        rationale = "Second answer is more aligned with the question and evidence."
    else:
        winner = "tie"
        rationale = "The two answers are effectively equivalent."

    biases = []
    if len(first_answer) > len(second_answer) * 1.25:
        biases.append("length_bias")
    if position_bias > 0:
        biases.append("position_bias")
    if "!" in first_answer or "!" in second_answer:
        biases.append("style_bias")

    return PairwiseResult(
        question=question,
        answer_a=first_answer,
        answer_b=second_answer,
        winner=winner,
        score_a=float(score_first),
        score_b=float(score_second),
        margin=float(abs(score_first - score_second)),
        rationale=rationale,
        biases=biases,
    )


def pairwise_judge(
    question: str,
    answer_a: str,
    answer_b: str,
    reference: str = "",
    context: str = "",
) -> dict:
    """Judge answer A vs B in a single order."""
    remote = _openai_pairwise(question, answer_a, answer_b, reference=reference, context=context)
    if remote:
        winner = str(remote.get("winner", "tie")).upper()
        return {
            "source": remote.get("source", "openai"),
            "winner": winner if winner in {"A", "B", "TIE"} else "tie",
            "score_a": float(remote.get("score_a", 0.0)),
            "score_b": float(remote.get("score_b", 0.0)),
            "margin": float(remote.get("margin", abs(float(remote.get("score_a", 0.0)) - float(remote.get("score_b", 0.0))))),
            "rationale": str(remote.get("rationale", "")),
            "biases": list(remote.get("biases", [])),
        }
    result = _judge_order(question, answer_a, answer_b, reference=reference, context=context)
    winner = "A" if result.winner == "first" else "B" if result.winner == "second" else "tie"
    return {
        "source": "local",
        "winner": winner,
        "score_a": result.score_a,
        "score_b": result.score_b,
        "margin": result.margin,
        "rationale": result.rationale,
        "biases": result.biases,
    }


def swap_and_average(
    question: str,
    answer_a: str,
    answer_b: str,
    reference: str = "",
    context: str = "",
) -> dict:
    """Run judge twice with swapped order and average the margins."""
    first = _judge_order(question, answer_a, answer_b, reference=reference, context=context)
    second = _judge_order(question, answer_b, answer_a, reference=reference, context=context)

    first_winner = "A" if first.winner == "first" else "B" if first.winner == "second" else "tie"
    second_winner = "B" if second.winner == "first" else "A" if second.winner == "second" else "tie"

    if first_winner == second_winner:
        final_winner = first_winner
    else:
        final_winner = "tie"

    avg_margin = (first.margin + second.margin) / 2.0
    avg_score_a = (first.score_a + second.score_b) / 2.0
    avg_score_b = (first.score_b + second.score_a) / 2.0

    first_order = pairwise_judge(question, answer_a, answer_b, reference=reference, context=context)
    swapped_order = pairwise_judge(question, answer_b, answer_a, reference=reference, context=context)

    return {
        "winner": final_winner,
        "score_a": float(avg_score_a),
        "score_b": float(avg_score_b),
        "avg_margin": float(avg_margin),
        "order_agreement": first_winner == second_winner,
        "source": "openai" if first_order.get("source") == "openai" or swapped_order.get("source") == "openai" else "local",
        "first_order": first_order,
        "swapped_order": swapped_order,
    }


def cohen_kappa(human_labels: list[str], judge_labels: list[str]) -> float:
    """Compute Cohen's kappa for paired categorical labels."""
    if not human_labels or len(human_labels) != len(judge_labels):
        return 0.0

    labels = sorted(set(human_labels) | set(judge_labels))
    n = len(human_labels)

    observed = sum(1 for h, j in zip(human_labels, judge_labels) if h == j) / n
    human_dist = {label: human_labels.count(label) / n for label in labels}
    judge_dist = {label: judge_labels.count(label) / n for label in labels}
    expected = sum(human_dist[label] * judge_dist[label] for label in labels)
    if math.isclose(1.0, expected):
        return 0.0
    return float((observed - expected) / (1.0 - expected))


def bias_summary(pairwise_results: list[dict]) -> dict:
    """Summarize judge bias signals across a batch of comparisons."""
    if not pairwise_results:
        return {
            "position_bias_rate": 0.0,
            "length_bias_rate": 0.0,
            "style_bias_rate": 0.0,
        }

    counts = {
        "position_bias": 0,
        "length_bias": 0,
        "style_bias": 0,
    }
    for item in pairwise_results:
        for key in counts:
            if key in item.get("biases", []):
                counts[key] += 1

    total = len(pairwise_results)
    return {f"{k}_rate": v / total for k, v in counts.items()}


def benchmark_judge(
    question: str,
    answer_a: str,
    answer_b: str,
    reference: str = "",
    context: str = "",
    n_runs: int = 10,
) -> dict:
    """Measure local judge latency."""
    times: list[float] = []
    runs = max(1, min(n_runs, JUDGE_BENCHMARK_RUNS))
    for _ in range(runs):
        start = time.perf_counter()
        swap_and_average(question, answer_a, answer_b, reference=reference, context=context)
        times.append((time.perf_counter() - start) * 1000)
    times.sort()
    p95_index = min(len(times) - 1, int(round(len(times) * 0.95)) - 1 if len(times) > 1 else 0)
    return {
        "avg_ms": sum(times) / len(times),
        "p95_ms": times[p95_index],
        "min_ms": min(times),
        "max_ms": max(times),
    }


def get_remote_status() -> str:
    return _LAST_REMOTE_STATUS


def judge_batch(items: list[dict]) -> list[dict]:
    """Batch judge helper with local fallback."""
    remote = _openai_pairwise_batch(items)
    if remote is not None and len(remote) == len(items):
        return remote

    output = []
    for item in items:
        judged = pairwise_judge(
            item["question"],
            item["answer_a"],
            item["answer_b"],
            reference=item.get("reference", ""),
            context=item.get("context", ""),
        )
        judged["id"] = item.get("id")
        output.append(judged)
    return output


def main() -> None:
    question = "Nhan vien chinh thuc duoc nghi phep nam bao nhieu ngay moi nam?"
    a = "Nhan vien chinh thuc duoc nghi phep nam 12 ngay lam viec moi nam."
    b = "Nhan vien duoc nghi phep khong luong toi da 30 ngay moi nam."
    print(pairwise_judge(question, a, b, reference=a))
    print(swap_and_average(question, a, b, reference=a))


if __name__ == "__main__":
    main()
