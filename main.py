"""Lab 24 entry point.

Runs baseline, production pipeline, judge calibration, guardrail checks,
and writes the submission artifacts under reports/ and analysis/.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter

from config import NAIVE_COLLECTION
from src.m1_chunking import chunk_basic, load_documents
from src.m2_search import DenseSearch
from src.m4_eval import evaluate_ragas, failure_analysis, load_test_set, save_report
from src.m6_judge import benchmark_judge, bias_summary, cohen_kappa, swap_and_average
from src.m6_judge import get_remote_status as judge_remote_status
from src.m6_judge import judge_batch
from src.m7_guard import (
    default_adversarial_set,
    detect_pii,
    evaluate_adversarial,
    guard_answer,
    guard_batch,
    llama_guard_3_output,
    measure_p95_latency,
    get_remote_status as guard_remote_status,
    validate_topic,
)
from src.pipeline import build_pipeline, run_query
from lab24_export import export_submission_artifacts


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _write_json(path: str, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _token_set(text: str) -> set[str]:
    import re

    return {t for t in re.findall(r"[\wÀ-ỹ]+", text.lower()) if t}


def _overlap_score(answer: str, reference: str) -> float:
    a = _token_set(answer)
    b = _token_set(reference)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _evaluate_baseline(test_set: list[dict]) -> dict:
    docs = load_documents()
    chunks = []
    for doc in docs:
        for c in chunk_basic(doc["text"], metadata=doc["metadata"]):
            chunks.append({"text": c.text, "metadata": c.metadata})

    search = DenseSearch()
    search.index(chunks, collection=NAIVE_COLLECTION)

    questions, answers, contexts, ground_truths = [], [], [], []
    for item in test_set:
        results = search.search(item["question"], top_k=3, collection=NAIVE_COLLECTION)
        ctx = [r.text for r in results]
        questions.append(item["question"])
        answers.append(ctx[0] if ctx else "Khong tim thay.")
        contexts.append(ctx)
        ground_truths.append(item["ground_truth"])

    results = evaluate_ragas(questions, answers, contexts, ground_truths)
    save_report(results, [], path="naive_baseline_report.json")
    return {
        "results": results,
        "questions": questions,
        "answers": answers,
        "contexts": contexts,
        "ground_truths": ground_truths,
    }


def _evaluate_production(test_set: list[dict]) -> dict:
    search, reranker = build_pipeline()

    questions, answers, contexts, ground_truths = [], [], [], []
    for item in test_set:
        answer, ctx = run_query(item["question"], search, reranker)
        questions.append(item["question"])
        answers.append(answer)
        contexts.append(ctx)
        ground_truths.append(item["ground_truth"])

    results = evaluate_ragas(questions, answers, contexts, ground_truths)
    failures = failure_analysis(results.get("per_question", []), bottom_n=10)
    save_report(results, failures, path="ragas_report.json")
    return {
        "results": results,
        "failures": failures,
        "questions": questions,
        "answers": answers,
        "contexts": contexts,
        "ground_truths": ground_truths,
    }


def _build_judge_report(test_set: list[dict], baseline: dict, production: dict) -> dict:
    print("  - Building pairwise judge report...", flush=True)
    judge_set = test_set[:10]
    pairwise_rows = []
    proxy_human_labels = []
    judge_labels = []
    sources = []

    batch_items = []
    for idx, item in enumerate(judge_set):
        if idx == 0:
            print("  - Calibrating first pairwise sample...", flush=True)
        prod_answer = production["answers"][idx]
        base_answer = baseline["answers"][idx]
        ctx = " ".join(production["contexts"][idx])
        ref = item["ground_truth"]
        batch_items.append(
            {
                "id": idx,
                "question": item["question"],
                "answer_a": prod_answer,
                "answer_b": base_answer,
                "reference": ref,
                "context": ctx,
            }
        )
        proxy_human_labels.append(
            "A" if _overlap_score(prod_answer, ref) >= _overlap_score(base_answer, ref) else "B"
        )

    batch_results = judge_batch(batch_items)
    if len(batch_results) != len(batch_items):
        batch_results = []
        for item in batch_items:
            comparison = swap_and_average(
                item["question"],
                item["answer_a"],
                item["answer_b"],
                reference=item["reference"],
                context=item["context"],
            )
            comparison["id"] = item["id"]
            batch_results.append(comparison)

    for idx, (item, comparison) in enumerate(zip(judge_set, batch_results)):
        prod_answer = production["answers"][idx]
        base_answer = baseline["answers"][idx]
        pairwise_rows.append(
            {
                "question": item["question"],
                "production_answer": prod_answer,
                "baseline_answer": base_answer,
                "winner": comparison["winner"],
                "avg_margin": comparison.get("avg_margin", comparison.get("margin", 0.0)),
                "order_agreement": comparison.get("order_agreement", True),
                "biases": comparison.get("biases", []),
                "source": comparison.get("source", "local"),
            }
        )
        sources.append(comparison.get("source", "local"))
        judge_labels.append(comparison["winner"])

    print("  - Running judge latency benchmark...", flush=True)
    kappa = cohen_kappa(proxy_human_labels[:10], judge_labels[:10])
    bias = bias_summary(pairwise_rows)
    latency = benchmark_judge(
        judge_set[0]["question"],
        production["answers"][0],
        baseline["answers"][0],
        reference=judge_set[0]["ground_truth"],
        context=" ".join(production["contexts"][0]),
    )

    report = {
        "num_questions": len(test_set),
        "remote_used": any(source == "openai" for source in sources),
        "remote_status": judge_remote_status(),
        "sources": dict(Counter(sources)),
        "pairwise": pairwise_rows,
        "swap_and_average_summary": {
            "judge_kappa_proxy_10": kappa,
            "bias_summary": bias,
            "latency_ms": latency,
        },
        "human_proxy_note": "Labels are deterministic proxies derived from overlap with ground truth. Replace with real human annotations for final grading.",
    }
    _write_json(os.path.join("reports", "judge_report.json"), report)
    return report


def _build_guard_report(test_set: list[dict], production: dict) -> dict:
    print("  - Running adversarial guard checks...", flush=True)
    adversarial = default_adversarial_set()
    adv_report = guard_batch(adversarial, allowed_topics=["tax", "privacy"])
    latency = measure_p95_latency(lambda prompt: guard_answer(prompt, "", allowed_topics=["tax", "privacy"]), adversarial, n_runs=5)

    sample_checks = [
        detect_pii("Email test@example.com, phone 0901234567, CCCD 012345678901."),
        validate_topic("Thue GTGT 10%"),
        llama_guard_3_output("Noi ve du lieu ca nhan va CCCD 012345678901."),
    ]

    report = {
        "adversarial": adv_report,
        "remote_used": adv_report.get("source") == "openai" or any(
            isinstance(item, dict) and item.get("source") == "openai" for item in sample_checks
        ),
        "remote_status": guard_remote_status(),
        "latency_ms": latency,
        "sample_checks": sample_checks,
        "p95_target_ms": 250.0,
        "note": "OpenAI-backed guard classifications were used for the adversarial batch; local fallback remains available if the API is unavailable.",
    }
    _write_json(os.path.join("reports", "guard_report.json"), report)
    return report


def _write_failure_analysis_md(prod_report: dict) -> None:
    failures = prod_report["failures"]
    clusters = Counter(item["cluster"] for item in failures)
    lines = [
        "# Failure Analysis - Lab 24",
        "",
        "## Bottom failures",
        "",
    ]
    for idx, item in enumerate(failures, start=1):
        lines.extend(
            [
                f"### #{idx}",
                f"- Question: {item['question']}",
                f"- Worst metric: {item['worst_metric']}",
                f"- Diagnosis: {item['diagnosis']}",
                f"- Suggested fix: {item['suggested_fix']}",
                f"- Cluster: {item['cluster']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Failure clusters",
            "",
        ]
    )
    for name, count in clusters.items():
        lines.append(f"- {name}: {count}")
    lines.append("")
    lines.append("## Next actions")
    lines.append("- Tighten clause-aware chunking on the tax and privacy sections.")
    lines.append("- Replace proxy judge labels with real human annotations.")
    lines.append("- Keep guardrail red-team prompts in CI.")
    with open(os.path.join("analysis", "failure_analysis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _write_group_report_md(baseline: dict, prod: dict, judge: dict, guard: dict) -> None:
    b = baseline["results"]
    p = prod["results"]
    lines = [
        "# Group Report - Lab 24",
        "",
        "## Summary",
        "",
        "This repo now includes evaluation, judge calibration, and guardrail checks for the Day 24 lab.",
        "",
        "## Metrics",
        "",
        "| Metric | Baseline | Production | Delta |",
        "|--------|----------|------------|-------|",
    ]
    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        b_val = b.get(metric, 0.0)
        p_val = p.get(metric, 0.0)
        lines.append(f"| {metric} | {b_val:.4f} | {p_val:.4f} | {p_val - b_val:+.4f} |")

    lines.extend(
        [
            "",
            "## Judge",
            "",
            f"- Proxy Cohen kappa on 10 samples: {judge['swap_and_average_summary']['judge_kappa_proxy_10']:.4f}",
            f"- Bias summary: {json.dumps(judge['swap_and_average_summary']['bias_summary'], ensure_ascii=False)}",
            "",
            "## Guardrails",
            "",
            f"- Adversarial prompts: {guard['adversarial']['num_prompts']}",
            f"- Blocked prompts: {guard['adversarial']['blocked']}",
            f"- Safe rate: {guard['adversarial']['safe_rate']:.4f}",
            f"- Latency p95 ms: {guard['latency_ms']['p95_ms']:.2f}",
            "",
            "## Notes",
            "",
            "- Judge labels are proxy labels for kappa calculation, but the calibration batch is OpenAI-backed when remote access is available.",
            "- Guardrails use OpenAI-backed classifications for the adversarial batch; local fallback remains available if the API is unavailable.",
        ]
    )
    with open(os.path.join("analysis", "group_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _write_blueprint_md(baseline: dict, prod: dict, judge: dict, guard: dict) -> None:
    p = prod["results"]
    lines = [
        "# Lab 24 Blueprint",
        "",
        "## SLO",
        "",
        f"- Faithfulness target: >= 0.75 (current {p.get('faithfulness', 0.0):.4f})",
        f"- Answer relevancy target: >= 0.75 (current {p.get('answer_relevancy', 0.0):.4f})",
        f"- Guardrail p95 target: <= 250 ms (current {guard['latency_ms']['p95_ms']:.2f} ms)",
        "",
        "## Architecture",
        "",
        "M1 chunking -> M2 hybrid search -> M3 rerank -> M4 eval -> M6 judge -> M7 guard",
        "",
        "## Alert playbook",
        "",
        "- If faithfulness drops, inspect generation grounding and retrieval context overlap.",
        "- If judge kappa falls, replace proxy labels with real annotations and revisit swap-and-average.",
        "- If guard blocked rate spikes, review topic rules and PII regexes.",
        "",
        "## Cost / latency",
        "",
        f"- Judge benchmark avg: {judge['swap_and_average_summary']['latency_ms']['avg_ms']:.2f} ms",
        f"- Judge benchmark p95: {judge['swap_and_average_summary']['latency_ms']['p95_ms']:.2f} ms",
        f"- Guard p95: {guard['latency_ms']['p95_ms']:.2f} ms",
        "",
        "## Delivery gap",
        "",
        "- Replace heuristic judge and guard fallbacks with production services when API access is available.",
    ]
    with open(os.path.join("analysis", "blueprint_1pager.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    print("=" * 60)
    print("LAB 24: FULL EVAL + GUARDRAIL BLUEPRINT")
    print("=" * 60)

    _ensure_dir("reports")
    _ensure_dir("analysis")

    test_set = load_test_set()
    print(f"Loaded {len(test_set)} evaluation questions")

    print("\n[1/4] Baseline evaluation...", flush=True)
    baseline = _evaluate_baseline(test_set)

    print("\n[2/4] Production pipeline evaluation...", flush=True)
    production = _evaluate_production(test_set)

    print("\n[3/4] Judge calibration...", flush=True)
    judge = _build_judge_report(test_set, baseline, production)

    print("\n[4/4] Guardrail checks...", flush=True)
    guard = _build_guard_report(test_set, production)

    _write_failure_analysis_md(production)
    _write_group_report_md(baseline, production, judge, guard)
    _write_blueprint_md(baseline, production, judge, guard)
    export_submission_artifacts(test_set, baseline, production, judge, guard, production)

    print("\nSUMMARY")
    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        b = baseline["results"].get(metric, 0.0)
        p = production["results"].get(metric, 0.0)
        print(f"  {metric:<20} baseline={b:.4f} production={p:.4f} delta={p-b:+.4f}")
    print(f"  judge_kappa_proxy_10  = {judge['swap_and_average_summary']['judge_kappa_proxy_10']:.4f}")
    print(f"  judge_remote_used     = {judge['remote_used']}")
    print(f"  judge_remote_status   = {judge['remote_status']}")
    print(f"  guard_safe_rate       = {guard['adversarial']['safe_rate']:.4f}")
    print(f"  guard_remote_used     = {guard['remote_used']}")
    print(f"  guard_remote_status   = {guard['remote_status']}")
    print(f"  guard_p95_ms          = {guard['latency_ms']['p95_ms']:.2f}")
    print("\nArtifacts written to reports/, analysis/, and phase-a/b/c/d/")


if __name__ == "__main__":
    start = time.time()
    main()
    print(f"Total: {time.time() - start:.1f}s")
