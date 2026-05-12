"""Check submission format for Lab 24 student-edition deliverables."""

import json
import os
import re
import subprocess
import sys
from collections import Counter


def check_file(path: str, required: bool = True) -> bool:
    if os.path.exists(path):
        print(f"  OK {path}")
        return True
    if required:
        print(f"  MISSING: {path}")
        return False
    print(f"  Optional: {path}")
    return True


def check_json(path: str, required_keys: list[str]) -> bool:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        missing = [k for k in required_keys if k not in data]
        if missing:
            print(f"  {path} missing keys: {missing}")
            return False
        print(f"  OK {path} - keys OK")
        return True
    except (json.JSONDecodeError, FileNotFoundError) as e:
        print(f"  {path} - {e}")
        return False


def check_todos() -> int:
    """Count remaining TODO markers in src/."""
    count = 0
    for root, _, files in os.walk("src"):
        for f in files:
            if f.endswith(".py"):
                with open(os.path.join(root, f), encoding="utf-8") as fh:
                    for line in fh:
                        if "# TODO:" in line:
                            count += 1
    return count


def run_tests() -> tuple[int, int]:
    """Run pytest and return (passed, total)."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "tests", "-q"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        output = result.stdout.strip().replace("\n", " ")
        passed = total = 0
        match = re.search(r"(\d+)\s+passed", output)
        if match:
            passed = int(match.group(1))
            total = passed
        match = re.search(r"(\d+)\s+failed", output)
        if match:
            total += int(match.group(1))
        return passed, total
    except Exception as e:
        print(f"  pytest error: {e}")
        return 0, 0


def read_word_count(path: str) -> int:
    try:
        with open(path, encoding="utf-8") as f:
            return len(f.read().split())
    except Exception:
        return 0


def validate():
    print("Kiem tra bai nop Lab 24: Eval + Judge + Guardrail + Blueprint\n")
    errors = 0

    print("Source code:")
    for f in [
        "src/m1_chunking.py",
        "src/m2_search.py",
        "src/m3_rerank.py",
        "src/m4_eval.py",
        "src/m5_enrichment.py",
        "src/m6_judge.py",
        "src/m7_guard.py",
        "src/pipeline.py",
    ]:
        if not check_file(f):
            errors += 1

    print("\nTest set:")
    if check_file("test_set.json"):
        try:
            with open("test_set.json", encoding="utf-8") as f:
                test_set = json.load(f)
            if isinstance(test_set, list) and len(test_set) >= 50:
                print(f"  OK test_set.json has {len(test_set)} questions")
                distributions = Counter(item.get("distribution", "unknown") for item in test_set if isinstance(item, dict))
                print(f"  distributions: {dict(distributions)}")
            else:
                print(f"  WARNING test_set.json has only {len(test_set) if isinstance(test_set, list) else 0} questions")
        except Exception as e:
            print(f"  test_set.json - {e}")
            errors += 1

    print("\nPhase A:")
    for path in [
        "phase-a/testset_v1.csv",
        "phase-a/testset_review_notes.md",
        "phase-a/ragas_results.csv",
        "phase-a/ragas_summary.json",
        "phase-a/failure_analysis.md",
    ]:
        if not check_file(path):
            errors += 1
    if check_file("phase-a/ragas_summary.json"):
        if not check_json("phase-a/ragas_summary.json", ["aggregate", "num_questions"]):
            errors += 1

    print("\nPhase B:")
    for path in [
        "phase-b/pairwise_results.csv",
        "phase-b/absolute_scores.csv",
        "phase-b/human_labels.csv",
        "phase-b/kappa_analysis.py",
        "phase-b/judge_bias_report.md",
    ]:
        if not check_file(path):
            errors += 1

    print("\nPhase C:")
    for path in [
        "phase-c/input_guard.py",
        "phase-c/output_guard.py",
        "phase-c/full_pipeline.py",
        "phase-c/pii_test_results.csv",
        "phase-c/adversarial_test_results.csv",
        "phase-c/latency_benchmark.csv",
        "phase-c/latency_benchmark_summary.json",
    ]:
        if not check_file(path):
            errors += 1

    print("\nPhase D:")
    if not check_file("phase-d/blueprint.md"):
        errors += 1

    print("\nWorkflow / docs:")
    for path in [
        "README.md",
        "prompts.md",
        ".github/workflows/eval-gate.yml",
        "demo/README.md",
    ]:
        if not check_file(path):
            errors += 1

    readme_words = read_word_count("README.md")
    if 200 <= readme_words <= 300:
        print(f"  OK README.md word count: {readme_words}")
    else:
        print(f"  WARNING README.md word count outside target range: {readme_words}")

    print("\nReports:")
    check_file("reports/ragas_report.json", required=False)
    check_file("reports/naive_baseline_report.json", required=False)
    check_file("reports/judge_report.json", required=False)
    check_file("reports/guard_report.json", required=False)

    print("\nAnalysis:")
    check_file("analysis/failure_analysis.md", required=False)
    check_file("analysis/group_report.md", required=False)
    check_file("analysis/blueprint_1pager.md", required=False)

    print("\nIndividual reflections:")
    reflections = []
    ref_dir = "analysis/reflections"
    if os.path.isdir(ref_dir):
        reflections = [
            f for f in os.listdir(ref_dir) if f.startswith("reflection_") and f.endswith(".md")
        ]
    if reflections:
        for r in reflections:
            print(f"  OK {ref_dir}/{r}")
    else:
        print(f"  No reflection files found in {ref_dir}/")

    print("\nTODO markers:")
    todo_count = check_todos()
    if todo_count == 0:
        print("  OK no TODO markers left")
    else:
        print(f"  WARNING {todo_count} TODO markers remain")

    print("\nAuto-tests:")
    passed, total = run_tests()
    if total > 0:
        pct = passed / total * 100
        print(f"  {'OK' if pct >= 80 else 'WARN'} {passed}/{total} tests passed ({pct:.0f}%)")
    else:
        print("  WARN could not run tests")

    print("\n" + "=" * 50)
    if errors == 0:
        print("Bai lab san sang de nop!")
    else:
        print(f"Co {errors} loi. Sua truoc khi nop.")
    print("=" * 50)


if __name__ == "__main__":
    validate()
