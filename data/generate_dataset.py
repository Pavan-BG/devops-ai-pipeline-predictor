"""
generate_dataset.py
────────────────────
Generates a realistic synthetic CI/CD pipeline log dataset for ML training.
Run once before training: python data/generate_dataset.py

In production the real data comes from GitHub Actions runs logged via
scripts/log_pipeline_run.py. This synthetic set bootstraps the model
so it works immediately out of the box.
"""
import random
import csv
import math
import os

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

N_ROWS = 2000
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "pipeline_logs_dataset.csv")

BRANCHES = ["main"] * 50 + ["develop"] * 30 + ["feature"] * 20
DAYS_OF_WEEK = list(range(7))

FIELDNAMES = [
    "run_id",
    "branch",
    "day_of_week",
    "hour_of_day",
    "tests_passed",
    "tests_failed",
    "test_coverage_pct",
    "test_duration_sec",
    "build_duration_sec",
    "dependency_errors",
    "lint_warnings",
    "previous_run_failed",
    "num_files_changed",
    "num_commits",
    "image_size_mb",
    "cpu_usage_pct",
    "memory_usage_pct",
    "outcome",          # 1 = failure, 0 = success  (target label)
]


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


def _generate_row(run_id: int, previous_failed: bool) -> dict:
    branch = random.choices(
        ["main", "develop", "feature"],
        weights=[50, 30, 20],
    )[0]

    day_of_week = random.randint(0, 6)
    hour_of_day = random.randint(0, 23)

    # ── Introduce realistic failure modes ─────────────────────────────────
    # 1. Flaky test (35 % chance of 1-3 test failures)
    flaky = random.random() < 0.35
    # 2. Dependency error spike
    dep_spike = random.random() < 0.20
    # 3. Resource pressure
    resource_pressure = random.random() < 0.15
    # 4. Large PR with many changes
    big_pr = random.random() < 0.10

    tests_total = random.randint(8, 12)
    if flaky:
        tests_failed = random.randint(1, 3)
    else:
        tests_failed = 0
    tests_passed = tests_total - tests_failed

    test_coverage_pct = _clamp(
        random.gauss(82, 8) - (tests_failed * 3), 30, 100
    )

    test_duration_sec = _clamp(
        random.gauss(25, 6) + (tests_failed * 4), 5, 120
    )

    build_duration_sec = _clamp(
        random.gauss(55, 12) + (20 if big_pr else 0), 15, 300
    )

    dependency_errors = 0
    if dep_spike:
        dependency_errors = random.randint(1, 5)

    lint_warnings = random.randint(0, 10) if branch != "main" else random.randint(0, 3)

    num_files_changed = random.randint(1, 5) if not big_pr else random.randint(15, 50)
    num_commits = random.randint(1, 3) if not big_pr else random.randint(5, 20)

    image_size_mb = _clamp(random.gauss(280, 40), 100, 600)

    cpu_usage_pct = _clamp(
        random.gauss(55, 15) + (20 if resource_pressure else 0), 10, 100
    )
    memory_usage_pct = _clamp(
        random.gauss(60, 12) + (20 if resource_pressure else 0), 20, 100
    )

    # ── Label: failure probability model ──────────────────────────────────
    failure_score = 0.0

    failure_score += tests_failed * 0.35
    failure_score += dependency_errors * 0.30
    if test_coverage_pct < 60:
        failure_score += 0.25
    if lint_warnings > 7:
        failure_score += 0.15
    if previous_failed:
        failure_score += 0.20
    if resource_pressure:
        failure_score += 0.20
    if big_pr:
        failure_score += 0.15
    if build_duration_sec > 180:
        failure_score += 0.15
    if hour_of_day < 6 or hour_of_day > 22:
        failure_score += 0.10
    if branch == "feature":
        failure_score += 0.10

    # Add noise
    failure_score += random.gauss(0, 0.08)

    outcome = 1 if failure_score > 0.55 else 0

    return {
        "run_id": run_id,
        "branch": branch,
        "day_of_week": day_of_week,
        "hour_of_day": hour_of_day,
        "tests_passed": tests_passed,
        "tests_failed": tests_failed,
        "test_coverage_pct": round(test_coverage_pct, 2),
        "test_duration_sec": round(test_duration_sec, 2),
        "build_duration_sec": round(build_duration_sec, 2),
        "dependency_errors": dependency_errors,
        "lint_warnings": lint_warnings,
        "previous_run_failed": int(previous_failed),
        "num_files_changed": num_files_changed,
        "num_commits": num_commits,
        "image_size_mb": round(image_size_mb, 2),
        "cpu_usage_pct": round(cpu_usage_pct, 2),
        "memory_usage_pct": round(memory_usage_pct, 2),
        "outcome": outcome,
    }


def generate(n: int = N_ROWS, path: str = OUTPUT_PATH) -> None:
    rows = []
    previous_failed = False

    for i in range(1, n + 1):
        row = _generate_row(run_id=i, previous_failed=previous_failed)
        rows.append(row)
        previous_failed = bool(row["outcome"])

    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    failures = sum(r["outcome"] for r in rows)
    print(f"✅  Dataset written → {path}")
    print(f"   Rows    : {n}")
    print(f"   Failures: {failures} ({failures/n*100:.1f} %)")
    print(f"   Successes: {n - failures} ({(n-failures)/n*100:.1f} %)")


if __name__ == "__main__":
    generate()
