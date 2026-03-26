"""
simulate_pipeline.py
─────────────────────
Simulates multiple CI/CD pipeline runs locally, generating predictions
and showing the alert system in action. Great for demos and testing
without needing GitHub Actions.

Usage:
    python scripts/simulate_pipeline.py --runs 10
    python scripts/simulate_pipeline.py --runs 5 --force-failures
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "ml-model"))
sys.path.insert(0, os.path.join(_ROOT, "alert"))

from predict_failure import predict, _load_artefacts
from alert_dispatcher import dispatch

random.seed(None)  # truly random each run


SCENARIOS = {
    "healthy_main": {
        "branch": "main",
        "tests_passed": 10,
        "tests_failed": 0,
        "test_coverage_pct": 88.0,
        "test_duration_sec": 20.0,
        "build_duration_sec": 50.0,
        "dependency_errors": 0,
        "lint_warnings": 1,
        "previous_run_failed": 0,
        "num_files_changed": 2,
        "num_commits": 1,
        "image_size_mb": 270.0,
        "cpu_usage_pct": 50.0,
        "memory_usage_pct": 55.0,
    },
    "flaky_tests": {
        "branch": "develop",
        "tests_passed": 7,
        "tests_failed": 3,
        "test_coverage_pct": 62.0,
        "test_duration_sec": 45.0,
        "build_duration_sec": 60.0,
        "dependency_errors": 0,
        "lint_warnings": 4,
        "previous_run_failed": 1,
        "num_files_changed": 5,
        "num_commits": 3,
        "image_size_mb": 285.0,
        "cpu_usage_pct": 65.0,
        "memory_usage_pct": 70.0,
    },
    "dependency_crisis": {
        "branch": "feature",
        "tests_passed": 5,
        "tests_failed": 2,
        "test_coverage_pct": 45.0,
        "test_duration_sec": 60.0,
        "build_duration_sec": 120.0,
        "dependency_errors": 4,
        "lint_warnings": 7,
        "previous_run_failed": 1,
        "num_files_changed": 20,
        "num_commits": 12,
        "image_size_mb": 400.0,
        "cpu_usage_pct": 88.0,
        "memory_usage_pct": 85.0,
    },
    "big_merge": {
        "branch": "main",
        "tests_passed": 9,
        "tests_failed": 1,
        "test_coverage_pct": 72.0,
        "test_duration_sec": 38.0,
        "build_duration_sec": 180.0,
        "dependency_errors": 1,
        "lint_warnings": 5,
        "previous_run_failed": 0,
        "num_files_changed": 35,
        "num_commits": 18,
        "image_size_mb": 520.0,
        "cpu_usage_pct": 78.0,
        "memory_usage_pct": 72.0,
    },
}


def random_features(force_failure: bool = False) -> dict:
    now = datetime.now(timezone.utc)
    base = {
        "branch": random.choices(["main", "develop", "feature"], weights=[50, 30, 20])[0],
        "day_of_week": now.weekday(),
        "hour_of_day": now.hour,
        "tests_passed": random.randint(7, 12),
        "tests_failed": random.randint(2, 4) if force_failure else random.randint(0, 2),
        "test_coverage_pct": random.uniform(35, 55) if force_failure else random.uniform(65, 95),
        "test_duration_sec": random.uniform(15, 80),
        "build_duration_sec": random.uniform(30, 180),
        "dependency_errors": random.randint(2, 5) if force_failure else random.randint(0, 1),
        "lint_warnings": random.randint(5, 10) if force_failure else random.randint(0, 4),
        "previous_run_failed": 1 if force_failure else random.randint(0, 1),
        "num_files_changed": random.randint(1, 10),
        "num_commits": random.randint(1, 6),
        "image_size_mb": random.uniform(200, 500),
        "cpu_usage_pct": random.uniform(40, 95),
        "memory_usage_pct": random.uniform(40, 90),
    }
    return base


def run_simulation(n_runs: int, force_failures: bool, use_scenarios: bool) -> None:
    print("\n" + "═" * 65)
    print("  🚀  CI/CD Pipeline Failure Predictor — Local Simulation")
    print("═" * 65)

    _load_artefacts()

    results_summary = []

    for i in range(1, n_runs + 1):
        print(f"\n{'─'*65}")
        print(f"  RUN #{i:03d}   {datetime.now().strftime('%H:%M:%S')}")
        print(f"{'─'*65}")

        if use_scenarios:
            scenario_name = random.choice(list(SCENARIOS.keys()))
            features = SCENARIOS[scenario_name].copy()
            now = datetime.now(timezone.utc)
            features["day_of_week"] = now.weekday()
            features["hour_of_day"] = now.hour
            print(f"  Scenario: {scenario_name}")
        else:
            features = random_features(force_failure=force_failures and random.random() < 0.6)

        for k, v in features.items():
            print(f"  {k:<30} {v}")

        try:
            result = predict(features)
        except FileNotFoundError:
            print("\n❌  Model not trained. Run setup first:")
            print("   python data/generate_dataset.py")
            print("   python ml-model/train_model.py")
            sys.exit(1)

        prob = result["failure_probability"]
        label = result["prediction"]
        conf = result["confidence"]

        bar_len = int(prob * 30)
        bar = "█" * bar_len + "░" * (30 - bar_len)

        print(f"\n  ┌── Prediction ──────────────────────────────────┐")
        print(f"  │  Prob     [{bar}] {prob:.1%}   │")
        print(f"  │  Label    {label:<20} Conf: {conf:<10}│")
        print(f"  └────────────────────────────────────────────────┘")

        ctx = {
            "branch": features.get("branch", "unknown"),
            "run_id": str(i),
            "repo": "pavan/devops-ai-pipeline-predictor",
            "current_stage": "simulate",
        }
        dispatch(result, ctx)

        results_summary.append({
            "run": i,
            "branch": features.get("branch"),
            "probability": prob,
            "label": label,
            "alerted": result["alert"],
        })

        if i < n_runs:
            time.sleep(0.5)

    # ── Summary ────────────────────────────────────────────────────────────
    print("\n" + "═" * 65)
    print("  📊  SIMULATION SUMMARY")
    print("═" * 65)
    total = len(results_summary)
    failures = sum(1 for r in results_summary if r["label"] == "FAILURE")
    alerted = sum(1 for r in results_summary if r["alerted"])
    avg_prob = sum(r["probability"] for r in results_summary) / total

    print(f"  Total runs       : {total}")
    print(f"  Predicted failure: {failures} ({failures/total:.0%})")
    print(f"  Alerts sent      : {alerted}")
    print(f"  Avg probability  : {avg_prob:.3f}")
    print("═" * 65 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Simulate CI/CD pipeline runs")
    parser.add_argument("--runs", type=int, default=5, help="Number of runs to simulate")
    parser.add_argument("--force-failures", action="store_true",
                        help="Bias simulation toward failure conditions")
    parser.add_argument("--scenarios", action="store_true",
                        help="Use pre-defined failure scenarios instead of random")
    args = parser.parse_args()
    run_simulation(args.runs, args.force_failures, args.scenarios)


if __name__ == "__main__":
    main()
