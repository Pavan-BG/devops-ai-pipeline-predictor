"""
run_prediction_in_ci.py
────────────────────────
This script runs as a GitHub Actions step.
It reads pipeline metrics from environment variables,
calls the ML prediction logic, and dispatches alerts.

All imports are self-contained — no running server needed.
"""
import json
import os
import sys
import datetime

_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.abspath(_ROOT))
sys.path.insert(0, os.path.abspath(os.path.join(_ROOT, "ml-model")))
sys.path.insert(0, os.path.abspath(os.path.join(_ROOT, "alert")))

from predict_failure import predict
from alert_dispatcher import dispatch

# ── Read pipeline context from env vars set by GitHub Actions ─────────────────
def _env_float(key: str, default: float = 0.0) -> float:
    try:
        return float(os.environ.get(key, default))
    except (ValueError, TypeError):
        return default


def _env_int(key: str, default: int = 0) -> int:
    try:
        return int(os.environ.get(key, default))
    except (ValueError, TypeError):
        return default


def _env_str(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


def main() -> int:
    now = datetime.datetime.now(datetime.timezone.utc)
    branch = _env_str("BRANCH", "main")

    features = {
        "branch": branch,
        "day_of_week": now.weekday(),
        "hour_of_day": now.hour,
        "tests_passed": _env_int("TESTS_PASSED", 10),
        "tests_failed": _env_int("TESTS_FAILED", 0),
        "test_coverage_pct": _env_float("TEST_COVERAGE", 80.0),
        "test_duration_sec": _env_float("TEST_DURATION", 25.0),
        "build_duration_sec": _env_float("BUILD_DURATION", 55.0),
        "dependency_errors": _env_int("DEPENDENCY_ERRORS", 0),
        "lint_warnings": _env_int("LINT_WARNINGS", 0),
        "previous_run_failed": _env_int("PREVIOUS_RUN_FAILED", 0),
        "num_files_changed": _env_int("NUM_FILES_CHANGED", 3),
        "num_commits": _env_int("NUM_COMMITS", 1),
        "image_size_mb": _env_float("IMAGE_SIZE_MB", 280.0),
        "cpu_usage_pct": _env_float("CPU_USAGE_PCT", 55.0),
        "memory_usage_pct": _env_float("MEMORY_USAGE_PCT", 60.0),
    }

    pipeline_ctx = {
        "branch": branch,
        "run_id": os.environ.get("GITHUB_RUN_NUMBER", "?"),
        "repo": os.environ.get("GITHUB_REPOSITORY", "unknown/repo"),
        "current_stage": "predict",
        "sha": os.environ.get("GITHUB_SHA", "")[:8],
    }

    print("\n── Pipeline Metrics ──────────────────────────────────────")
    for k, v in features.items():
        print(f"  {k:<30} {v}")

    try:
        result = predict(features)
    except FileNotFoundError as exc:
        print(f"\n⚠️  {exc}")
        print("Model not trained yet. Skipping prediction in this run.")
        print("Run:  python data/generate_dataset.py && python ml-model/train_model.py")
        return 0  # Don't fail the pipeline just because model isn't trained yet

    print("\n── Prediction Result ─────────────────────────────────────")
    print(json.dumps(result, indent=2))

    # Write to GitHub Actions summary
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "")
    if summary_path:
        prob = result["failure_probability"]
        label = result["prediction"]
        emoji = "🔴" if label == "FAILURE" else "✅"
        with open(summary_path, "a") as f:
            f.write(f"\n## {emoji} ML Failure Prediction\n\n")
            f.write(f"| Metric | Value |\n|--------|-------|\n")
            f.write(f"| Failure Probability | **{prob:.1%}** |\n")
            f.write(f"| Prediction | **{label}** |\n")
            f.write(f"| Confidence | {result['confidence']} |\n")
            f.write(f"| Threshold | {result['threshold']} |\n")
            if result.get("top_features"):
                f.write(f"\n### Top Features\n\n")
                for t in result["top_features"]:
                    f.write(f"- `{t['feature']}`: {t['importance']:.4f}\n")

    # Dispatch alerts
    dispatch(result, pipeline_ctx)

    # Log the run for future training data
    _log_run(features, result, pipeline_ctx)

    # Return 0 always — prediction alert doesn't fail the pipeline step
    # (the actual failure will be caught by test/build steps themselves)
    return 0


def _log_run(features: dict, result: dict, ctx: dict) -> None:
    """Append this run to the dataset for retraining."""
    log_path = os.path.join(
        os.path.dirname(__file__), "..", "data", "live_pipeline_runs.csv"
    )
    import csv
    FIELDNAMES = [
        "run_id","branch","day_of_week","hour_of_day","tests_passed","tests_failed",
        "test_coverage_pct","test_duration_sec","build_duration_sec","dependency_errors",
        "lint_warnings","previous_run_failed","num_files_changed","num_commits",
        "image_size_mb","cpu_usage_pct","memory_usage_pct","outcome",
    ]

    row = {**features}
    row["run_id"] = ctx.get("run_id", "?")
    row["outcome"] = 1 if result["prediction"] == "FAILURE" else 0

    file_exists = os.path.exists(log_path)
    with open(log_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    sys.exit(main())
