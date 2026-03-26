"""
prometheus_exporter.py
───────────────────────
A lightweight Prometheus push-gateway client that publishes pipeline
stage metrics during each CI/CD run.

In GitHub Actions it is called as a shell step:
    python monitoring/prometheus_exporter.py --stage build --duration 42 --status 0

Locally it also runs as a Prometheus HTTP exporter on port 8000,
scraped by the Prometheus container defined in docker-compose.yml.
"""
from __future__ import annotations

import argparse
import http.server
import os
import time
import threading
from typing import Optional

# ── Prometheus client (optional — gracefully degraded if not installed) ────────
try:
    from prometheus_client import (
        CollectorRegistry,
        Counter,
        Gauge,
        Histogram,
        push_to_gateway,
        start_http_server,
        REGISTRY,
    )
    _PROMETHEUS_AVAILABLE = True
except ImportError:
    _PROMETHEUS_AVAILABLE = False
    print("⚠️  prometheus_client not installed. Metrics will be printed only.")
    print("   Install: pip install prometheus-client")


PUSHGATEWAY_URL = os.getenv("PUSHGATEWAY_URL", "http://localhost:9091")
EXPORTER_PORT = int(os.getenv("PROMETHEUS_EXPORTER_PORT", "8000"))
JOB_NAME = "cicd_pipeline"


class PipelineMetrics:
    """Wrapper around Prometheus metrics for CI/CD pipeline stages."""

    def __init__(self):
        if not _PROMETHEUS_AVAILABLE:
            return

        self.registry = CollectorRegistry()

        self.build_duration = Gauge(
            "cicd_build_duration_seconds",
            "Duration of the build stage in seconds",
            ["branch", "stage"],
            registry=self.registry,
        )
        self.test_duration = Gauge(
            "cicd_test_duration_seconds",
            "Duration of the test stage in seconds",
            ["branch"],
            registry=self.registry,
        )
        self.tests_passed = Gauge(
            "cicd_tests_passed_total",
            "Number of tests that passed",
            ["branch"],
            registry=self.registry,
        )
        self.tests_failed = Gauge(
            "cicd_tests_failed_total",
            "Number of tests that failed",
            ["branch"],
            registry=self.registry,
        )
        self.test_coverage = Gauge(
            "cicd_test_coverage_percent",
            "Test coverage percentage",
            ["branch"],
            registry=self.registry,
        )
        self.failure_probability = Gauge(
            "cicd_failure_probability",
            "ML-predicted failure probability for current run",
            ["branch"],
            registry=self.registry,
        )
        self.pipeline_runs_total = Counter(
            "cicd_pipeline_runs_total",
            "Total pipeline runs",
            ["branch", "outcome"],
            registry=self.registry,
        )
        self.dependency_errors = Gauge(
            "cicd_dependency_errors_total",
            "Number of dependency resolution errors",
            ["branch"],
            registry=self.registry,
        )

    def record_stage(
        self,
        stage: str,
        duration: float,
        status: int,
        branch: str = "main",
        tests_passed: int = 0,
        tests_failed: int = 0,
        coverage: float = 0.0,
        dependency_errors: int = 0,
        failure_prob: float = 0.0,
    ) -> None:
        """Record metrics for a completed pipeline stage."""
        print(f"\n── Prometheus Metrics [{stage}] ────────────────────────")
        print(f"  branch            : {branch}")
        print(f"  duration_seconds  : {duration}")
        print(f"  exit_status       : {status}")
        print(f"  tests_passed      : {tests_passed}")
        print(f"  tests_failed      : {tests_failed}")
        print(f"  coverage_pct      : {coverage}")
        print(f"  dependency_errors : {dependency_errors}")
        print(f"  failure_prob      : {failure_prob}")

        if not _PROMETHEUS_AVAILABLE:
            return

        if stage == "test":
            self.test_duration.labels(branch=branch).set(duration)
            self.tests_passed.labels(branch=branch).set(tests_passed)
            self.tests_failed.labels(branch=branch).set(tests_failed)
            self.test_coverage.labels(branch=branch).set(coverage)
            self.dependency_errors.labels(branch=branch).set(dependency_errors)
        else:
            self.build_duration.labels(branch=branch, stage=stage).set(duration)

        if failure_prob > 0:
            self.failure_probability.labels(branch=branch).set(failure_prob)

        outcome = "success" if status == 0 else "failure"
        self.pipeline_runs_total.labels(branch=branch, outcome=outcome).inc()

        try:
            push_to_gateway(
                PUSHGATEWAY_URL,
                job=JOB_NAME,
                registry=self.registry,
            )
            print(f"  ✅ Pushed to Prometheus Pushgateway ({PUSHGATEWAY_URL})")
        except Exception as exc:
            print(f"  ⚠️  Could not push to Pushgateway: {exc}")
            print("     (This is OK in GitHub Actions without a running Pushgateway)")


def start_local_exporter(port: int = EXPORTER_PORT) -> None:
    """Start a local HTTP exporter — used when running Docker Compose locally."""
    if not _PROMETHEUS_AVAILABLE:
        print("Cannot start exporter — prometheus_client not installed.")
        return

    print(f"Starting Prometheus exporter on http://0.0.0.0:{port}/metrics")
    start_http_server(port)

    # Expose some static metrics while the server runs
    failure_prob_gauge = Gauge(
        "cicd_live_failure_probability",
        "Live ML failure probability (updated by prediction API)",
    )
    while True:
        time.sleep(15)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pipeline Prometheus Exporter")
    p.add_argument("--stage", default="build", help="Pipeline stage name")
    p.add_argument("--duration", type=float, default=0.0, help="Stage duration (s)")
    p.add_argument("--status", type=int, default=0, help="Exit code (0=success)")
    p.add_argument("--branch", default="main", help="Git branch")
    p.add_argument("--tests-passed", type=int, default=0)
    p.add_argument("--tests-failed", type=int, default=0)
    p.add_argument("--coverage", type=float, default=0.0)
    p.add_argument("--dependency-errors", type=int, default=0)
    p.add_argument("--failure-prob", type=float, default=0.0)
    p.add_argument("--serve", action="store_true", help="Run as HTTP exporter")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    metrics = PipelineMetrics()

    if args.serve:
        start_local_exporter()
    else:
        metrics.record_stage(
            stage=args.stage,
            duration=args.duration,
            status=args.status,
            branch=args.branch,
            tests_passed=args.tests_passed,
            tests_failed=args.tests_failed,
            coverage=args.coverage,
            dependency_errors=args.dependency_errors,
            failure_prob=args.failure_prob,
        )
