"""
predict_failure.py  +  Flask REST API
───────────────────────────────────────
Loads the serialised model and exposes two interfaces:

1. Python function  predict(features: dict) → dict
   — used by the GitHub Actions step and unit tests.

2. Flask REST API   POST /predict
   — called mid-pipeline by the CI/CD workflow to get a real-time
     failure probability score.

Run the API server:
    python ml-model/predict_failure.py          (development)
    gunicorn ml-model.predict_failure:app       (production)
"""
from __future__ import annotations

import json
import os
import sys
import logging

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
)
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_HERE, "best_model.pkl")
PREPROCESSOR_PATH = os.path.join(_HERE, "preprocessor.pkl")
METRICS_PATH = os.path.join(_HERE, "model_metrics.json")
FEATURE_IMPORTANCE_PATH = os.path.join(_HERE, "feature_importances.json")

FAILURE_THRESHOLD = float(os.getenv("FAILURE_THRESHOLD", "0.70"))

# ── Load artefacts ────────────────────────────────────────────────────────────
_model = None
_preprocessor = None
_feature_names: list[str] = []
_importances: dict = {}


def _load_artefacts() -> None:
    global _model, _preprocessor, _feature_names, _importances

    if not os.path.exists(MODEL_PATH):
        logger.error(
            "Model not found at %s. Run:  python ml-model/train_model.py", MODEL_PATH
        )
        sys.exit(1)

    _model = joblib.load(MODEL_PATH)
    _preprocessor = joblib.load(PREPROCESSOR_PATH)
    logger.info("Model loaded from %s", MODEL_PATH)

    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            metrics = json.load(f)
            _feature_names = metrics.get("feature_names", [])

    if os.path.exists(FEATURE_IMPORTANCE_PATH):
        with open(FEATURE_IMPORTANCE_PATH) as f:
            _importances = json.load(f)


def _engineer(raw: dict) -> pd.DataFrame:
    """Apply the same feature engineering as in data_preprocessing.py."""
    df = pd.DataFrame([raw])

    tests_passed = float(df.get("tests_passed", [0])[0])
    tests_failed = float(df.get("tests_failed", [0])[0])
    total = tests_passed + tests_failed
    df["test_failure_rate"] = tests_failed / total if total > 0 else 0.0
    df["coverage_x_failure"] = (
        df["test_coverage_pct"] * df["test_failure_rate"]
    )
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_off_hours"] = (
        (df["hour_of_day"] < 7) | (df["hour_of_day"] > 21)
    ).astype(int)
    df["total_duration_sec"] = (
        df["test_duration_sec"] + df["build_duration_sec"]
    )
    df["has_any_issue"] = (
        (df["tests_failed"] > 0) | (df["dependency_errors"] > 0)
    ).astype(int)
    return df


def predict(features: dict) -> dict:
    """
    Core prediction function.

    Parameters
    ----------
    features : dict matching the pipeline log schema.

    Returns
    -------
    {
        "failure_probability": float,   # 0–1
        "prediction": str,              # "FAILURE" or "SUCCESS"
        "confidence": str,              # "HIGH" / "MEDIUM" / "LOW"
        "alert": bool,
        "top_features": list[dict],
        "threshold": float,
    }
    """
    _load_artefacts()

    df = _engineer(features)
    X_t = _preprocessor.transform(df)
    prob = float(_model.predict_proba(X_t)[0, 1])

    prediction = "FAILURE" if prob >= FAILURE_THRESHOLD else "SUCCESS"
    alert = prob >= FAILURE_THRESHOLD

    if prob >= 0.85:
        confidence = "HIGH"
    elif prob >= 0.60:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    # Top contributing features
    top_features = []
    if hasattr(_model, "feature_importances_") and _importances:
        top_features = [
            {"feature": k, "importance": round(v, 4)}
            for k, v in list(_importances.items())[:5]
        ]

    return {
        "failure_probability": round(prob, 4),
        "prediction": prediction,
        "confidence": confidence,
        "alert": alert,
        "top_features": top_features,
        "threshold": FAILURE_THRESHOLD,
    }


# ── Flask API ─────────────────────────────────────────────────────────────────
app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "ml-prediction-api"})


@app.route("/predict", methods=["POST"])
def api_predict():
    """
    POST /predict
    Body (JSON):
    {
        "branch": "main",
        "day_of_week": 1,
        "hour_of_day": 14,
        "tests_passed": 10,
        "tests_failed": 0,
        "test_coverage_pct": 85.0,
        "test_duration_sec": 22.0,
        "build_duration_sec": 55.0,
        "dependency_errors": 0,
        "lint_warnings": 1,
        "previous_run_failed": 0,
        "num_files_changed": 3,
        "num_commits": 2,
        "image_size_mb": 280.0,
        "cpu_usage_pct": 55.0,
        "memory_usage_pct": 60.0
    }
    """
    try:
        data = request.get_json(force=True)
        if data is None:
            return jsonify({"error": "Expected JSON body"}), 400

        result = predict(data)
        logger.info(
            "Prediction: prob=%.4f  label=%s  alert=%s",
            result["failure_probability"],
            result["prediction"],
            result["alert"],
        )
        return jsonify(result), 200

    except Exception as exc:
        logger.exception("Prediction error")
        return jsonify({"error": str(exc)}), 500


@app.route("/model-info", methods=["GET"])
def model_info():
    if not os.path.exists(METRICS_PATH):
        return jsonify({"error": "Metrics not found. Train first."}), 404
    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    return jsonify(metrics)


@app.route("/feature-importance", methods=["GET"])
def feature_importance():
    if not os.path.exists(FEATURE_IMPORTANCE_PATH):
        return jsonify({"error": "Feature importance not found. Train first."}), 404
    with open(FEATURE_IMPORTANCE_PATH) as f:
        imp = json.load(f)
    top_n = int(request.args.get("top", 10))
    return jsonify(dict(list(imp.items())[:top_n]))


if __name__ == "__main__":
    _load_artefacts()
    logger.info("Starting ML Prediction API on http://0.0.0.0:5001")
    logger.info("Failure threshold: %.2f", FAILURE_THRESHOLD)
    app.run(host="0.0.0.0", port=5001, debug=False)
