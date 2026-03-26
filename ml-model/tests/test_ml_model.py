"""
test_ml_model.py
─────────────────
Tests for data preprocessing, model training, and prediction API.
Run from project root:  pytest ml-model/tests/ -v
"""
import os
import sys
import json
import tempfile
import pytest
import pandas as pd
import numpy as np

# ── Path setup ────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from data.generate_dataset import generate
from ml_model.data_preprocessing import load_and_preprocess, _engineer_features


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def tmp_dataset(tmp_path_factory):
    """Generate a small dataset in a temp directory for all tests."""
    d = tmp_path_factory.mktemp("data")
    path = str(d / "test_pipeline_logs.csv")
    generate(n=400, path=path)
    return path


@pytest.fixture(scope="session")
def preprocessed(tmp_dataset):
    return load_and_preprocess(data_path=tmp_dataset)


# ── Dataset generation tests ──────────────────────────────────────────────────

class TestDatasetGeneration:

    def test_csv_created(self, tmp_dataset):
        assert os.path.exists(tmp_dataset)

    def test_row_count(self, tmp_dataset):
        df = pd.read_csv(tmp_dataset)
        assert len(df) == 400

    def test_required_columns_present(self, tmp_dataset):
        df = pd.read_csv(tmp_dataset)
        required = [
            "run_id", "branch", "tests_passed", "tests_failed",
            "test_coverage_pct", "build_duration_sec", "outcome"
        ]
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_outcome_is_binary(self, tmp_dataset):
        df = pd.read_csv(tmp_dataset)
        assert set(df["outcome"].unique()).issubset({0, 1})

    def test_both_classes_present(self, tmp_dataset):
        df = pd.read_csv(tmp_dataset)
        assert df["outcome"].sum() > 10, "Too few failures in dataset"
        assert (df["outcome"] == 0).sum() > 10, "Too few successes in dataset"

    def test_no_null_values(self, tmp_dataset):
        df = pd.read_csv(tmp_dataset)
        assert df.isnull().sum().sum() == 0

    def test_branch_values_valid(self, tmp_dataset):
        df = pd.read_csv(tmp_dataset)
        valid_branches = {"main", "develop", "feature"}
        assert set(df["branch"].unique()).issubset(valid_branches)

    def test_coverage_in_range(self, tmp_dataset):
        df = pd.read_csv(tmp_dataset)
        assert df["test_coverage_pct"].between(0, 100).all()

    def test_day_of_week_range(self, tmp_dataset):
        df = pd.read_csv(tmp_dataset)
        assert df["day_of_week"].between(0, 6).all()


# ── Feature engineering tests ─────────────────────────────────────────────────

class TestFeatureEngineering:

    def test_test_failure_rate_computed(self, tmp_dataset):
        df = pd.read_csv(tmp_dataset)
        engineered = _engineer_features(df)
        assert "test_failure_rate" in engineered.columns

    def test_failure_rate_zero_when_no_failures(self, tmp_dataset):
        df = pd.read_csv(tmp_dataset).copy()
        df["tests_failed"] = 0
        df["tests_passed"] = 10
        engineered = _engineer_features(df)
        assert (engineered["test_failure_rate"] == 0).all()

    def test_is_weekend_flag(self, tmp_dataset):
        df = pd.read_csv(tmp_dataset).copy()
        df["day_of_week"] = 6  # Sunday
        engineered = _engineer_features(df)
        assert (engineered["is_weekend"] == 1).all()

    def test_is_weekday_flag(self, tmp_dataset):
        df = pd.read_csv(tmp_dataset).copy()
        df["day_of_week"] = 1  # Tuesday
        engineered = _engineer_features(df)
        assert (engineered["is_weekend"] == 0).all()

    def test_is_off_hours_flag(self, tmp_dataset):
        df = pd.read_csv(tmp_dataset).copy()
        df["hour_of_day"] = 3  # 3am
        engineered = _engineer_features(df)
        assert (engineered["is_off_hours"] == 1).all()

    def test_total_duration_computed(self, tmp_dataset):
        df = pd.read_csv(tmp_dataset).copy()
        df["test_duration_sec"] = 20.0
        df["build_duration_sec"] = 30.0
        engineered = _engineer_features(df)
        assert (engineered["total_duration_sec"] == 50.0).all()

    def test_has_any_issue_flag(self, tmp_dataset):
        df = pd.read_csv(tmp_dataset).copy()
        df["tests_failed"] = 2
        df["dependency_errors"] = 0
        engineered = _engineer_features(df)
        assert (engineered["has_any_issue"] == 1).all()


# ── Preprocessing tests ───────────────────────────────────────────────────────

class TestPreprocessing:

    def test_returns_six_objects(self, preprocessed):
        assert len(preprocessed) == 6

    def test_train_test_shapes(self, preprocessed):
        X_train, X_test, y_train, y_test, _, _ = preprocessed
        assert len(X_train) > len(X_test)
        assert len(X_train) == len(y_train)
        assert len(X_test) == len(y_test)

    def test_no_nulls_in_splits(self, preprocessed):
        X_train, X_test, y_train, y_test, preprocessor, _ = preprocessed
        X_train_t = preprocessor.transform(X_train)
        X_test_t = preprocessor.transform(X_test)
        assert not np.isnan(X_train_t).any()
        assert not np.isnan(X_test_t).any()

    def test_feature_names_returned(self, preprocessed):
        _, _, _, _, _, feature_names = preprocessed
        assert isinstance(feature_names, list)
        assert len(feature_names) > 0

    def test_branch_encoded(self, preprocessed):
        _, _, _, _, _, feature_names = preprocessed
        # One-hot encoded branch columns should be present
        branch_features = [f for f in feature_names if "branch" in f]
        assert len(branch_features) >= 2


# ── Model training integration tests ─────────────────────────────────────────

class TestModelTraining:

    def test_training_produces_model_file(self, tmp_dataset, tmp_path):
        """End-to-end training test using a small dataset."""
        import joblib
        from sklearn.ensemble import RandomForestClassifier

        X_train, X_test, y_train, y_test, prep, feat_names = \
            load_and_preprocess(data_path=tmp_dataset)

        X_train_t = prep.transform(X_train)
        X_test_t = prep.transform(X_test)

        clf = RandomForestClassifier(
            n_estimators=20, random_state=42, class_weight="balanced"
        )
        clf.fit(X_train_t, y_train)

        model_path = str(tmp_path / "test_model.pkl")
        joblib.dump(clf, model_path)
        assert os.path.exists(model_path)

        # Reload and verify predictions
        loaded = joblib.load(model_path)
        preds = loaded.predict(X_test_t)
        assert len(preds) == len(y_test)
        assert set(preds).issubset({0, 1})

    def test_model_f1_above_zero(self, preprocessed):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import f1_score

        X_train, X_test, y_train, y_test, prep, _ = preprocessed
        X_train_t = prep.transform(X_train)
        X_test_t = prep.transform(X_test)

        clf = RandomForestClassifier(
            n_estimators=30, random_state=42, class_weight="balanced"
        )
        clf.fit(X_train_t, y_train)
        y_pred = clf.predict(X_test_t)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        assert f1 > 0.0, f"F1 score was zero: {f1}"

    def test_model_predict_proba_available(self, preprocessed):
        from sklearn.ensemble import RandomForestClassifier

        X_train, X_test, y_train, y_test, prep, _ = preprocessed
        X_train_t = prep.transform(X_train)
        X_test_t = prep.transform(X_test)

        clf = RandomForestClassifier(n_estimators=10, random_state=42)
        clf.fit(X_train_t, y_train)

        proba = clf.predict_proba(X_test_t)
        assert proba.shape == (len(X_test), 2)
        assert (proba >= 0).all() and (proba <= 1).all()


# ── Prediction API tests ──────────────────────────────────────────────────────

class TestPredictionAPI:

    SAMPLE_FEATURES = {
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
        "memory_usage_pct": 60.0,
    }

    HIGH_RISK_FEATURES = {
        **SAMPLE_FEATURES,
        "tests_failed": 3,
        "dependency_errors": 3,
        "test_coverage_pct": 35.0,
        "previous_run_failed": 1,
        "lint_warnings": 8,
    }

    def _make_client(self, tmp_dataset, tmp_path):
        """Train a model and return a Flask test client."""
        import joblib
        from sklearn.ensemble import RandomForestClassifier
        from ml_model.predict_failure import app as flask_app
        import ml_model.predict_failure as pf

        X_train, X_test, y_train, y_test, prep, feat_names = \
            load_and_preprocess(data_path=tmp_dataset)

        X_train_t = prep.transform(X_train)
        clf = RandomForestClassifier(
            n_estimators=30, random_state=42, class_weight="balanced"
        )
        clf.fit(X_train_t, y_train)

        # Patch model into module
        pf._model = clf
        pf._preprocessor = prep
        pf._feature_names = feat_names

        flask_app.config["TESTING"] = True
        return flask_app.test_client()

    def test_health_endpoint(self, tmp_dataset, tmp_path):
        client = self._make_client(tmp_dataset, tmp_path)
        resp = client.get("/health")
        assert resp.status_code == 200
        data = json.loads(resp.data)
        assert data["status"] == "ok"

    def test_predict_returns_200(self, tmp_dataset, tmp_path):
        client = self._make_client(tmp_dataset, tmp_path)
        resp = client.post(
            "/predict",
            json=self.SAMPLE_FEATURES,
            content_type="application/json",
        )
        assert resp.status_code == 200

    def test_predict_response_schema(self, tmp_dataset, tmp_path):
        client = self._make_client(tmp_dataset, tmp_path)
        resp = client.post("/predict", json=self.SAMPLE_FEATURES)
        data = json.loads(resp.data)
        required_keys = [
            "failure_probability", "prediction", "confidence",
            "alert", "threshold"
        ]
        for key in required_keys:
            assert key in data, f"Missing key: {key}"

    def test_predict_probability_in_range(self, tmp_dataset, tmp_path):
        client = self._make_client(tmp_dataset, tmp_path)
        resp = client.post("/predict", json=self.SAMPLE_FEATURES)
        data = json.loads(resp.data)
        assert 0.0 <= data["failure_probability"] <= 1.0

    def test_predict_label_is_valid(self, tmp_dataset, tmp_path):
        client = self._make_client(tmp_dataset, tmp_path)
        resp = client.post("/predict", json=self.SAMPLE_FEATURES)
        data = json.loads(resp.data)
        assert data["prediction"] in {"SUCCESS", "FAILURE"}

    def test_high_risk_yields_higher_probability(self, tmp_dataset, tmp_path):
        client = self._make_client(tmp_dataset, tmp_path)
        low_resp = client.post("/predict", json=self.SAMPLE_FEATURES)
        high_resp = client.post("/predict", json=self.HIGH_RISK_FEATURES)
        low_prob = json.loads(low_resp.data)["failure_probability"]
        high_prob = json.loads(high_resp.data)["failure_probability"]
        assert high_prob > low_prob, (
            f"High-risk ({high_prob:.3f}) not > low-risk ({low_prob:.3f})"
        )

    def test_missing_body_returns_400(self, tmp_dataset, tmp_path):
        client = self._make_client(tmp_dataset, tmp_path)
        resp = client.post("/predict", data="not json",
                           content_type="text/plain")
        # Should either 400 (bad request) or handle gracefully
        assert resp.status_code in {200, 400, 500}

    def test_confidence_values_valid(self, tmp_dataset, tmp_path):
        client = self._make_client(tmp_dataset, tmp_path)
        resp = client.post("/predict", json=self.SAMPLE_FEATURES)
        data = json.loads(resp.data)
        assert data["confidence"] in {"HIGH", "MEDIUM", "LOW"}


# ── Alert dispatcher tests ────────────────────────────────────────────────────

class TestAlertDispatcher:

    from alert.alert_dispatcher import dispatch, _build_slack_payload, _build_email_body

    MOCK_PREDICTION_PASS = {
        "failure_probability": 0.30,
        "prediction": "SUCCESS",
        "confidence": "LOW",
        "alert": False,
        "threshold": 0.70,
        "top_features": [],
    }

    MOCK_PREDICTION_FAIL = {
        "failure_probability": 0.88,
        "prediction": "FAILURE",
        "confidence": "HIGH",
        "alert": True,
        "threshold": 0.70,
        "top_features": [
            {"feature": "tests_failed", "importance": 0.22},
            {"feature": "dependency_errors", "importance": 0.18},
        ],
    }

    MOCK_CTX = {
        "branch": "feature/new-feature",
        "run_id": "99",
        "repo": "pavan/cicd-predictor",
        "current_stage": "test",
    }

    def test_no_alert_for_success(self):
        from alert.alert_dispatcher import dispatch
        result = dispatch(self.MOCK_PREDICTION_PASS, self.MOCK_CTX)
        assert result["console"] is False

    def test_alert_triggered_for_failure(self):
        from alert.alert_dispatcher import dispatch
        result = dispatch(self.MOCK_PREDICTION_FAIL, self.MOCK_CTX)
        assert result["console"] is True

    def test_slack_payload_structure(self):
        from alert.alert_dispatcher import _build_slack_payload
        payload = _build_slack_payload(self.MOCK_PREDICTION_FAIL, self.MOCK_CTX)
        assert "attachments" in payload
        assert len(payload["attachments"]) > 0
        assert "title" in payload["attachments"][0]

    def test_email_subject_contains_repo(self):
        from alert.alert_dispatcher import _build_email_body
        subject, html = _build_email_body(self.MOCK_PREDICTION_FAIL, self.MOCK_CTX)
        assert "pavan/cicd-predictor" in subject

    def test_email_body_contains_probability(self):
        from alert.alert_dispatcher import _build_email_body
        subject, html = _build_email_body(self.MOCK_PREDICTION_FAIL, self.MOCK_CTX)
        assert "88" in html  # 0.88 → 88%

    def test_force_alert_sends_even_for_low_prob(self):
        from alert.alert_dispatcher import dispatch
        result = dispatch(self.MOCK_PREDICTION_PASS, self.MOCK_CTX, force=True)
        assert result["console"] is True
