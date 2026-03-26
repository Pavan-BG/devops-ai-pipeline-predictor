"""
data_preprocessing.py
──────────────────────
Loads the raw pipeline log CSV, cleans it, engineers features,
and returns train/test splits ready for model training.

Usage (from project root):
    from ml_model.data_preprocessing import load_and_preprocess
    X_train, X_test, y_train, y_test, preprocessor = load_and_preprocess()
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

DEFAULT_DATA_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "pipeline_logs_dataset.csv"
)


# ── Feature definitions ────────────────────────────────────────────────────

NUMERIC_FEATURES = [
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
]

CATEGORICAL_FEATURES = ["branch"]

TARGET = "outcome"
DROP_COLS = ["run_id"]


# ── Engineering helpers ────────────────────────────────────────────────────

def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features that improve predictive power."""
    df = df.copy()

    # Failure rate of tests (proportion)
    total_tests = df["tests_passed"] + df["tests_failed"]
    df["test_failure_rate"] = np.where(
        total_tests > 0, df["tests_failed"] / total_tests, 0.0
    )

    # Coverage × failure rate interaction
    df["coverage_x_failure"] = df["test_coverage_pct"] * df["test_failure_rate"]

    # Weekend flag
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Off-hours flag (before 7am or after 9pm)
    df["is_off_hours"] = (
        (df["hour_of_day"] < 7) | (df["hour_of_day"] > 21)
    ).astype(int)

    # Total pipeline duration
    df["total_duration_sec"] = df["test_duration_sec"] + df["build_duration_sec"]

    # Problem indicator: any errors or failed tests
    df["has_any_issue"] = (
        (df["tests_failed"] > 0) | (df["dependency_errors"] > 0)
    ).astype(int)

    return df


def load_and_preprocess(
    data_path: str = DEFAULT_DATA_PATH,
    test_size: float = 0.20,
    random_state: int = 42,
):
    """
    Load CSV → engineer features → build preprocessor → split.

    Returns
    -------
    X_train, X_test : pd.DataFrame
    y_train, y_test : pd.Series
    preprocessor    : fitted ColumnTransformer (save alongside model)
    feature_names   : list[str]  (after one-hot expansion)
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Dataset not found at {data_path}.\n"
            "Run:  python data/generate_dataset.py  first."
        )

    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} rows from {data_path}")

    # Drop irrelevant columns
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    # Feature engineering
    df = _engineer_features(df)

    # Collect all numeric features (including engineered ones)
    all_numeric = NUMERIC_FEATURES + [
        "test_failure_rate",
        "coverage_x_failure",
        "is_weekend",
        "is_off_hours",
        "total_duration_sec",
        "has_any_issue",
    ]
    # Keep only columns that exist
    all_numeric = [c for c in all_numeric if c in df.columns]

    X = df[all_numeric + CATEGORICAL_FEATURES]
    y = df[TARGET]

    print(f"Class distribution:\n{y.value_counts(normalize=True).round(3)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # ── Preprocessor ──────────────────────────────────────────────────────
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, all_numeric),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    preprocessor.fit(X_train)

    # Derive feature names for explainability
    cat_names = preprocessor.named_transformers_["cat"]["onehot"].get_feature_names_out(
        CATEGORICAL_FEATURES
    ).tolist()
    feature_names = all_numeric + cat_names

    return X_train, X_test, y_train, y_test, preprocessor, feature_names


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, prep, names = load_and_preprocess()
    print(f"\nTrain shape : {X_train.shape}")
    print(f"Test shape  : {X_test.shape}")
    print(f"Features ({len(names)}):", names)
