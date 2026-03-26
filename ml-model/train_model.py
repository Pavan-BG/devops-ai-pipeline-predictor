"""
train_model.py
───────────────
Trains Random Forest, Logistic Regression, and Gradient Boosting classifiers
on the pipeline log dataset. Evaluates each with cross-validation, selects
the best by F1-score, and serialises the winner alongside its preprocessor.

Run from project root:
    python ml-model/train_model.py
"""
import os
import sys
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(__file__))
from data_preprocessing import load_and_preprocess

# ── Output paths ──────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "ml-model")
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "model_metrics.json")
FEATURE_IMPORTANCE_PATH = os.path.join(MODEL_DIR, "feature_importances.json")

RANDOM_SEED = 42
CV_FOLDS = 5

# ── Candidate algorithms ──────────────────────────────────────────────────────
CANDIDATES = {
    "random_forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    ),
    "logistic_regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=RANDOM_SEED,
    ),
    "gradient_boosting": GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.08,
        max_depth=5,
        subsample=0.8,
        random_state=RANDOM_SEED,
    ),
}


def _banner(text: str) -> None:
    line = "─" * 60
    print(f"\n{line}\n  {text}\n{line}")


def train_and_evaluate() -> None:
    _banner("Loading & preprocessing data")
    X_train, X_test, y_train, y_test, preprocessor, feature_names = (
        load_and_preprocess()
    )

    X_train_t = preprocessor.transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    results = {}
    trained_models = {}

    _banner("Training & cross-validating candidates")

    for name, clf in CANDIDATES.items():
        print(f"\n▸  {name}")

        # Cross-validation on training set
        cv_f1 = cross_val_score(
            clf, X_train_t, y_train, cv=cv, scoring="f1", n_jobs=-1
        )
        cv_auc = cross_val_score(
            clf, X_train_t, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
        )
        print(
            f"   CV F1-score : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}"
        )
        print(
            f"   CV AUC-ROC  : {cv_auc.mean():.4f} ± {cv_auc.std():.4f}"
        )

        # Fit on full training data
        clf.fit(X_train_t, y_train)
        trained_models[name] = clf

        # Evaluate on held-out test set
        y_pred = clf.predict(X_test_t)
        y_prob = (
            clf.predict_proba(X_test_t)[:, 1]
            if hasattr(clf, "predict_proba")
            else None
        )

        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob) if y_prob is not None else None
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)

        print(f"   Test F1     : {f1:.4f}")
        print(f"   Test AUC    : {auc:.4f}" if auc else "   Test AUC    : N/A")
        print(f"   Precision   : {precision:.4f}  |  Recall: {recall:.4f}")

        results[name] = {
            "cv_f1_mean": float(cv_f1.mean()),
            "cv_f1_std": float(cv_f1.std()),
            "cv_auc_mean": float(cv_auc.mean()),
            "cv_auc_std": float(cv_auc.std()),
            "test_f1": float(f1),
            "test_auc": float(auc) if auc else None,
            "test_precision": float(precision),
            "test_recall": float(recall),
        }

    # ── Select best model ──────────────────────────────────────────────────
    _banner("Model selection")
    best_name = max(results, key=lambda n: results[n]["test_f1"])
    best_clf = trained_models[best_name]
    best_metrics = results[best_name]

    print(f"\n🏆  Best model : {best_name}")
    print(f"   Test F1     : {best_metrics['test_f1']:.4f}")
    print(f"   Test AUC    : {best_metrics['test_auc']:.4f}")

    # ── Detailed evaluation of best model ─────────────────────────────────
    y_pred_best = best_clf.predict(X_test_t)
    print("\n" + classification_report(y_test, y_pred_best, target_names=["Success", "Failure"]))
    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred_best)
    print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"  FN={cm[1,0]}  TP={cm[1,1]}")

    # ── Feature importance ─────────────────────────────────────────────────
    _banner("Feature importances")
    importances = {}
    if hasattr(best_clf, "feature_importances_"):
        imp = best_clf.feature_importances_
        importances = dict(
            sorted(
                zip(feature_names, imp.tolist()),
                key=lambda x: x[1],
                reverse=True,
            )
        )
        print("\nTop 10 features:")
        for feat, score in list(importances.items())[:10]:
            bar = "█" * int(score * 60)
            print(f"  {feat:<30} {score:.4f}  {bar}")
    elif hasattr(best_clf, "coef_"):
        coef = np.abs(best_clf.coef_[0])
        importances = dict(
            sorted(
                zip(feature_names, coef.tolist()),
                key=lambda x: x[1],
                reverse=True,
            )
        )

    # ── Save artefacts ─────────────────────────────────────────────────────
    _banner("Saving artefacts")
    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(best_clf, MODEL_PATH)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    print(f"  Model       → {MODEL_PATH}")
    print(f"  Preprocessor→ {PREPROCESSOR_PATH}")

    all_metrics = {
        "best_model": best_name,
        "all_models": results,
        "feature_names": feature_names,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"  Metrics     → {METRICS_PATH}")

    if importances:
        with open(FEATURE_IMPORTANCE_PATH, "w") as f:
            json.dump(importances, f, indent=2)
        print(f"  Importances → {FEATURE_IMPORTANCE_PATH}")

    _banner("Training complete ✅")
    print(f"\nModel ready for predictions.  F1={best_metrics['test_f1']:.4f}  AUC={best_metrics['test_auc']:.4f}")
    target_f1 = 0.80
    if best_metrics["test_f1"] >= target_f1:
        print(f"✅  Target F1 ≥ {target_f1} achieved!")
    else:
        print(f"⚠️   F1={best_metrics['test_f1']:.4f} below target {target_f1}. Consider more data or tuning.")


if __name__ == "__main__":
    train_and_evaluate()
