# Predictive Failure Detection in CI/CD Pipelines
### Using Machine Learning and DevOps Monitoring

> **Master's Project — IU International University of Applied Sciences**  
> Course: DLMCSPCSP01 — Project: Computer Science Project  
> Student: Pavan Bhadravathi Govindaraju | Matriculation: 10249526

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Architecture](#2-architecture)
3. [Technology Stack](#3-technology-stack)
4. [Repository Structure](#4-repository-structure)
5. [Quick Start (Local — No Docker)](#5-quick-start-local--no-docker)
6. [Full Stack with Docker Compose](#6-full-stack-with-docker-compose)
7. [GitHub Actions CI/CD Pipeline Setup](#7-github-actions-cicd-pipeline-setup)
8. [Optional: Alert Configuration](#8-optional-alert-configuration)
9. [Running Tests](#9-running-tests)
10. [How the ML Model Works](#10-how-the-ml-model-works)
11. [Using the Prediction API](#11-using-the-prediction-api)
12. [Monitoring Dashboards](#12-monitoring-dashboards)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. Project Overview

CI/CD pipelines are the backbone of modern software delivery. Despite automation, failures remain a constant source of friction — a build collapses mid-way, a flaky test blocks a release, or a dependency conflict breaks a deployment. Engineers then spend valuable time diagnosing failures **after the fact** rather than preventing them.

This project builds an **AI-driven monitoring system** that:
- Continuously analyses pipeline execution logs and metrics
- Trains a machine learning classifier on historical pipeline data
- Predicts failure probability **before** a pipeline run completes
- Sends real-time alerts (Slack / Email / console) with actionable context

**All services and tools used are 100% free and open-source.**

---

## 2. Architecture

```
Developer Code Commit
        │
        ▼
GitHub Repository
        │
        ▼
┌─────────────────────────────────────────────┐
│         CI/CD Pipeline (GitHub Actions)      │
│                                              │
│  Stage 1: Checkout & Dependency Install      │
│  Stage 2: Run Tests (pytest + coverage)  ───►│── Metrics ──►┐
│  Stage 3: Docker Build                   ───►│── Metrics ──►│
│  Stage 4: ML Failure Prediction ◄────────────│◄─────────────┘
│  Stage 5: Deploy (if prediction is safe)     │
└─────────────────────────────────────────────┘
        │                    │
        ▼                    ▼
 Alert System          Prometheus + Grafana
 (Slack / Email)       (Monitoring Dashboards)
        │
        ▼
  ML Model (scikit-learn)
  ├─ Random Forest
  ├─ Logistic Regression
  └─ Gradient Boosting
```

---

## 3. Technology Stack

| Layer | Tool | Purpose |
|---|---|---|
| CI/CD | GitHub Actions | Pipeline orchestration (free) |
| Containerisation | Docker | Consistent execution environments |
| Metrics | Prometheus | Time-series metrics collection (free) |
| Dashboards | Grafana | Real-time visualisation (free) |
| Language | Python 3.11 | All ML, API, and scripting |
| ML | scikit-learn | Classification models |
| Data | pandas / numpy | Feature engineering |
| API | Flask + Gunicorn | REST prediction service |
| Alerts | Slack Webhooks / SMTP | Free notification channels |

---

## 4. Repository Structure

```
devops-ai-pipeline-predictor/
│
├── app/                          # Demo Flask application (the "target" service)
│   ├── app.py                    # Flask app with REST endpoints
│   ├── requirements.txt
│   └── tests/
│       └── test_app.py           # 10 unit tests for the app
│
├── ci-pipeline/
│   └── main.yml                  # GitHub Actions workflow (copy → .github/workflows/)
│
├── data/
│   └── generate_dataset.py       # Generates synthetic training data (2000 rows)
│
├── ml-model/
│   ├── __init__.py
│   ├── data_preprocessing.py     # Feature engineering + train/test split
│   ├── train_model.py            # Trains & evaluates 3 algorithms, saves best
│   ├── predict_failure.py        # Prediction function + Flask REST API
│   ├── requirements.txt
│   └── tests/
│       └── test_ml_model.py      # 25+ unit tests for ML pipeline
│
├── alert/
│   ├── __init__.py
│   └── alert_dispatcher.py       # Slack, Email, and console alerts
│
├── monitoring/
│   ├── prometheus.yml            # Prometheus scrape configuration
│   ├── prometheus_exporter.py    # Pushes pipeline metrics to Prometheus
│   └── grafana/
│       └── provisioning/
│           ├── datasources/      # Auto-configures Prometheus as data source
│           └── dashboards/       # Auto-loads CI/CD monitoring dashboard
│
├── scripts/
│   ├── run_prediction_in_ci.py   # Runs in GitHub Actions predict step
│   └── simulate_pipeline.py      # Local simulation tool for testing
│
├── docker/
│   ├── Dockerfile                # Demo app image
│   └── Dockerfile.ml             # ML API image
│
├── docker-compose.yml            # Full local stack (all 6 services)
├── conftest.py                   # pytest path configuration
├── pyproject.toml                # pytest + coverage configuration
├── setup.sh                      # One-command first-time setup
├── .env                          # Alert credentials (you fill in)
└── README.md
```

---

## 5. Quick Start (Local — No Docker)

> **Requirements:** Python 3.9+, Git  
> **Time:** ~5 minutes

### Step 1 — Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/devops-ai-pipeline-predictor.git
cd devops-ai-pipeline-predictor
```

### Step 2 — Run automatic setup

```bash
bash setup.sh
```

This single command:
- Creates a Python virtual environment
- Installs all dependencies
- Generates the training dataset (2000 rows)
- Trains all 3 ML models and selects the best
- Runs the full test suite
- Creates the `.env` file for alert credentials

### Step 3 — Activate the virtual environment

```bash
# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### Step 4 — Start the ML Prediction API

```bash
python ml-model/predict_failure.py
```

You should see:
```
Starting ML Prediction API on http://0.0.0.0:5001
Failure threshold: 0.70
```

### Step 5 — Run a simulation (new terminal)

```bash
source venv/bin/activate

# Simulate 5 random pipeline runs
python scripts/simulate_pipeline.py --runs 5

# Use predefined failure scenarios
python scripts/simulate_pipeline.py --runs 8 --scenarios

# Force failure conditions
python scripts/simulate_pipeline.py --runs 5 --force-failures
```

### Step 6 — Make a manual prediction

```bash
curl -X POST http://localhost:5001/predict \
  -H "Content-Type: application/json" \
  -d '{
    "branch": "feature/new-auth",
    "day_of_week": 1,
    "hour_of_day": 14,
    "tests_passed": 5,
    "tests_failed": 3,
    "test_coverage_pct": 45.0,
    "test_duration_sec": 55.0,
    "build_duration_sec": 90.0,
    "dependency_errors": 2,
    "lint_warnings": 8,
    "previous_run_failed": 1,
    "num_files_changed": 25,
    "num_commits": 10,
    "image_size_mb": 400.0,
    "cpu_usage_pct": 85.0,
    "memory_usage_pct": 80.0
  }'
```

Expected response:
```json
{
  "failure_probability": 0.8734,
  "prediction": "FAILURE",
  "confidence": "HIGH",
  "alert": true,
  "threshold": 0.70,
  "top_features": [...]
}
```

---

## 6. Full Stack with Docker Compose

> **Requirements:** Docker Desktop (free from https://docs.docker.com/get-docker/)

### Start all services

```bash
docker compose up --build
```

This starts 6 containers:

| Service | URL | Credentials |
|---|---|---|
| Demo Flask App | http://localhost:5000 | — |
| ML Prediction API | http://localhost:5001 | — |
| Grafana Dashboard | http://localhost:3000 | admin / admin |
| Prometheus | http://localhost:9090 | — |
| Pushgateway | http://localhost:9091 | — |
| Pipeline Exporter | http://localhost:8000/metrics | — |

### Stop all services

```bash
docker compose down

# Remove volumes too (fresh start)
docker compose down -v
```

### Rebuild after code changes

```bash
docker compose up --build ml-api
```

---

## 7. GitHub Actions CI/CD Pipeline Setup

### Step 1 — Create your GitHub repository

1. Go to https://github.com/new
2. Create a new **public** repository named `devops-ai-pipeline-predictor`
3. Push this code:

```bash
git init
git add .
git commit -m "Initial commit: CI/CD failure predictor"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/devops-ai-pipeline-predictor.git
git push -u origin main
```

### Step 2 — Copy the workflow file

```bash
mkdir -p .github/workflows
cp ci-pipeline/main.yml .github/workflows/main.yml
git add .github/workflows/main.yml
git commit -m "Add GitHub Actions CI/CD workflow"
git push
```

### Step 3 — Watch your pipeline run

Go to your GitHub repo → **Actions** tab. You'll see the pipeline executing all 5 stages with the ML prediction appearing in Stage 4.

### Step 4 (Optional) — Add alert secrets

Go to GitHub repo → **Settings** → **Secrets and variables** → **Actions** → **New repository secret**:

| Secret Name | Value |
|---|---|
| `SLACK_WEBHOOK_URL` | Your Slack webhook URL (see Section 8) |
| `ALERT_EMAIL` | Email to receive alerts |
| `SMTP_USER` | Gmail address |
| `SMTP_PASS` | Gmail App Password |

---

## 8. Optional: Alert Configuration

### Slack Alerts (Free)

1. Go to https://api.slack.com/messaging/webhooks
2. Click **Create your Slack app** → select your workspace
3. Enable **Incoming Webhooks**
4. Click **Add New Webhook to Workspace** → select a channel
5. Copy the webhook URL (starts with `https://hooks.slack.com/services/...`)
6. Add to `.env`: `SLACK_WEBHOOK_URL=https://hooks.slack.com/services/YOUR/WEBHOOK/URL`
7. For GitHub Actions, add as a secret named `SLACK_WEBHOOK_URL`

### Email Alerts (Free via Gmail)

1. Enable 2-factor authentication on your Google account
2. Go to https://myaccount.google.com/apppasswords
3. Create an App Password for "Mail"
4. Add to `.env`:
   ```
   SMTP_USER=youraddress@gmail.com
   SMTP_PASS=your_16_char_app_password
   ALERT_EMAIL=recipient@email.com
   ```

### Test alerts locally

```bash
source venv/bin/activate
python alert/alert_dispatcher.py
```

---

## 9. Running Tests

### Run all tests

```bash
source venv/bin/activate

# All tests with coverage report
python -m pytest app/tests/ ml-model/tests/ -v --cov=. --cov-report=term-missing

# App tests only
python -m pytest app/tests/ -v

# ML model tests only
python -m pytest ml-model/tests/ -v

# Specific test class
python -m pytest ml-model/tests/ -v -k "TestPredictionAPI"
```

### Expected output

```
app/tests/test_app.py::test_index_returns_200         PASSED
app/tests/test_app.py::test_health_returns_healthy    PASSED
...
ml-model/tests/test_ml_model.py::TestDatasetGeneration::test_row_count  PASSED
ml-model/tests/test_ml_model.py::TestPredictionAPI::test_predict_returns_200  PASSED
...
========= 35 passed in X.XXs =========
```

---

## 10. How the ML Model Works

### Features (inputs to the model)

| Feature | Description |
|---|---|
| `tests_failed` | Number of test failures |
| `test_failure_rate` | Proportion of tests failed (engineered) |
| `test_coverage_pct` | Code coverage percentage |
| `dependency_errors` | Dependency resolution errors |
| `build_duration_sec` | Time taken to build Docker image |
| `lint_warnings` | Number of linting warnings |
| `previous_run_failed` | Whether last run failed (1/0) |
| `branch` | Git branch (one-hot encoded) |
| `is_weekend` | Whether run is on weekend (engineered) |
| `is_off_hours` | Whether run is before 7am or after 9pm (engineered) |
| + 10 more | See `data_preprocessing.py` |

### Algorithms evaluated

| Algorithm | Strengths |
|---|---|
| **Random Forest** | Handles non-linear patterns; robust to noise; feature importance |
| **Logistic Regression** | Fast; interpretable; good baseline |
| **Gradient Boosting** | High accuracy; handles class imbalance well |

### Model selection

The best model is selected by **F1-score** on the held-out test set (20% split). All results are saved to `ml-model/model_metrics.json`.

### Retraining with real data

As real pipeline runs accumulate in `data/live_pipeline_runs.csv`, retrain the model:

```bash
# Merge live data with synthetic data, then retrain
python ml-model/train_model.py
```

---

## 11. Using the Prediction API

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/predict` | Get failure prediction |
| GET | `/model-info` | Model metrics and metadata |
| GET | `/feature-importance?top=10` | Top N most important features |

### Python client example

```python
import requests

features = {
    "branch": "main",
    "day_of_week": 1,
    "hour_of_day": 14,
    "tests_passed": 10,
    "tests_failed": 0,
    "test_coverage_pct": 88.0,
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

response = requests.post("http://localhost:5001/predict", json=features)
result = response.json()

print(f"Failure probability: {result['failure_probability']:.1%}")
print(f"Prediction: {result['prediction']}")
print(f"Alert: {result['alert']}")
```

---

## 12. Monitoring Dashboards

After starting with `docker compose up`:

### Grafana (http://localhost:3000)
- Login: `admin` / `admin`
- Navigate to **Dashboards** → **DevOps AI** → **CI/CD Pipeline — ML Failure Prediction**
- Panels: Failure Probability Gauge, Tests Passed/Failed, Build Duration, Coverage, Run Outcomes

### Prometheus (http://localhost:9090)
- Query: `cicd_failure_probability` — Current predicted failure probability
- Query: `cicd_tests_failed_total` — Failed test count over time
- Query: `cicd_pipeline_runs_total` — Run outcomes by branch

---

## 13. Troubleshooting

### "Model not found" error
```bash
python data/generate_dataset.py
python ml-model/train_model.py
```

### Port already in use
```bash
# Find and kill the process using port 5001
lsof -i :5001        # macOS/Linux
netstat -ano | findstr :5001  # Windows
```

### Docker Compose issues
```bash
# Full clean restart
docker compose down -v
docker system prune -f
docker compose up --build
```

### Import errors when running scripts
```bash
# Always run from the project root
cd devops-ai-pipeline-predictor
source venv/bin/activate
python ml-model/train_model.py  # ✅ correct
```

### Tests fail due to missing model
The ML tests train their own small model on-the-fly — they don't need the pre-trained model file. If tests still fail, verify:
```bash
python -m pytest ml-model/tests/test_ml_model.py::TestDatasetGeneration -v
```

---

## Research Report

The full research report is submitted alongside this repository as per Phase 3 requirements.

---

*IU International University of Applied Sciences — Master of Applied Computer Science*
