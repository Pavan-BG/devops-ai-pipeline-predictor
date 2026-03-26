# Predictive Failure Detection in CI/CD Pipelines
### Using Machine Learning and DevOps Monitoring

> **Master's Project — IU International University of Applied Sciences**
> Course: DLMCSPCSP01 | Student: Pavan Bhadravathi Govindaraju | Matriculation: 10249526
> **GitHub:** https://github.com/Pavan-BG/devops-ai-pipeline-predictor

---

## Quick Start (Windows PowerShell)

```powershell
# 1. Install packages
pip install scikit-learn pandas numpy joblib flask requests

# 2. Generate dataset
python data/generate_dataset.py

# 3. Train ML model
python ml-model/train_model.py

# 4. Run demo simulation
$env:PYTHONPATH = "ml-model;alert"
python scripts/simulate_pipeline.py --scenarios

# 5. Start ML API server (keep running, open new terminal for other commands)
$env:PYTHONPATH = "ml-model;alert"
python ml-model/predict_failure.py
```

---

## Full Docker Stack

```powershell
docker compose up --build
```

| Service | URL | Login |
|---------|-----|-------|
| Flask App | http://localhost:5000/health | — |
| ML API | http://localhost:5001/health | — |
| Grafana | http://localhost:3000 | admin / admin |
| Prometheus | http://localhost:9090 | — |

```powershell
docker compose down    # stop all services
```

---

## GitHub & CI/CD Pipeline

```powershell
# Save and push code changes
git add .
git commit -m "your message"
git push

# Watch pipeline: https://github.com/Pavan-BG/devops-ai-pipeline-predictor/actions
```

**Pipeline stages:**
- Stage 1: Install dependencies
- Stage 2: Run tests + coverage
- Stage 3: Build Docker image
- Stage 4: Generate data → train ML model → predict THIS run ← main innovation
- Stage 5: Deploy and verify

---

## Test Predictions (API must be running on port 5001)

**High-risk scenario → FAILURE:**
```powershell
curl -Method POST http://localhost:5001/predict -ContentType "application/json" -UseBasicParsing -Body '{"branch":"feature","day_of_week":1,"hour_of_day":2,"tests_passed":4,"tests_failed":4,"test_coverage_pct":30.0,"test_duration_sec":80.0,"build_duration_sec":200.0,"dependency_errors":5,"lint_warnings":9,"previous_run_failed":1,"num_files_changed":40,"num_commits":15,"image_size_mb":500.0,"cpu_usage_pct":95.0,"memory_usage_pct":90.0}'
```

**Healthy scenario → SUCCESS:**
```powershell
curl -Method POST http://localhost:5001/predict -ContentType "application/json" -UseBasicParsing -Body '{"branch":"main","day_of_week":1,"hour_of_day":10,"tests_passed":12,"tests_failed":0,"test_coverage_pct":95.0,"test_duration_sec":15.0,"build_duration_sec":40.0,"dependency_errors":0,"lint_warnings":0,"previous_run_failed":0,"num_files_changed":2,"num_commits":1,"image_size_mb":250.0,"cpu_usage_pct":40.0,"memory_usage_pct":45.0}'
```

---

## ML Results

| Model | F1 Score | AUC-ROC |
|-------|----------|---------|
| **Logistic Regression (winner)** | **0.9501** | **0.9935** |
| Random Forest | 0.9384 | 0.9907 |
| Gradient Boosting | 0.9464 | 0.9919 |

Target: F1 >= 0.80 ✅ Achieved: F1 = 0.9501

---

## Architecture

```
Developer pushes code → GitHub Actions runs 5-stage pipeline
                                    │
              ┌─────────────────────▼───────────────────────┐
              │  Stage 4: ML Failure Prediction              │
              │  1. Generate 2000 pipeline run records        │
              │  2. Train Random Forest, LR, Gradient Boost  │
              │  3. Select best model by F1-score             │
              │  4. Predict: will THIS run fail? (0-100%)     │
              │  5. If > 70% → fire Slack/Email alert         │
              └─────────────────────────────────────────────┘
```

---


