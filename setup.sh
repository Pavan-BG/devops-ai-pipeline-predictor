#!/usr/bin/env bash
# =============================================================================
#  setup.sh  —  First-time project setup
#  Run:  bash setup.sh
# =============================================================================
set -e

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
BLUE='\033[0;34m'; BOLD='\033[1m'; NC='\033[0m'

log()   { echo -e "${BLUE}[INFO]${NC}  $*"; }
ok()    { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

echo ""
echo -e "${BOLD}╔══════════════════════════════════════════════════════════╗${NC}"
echo -e "${BOLD}║   CI/CD Pipeline Failure Predictor — Setup               ║${NC}"
echo -e "${BOLD}╚══════════════════════════════════════════════════════════╝${NC}"
echo ""

# ── 1. Python version check ───────────────────────────────────────────────────
log "Checking Python..."
if ! command -v python3 &>/dev/null; then
    error "Python 3 is not installed. Install Python 3.11+ from https://python.org"
fi
PYVER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
log "Found Python $PYVER"
if python3 -c "import sys; sys.exit(0 if sys.version_info >= (3,9) else 1)"; then
    ok "Python version is compatible"
else
    error "Python 3.9+ required. Found $PYVER"
fi

# ── 2. Virtual environment ────────────────────────────────────────────────────
log "Setting up virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    ok "Virtual environment created"
else
    warn "Virtual environment already exists — skipping creation"
fi

# Activate
source venv/bin/activate || source venv/Scripts/activate 2>/dev/null || \
    error "Could not activate venv. Run manually: source venv/bin/activate"

# ── 3. Install dependencies ───────────────────────────────────────────────────
log "Installing dependencies..."
pip install --upgrade pip --quiet

pip install --quiet \
    flask==3.0.3 \
    gunicorn==22.0.0 \
    scikit-learn==1.5.2 \
    pandas==2.2.3 \
    numpy==1.26.4 \
    joblib==1.4.2 \
    requests==2.32.3 \
    prometheus-client==0.21.0 \
    pytest==8.3.3 \
    pytest-cov==6.0.0

ok "Dependencies installed"

# ── 4. Generate dataset ───────────────────────────────────────────────────────
log "Generating synthetic training dataset..."
python3 data/generate_dataset.py
ok "Dataset generated → data/pipeline_logs_dataset.csv"

# ── 5. Train the ML model ─────────────────────────────────────────────────────
log "Training ML model (this takes ~30 seconds)..."
python3 ml-model/train_model.py
ok "Model trained → ml-model/best_model.pkl"

# ── 6. Run tests ──────────────────────────────────────────────────────────────
log "Running test suite..."
python3 -m pytest app/tests/ ml-model/tests/ -v --tb=short -q 2>&1 | tail -20
ok "Tests complete"

# ── 7. Check Docker ───────────────────────────────────────────────────────────
echo ""
log "Checking Docker..."
if command -v docker &>/dev/null; then
    DOCKER_VER=$(docker --version)
    ok "Docker found: $DOCKER_VER"
    DOCKER_OK=true
else
    warn "Docker not found. Install from https://docs.docker.com/get-docker/"
    warn "You can still run locally without Docker."
    DOCKER_OK=false
fi

if command -v docker &>/dev/null && command -v docker compose &>/dev/null; then
    ok "Docker Compose found"
    COMPOSE_OK=true
else
    warn "Docker Compose not found (needed for full stack)"
    COMPOSE_OK=false
fi

# ── 8. Create .env file ───────────────────────────────────────────────────────
if [ ! -f ".env" ]; then
    log "Creating .env file..."
    cat > .env <<'EOF'
# ── Alert Configuration (all optional) ───────────────────────────────────────
# Slack: Create a free Incoming Webhook at https://api.slack.com/messaging/webhooks
SLACK_WEBHOOK_URL=

# Email: Use Gmail App Password (free) — https://myaccount.google.com/apppasswords
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=
SMTP_PASS=
ALERT_EMAIL=

# ML threshold (0.0 → 1.0)
FAILURE_THRESHOLD=0.70
EOF
    ok ".env file created (fill in optional alert credentials)"
fi

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}╔══════════════════════════════════════════════════════════╗${NC}"
echo -e "${BOLD}║   ✅  Setup Complete!                                      ║${NC}"
echo -e "${BOLD}╚══════════════════════════════════════════════════════════╝${NC}"
echo ""
echo "  Next steps:"
echo ""
echo "  1️⃣  Start the ML API (terminal 1):"
echo "      source venv/bin/activate"
echo "      python ml-model/predict_failure.py"
echo ""
echo "  2️⃣  Test a prediction (terminal 2):"
echo "      python scripts/simulate_pipeline.py --runs 5"
echo ""
if [ "$DOCKER_OK" = true ] && [ "$COMPOSE_OK" = true ]; then
echo "  3️⃣  Start full monitoring stack:"
echo "      docker compose up --build"
echo "      → App:        http://localhost:5000"
echo "      → ML API:     http://localhost:5001"
echo "      → Grafana:    http://localhost:3000  (admin/admin)"
echo "      → Prometheus: http://localhost:9090"
echo ""
fi
echo "  4️⃣  Push to GitHub to trigger CI/CD pipeline"
echo "      (copy ci-pipeline/main.yml → .github/workflows/main.yml)"
echo ""
echo "  📖  Full documentation: README.md"
echo ""
