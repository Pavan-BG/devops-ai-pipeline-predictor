FROM python:3.11-slim

WORKDIR /app

# Install ML dependencies
RUN pip install --upgrade pip && \
    pip install --no-cache-dir \
        flask==3.0.3 \
        gunicorn==22.0.0 \
        scikit-learn==1.5.2 \
        pandas==2.2.3 \
        numpy==1.26.4 \
        joblib==1.4.2 \
        requests==2.32.3 \
        prometheus-client==0.21.0

# Copy ML model files
COPY ml-model/ ./ml_model/
COPY data/ ./data/
COPY alert/ ./alert/

# Make sure __init__.py files exist
RUN touch ml_model/__init__.py alert/__init__.py

EXPOSE 5001

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5001/health')"

# Entrypoint trains model if not present, then starts API
CMD ["sh", "-c", "\
    echo 'Checking for trained model...' && \
    if [ ! -f /app/ml_model/best_model.pkl ]; then \
        echo 'Training model (first run)...' && \
        python data/generate_dataset.py && \
        python ml_model/train_model.py; \
    fi && \
    echo 'Starting ML Prediction API...' && \
    gunicorn --bind 0.0.0.0:5001 --workers 1 --timeout 120 'ml_model.predict_failure:app' \
"]
