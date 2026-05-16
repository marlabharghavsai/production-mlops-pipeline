# Install dependencies
.\venv\Scripts\pip install -r requirements.txt

# Start docker services
docker-compose up -d --build

# Wait for MLflow server to be healthy
Write-Host "Waiting for services to become healthy..."
Start-Sleep -Seconds 20

# Run data pipeline
.\venv\Scripts\dvc init -f
.\venv\Scripts\python src/data_ingestion.py
.\venv\Scripts\dvc add data/raw/dataset.csv
.\venv\Scripts\dvc repro

# Train model
.\venv\Scripts\python src/train.py

# Run monitoring
.\venv\Scripts\python src/monitoring.py

# Run retraining
.\venv\Scripts\python src/retrain.py

# Run tests
.\venv\Scripts\pytest --cov=src tests/
