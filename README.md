# MLOps Pipeline

This project is a complete, end-to-end MLOps pipeline for a machine learning model. It demonstrates automated training, data versioning with DVC, experiment tracking and model registry with MLflow, containerized API deployment with FastAPI, and production monitoring for data drift using Evidently AI, which triggers automated retraining.

## Architecture
- **Data Versioning**: DVC
- **Experiment Tracking & Registry**: MLflow (backed by PostgreSQL)
- **Model Serving**: FastAPI & Uvicorn
- **Containerization**: Docker & Docker Compose
- **Data Validation**: Great Expectations
- **Drift Detection**: Evidently AI
- **Dataset**: Scikit-Learn Breast Cancer Dataset

## Project Structure
- `data/`: Raw and processed data.
- `notebooks/`: Jupyter notebooks.
- `reports/`: Drift reports.
- `src/`: Source code for ingestion, processing, training, API, monitoring, and retraining.
- `tests/`: Unit and integration tests.

## Setup & Execution

1. **Prerequisites**
   - Docker and Docker Compose installed.
   - Python 3.10+ installed.

2. **Environment Variables**
   - Copy `.env.example` to `.env` and configure if necessary.
   
3. **Start Services**
   ```bash
   docker-compose up --build -d
   ```
   Wait for the DB, MLflow, and API services to become healthy.

4. **Data Pipeline**
   ```bash
   # In a local virtual environment:
   python src/data_ingestion.py
   dvc add data/raw/dataset.csv
   dvc repro
   ```

5. **Train Model**
   ```bash
   python src/train.py
   ```
   This will train the model, log runs to MLflow (`http://localhost:5000`), and register the best one to "Production".

6. **Test API**
   ```bash
   # Check health
   curl http://localhost:8000/health
   # Make prediction
   curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"mean radius\": 17.99, \"mean texture\": 10.38}"
   ```

7. **Monitoring & Retraining**
   ```bash
   python src/monitoring.py
   # If drift is detected, a drift_detected.flag is created
   python src/retrain.py
   ```

8. **Testing**
   ```bash
   pytest --cov=src tests/
   ```
 
"## Deployment Steps" 
"Check out the walkthrough for more details." 
