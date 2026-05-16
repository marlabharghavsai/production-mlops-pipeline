from fastapi import FastAPI, HTTPException
from typing import Dict, Any
import mlflow
import os
import pandas as pd

app = FastAPI()

model = None

def load_model():
    global model
    try:
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
        model_name = "production-model"
        model_uri = f"models:/{model_name}/Production"
        model = mlflow.pyfunc.load_model(model_uri)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")

@app.on_event("startup")
def startup_event():
    load_model()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(request: Dict[str, float]):
    global model
    if model is None:
        load_model()
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not available")
        
    try:
        df = pd.DataFrame([request])
        prediction = model.predict(df)
        return {"prediction": int(prediction[0])}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
