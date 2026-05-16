from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_predict_invalid():
    response = client.post("/predict", json={"feature1": "this-should-be-a-float"})
    assert response.status_code == 422
