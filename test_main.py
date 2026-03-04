from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_read_main():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "detector is running"}

def test_prediction_spam():
    payload = {"text": "WINNER!!! get your price now!!!"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["prediction"] == "SPAM"

def test_prediction_ham():
    payload = {"text": "Hej siema moze kawa dzisiaj?"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["prediction"] == "HAM"
