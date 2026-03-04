from fastapi import FastAPI
from pydantic import BaseModel
import joblib

class SMS(BaseModel):
    text: str

app = FastAPI()

model = joblib.load("model.joblib")
vectorizer = joblib.load("vectorizer.joblib")

@app.get("/")
def home():
    return {"message": "detector is running"}

@app.post("/predict")
def predict(sms: SMS):

    data = vectorizer.transform([sms.text])
    prediction = model.predict(data)
    result = "SPAM" if prediction[0] == 1 else "HAM"
    return {
        "input_text": sms.text,
        "prediction": result
    }