from fastapi import FastAPI
import joblib

app = FastAPI()

# Load trained model
model = joblib.load("domain_model.pkl")

@app.get("/")
def home():
    return {"message": "VitXplore ML Model Running"}

@app.post("/predict")
def predict(data: dict):

    text = data["text"]

    prediction = model.predict([text])[0]

    return {
        "predicted_domain": prediction
    }