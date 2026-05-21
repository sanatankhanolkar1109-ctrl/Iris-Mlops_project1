from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib

app = FastAPI()

# Define input schema
class Features(BaseModel):
    data: list

# Load model
model = joblib.load("iris_model.pkl")
scaler = joblib.load("scaler.pkl")

@app.get("/")
def home():
    return {"message": "Iris API is running"}

@app.post("/predict")
def predict(features: Features):
    data = np.array(features.data).reshape(1, -1)
    scaled = scaler.transform(data)
    prediction = model.predict(scaled)
    labels = ["setosa", "versicolor", "virginica"]
    return {"prediction": labels[prediction[0]]}
