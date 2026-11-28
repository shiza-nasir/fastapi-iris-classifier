
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="Iris Flower Prediction API")

model = joblib.load("model.joblib")

class FlowerData(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/")
def home():
    return {"message": "Iris Flower Prediction API is running"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: FlowerData):
    features = [[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]]

    prediction = model.predict(features)[0]

    flower_names = [
        "setosa",
        "versicolor",
        "virginica"
    ]

    return {
        "prediction": int(prediction),
        "flower_name": flower_names[prediction]
    }