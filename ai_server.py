from fastapi import FastAPI
import joblib

app = FastAPI()

model = joblib.load("irrigation_model.pkl")

@app.post("/predict")
def predict(data: dict):
    moistureA = data["moistureA"]
    moistureC = data["moistureC"]

    prediction = model.predict([[moistureA, moistureC]])[0]

    return {
        "moistureA": moistureA,
        "moistureC": moistureC,
        "water": int(prediction)
    }
