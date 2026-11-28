from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="Iris Classifier API")
model = joblib.load("model.joblib")
CLASS_NAMES = ["setosa", "versicolor", "virginica"]


class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.get("/")
def root():
    return {"message": "Model API is running"}


@app.post("/predict")
def predict(data: IrisInput):
    features = [[data.sepal_length, data.sepal_width,
                 data.petal_length, data.petal_width]]
    pred = int(model.predict(features)[0])
    return {"prediction": pred, "class_name": CLASS_NAMES[pred]}
