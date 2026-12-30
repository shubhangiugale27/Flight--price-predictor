
import os
import joblib
import pandas as pd

from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).with_name("model.joblib")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(
    title="Flight Price Predictor",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        os.getenv("FRONTEND_ORIGIN", "http://localhost:8080")
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


class FlightData(BaseModel):
    airline: str
    source_city: str
    destination_city: str
    cabin_class: str
    duration: float = Field(gt=0)
    days_left: int = Field(ge=1)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(data: FlightData):

    input_data = pd.DataFrame([{
        "airline": data.airline,
        "source_city": data.source_city,
        "destination_city": data.destination_city,
        "class": data.cabin_class,
        "duration": data.duration,
        "days_left": data.days_left
    }])

    prediction = app.state.model.predict(input_data)[0]

    return {
        "predicted_price": round(float(prediction), 2),
        "currency": "INR"
    }
