from pathlib import Path
import json
import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

# Load trained model
model = joblib.load(MODEL_DIR / "model.joblib")

with open(MODEL_DIR / "metrics.json") as f:
    metadata = json.load(f)

FEATURES = metadata["features"]

# Create FastAPI application
app = FastAPI(
    title="Product Demand Forecasting API",
    description="Predict weekly product demand",
    version="1.0.0"
)

# Input validation
class PredictionInput(BaseModel):

    model_config = ConfigDict(allow_inf_nan=False)

    Lag_1: float = Field(ge=0)
    Lag_2: float = Field(ge=0)
    Lag_3: float = Field(ge=0)
    Lag_4: float = Field(ge=0)
    Rolling_Mean_4: float = Field(ge=0)
    Month: int = Field(ge=1, le=12)
    WeekOfYear: int = Field(ge=1, le=53)


# Root endpoint
@app.get("/")
def home():
    return {
        "message": "ML API is running",
        "model": metadata["best_model"],
        "status": "active"
    }


# Prediction endpoint
@app.post("/predict")
def predict(data: PredictionInput):

    input_df = pd.DataFrame(
        [data.model_dump()]
    )[FEATURES]

    prediction = model.predict(input_df)[0]

    prediction = max(0, float(prediction))

    return {
        "model": metadata["best_model"],
        "predicted_demand": round(prediction),
        "unit": "units",
        "period": "1 week"
    }


# Model performance endpoint
@app.get("/metrics")
def get_metrics():
    return metadata


# Products available for forecasting
@app.get("/products")
def get_products():

    df = pd.read_csv(
        DATA_DIR / "forecast_inputs.csv",
        dtype={"StockCode": str}
    )

    return df.to_dict(orient="records")