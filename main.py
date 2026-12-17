
from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# 1. Initialize FastAPI

app = FastAPI(
    title="Industrial Oil Monitoring API",
    description="Oil condition prediction and monitoring system",
    version="1.0.0"
)


# 2. Load trained model

BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "model" / "oil_rf_model.pkl"
HISTORY_PATH = BASE_DIR / "oil_history.csv"

model_bundle = joblib.load(MODEL_PATH)

rf_model = model_bundle["model"]
features = model_bundle["features"]
od_min = model_bundle["od_min"]
od_max = model_bundle["od_max"]


# 3. CSV configuration

COLUMNS = [
    "timestamp",
    "operating_hours",
    "fps_temp",
    "fps_v",
    "icm_rh",
    "icm_pc14",
    "predicted_oh_od",
    "relative_degradation_percent"
]


def initialize_history():
    if not HISTORY_PATH.exists():
        pd.DataFrame(columns=COLUMNS).to_csv(
            HISTORY_PATH, index=False
        )


initialize_history()


# 4. Sensor input

class SensorInput(BaseModel):
    fps_temp: float = Field(ge=0, le=200)
    fps_v: float = Field(gt=0)
    icm_rh: float = Field(ge=0, le=100)
    icm_pc14: float = Field(ge=0)


class ReadingInput(SensorInput):
    operating_hours: float = Field(ge=0)


# 5. Prediction function

def predict_oil_degradation(data):

    input_data = pd.DataFrame(
        [[
            data.fps_temp,
            data.fps_v,
            data.icm_rh,
            data.icm_pc14
        ]],
        columns=features
    )

    predicted_oh_od = float(
        rf_model.predict(input_data)[0]
    )

    relative_percentage = (
        (predicted_oh_od - od_min) /
        (od_max - od_min)
    ) * 100

    relative_percentage = np.clip(
        relative_percentage, 0, 100
    )

    return {
        "predicted_oh_od": round(predicted_oh_od, 3),
        "relative_degradation_percent": round(
            float(relative_percentage), 2
        )
    }


# 6. Root endpoint

@app.get("/")
def home():
    return {
        "message": "Industrial Oil Monitoring API is running!"
    }


# 7. Health endpoint

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


# 8. Prediction endpoint

@app.post("/predict")
def predict_oil(data: SensorInput):

    try:
        return predict_oil_degradation(data)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 9. Save reading endpoint

@app.post("/readings")
def save_reading(data: ReadingInput):

    try:
        history = pd.read_csv(HISTORY_PATH)

        if not history.empty:
            last_hours = float(
                history["operating_hours"].iloc[-1]
            )

            if data.operating_hours <= last_hours:
                raise HTTPException(
                    status_code=400,
                    detail="Operating hours must be greater than the previous reading."
                )

        prediction = predict_oil_degradation(data)

        reading = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "operating_hours": data.operating_hours,
            "fps_temp": data.fps_temp,
            "fps_v": data.fps_v,
            "icm_rh": data.icm_rh,
            "icm_pc14": data.icm_pc14,
            "predicted_oh_od": prediction["predicted_oh_od"],
            "relative_degradation_percent": prediction[
                "relative_degradation_percent"
            ]
        }

        pd.DataFrame([reading]).to_csv(
            HISTORY_PATH,
            mode="a",
            header=False,
            index=False
        )

        return {
            "message": "Oil reading saved successfully",
            "reading": reading
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 10. Reading history endpoint

@app.get("/history")
def get_history():

    history = pd.read_csv(HISTORY_PATH)

    return {
        "total_readings": len(history),
        "readings": history.to_dict(orient="records")
    }


# 11. Trend endpoint

@app.get("/trend")
def get_trend():

    history = pd.read_csv(HISTORY_PATH)

    if len(history) < 2:
        raise HTTPException(
            status_code=400,
            detail="At least 2 readings are required."
        )

    hours = history["operating_hours"].to_numpy(dtype=float)

    values = history[
        "relative_degradation_percent"
    ].to_numpy(dtype=float)

    slope, intercept = np.polyfit(hours, values, 1)

    predicted_values = slope * hours + intercept

    ss_total = np.sum((values - np.mean(values)) ** 2)
    ss_residual = np.sum((values - predicted_values) ** 2)

    r_squared = (
        1 - ss_residual / ss_total
        if ss_total > 0 else None
    )

    if slope < 0:
        direction = "Decreasing"
    elif slope > 0:
        direction = "Increasing"
    else:
        direction = "Stable"

    return {
        "total_readings": len(history),
        "first_operating_hour": float(hours[0]),
        "latest_operating_hour": float(hours[-1]),
        "latest_relative_index": round(float(values[-1]), 2),
        "change_per_operating_hour": round(float(slope), 6),
        "trend_direction": direction,
        "trend_r_squared": (
            round(float(r_squared), 4)
            if r_squared is not None else None
        ),
        "note": "Dataset-relative trend, not yet validated as physical oil degradation."
    }
