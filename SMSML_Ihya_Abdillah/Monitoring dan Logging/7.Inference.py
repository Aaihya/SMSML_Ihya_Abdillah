"""
Inference.py — FastAPI Model Serving Application
==================================================
Proyek: SMSML_Ihya_Abdillah
Dicoding: Membangun Sistem Machine Learning

Production-grade FastAPI server for serving the Churn Prediction model.
Includes Prometheus metrics integration, data drift detection, and
comprehensive request/response logging.

Endpoints:
  POST /predict         — Single customer churn prediction
  POST /predict/batch   — Batch predictions
  GET  /health          — Health check
  GET  /metrics         — Prometheus metrics endpoint
  GET  /model/info      — Model metadata
"""

import os
import sys
import time
import json
import logging
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Add parent directory for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import prometheus exporter (same directory, using importlib for filename with dot)
import importlib.util
exporter_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "3.prometheus_exporter.py")
spec = importlib.util.spec_from_file_location("prometheus_exporter", exporter_path)
prom = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prom)

# ──────────────────────────── Logging ──────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# ──────────────────────────── Constants ────────────────────────────────
MODEL_PATH = os.path.join("..", "data", "models", "best_model.joblib")
SCALER_PATH = os.path.join("..", "data", "artifacts", "scaler.joblib")
FEATURES_PATH = os.path.join("..", "data", "artifacts", "feature_names.json")
REFERENCE_DATA_PATH = os.path.join("..", "data", "processed", "X_train.csv")

# Resolve relative paths based on script location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.normpath(os.path.join(SCRIPT_DIR, MODEL_PATH))
SCALER_PATH = os.path.normpath(os.path.join(SCRIPT_DIR, SCALER_PATH))
FEATURES_PATH = os.path.normpath(os.path.join(SCRIPT_DIR, FEATURES_PATH))
REFERENCE_DATA_PATH = os.path.normpath(os.path.join(SCRIPT_DIR, REFERENCE_DATA_PATH))


# ──────────────────────────── Pydantic Models ──────────────────────────
class CustomerInput(BaseModel):
    """Input schema for a single customer prediction."""
    gender: str = Field(..., description="Male or Female")
    SeniorCitizen: int = Field(..., ge=0, le=1, description="0 or 1")
    Partner: str = Field(..., description="Yes or No")
    Dependents: str = Field(..., description="Yes or No")
    tenure: int = Field(..., ge=0, description="Months of tenure")
    PhoneService: str = Field(..., description="Yes or No")
    MultipleLines: str = Field(..., description="Yes, No, or No phone service")
    InternetService: str = Field(..., description="DSL, Fiber optic, or No")
    OnlineSecurity: str = Field(...)
    OnlineBackup: str = Field(...)
    DeviceProtection: str = Field(...)
    TechSupport: str = Field(...)
    StreamingTV: str = Field(...)
    StreamingMovies: str = Field(...)
    Contract: str = Field(..., description="Month-to-month, One year, Two year")
    PaperlessBilling: str = Field(..., description="Yes or No")
    PaymentMethod: str = Field(...)
    MonthlyCharges: float = Field(..., ge=0)
    TotalCharges: float = Field(..., ge=0)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "gender": "Female",
                    "SeniorCitizen": 0,
                    "Partner": "Yes",
                    "Dependents": "No",
                    "tenure": 1,
                    "PhoneService": "No",
                    "MultipleLines": "No phone service",
                    "InternetService": "DSL",
                    "OnlineSecurity": "No",
                    "OnlineBackup": "Yes",
                    "DeviceProtection": "No",
                    "TechSupport": "No",
                    "StreamingTV": "No",
                    "StreamingMovies": "No",
                    "Contract": "Month-to-month",
                    "PaperlessBilling": "Yes",
                    "PaymentMethod": "Electronic check",
                    "MonthlyCharges": 29.85,
                    "TotalCharges": 29.85,
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    """Response schema for prediction."""
    prediction: int = Field(..., description="0 = No Churn, 1 = Churn")
    prediction_label: str = Field(..., description="Churn or No Churn")
    probability: float = Field(..., description="Churn probability")
    confidence: float = Field(..., description="Model confidence (max prob)")


class BatchInput(BaseModel):
    """Batch prediction input."""
    customers: list[CustomerInput]


class BatchResponse(BaseModel):
    """Batch prediction response."""
    predictions: list[PredictionResponse]
    count: int


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    uptime_seconds: float


# ──────────────────────────── Application State ────────────────────────
class AppState:
    """Holds loaded model and artifacts."""
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.reference_data = None
        self.model_loaded = False
        self.start_time = time.time()


app_state = AppState()


# ──────────────────────────── Preprocessing ────────────────────────────
def preprocess_input(customer: CustomerInput) -> pd.DataFrame:
    """
    Convert a CustomerInput into the model-ready feature vector.
    Mirrors churn_preprocessing.py logic.
    """
    data = customer.model_dump()
    df = pd.DataFrame([data])

    # Feature engineering
    bins = [0, 12, 24, 48, 60, 72]
    labels = ["0-12", "13-24", "25-48", "49-60", "61-72"]
    df["TenureGroup"] = pd.cut(
        df["tenure"], bins=bins, labels=labels, include_lowest=True
    )
    df["ChargeRatio"] = np.where(
        df["TotalCharges"] > 0,
        df["MonthlyCharges"] / df["TotalCharges"],
        0.0,
    )
    df["AvgMonthlyCharge"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"],
        df["MonthlyCharges"],
    )
    service_cols = [
        "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    df["NumServices"] = df[service_cols].apply(
        lambda row: sum(
            1 for v in row
            if v not in ["No", "No phone service", "No internet service"]
        ),
        axis=1,
    )

    # Encode
    df = pd.get_dummies(df, drop_first=True, dtype=int)

    # Align with training features
    if app_state.feature_names:
        for col in app_state.feature_names:
            if col not in df.columns:
                df[col] = 0
        df = df[app_state.feature_names]

    # Scale
    if app_state.scaler is not None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        scaler_features = list(app_state.scaler.feature_names_in_) if hasattr(app_state.scaler, 'feature_names_in_') else numeric_cols
        cols_to_scale = [c for c in scaler_features if c in df.columns]
        if cols_to_scale:
            df[cols_to_scale] = app_state.scaler.transform(df[cols_to_scale])

    # Compute missing rate
    total_features = len(app_state.feature_names) if app_state.feature_names else df.shape[1]
    missing_count = df.isna().sum().sum()
    missing_rate = missing_count / (total_features if total_features > 0 else 1)
    prom.update_missing_rate(missing_rate)

    return df


def check_drift(input_df: pd.DataFrame):
    """Check data drift against reference distribution."""
    if app_state.reference_data is None:
        return

    numeric_cols = input_df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols[:5]:  # Check top 5 numeric features
        if col in app_state.reference_data.columns:
            try:
                ref_values = app_state.reference_data[col].values
                cur_values = input_df[col].values
                if len(cur_values) > 0:
                    drift = prom.compute_drift_score(ref_values, cur_values)
                    prom.update_drift_score(col, drift)
            except Exception:
                pass


# ──────────────────────────── Lifespan ─────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and artifacts on startup."""
    logger.info("Starting application...")
    load_start = time.time()

    try:
        # Load model
        if os.path.exists(MODEL_PATH):
            app_state.model = joblib.load(MODEL_PATH)
            logger.info(f"Model loaded from {MODEL_PATH}")
        else:
            logger.warning(f"Model not found at {MODEL_PATH}")

        # Load scaler
        if os.path.exists(SCALER_PATH):
            app_state.scaler = joblib.load(SCALER_PATH)
            logger.info(f"Scaler loaded from {SCALER_PATH}")

        # Load feature names
        if os.path.exists(FEATURES_PATH):
            with open(FEATURES_PATH, "r") as f:
                app_state.feature_names = json.load(f)
            logger.info(f"Feature names loaded: {len(app_state.feature_names)} features")

        # Load reference data for drift detection
        if os.path.exists(REFERENCE_DATA_PATH):
            app_state.reference_data = pd.read_csv(REFERENCE_DATA_PATH)
            logger.info(f"Reference data loaded: {app_state.reference_data.shape}")

        app_state.model_loaded = app_state.model is not None
        load_duration = time.time() - load_start
        prom.set_model_load_time(load_duration)
        logger.info(f"Application ready! (load time: {load_duration:.2f}s)")

    except Exception as e:
        logger.error(f"Error loading model: {e}")

    yield

    logger.info("Shutting down application...")


# ──────────────────────────── FastAPI App ───────────────────────────────
app = FastAPI(
    title="Churn Prediction API — SMSML_Ihya_Abdillah",
    description="ML Model Serving for Telco Customer Churn Prediction",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────── Middleware ────────────────────────────────
@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    """Track request latency and error rates."""
    prom.track_active_request()
    start_time = time.time()

    try:
        response = await call_next(request)
        duration = time.time() - start_time
        prom.record_inference_latency(
            endpoint=request.url.path,
            method=request.method,
            duration=duration,
        )
        if response.status_code >= 400:
            prom.record_http_error(response.status_code, request.url.path)
        return response
    except Exception as e:
        prom.record_http_error(500, request.url.path)
        raise e
    finally:
        prom.release_active_request()


# ──────────────────────────── Endpoints ────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if app_state.model_loaded else "degraded",
        model_loaded=app_state.model_loaded,
        uptime_seconds=round(time.time() - app_state.start_time, 2),
    )


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    metrics_data = prom.get_metrics()
    return Response(
        content=metrics_data,
        media_type=prom.get_content_type(),
    )


@app.get("/model/info")
async def model_info():
    """Return model metadata."""
    return {
        "model_loaded": app_state.model_loaded,
        "model_type": type(app_state.model).__name__ if app_state.model else None,
        "n_features": len(app_state.feature_names) if app_state.feature_names else 0,
        "feature_names": app_state.feature_names,
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(customer: CustomerInput):
    """Single customer churn prediction."""
    if not app_state.model_loaded:
        prom.record_http_error(503, "/predict")
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Preprocess
        input_df = preprocess_input(customer)

        # Predict
        prediction = int(app_state.model.predict(input_df)[0])
        probabilities = app_state.model.predict_proba(input_df)[0]
        churn_prob = float(probabilities[1])
        confidence = float(max(probabilities))

        # Record metrics
        prom.record_prediction(
            endpoint="/predict",
            status="success",
            prediction=prediction,
            probability=churn_prob,
        )

        # Drift check
        check_drift(input_df)

        return PredictionResponse(
            prediction=prediction,
            prediction_label="Churn" if prediction == 1 else "No Churn",
            probability=round(churn_prob, 4),
            confidence=round(confidence, 4),
        )

    except Exception as e:
        prom.record_prediction(
            endpoint="/predict", status="error", prediction=-1, probability=0.0
        )
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(batch: BatchInput):
    """Batch customer churn predictions."""
    if not app_state.model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    predictions = []
    for customer in batch.customers:
        try:
            input_df = preprocess_input(customer)
            pred = int(app_state.model.predict(input_df)[0])
            probs = app_state.model.predict_proba(input_df)[0]
            churn_prob = float(probs[1])
            confidence = float(max(probs))

            prom.record_prediction("/predict/batch", "success", pred, churn_prob)

            predictions.append(PredictionResponse(
                prediction=pred,
                prediction_label="Churn" if pred == 1 else "No Churn",
                probability=round(churn_prob, 4),
                confidence=round(confidence, 4),
            ))
        except Exception as e:
            logger.error(f"Batch prediction error: {e}")
            prom.record_prediction("/predict/batch", "error", -1, 0.0)
            predictions.append(PredictionResponse(
                prediction=-1,
                prediction_label="Error",
                probability=0.0,
                confidence=0.0,
            ))

    return BatchResponse(predictions=predictions, count=len(predictions))


# ──────────────────────────── Main ─────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
    )
