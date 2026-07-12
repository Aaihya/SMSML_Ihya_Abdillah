"""
prometheus_exporter.py — Custom Prometheus Metrics for ML Serving
=================================================================
Proyek: SMSML_Ihya_Abdillah
Dicoding: Membangun Sistem Machine Learning

Defines 10+ custom Prometheus metrics for comprehensive ML monitoring:
  1. inference_latency_seconds        — Histogram (request latency)
  2. prediction_request_total         — Counter (total predictions)
  3. http_error_total                 — Counter (HTTP errors by status)
  4. cpu_usage_percent                — Gauge (system CPU)
  5. memory_usage_percent             — Gauge (system memory)
  6. data_drift_score                 — Gauge (feature distribution shift)
  7. prediction_distribution          — Histogram (predicted probabilities)
  8. model_confidence_score           — Gauge (avg prediction confidence)
  9. feature_missing_rate             — Gauge (% missing input features)
 10. active_requests                  — Gauge (concurrent in-flight requests)
 11. prediction_class_total           — Counter (predictions by class)
 12. model_load_time_seconds          — Gauge (model loading duration)
"""

import time
import psutil
import numpy as np
from prometheus_client import (
    Counter, Gauge, Histogram, Summary,
    CollectorRegistry, generate_latest, CONTENT_TYPE_LATEST,
)

# ──────────────────────────── Registry ─────────────────────────────────
# Use a custom registry to avoid default process/platform collectors
# that may conflict with the FastAPI app.
REGISTRY = CollectorRegistry(auto_describe=True)


# ═══════════════════════════════════════════════════════════════════════
# METRIC DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════

# 1. Inference Latency (Histogram)
INFERENCE_LATENCY = Histogram(
    name="inference_latency_seconds",
    documentation="Time taken for model inference in seconds",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
    labelnames=["endpoint", "method"],
    registry=REGISTRY,
)

# 2. Total Prediction Requests (Counter)
PREDICTION_REQUEST_TOTAL = Counter(
    name="prediction_request_total",
    documentation="Total number of prediction requests received",
    labelnames=["endpoint", "status"],
    registry=REGISTRY,
)

# 3. HTTP Errors (Counter)
HTTP_ERROR_TOTAL = Counter(
    name="http_error_total",
    documentation="Total number of HTTP errors by status code",
    labelnames=["status_code", "endpoint"],
    registry=REGISTRY,
)

# 4. CPU Usage (Gauge)
CPU_USAGE_PERCENT = Gauge(
    name="cpu_usage_percent",
    documentation="Current CPU usage percentage",
    registry=REGISTRY,
)

# 5. Memory Usage (Gauge)
MEMORY_USAGE_PERCENT = Gauge(
    name="memory_usage_percent",
    documentation="Current memory usage percentage",
    registry=REGISTRY,
)

# 6. Data Drift Score (Gauge)
DATA_DRIFT_SCORE = Gauge(
    name="data_drift_score",
    documentation="Feature distribution shift score (0=no drift, 1=full drift)",
    labelnames=["feature"],
    registry=REGISTRY,
)

# 7. Prediction Distribution (Histogram)
PREDICTION_DISTRIBUTION = Histogram(
    name="prediction_probability_distribution",
    documentation="Distribution of predicted probabilities",
    buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    registry=REGISTRY,
)

# 8. Model Confidence Score (Gauge)
MODEL_CONFIDENCE_SCORE = Gauge(
    name="model_confidence_score",
    documentation="Average model prediction confidence (max probability)",
    registry=REGISTRY,
)

# 9. Feature Missing Rate (Gauge)
FEATURE_MISSING_RATE = Gauge(
    name="feature_missing_rate",
    documentation="Percentage of missing features in input data",
    registry=REGISTRY,
)

# 10. Active Requests (Gauge)
ACTIVE_REQUESTS = Gauge(
    name="active_requests",
    documentation="Number of currently active (in-flight) requests",
    registry=REGISTRY,
)

# 11. Prediction Class Distribution (Counter)
PREDICTION_CLASS_TOTAL = Counter(
    name="prediction_class_total",
    documentation="Total predictions per class",
    labelnames=["predicted_class"],
    registry=REGISTRY,
)

# 12. Model Load Time (Gauge)
MODEL_LOAD_TIME = Gauge(
    name="model_load_time_seconds",
    documentation="Time taken to load the ML model in seconds",
    registry=REGISTRY,
)


# ═══════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════

def update_system_metrics():
    """Update CPU and memory usage gauges."""
    CPU_USAGE_PERCENT.set(psutil.cpu_percent(interval=None))
    MEMORY_USAGE_PERCENT.set(psutil.virtual_memory().percent)


def record_inference_latency(endpoint: str, method: str, duration: float):
    """Record inference latency for a specific endpoint."""
    INFERENCE_LATENCY.labels(endpoint=endpoint, method=method).observe(duration)


def record_prediction(endpoint: str, status: str, prediction: int, probability: float):
    """Record a prediction event with all related metrics."""
    PREDICTION_REQUEST_TOTAL.labels(endpoint=endpoint, status=status).inc()
    PREDICTION_CLASS_TOTAL.labels(predicted_class=str(prediction)).inc()
    PREDICTION_DISTRIBUTION.observe(probability)
    MODEL_CONFIDENCE_SCORE.set(probability)


def record_http_error(status_code: int, endpoint: str):
    """Record an HTTP error."""
    HTTP_ERROR_TOTAL.labels(status_code=str(status_code), endpoint=endpoint).inc()


def update_drift_score(feature_name: str, score: float):
    """Update the data drift score for a specific feature."""
    DATA_DRIFT_SCORE.labels(feature=feature_name).set(score)


def update_missing_rate(rate: float):
    """Update the feature missing rate."""
    FEATURE_MISSING_RATE.set(rate)


def track_active_request():
    """Context manager for tracking active requests."""
    ACTIVE_REQUESTS.inc()
    return ACTIVE_REQUESTS


def release_active_request():
    """Release an active request slot."""
    ACTIVE_REQUESTS.dec()


def set_model_load_time(duration: float):
    """Record the model loading time."""
    MODEL_LOAD_TIME.set(duration)


def compute_drift_score(reference_values: np.ndarray, current_values: np.ndarray) -> float:
    """
    Compute a simple drift score using Population Stability Index (PSI).
    Returns a score between 0 (no drift) and 1+ (significant drift).
    """
    eps = 1e-10
    n_bins = 10

    # Create bins from reference distribution
    breakpoints = np.percentile(reference_values, np.linspace(0, 100, n_bins + 1))
    breakpoints = np.unique(breakpoints)

    ref_counts = np.histogram(reference_values, bins=breakpoints)[0] + eps
    cur_counts = np.histogram(current_values, bins=breakpoints)[0] + eps

    ref_pct = ref_counts / ref_counts.sum()
    cur_pct = cur_counts / cur_counts.sum()

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)


def get_metrics():
    """Generate Prometheus metrics output."""
    update_system_metrics()
    return generate_latest(REGISTRY)


def get_content_type():
    """Return the Prometheus content type."""
    return CONTENT_TYPE_LATEST
