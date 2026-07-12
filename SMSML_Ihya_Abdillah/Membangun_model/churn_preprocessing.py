"""
churn_preprocessing.py — Modular Preprocessing Pipeline
========================================================
Telco Customer Churn Dataset
Proyek: SMSML_Ihya_Abdillah
Dicoding: Membangun Sistem Machine Learning

Modul ini menyediakan pipeline preprocessing end-to-end:
  1. Data Loading
  2. Data Cleaning (missing values, dtype fixes)
  3. Feature Engineering (tenure groups, charge ratios)
  4. Feature Encoding (Label/One-Hot)
  5. Feature Scaling (StandardScaler)
  6. Data Splitting (stratified 80/20)
"""

import os
import sys
import json
import logging
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

# ──────────────────────────── Logging Setup ────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# ──────────────────────────── Constants ────────────────────────────────
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
RAW_DATA_DIR = os.path.join("data", "raw")
PROCESSED_DATA_DIR = os.path.join("data", "processed")
ARTIFACTS_DIR = os.path.join("data", "artifacts")

NUMERIC_FEATURES = [
    "tenure", "MonthlyCharges", "TotalCharges",
]
CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
TARGET = "Churn"
ID_COL = "customerID"


# ═══════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ═══════════════════════════════════════════════════════════════════════
def load_data(path: str | None = None) -> pd.DataFrame:
    """
    Load the Telco Customer Churn dataset.
    If `path` is provided, read from local CSV; otherwise download from URL.
    """
    if path and os.path.isfile(path):
        logger.info(f"Loading data from local file: {path}")
        df = pd.read_csv(path)
    else:
        logger.info("Downloading dataset from GitHub (IBM)...")
        df = pd.read_csv(DATA_URL)
        os.makedirs(RAW_DATA_DIR, exist_ok=True)
        raw_path = os.path.join(RAW_DATA_DIR, "Telco-Customer-Churn.csv")
        df.to_csv(raw_path, index=False)
        logger.info(f"Raw data saved -> {raw_path}")

    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Columns: {list(df.columns)}")
    return df


# ═══════════════════════════════════════════════════════════════════════
# 2. DATA CLEANING
# ═══════════════════════════════════════════════════════════════════════
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values and fix data types.
    - TotalCharges contains whitespace strings -> convert to float, fill NaN with 0.
    - Drop customerID (non-informative).
    """
    df = df.copy()

    # TotalCharges: whitespace -> NaN -> 0 (new customers with 0 tenure)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_count = df["TotalCharges"].isna().sum()
    if missing_count > 0:
        logger.info(f"Filling {missing_count} missing TotalCharges with 0.0")
        df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # Drop ID column
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])
        logger.info(f"Dropped column: {ID_COL}")

    # Encode target: Yes -> 1, No -> 0
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0}).astype(int)
    logger.info(f"Target distribution:\n{df[TARGET].value_counts().to_string()}")

    logger.info(f"Cleaned data shape: {df.shape}")
    return df


# ═══════════════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════
def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features to improve model performance.
    """
    df = df.copy()

    # Tenure Groups (binned)
    bins = [0, 12, 24, 48, 60, 72]
    labels = ["0-12", "13-24", "25-48", "49-60", "61-72"]
    df["TenureGroup"] = pd.cut(df["tenure"], bins=bins, labels=labels, include_lowest=True)
    logger.info("Created feature: TenureGroup")

    # Charge ratio: monthly / total (avoid division by zero)
    df["ChargeRatio"] = np.where(
        df["TotalCharges"] > 0,
        df["MonthlyCharges"] / df["TotalCharges"],
        0.0
    )
    logger.info("Created feature: ChargeRatio")

    # Average monthly charge over tenure
    df["AvgMonthlyCharge"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"],
        df["MonthlyCharges"]
    )
    logger.info("Created feature: AvgMonthlyCharge")

    # Number of services subscribed
    service_columns = [
        "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    df["NumServices"] = df[service_columns].apply(
        lambda row: sum(1 for v in row if v not in ["No", "No phone service", "No internet service"]),
        axis=1,
    )
    logger.info("Created feature: NumServices")

    return df


# ═══════════════════════════════════════════════════════════════════════
# 4. FEATURE ENCODING
# ═══════════════════════════════════════════════════════════════════════
def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical features using One-Hot Encoding.
    """
    df = df.copy()

    # Identify all object/category columns (excluding target)
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if TARGET in cat_cols:
        cat_cols.remove(TARGET)

    logger.info(f"Encoding {len(cat_cols)} categorical columns: {cat_cols}")

    df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)

    logger.info(f"Shape after encoding: {df.shape}")
    return df


# ═══════════════════════════════════════════════════════════════════════
# 5. FEATURE SCALING
# ═══════════════════════════════════════════════════════════════════════
def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    numeric_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    Apply StandardScaler to numeric columns.
    Returns scaled DataFrames and the fitted scaler.
    """
    if numeric_cols is None:
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

    scaler = StandardScaler()
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

    logger.info(f"Scaled {len(numeric_cols)} numeric columns")
    return X_train, X_test, scaler


# ═══════════════════════════════════════════════════════════════════════
# 6. DATA SPLITTING
# ═══════════════════════════════════════════════════════════════════════
def split_data(
    df: pd.DataFrame,
    target_col: str = TARGET,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Stratified train/test split.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    logger.info(
        f"Split -> Train: {X_train.shape[0]} samples, Test: {X_test.shape[0]} samples"
    )
    return X_train, X_test, y_train, y_test


# ═══════════════════════════════════════════════════════════════════════
# 7. FULL PIPELINE ORCHESTRATION
# ═══════════════════════════════════════════════════════════════════════
def run_pipeline(data_path: str | None = None) -> dict:
    """
    Execute the complete preprocessing pipeline end-to-end.
    Returns a dict with paths to all saved artifacts.
    """
    logger.info("=" * 60)
    logger.info("STARTING PREPROCESSING PIPELINE")
    logger.info("=" * 60)

    # Step 1: Load
    df = load_data(data_path)

    # Step 2: Clean
    df = clean_data(df)

    # Step 3: Feature Engineering
    df = feature_engineering(df)

    # Step 4: Encode
    df = encode_features(df)

    # Step 5: Split
    X_train, X_test, y_train, y_test = split_data(df)

    # Step 6: Scale
    X_train, X_test, scaler = scale_features(
        X_train.copy(), X_test.copy()
    )

    # ── Save artifacts ──────────────────────────────────────────────
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    X_train.to_csv(os.path.join(PROCESSED_DATA_DIR, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(PROCESSED_DATA_DIR, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(PROCESSED_DATA_DIR, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(PROCESSED_DATA_DIR, "y_test.csv"), index=False)

    scaler_path = os.path.join(ARTIFACTS_DIR, "scaler.joblib")
    joblib.dump(scaler, scaler_path)

    # Save feature names for inference
    feature_names = X_train.columns.tolist()
    features_path = os.path.join(ARTIFACTS_DIR, "feature_names.json")
    with open(features_path, "w") as f:
        json.dump(feature_names, f, indent=2)

    # Save pipeline metadata
    metadata = {
        "n_train_samples": int(X_train.shape[0]),
        "n_test_samples": int(X_test.shape[0]),
        "n_features": int(X_train.shape[1]),
        "feature_names": feature_names,
        "target_column": TARGET,
        "test_size": 0.2,
        "random_state": 42,
    }
    metadata_path = os.path.join(ARTIFACTS_DIR, "pipeline_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("=" * 60)
    logger.info("PREPROCESSING PIPELINE COMPLETE")
    logger.info(f"  Processed data -> {PROCESSED_DATA_DIR}")
    logger.info(f"  Artifacts      -> {ARTIFACTS_DIR}")
    logger.info("=" * 60)

    return {
        "X_train_path": os.path.join(PROCESSED_DATA_DIR, "X_train.csv"),
        "X_test_path": os.path.join(PROCESSED_DATA_DIR, "X_test.csv"),
        "y_train_path": os.path.join(PROCESSED_DATA_DIR, "y_train.csv"),
        "y_test_path": os.path.join(PROCESSED_DATA_DIR, "y_test.csv"),
        "scaler_path": scaler_path,
        "features_path": features_path,
        "metadata_path": metadata_path,
    }


# ═══════════════════════════════════════════════════════════════════════
# CLI Entry Point
# ═══════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Telco Churn Preprocessing Pipeline")
    parser.add_argument(
        "--data-path", type=str, default=None,
        help="Path to local CSV file. If not provided, downloads from URL.",
    )
    args = parser.parse_args()

    artifacts = run_pipeline(data_path=args.data_path)
    print("\nSaved artifact paths:")
    for key, path in artifacts.items():
        print(f"  {key}: {path}")
