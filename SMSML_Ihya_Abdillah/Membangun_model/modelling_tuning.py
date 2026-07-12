"""
modelling_tuning.py — Hyperparameter Tuning with MLflow Tracking
=================================================================
Proyek: SMSML_Ihya_Abdillah
Dicoding: Membangun Sistem Machine Learning

Performs GridSearchCV / RandomizedSearchCV on the best baseline model
(Random Forest / Gradient Boosting) with full MLflow experiment tracking.
Each trial is logged as a nested MLflow run.
"""

import os
import sys
import json
import logging
import warnings

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    make_scorer,
)

import mlflow
import mlflow.sklearn

warnings.filterwarnings("ignore")

# ──────────────────────────── Logging ──────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# ──────────────────────────── Constants ────────────────────────────────
PROCESSED_DATA_DIR = os.path.join("data", "processed")
MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Churn_Tuning_Experiments"


# ──────────────────────────── Data Loading ─────────────────────────────
def load_processed_data() -> tuple:
    """Load preprocessed train/test splits."""
    X_train = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "y_train.csv")).squeeze()
    y_test = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "y_test.csv")).squeeze()
    logger.info(f"Loaded data — Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test


# ──────────────────────────── Artifact Helpers ─────────────────────────
def save_confusion_matrix(y_true, y_pred, filepath: str) -> str:
    """Generate and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Purples",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
        ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title("Confusion Matrix (Tuned Model)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(filepath, dpi=150)
    plt.close(fig)
    return filepath


def save_classification_report(y_true, y_pred, filepath: str) -> str:
    """Generate and save classification report as JSON."""
    report = classification_report(
        y_true, y_pred,
        target_names=["No Churn", "Churn"],
        output_dict=True,
    )
    with open(filepath, "w") as f:
        json.dump(report, f, indent=2)
    return filepath


# ──────────────────────────── Tuning Config ────────────────────────────

# Random Forest parameter grid
RF_PARAM_DISTRIBUTIONS = {
    "n_estimators": [50, 100, 200, 300, 500],
    "max_depth": [5, 10, 15, 20, None],
    "min_samples_split": [2, 5, 10, 15],
    "min_samples_leaf": [1, 2, 4, 8],
    "max_features": ["sqrt", "log2", None],
    "class_weight": ["balanced", "balanced_subsample", None],
}

# Gradient Boosting parameter grid
GB_PARAM_DISTRIBUTIONS = {
    "n_estimators": [50, 100, 200, 300],
    "max_depth": [3, 5, 7, 10],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "max_features": ["sqrt", "log2", None],
}


# ──────────────────────────── Tuning Function ──────────────────────────
def tune_model(
    model_class,
    model_name: str,
    param_distributions: dict,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    n_iter: int = 30,
):
    """
    Run RandomizedSearchCV with nested MLflow logging.
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"HYPERPARAMETER TUNING: {model_name}")
    logger.info(f"{'='*60}")

    with mlflow.start_run(run_name=f"{model_name}_Tuning_Parent"):
        # Log tuning metadata
        mlflow.log_param("model_type", model_name)
        mlflow.log_param("tuning_method", "RandomizedSearchCV")
        mlflow.log_param("n_iter", n_iter)
        mlflow.log_param("cv_folds", 5)
        mlflow.set_tag("project", "SMSML_Ihya_Abdillah")
        mlflow.set_tag("stage", "tuning")

        # Setup cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scorer = make_scorer(f1_score)

        # Run RandomizedSearchCV
        model = model_class(random_state=42)
        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_distributions,
            n_iter=n_iter,
            cv=cv,
            scoring=scorer,
            n_jobs=-1,
            random_state=42,
            verbose=1,
            return_train_score=True,
        )

        search.fit(X_train, y_train)

        # ── Log each CV trial as a nested run ──
        cv_results = pd.DataFrame(search.cv_results_)
        for i in range(min(n_iter, len(cv_results))):
            with mlflow.start_run(
                run_name=f"Trial_{i+1}",
                nested=True,
            ):
                trial_params = cv_results.loc[i, "params"]
                mlflow.log_params(trial_params)
                mlflow.log_metric("cv_mean_f1", cv_results.loc[i, "mean_test_score"])
                mlflow.log_metric("cv_std_f1", cv_results.loc[i, "std_test_score"])
                mlflow.log_metric("cv_mean_train_f1", cv_results.loc[i, "mean_train_score"])
                mlflow.log_metric("rank", int(cv_results.loc[i, "rank_test_score"]))

        # ── Evaluate best model on test set ──
        best_model = search.best_estimator_
        y_pred = best_model.predict(X_test)
        y_prob = (
            best_model.predict_proba(X_test)[:, 1]
            if hasattr(best_model, "predict_proba")
            else None
        )

        metrics = {
            "test_accuracy": accuracy_score(y_test, y_pred),
            "test_precision": precision_score(y_test, y_pred, zero_division=0),
            "test_recall": recall_score(y_test, y_pred, zero_division=0),
            "test_f1_score": f1_score(y_test, y_pred, zero_division=0),
            "best_cv_f1": search.best_score_,
        }
        if y_prob is not None:
            metrics["test_roc_auc"] = roc_auc_score(y_test, y_prob)

        # ── Log best results to parent run ──
        mlflow.log_params({f"best_{k}": v for k, v in search.best_params_.items()})
        mlflow.log_metrics(metrics)

        for name, value in metrics.items():
            logger.info(f"  {name}: {value:.4f}")

        # ── Log best model ──
        mlflow.sklearn.log_model(best_model, artifact_path="best_model")

        # ── Custom Artifact 1: Confusion Matrix PNG ──
        cm_path = "confusion_matrix.png"
        save_confusion_matrix(y_test, y_pred, cm_path)
        mlflow.log_artifact(cm_path, artifact_path="evaluation")
        os.remove(cm_path)

        # ── Custom Artifact 2: Classification Report JSON ──
        cr_path = "classification_report.json"
        save_classification_report(y_test, y_pred, cr_path)
        mlflow.log_artifact(cr_path, artifact_path="evaluation")
        os.remove(cr_path)

        # ── Save CV results as artifact ──
        cv_results_path = "cv_results.csv"
        cv_results.to_csv(cv_results_path, index=False)
        mlflow.log_artifact(cv_results_path, artifact_path="evaluation")
        os.remove(cv_results_path)

        logger.info(f"\n[BEST] Best Parameters: {search.best_params_}")
        logger.info(f"[BEST] Best CV F1: {search.best_score_:.4f}")

    return best_model, metrics


# ──────────────────────────── Main ─────────────────────────────────────
def main():
    """Run hyperparameter tuning with local MLflow tracking."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    logger.info(f"MLflow tracking URI: {MLFLOW_TRACKING_URI}")
    logger.info(f"Experiment: {EXPERIMENT_NAME}")

    X_train, X_test, y_train, y_test = load_processed_data()

    # Tune Random Forest
    best_rf, rf_metrics = tune_model(
        model_class=RandomForestClassifier,
        model_name="Random Forest",
        param_distributions=RF_PARAM_DISTRIBUTIONS,
        X_train=X_train, X_test=X_test,
        y_train=y_train, y_test=y_test,
        n_iter=30,
    )

    # Tune Gradient Boosting
    best_gb, gb_metrics = tune_model(
        model_class=GradientBoostingClassifier,
        model_name="Gradient Boosting",
        param_distributions=GB_PARAM_DISTRIBUTIONS,
        X_train=X_train, X_test=X_test,
        y_train=y_train, y_test=y_test,
        n_iter=30,
    )

    # ── Final Comparison ──
    logger.info("\n" + "=" * 60)
    logger.info("TUNING RESULTS COMPARISON")
    logger.info("=" * 60)
    comparison = pd.DataFrame({
        "Random Forest (Tuned)": rf_metrics,
        "Gradient Boosting (Tuned)": gb_metrics,
    })
    logger.info(f"\n{comparison.to_string()}")

    # Save best model locally
    import joblib
    os.makedirs(os.path.join("data", "models"), exist_ok=True)
    if rf_metrics["test_f1_score"] >= gb_metrics["test_f1_score"]:
        best_overall = best_rf
        best_name = "Random Forest"
    else:
        best_overall = best_gb
        best_name = "Gradient Boosting"

    model_path = os.path.join("data", "models", "best_model.joblib")
    joblib.dump(best_overall, model_path)
    logger.info(f"\n[BEST] Overall Best: {best_name} -> saved to {model_path}")


def main_dagshub():
    """Run hyperparameter tuning with DagsHub remote tracking."""
    import dagshub

    dagshub.init(
        repo_owner='Aaihya',
        repo_name='SMSML_Ihya_Abdillah',
        mlflow=True,
    )

    mlflow.set_experiment(EXPERIMENT_NAME)
    logger.info("DagsHub remote tracking initialized")

    X_train, X_test, y_train, y_test = load_processed_data()

    # Tune Random Forest
    best_rf, rf_metrics = tune_model(
        model_class=RandomForestClassifier,
        model_name="Random Forest",
        param_distributions=RF_PARAM_DISTRIBUTIONS,
        X_train=X_train, X_test=X_test,
        y_train=y_train, y_test=y_test,
        n_iter=30,
    )

    # Tune Gradient Boosting
    best_gb, gb_metrics = tune_model(
        model_class=GradientBoostingClassifier,
        model_name="Gradient Boosting",
        param_distributions=GB_PARAM_DISTRIBUTIONS,
        X_train=X_train, X_test=X_test,
        y_train=y_train, y_test=y_test,
        n_iter=30,
    )

    # Save best model locally
    import joblib
    os.makedirs(os.path.join("data", "models"), exist_ok=True)
    if rf_metrics["test_f1_score"] >= gb_metrics["test_f1_score"]:
        best_overall = best_rf
        best_name = "Random Forest"
    else:
        best_overall = best_gb
        best_name = "Gradient Boosting"

    model_path = os.path.join("data", "models", "best_model.joblib")
    joblib.dump(best_overall, model_path)
    logger.info(f"\n[BEST] Overall Best: {best_name} -> saved to {model_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Hyperparameter Tuning")
    parser.add_argument(
        "--remote", action="store_true",
        help="Use DagsHub remote tracking instead of local MLflow server",
    )
    args = parser.parse_args()

    if args.remote:
        main_dagshub()
    else:
        main()
