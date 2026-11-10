from abc import ABC, abstractmethod
import subprocess
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import shap
import logging

from minio_storage import save, model_key, explainer_key, candidate_key, StorageSingleton
from model_config import ModelFactory

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# PORT
# ─────────────────────────────────────────────

class Trainer(ABC):
    """
    Port — training contract.
    Implement for sklearn, PyTorch, TensorFlow, or any future framework.
    Adding a new training paradigm = new implementation. Nothing else changes.
    """

    @abstractmethod
    def train(self) -> dict:
        """Train all models. Returns dict of name → trained model."""
        ...

    @abstractmethod
    def get_trained_models(self) -> dict:
        """Return trained models without retraining."""
        ...


# ─────────────────────────────────────────────
# SHAP HELPER
# Isolated — works for any tree-based model.
# Returns explainer and shap values.
# ─────────────────────────────────────────────

SHAP_SAMPLE_SIZE = 5000


def _compute_shap(model, X: np.ndarray, feature_names: list) -> tuple:
    """
    Computes SHAP values for tree-based models.
    Returns (explainer, shap_values, importance_df)

    Uses TreeExplainer — fast, exact, works for:
    XGBoost, RandomForest, LightGBM, ExtraTrees.

    For non-tree models (LogisticRegression) falls back
    to LinearExplainer cleanly.
    """
    # A sample is enough for global importance and keeps retraining fast.
    if X.shape[0] > SHAP_SAMPLE_SIZE:
        rows = np.random.default_rng(42).choice(X.shape[0], SHAP_SAMPLE_SIZE, replace=False)
        X = X[rows]

    try:
        # Tree-based models — fast and exact
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)

        # For binary classification RandomForest returns list [class0, class1]
        # Take class 1 (fraud) values
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

    except Exception:
        # Fallback for linear models like LogisticRegression
        explainer = shap.LinearExplainer(model, X)
        shap_values = explainer.shap_values(X)

    # Global feature importance — mean absolute SHAP value per feature
    importance_df = pd.DataFrame({
        "feature":    feature_names,
        "shap_importance": np.abs(shap_values).mean(axis=0)
    }).sort_values("shap_importance", ascending=False)

    return explainer, shap_values, importance_df, X


def _save_shap_artifacts(
    name: str,
    explainer,
    shap_values: np.ndarray,
    importance_df: pd.DataFrame,
    feature_names: list,
    X: np.ndarray,
):
    """
    Saves SHAP artifacts to MLflow and MinIO.
    Isolated so MLTrainer.train() stays clean.
    """
    import matplotlib.pyplot as plt

    # 1. Save importance CSV to MLflow
    importance_path = f"shap_importance_{name}.csv"
    importance_df.to_csv(importance_path, index=False)
    mlflow.log_artifact(importance_path)

    # 2. Save SHAP summary plot to MLflow
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        features=X,
        feature_names=feature_names,
        show=False,
        plot_type="bar"        # global bar chart — cleaner for logging
    )
    plot_path = f"shap_summary_{name}.png"
    plt.savefig(plot_path, bbox_inches="tight", dpi=150)
    plt.close()
    mlflow.log_artifact(plot_path)

    # 3. Save SHAP values as numpy array to MLflow
    shap_values_path = f"shap_values_{name}.npy"
    np.save(shap_values_path, shap_values)
    mlflow.log_artifact(shap_values_path)

    # 4. Save explainer to MinIO — needed at inference time
    # for local (per-prediction) explanations
    storage = StorageSingleton.get()
    uri = storage.save(explainer, candidate_key(explainer_key(name)))
    mlflow.log_param(f"{name}_explainer_minio_uri", uri)

    logger.info(f"SHAP artifacts saved for {name} — explainer at {uri}")


# ─────────────────────────────────────────────
# IMPLEMENTATION
# ─────────────────────────────────────────────

class MLTrainer(Trainer):
    """
    Sklearn/XGBoost trainer with SHAP explainability.
    Logs models, feature importance, and SHAP artifacts to MLflow.
    Saves models and explainers to MinIO for inference.
    """

    def __init__(self, X_train, y_train, feature_names: list):
        self.X_train = X_train
        self.y_train = y_train
        self.feature_names = feature_names
        self._trained_models = {}

    def train(self) -> dict:
        mlflow.set_experiment("fraud-detection")

        try:
            git_commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"]
            ).decode().strip()
        except Exception:
            git_commit = "unknown"

        model_factory = ModelFactory()

        for name in model_factory.available_models():
            model = model_factory.create_model(name)

            with mlflow.start_run(run_name=name):
                mlflow.log_param("git_commit", git_commit)
                mlflow.log_params(model.get_params())

                # ── Train ────────────────────────────────────────────────────
                model.fit(self.X_train, self.y_train)

                # ── Log model to MLflow ──────────────────────────────────────
                mlflow.sklearn.log_model(
                    model,
                    artifact_path="model",
                    registered_model_name=f"fraud-{name}"
                )

                # ── Traditional feature importance (tree models) ─────────────
                if model_factory.supports_feature_importance(name):
                    importance = pd.DataFrame({
                        "feature":    self.feature_names,
                        "importance": model.feature_importances_
                    }).sort_values("importance", ascending=False)
                    importance.to_csv("feature_importance.csv", index=False)
                    mlflow.log_artifact("feature_importance.csv")

                # ── SHAP explainability ──────────────────────────────────────
                try:
                    explainer, shap_values, shap_importance, X_sample = _compute_shap(
                        model, self.X_train, self.feature_names
                    )
                    _save_shap_artifacts(
                        name, explainer, shap_values,
                        shap_importance, self.feature_names, X_sample
                    )
                    # Log top 5 most important features as MLflow params
                    # for quick visibility in MLflow UI
                    for i, row in shap_importance.head(5).iterrows():
                        mlflow.log_metric(
                            f"shap_top_feature_{i+1}_{row['feature']}",
                            round(row['shap_importance'], 4)
                        )
                except Exception as e:
                    # SHAP failure never kills training
                    logger.warning(f"SHAP computation skipped for {name}: {e}")

                # ── Save model to MinIO ──────────────────────────────────────
                uri = save(model, candidate_key(model_key(name)))
                mlflow.log_param(f"{name}_minio_uri", uri)

                self._trained_models[name] = model
                logger.info(f"Trained and logged: {name}")

        return self._trained_models

    def get_trained_models(self) -> dict:
        return self._trained_models