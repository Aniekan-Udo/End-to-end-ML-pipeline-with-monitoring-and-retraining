"""
Shared validate, tune and promote step for the training and retraining flows.

Candidates are stored under candidates/. A candidate only replaces production
if it beats the current production model on the same test rows, so a worse
retrain leaves the served model untouched.
"""
import logging
from datetime import datetime, timezone

import mlflow
from mlflow.tracking import MlflowClient
from sklearn.metrics import average_precision_score

from inference import Inference
from minio_storage import (
    StorageSingleton,
    candidate_key,
    clip_boundary_key,
    explainer_key,
    model_key,
    preprocessor_key,
    production_pointer_key,
    save,
    save_parquet,
)
from model_config import ModelFactory
from train import _compute_shap, _save_shap_artifacts
from validate import Validator

logger = logging.getLogger(__name__)

REFERENCE_DATA_KEY = "reference/reference_data.parquet"


def save_candidate_preprocessing(preprocessor, clip_bounds: dict) -> None:
    """Stage preprocessing artifacts alongside the candidate models."""
    save(preprocessor, candidate_key(preprocessor_key()))
    save(clip_bounds, candidate_key(clip_boundary_key()))


def should_promote(candidate_pr_auc: float, production_pr_auc: float | None,
                   min_improvement: float = 0.0) -> bool:
    """Promote if nothing is in production, or the candidate is strictly better."""
    if production_pr_auc is None:
        return True
    return candidate_pr_auc > production_pr_auc + min_improvement


def score_production(X_test_raw, y_test) -> tuple[str | None, float | None]:
    """
    PR-AUC of the current production model on the candidate's test rows.

    Errors propagate on purpose: if production cannot be scored, the run fails
    and production stays as it is. Test amounts were clipped with the candidate's
    bounds and are re-clipped with production's, a small effect limited to the tails.
    """
    storage = StorageSingleton.get()
    if not storage.exists(production_pointer_key()):
        return None, None
    name = storage.load(production_pointer_key())["model_name"]
    proba = Inference(best_model_name=name).predict_proba(X_test_raw)
    return name, float(average_precision_score(y_test, proba))


def promote(model_name: str, metrics: dict) -> dict:
    """Copy candidate artifacts to production, writing the pointer last."""
    storage = StorageSingleton.get()
    keys = [preprocessor_key(), clip_boundary_key(), explainer_key(model_name), model_key(model_name)]
    for key in keys:
        source = candidate_key(key)
        if storage.exists(source):
            storage.save(storage.load(source), key)
        else:
            logger.warning(f"Candidate artifact missing, not copied: {source}")
    pointer = {
        "model_name": model_name,
        "version": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S"),
        "metrics": metrics,
    }
    storage.save(pointer, production_pointer_key())
    return pointer


def _tune(name, X_train, y_train, X_val, y_val, feature_names, n_trials):
    """Tune the selected model and stage it, with a matching SHAP explainer."""
    tuner = ModelFactory().create_tuner(name)
    best_params, best_score, _, tuned_model = tuner.tune(
        X_train, y_train, X_val, y_val, n_trials=n_trials
    )
    with mlflow.start_run(run_name=f"{name}_tuned"):
        mlflow.log_params(best_params)
        mlflow.log_metric("tuned_val_pr_auc", best_score)
        mlflow.sklearn.log_model(
            tuned_model, artifact_path="model", registered_model_name=f"fraud-{name}-tuned"
        )
        save(tuned_model, candidate_key(model_key(name)))
        try:
            explainer, values, importance, sample = _compute_shap(tuned_model, X_train, feature_names)
            _save_shap_artifacts(name, explainer, values, importance, feature_names, sample)
        except Exception as e:
            logger.warning(f"SHAP computation skipped for tuned {name}: {e}")
    return best_params


def _set_mlflow_alias(name: str, tuned: bool) -> None:
    """Record the promotion in the MLflow registry. The pointer is the source of truth."""
    try:
        client = MlflowClient()
        registered = f"fraud-{name}-tuned" if tuned else f"fraud-{name}"
        for model in client.search_registered_models():
            if model.aliases.get("production") is not None and model.name != registered:
                client.delete_registered_model_alias(model.name, "production")
        version = client.get_latest_versions(registered)[0].version
        client.set_registered_model_alias(registered, "production", version)
    except Exception as e:
        logger.warning(f"MLflow alias not updated: {e}")


def validate_and_promote(model_names, X_train, y_train, X_val, y_val, X_test, y_test,
                         X_test_raw, feature_names, reference_df=None,
                         do_tuning: bool = True, n_trials: int = 30,
                         min_improvement: float = 0.0) -> dict:
    """Evaluate candidates, optionally tune the best, and promote only if it wins."""
    validator = Validator(model_names=model_names, X_val=X_val, y_val=y_val,
                          X_test=X_test, y_test=y_test)
    with mlflow.start_run(run_name="validation"):
        results = validator.evaluate()
        for name, metrics in results.items():
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_metrics(metrics)

    best = validator.best_model(results)
    metrics = results[best]
    best_params = {}

    if do_tuning:
        best_params = _tune(best, X_train, y_train, X_val, y_val, feature_names, n_trials)
        metrics = Validator(model_names=[best], X_val=X_val, y_val=y_val,
                            X_test=X_test, y_test=y_test).evaluate()[best]

    production_name, production_pr_auc = score_production(X_test_raw, y_test)
    promoted = should_promote(metrics["pr_auc"], production_pr_auc, min_improvement)

    if promoted:
        promote(best, metrics)
        _set_mlflow_alias(best, tuned=do_tuning)
        if reference_df is not None:
            save_parquet(reference_df, REFERENCE_DATA_KEY)
        logger.info(f"Promoted {best}: PR-AUC {metrics['pr_auc']:.4f} vs production {production_pr_auc}")
    else:
        logger.info(f"Kept {production_name}: PR-AUC {production_pr_auc:.4f} "
                    f"vs candidate {best} {metrics['pr_auc']:.4f}")

    return {
        "best": best,
        "promoted": promoted,
        "metrics": metrics,
        "all_results": results,
        "best_params": best_params,
        "production_model": production_name,
        "production_pr_auc": production_pr_auc,
    }
