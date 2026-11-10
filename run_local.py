"""
Runs the real retraining flow end to end without Docker, MinIO or a Prefect server,
then serves the promoted model through the FastAPI app and reports test-set results.

Usage: python run_local.py [--trials 30] [--out reports/results.json]

Run 1 should promote a model. Run 2 uses the same data, so it should keep production.
"""
import argparse
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).parent
WORK = Path(tempfile.mkdtemp(prefix="fraud-local-"))
# Prefect starts a child Python process: give it a valid UTF-8 setting whatever the shell has.
os.environ["PYTHONUTF8"] = "1"
os.environ["LOCAL_ARTIFACT_DIR"] = str(WORK / "artifacts")
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(WORK / 'mlflow.db').as_posix()}"
os.environ["PREFECT_HOME"] = str(WORK / "prefect")
os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)

from minio_storage import StorageSingleton, candidate_key, model_key, production_pointer_key
from preprocessing import FeatureEngineer, Preprocessor
from retrain_flow import retrain_pipeline
from validate import threshold_for_recall


def round_all(obj, digits=4):
    if isinstance(obj, dict):
        return {k: round_all(v, digits) for k, v in obj.items()}
    return round(float(obj), digits) if isinstance(obj, (float, np.floating)) else obj


def operating_point(y, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return dict(threshold=threshold, flagged=int(pred.sum()), caught=int(pred[y == 1].sum()),
                frauds=int(y.sum()), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0))


def bootstrap(y, proba, threshold, n=1000):
    rng = np.random.default_rng(42)
    out = {"roc_auc": [], "pr_auc": [], "precision": [], "recall": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        out["roc_auc"].append(roc_auc_score(y[i], proba[i]))
        out["pr_auc"].append(average_precision_score(y[i], proba[i]))
        out["precision"].append(precision_score(y[i], proba[i] >= threshold, zero_division=0))
        out["recall"].append(recall_score(y[i], proba[i] >= threshold, zero_division=0))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def prepare(df):
    fe = FeatureEngineer(df)
    fe.cleaning()
    p = Preprocessor(fe.transform())
    p.split()
    p.periods = dict(train_end=str(p.X_train["transaction_time"].max()),
                     val_end=str(p.X_val["transaction_time"].max()),
                     test_end=str(p.X_test["transaction_time"].max()))
    return p, p.run()


def report(csv_path, name, production):
    """Score the promoted model and test how much it relies on one suspect feature."""
    df = pd.read_csv(csv_path)
    p, (X_train, X_test, X_val, y_train, y_test, y_val) = prepare(df)
    y_test_np, y_val_np = y_test.to_numpy(), y_val.to_numpy()
    calibrated = production.model
    raw = calibrated.calibrated_classifiers_[0].estimator.estimator  # inside FrozenEstimator
    proba = production.predict_proba(X_test)[:, 1]

    deciles = pd.DataFrame({"predicted": proba, "actual": y_test_np})
    deciles["bin"] = pd.qcut(pd.Series(proba).rank(method="first"), 10, labels=False)
    calibration = deciles.groupby("bin")[["predicted", "actual"]].mean().round(4).to_dict("records")

    # Same model settings, with previous_transactions_count neutralised.
    blanked = df.assign(previous_transactions_count=0)
    _, (Xb_train, Xb_test, Xb_val, yb_train, yb_test, yb_val) = prepare(blanked)
    model = type(raw)(**raw.get_params()).fit(Xb_train, yb_train)
    cal = CalibratedClassifierCV(FrozenEstimator(model), method="isotonic").fit(Xb_val, yb_val)
    thr = threshold_for_recall(yb_val, cal.predict_proba(Xb_val)[:, 1])
    pb = cal.predict_proba(Xb_test)[:, 1]

    names = p.get_feature_names_out()
    importance = getattr(raw, "feature_importances_", None)
    return dict(
        model=name,
        params={k: v for k, v in raw.get_params().items() if v is not None and k != "missing"},
        test=dict(
            rows=len(y_test), **p.periods,
            roc_auc=roc_auc_score(y_test_np, proba), pr_auc=average_precision_score(y_test_np, proba),
            raw_pr_auc=average_precision_score(y_test_np, raw.predict_proba(X_test)[:, 1]),
            val_raw_pr_auc=average_precision_score(y_val_np, raw.predict_proba(X_val)[:, 1]),
            brier=brier_score_loss(y_test_np, proba),
            operating_point=operating_point(y_test_np, proba, production.threshold),
            ci95=bootstrap(y_test_np, proba, production.threshold),
            calibration_deciles=calibration,
        ),
        without_previous_transactions_count=dict(
            roc_auc=roc_auc_score(yb_test, pb), pr_auc=average_precision_score(yb_test, pb),
            operating_point=operating_point(yb_test.to_numpy(), pb, thr),
        ),
        top_features=None if importance is None else [
            (names[i], float(importance[i])) for i in np.argsort(importance)[::-1][:10]
        ],
    )


def smoke_test_api(csv_path, expected_threshold):
    """Start the real FastAPI app against the promoted artifacts and score transactions."""
    from fastapi.testclient import TestClient
    import app as api

    rows = pd.read_csv(csv_path, nrows=3).drop(columns=["is_fraud"]).to_dict("records")
    with patch.object(api.log_predictions, "delay"), TestClient(api.app) as client:
        response = client.post("/predict", json={"data": rows})
    response.raise_for_status()
    body = response.json()
    assert len(body["prediction"]) == 3
    assert api.inference.model.threshold == expected_threshold
    return {k: body[k] for k in ("prediction", "confidence", "model_used", "model_version")} | {
        "explanation_available": body["explanation"].get("available"),
        "top_reasons": body["explanation"].get("top_reasons", [])[:3],
    }


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--csv", default=str(ROOT / "data" / "transactions.csv"))
    args.add_argument("--trials", type=int, default=30)
    args.add_argument("--out", default=str(ROOT / "reports" / "results.json"))
    args = args.parse_args()

    # Training writes SHAP files to the working directory: keep them out of the repo.
    args.csv, args.out = str(Path(args.csv).resolve()), str(Path(args.out).resolve())
    os.chdir(WORK)

    first = retrain_pipeline(source="csv", query=args.csv, n_trials=args.trials)
    assert first["promoted"] is True, "First run should promote: nothing is in production."

    storage = StorageSingleton.get()
    pointer = storage.load(production_pointer_key())
    production = storage.load(model_key(first["best"]))
    candidate_after_first = storage.load(candidate_key(model_key(first["best"])))
    assert production.threshold == candidate_after_first.threshold

    api_result = smoke_test_api(args.csv, production.threshold)

    second = retrain_pipeline(source="csv", query=args.csv, n_trials=args.trials)
    assert second["promoted"] is False, "Identical data must not beat production."
    assert storage.load(production_pointer_key()) == pointer, "Production pointer changed."

    results = dict(
        run_1=dict(best=first["best"], promoted=first["promoted"], metrics=first["metrics"],
                   candidates=first["all_results"], best_params=first["best_params"]),
        run_2=dict(best=second["best"], promoted=second["promoted"], candidate_pr_auc=second["metrics"]["pr_auc"],
                   production_model=second["production_model"], production_pr_auc=second["production_pr_auc"]),
        api=api_result,
        final=report(args.csv, first["best"], production),
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(round_all(results), indent=1, default=str))
    print(f"Run 1 promoted {first['best']}. Run 2 promoted: {second['promoted']}. Results: {args.out}")


if __name__ == "__main__":
    main()
