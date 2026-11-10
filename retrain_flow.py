import os
import mlflow
from mlflow import MlflowClient
from prefect import flow, task
from dotenv import load_dotenv

from extraction import CSVExtractor, PostgresExtractor, BigQueryExtractor
from preprocessing import FeatureEngineer, Preprocessor
from promotion import save_candidate_preprocessing, validate_and_promote
from train import MLTrainer
from model_config import ModelFactory

load_dotenv()
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))



    

def get_extractor(source: str, config: dict | None = None):
    if source == "csv":
        return CSVExtractor()
    elif source == "postgres":
        return PostgresExtractor(**config)
    elif source == "bigquery":
        return BigQueryExtractor(**config)
    else:
        raise ValueError(f"Unknown source: {source}")


@task(name="retrain extract")
def retrain_extract(source: str, query: str, config: dict | None = None):
    extractor = get_extractor(source, config)
    return extractor.extract_and_validate(query)


@task(name="retrain feature engineering")
def retrain_feature_engineer(df):
    fe = FeatureEngineer(df)
    fe.cleaning()
    return fe.transform(), fe.clip_bounds


@task(name="retrain preprocess")
def retrain_preprocess(df, target_col, clip_bounds):
    preprocessor = Preprocessor(df)
    X_train, X_test, X_val, y_train, y_test, y_val = preprocessor.run(target_col=target_col)
    feature_names = preprocessor.get_feature_names_out()

    save_candidate_preprocessing(preprocessor, clip_bounds)

    return X_train, X_test, X_val, y_train, y_test, y_val, preprocessor, feature_names

@task(name="retrain train")
def retrain_train(X_train, y_train, feature_names):
    trainer = MLTrainer(X_train=X_train, y_train=y_train, feature_names=feature_names)
    trainer.train()


@task(name="retrain validate and promote")
def retrain_validate_and_promote(*args, **kwargs):
    mlflow.set_experiment("fraud-detection-retraining")
    return validate_and_promote(*args, **kwargs)


@flow(name="Retraining Pipeline")
def retrain_pipeline(
    source: str,
    query: str,
    target_col: str = "is_fraud",
    extractor_config: dict | None = None,
    trigger_reason: str = "manual",
    do_tuning: bool = True,
    n_trials: int = 30,
):
    mlflow.set_experiment("fraud-detection-retraining")
    # Set trigger metadata as experiment tags (available outside of a run context)
    client = MlflowClient()
    experiment = client.get_experiment_by_name("fraud-detection-retraining")
    if experiment:
        client.set_experiment_tag(experiment.experiment_id, "trigger", trigger_reason)
        client.set_experiment_tag(experiment.experiment_id, "source", source)


    df = retrain_extract(source, query, extractor_config)
    df, clip_bounds = retrain_feature_engineer(df)

    X_train, X_test, X_val, y_train, y_test, y_val, preprocessor, feature_names = retrain_preprocess(
        df, target_col, clip_bounds
    )

    retrain_train(X_train, y_train, feature_names)
    return retrain_validate_and_promote(
        ModelFactory().available_models(), X_train, y_train, X_val, y_val, X_test, y_test,
        preprocessor.X_test_raw, feature_names, reference_df=df,
        do_tuning=do_tuning, n_trials=n_trials,
    )


if __name__ == "__main__":
    retrain_pipeline.serve(name="retraining-deployment")
