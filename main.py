import subprocess 
import logging
from datetime import datetime

from extraction import CSVExtractor, PostgresExtractor, BigQueryExtractor
from model_config import  ModelFactory
from preprocessing import FeatureEngineer, Preprocessor
from promotion import save_candidate_preprocessing, validate_and_promote
from train import MLTrainer
from prefect import flow, task
import mlflow
import mlflow.sklearn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Any

from dotenv import load_dotenv
load_dotenv()

class PipelineConfig(BaseModel):
    """
    Validated pipeline configuration.
    Pydantic enforces types and constraints automatically.
    Fails immediately on instantiation — never mid-pipeline.
    """
    extractor: Any
    query: str
    target_col: str = "is_fraud"
    do_tuning: bool = True
    n_trials: int = Field(default=30, ge=1)        # ge=1 → must be >= 1
    mlflow_uri: str = Field(default="http://localhost:5000")
    mlflow_experiment: str = "fraud-detection"

    model_config = {"arbitrary_types_allowed": True}  # allows extractor objects

    @field_validator("query")
    @classmethod
    def query_not_empty(cls, v):
        if not v.strip():
            raise ValueError("Query cannot be empty")
        return v

    @field_validator("mlflow_uri")
    @classmethod
    def valid_mlflow_uri(cls, v):
        if not v.startswith("http"):
            raise ValueError(f"Invalid MLflow URI: {v}")
        return v

    @model_validator(mode="after")
    def tuning_requires_trials(self):
        if self.do_tuning and self.n_trials < 1:
            raise ValueError("n_trials must be positive when tuning is enabled")
        return self
    


@task(name="extract data", description="Extract data from source")
def extract(extractor, query, **kwargs):
    return extractor.extract_and_validate(query, **kwargs)


@task(name="feature engineering", description="Cleans and transforms raw data into model-ready features")
def feature_engineer(df):
    fe = FeatureEngineer(df)
    fe.cleaning()
    return fe.transform(), fe.clip_bounds


@task(name="preprocess data", description="Preprocesses the data for training")
def preprocess(df, target_col, clip_bounds):
    mlflow.set_experiment("fraud-detection")

    preprocessor = Preprocessor(df)
    X_train, X_test, X_val, y_train, y_test, y_val = preprocessor.run(
        target_col=target_col
    )
    feature_names = preprocessor.get_feature_names_out()
    save_candidate_preprocessing(preprocessor, clip_bounds)

    return X_train, X_test, X_val, y_train, y_test, y_val, preprocessor, feature_names


@task(name="Training", description="Trains all models and logs to MLflow")
def train(X_train, y_train, feature_names):
    trainer = MLTrainer(X_train=X_train, y_train=y_train, feature_names=feature_names)
    trainer.train()


@task(name="Validate and promote", description="Selects and tunes the best model, promoting it only if it beats production")
def validate_promote(*args, **kwargs):
    mlflow.set_experiment("fraud-detection")
    return validate_and_promote(*args, **kwargs)



@task(name="version data")
def version_data(df, source: str):
    if source != "csv":
        # Save extracted data locally first, then version it
        df.to_csv("data/transactions.csv", index=False)
    
    subprocess.run(["dvc", "add", "data/transactions.csv"], shell=True)
    subprocess.run(["git", "add", "data/transactions.csv.dvc"], shell=True)
    subprocess.run(["git", "commit", "-m",
        f"auto-version: {source} snapshot {datetime.now().isoformat()}"])
    subprocess.run(["dvc", "push"], shell=True)


@flow(name="ML Data Pipeline")
def run_pipeline(
    extractor,
    query,
    target_col: str = "is_fraud",
    do_tuning: bool = True,
    n_trials: int = 30,
    mlflow_uri: str = "http://localhost:5000",
    mlflow_experiment: str = "fraud-detection",
    **kwargs
):
    # Pydantic validates everything instantly
    config = PipelineConfig(
        extractor=extractor,
        query=query,
        target_col=target_col,
        do_tuning=do_tuning,
        n_trials=n_trials,
        mlflow_uri=mlflow_uri,
        mlflow_experiment=mlflow_experiment
    )

    # Rest of pipeline unchanged
    model_factory = ModelFactory()
    mlflow.set_tracking_uri(config.mlflow_uri)
    
    model_factory = ModelFactory()
    #version_data()

    df = extract(extractor, query, **kwargs)
    
    version_data(df, source=extractor.source)
    df, clip_bounds = feature_engineer(df)

    X_train, X_test, X_val, y_train, y_test, y_val, preprocessor, feature_names = preprocess(
        df, target_col, clip_bounds
    )

    train(X_train, y_train, feature_names)
    return validate_promote(
        model_factory.available_models(), X_train, y_train, X_val, y_val, X_test, y_test,
        preprocessor.X_test_raw, feature_names, reference_df=df,
        do_tuning=config.do_tuning, n_trials=config.n_trials,
    )


if __name__ == "__main__":
    mlflow.set_tracking_uri("http://localhost:5000")

    # --- Option 1: CSV ---
    # best, preprocessor = run_pipeline(
    #     extractor=CSVExtractor(),
    #     query="data/transactions.csv",
    #     target_col="is_fraud"
    # )

    # --- Option 2: PostgreSQL ---
    # best, preprocessor = run_pipeline(
    #     extractor=PostgresExtractor(
    #         host="localhost", port=5432,
    #         database="ml_db", user="admin", password="secret"
    #     ),
    #     query="SELECT * FROM transactions WHERE created_at > %(start)s",
    #     target_col="is_fraud",
    #     params={"start": "2024-01-01"}
    # )

    # --- Option 3: BigQuery ---
    run_pipeline(
            extractor=BigQueryExtractor(
        project_id="fraud-detection-495412",
        dataset="fraud_dataset",
        location="US"
        ),

        query="""
            SELECT * FROM `fraud-detection-495412.fraud_dataset.transactions`
        """,

        target_col="is_fraud",
        
    )

    
    
    

