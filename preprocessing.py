from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
import logging
import pandera.pandas as pa
from pandera import Column, DataFrameSchema, Check

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Chronological split: train on the past, test on the future.
TRAIN_FRACTION = 0.72
VAL_FRACTION = 0.08

# Identifiers are excluded: unique IDs carry no signal for unseen transactions.
NUMERIC_FEATURES = [
    "transaction_amount",
    "previous_transactions_count",
    "log_transaction_amount",
    "transaction_year",
    "transaction_month",
    "transaction_day",
    "transaction_hour",
    "transaction_day_of_week",
    "amount_by_device",
]
CATEGORICAL_FEATURES = ["transaction_type", "transaction_location", "device_type"]


raw_transaction_schema = DataFrameSchema(
    columns={
        "transaction_amount": Column(
            float,
            checks=[
                Check.greater_than(0, error="transaction_amount must be positive"),
            ],
            nullable=False,
        ),
        "transaction_time": Column(
            str,
            nullable=False,
        ),
        "device_type": Column(
            str,
            checks=Check.isin(["mobile", "desktop", "tablet", "pos_terminal"],
                              error="device_type must be mobile, desktop, tablet or pos_terminal"),
            nullable=False,
        ),
        "is_fraud": Column(
            int,
            checks=Check.isin([0, 1], error="is_fraud must be 0 or 1"),
            nullable=False,
            required=False,
        ),
    },
    coerce=True,         
    strict=False,        # allow extra columns beyond the declared ones
)

engineered_schema = DataFrameSchema(
    columns={
        "log_transaction_amount": Column(
            float,
            checks=Check.greater_than_or_equal_to(0),
            nullable=False,
        ),
        "transaction_year": Column(int, nullable=False),
        "transaction_month": Column(
            int,
            checks=Check.in_range(1, 12),
            nullable=False,
        ),
        "transaction_day": Column(
            int,
            checks=Check.in_range(1, 31),
            nullable=False,
        ),
        "transaction_hour": Column(
            int,
            checks=Check.in_range(0, 23),
            nullable=False,
        ),
        "transaction_day_of_week": Column(
            int,
            checks=Check.in_range(0, 6),
            nullable=False,
        ),
        "amount_by_device": Column(float, nullable=False),
    },
    coerce=True,
    strict=False,        # raw columns still present alongside engineered ones
)




class FeatureEngineerPort(ABC):
    @abstractmethod
    def cleaning(self, amount_col: str = 'transaction_amount') -> pd.DataFrame: ...

    @abstractmethod
    def transform(self) -> pd.DataFrame: ...


class PreprocessorPort(ABC):
    @abstractmethod
    def split(self, target_col: str = 'is_fraud'): ...

    @abstractmethod
    def preprocess(self): ...

    @abstractmethod
    def inbalance_handling(self): ...

    @abstractmethod
    def get_feature_names_out(self) -> list: ...

    @abstractmethod
    def transform(self, X: pd.DataFrame): ...

    @abstractmethod
    def run(self, target_col: str = 'is_fraud'):
        """Returns X_train, X_test, X_val, y_train, y_test, y_val"""
        ...



class FeatureEngineer(FeatureEngineerPort):
    """Sklearn/pandas feature engineering implementation with Pandera validation."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def _validate_raw(self) -> None:
        """Validates raw input against the raw transaction schema."""
        try:
            raw_transaction_schema.validate(self.df, lazy=True)
            logger.info("Raw schema validation passed.")
        except pa.errors.SchemaErrors as e:
            logger.error(f"Raw schema validation failed:\n{e.failure_cases}")
            raise

    def _validate_engineered(self) -> None:
        """Validates that all engineered features were created correctly."""
        try:
            engineered_schema.validate(self.df, lazy=True)
            logger.info("Engineered schema validation passed.")
        except pa.errors.SchemaErrors as e:
            logger.error(f"Engineered schema validation failed:\n{e.failure_cases}")
            raise

    def cleaning(self, amount_col: str = 'transaction_amount') -> pd.DataFrame:
        self.df = self.df.dropna(how="all")
        self._validate_raw()

        self.df = self.df.drop_duplicates()
        self.df.columns = [c.lower().strip() for c in self.df.columns]

        for col in self.df.columns:
            if self.df[col].isnull().mean() > 0.10:
                self.df = self.df.dropna(subset=[col])

        # Learn clip bounds from the training period only, so the test period
        # cannot influence them. The caller persists self.clip_bounds.
        times = pd.to_datetime(self.df['transaction_time'], utc=True)
        n_train = max(1, int(len(self.df) * TRAIN_FRACTION))
        train_rows = times.sort_values(kind="mergesort").index[:n_train]
        lower = self.df.loc[train_rows, amount_col].quantile(0.01)
        upper = self.df.loc[train_rows, amount_col].quantile(0.99)
        self.df[amount_col] = self.df[amount_col].clip(lower, upper)

        self.clip_bounds = {"lower": lower, "upper": upper}
        return self.df

    def transform(self) -> pd.DataFrame:
        self.df['log_transaction_amount'] = np.log1p(self.df['transaction_amount'])
        self.df['transaction_time'] = pd.to_datetime(self.df['transaction_time'])
        self.df['transaction_year'] = self.df['transaction_time'].dt.year
        self.df['transaction_month'] = self.df['transaction_time'].dt.month
        self.df['transaction_day'] = self.df['transaction_time'].dt.day
        self.df['transaction_hour'] = self.df['transaction_time'].dt.hour
        self.df['transaction_day_of_week'] = self.df['transaction_time'].dt.dayofweek
        self.df['amount_by_device'] = self.df['transaction_amount'] * (
            self.df['device_type'] == 'mobile').astype(int)

        self._validate_engineered()                  
        return self.df


class Preprocessor(PreprocessorPort):
    """Sklearn preprocessing — returns numpy arrays."""

    def __init__(self, df: pd.DataFrame, use_smote: bool = False):
        self.df = df.copy()
        self.use_smote = use_smote
        self.column_transformer = None

    def __getstate__(self):
        # Only the fitted transformer is needed at inference. Never persist data.
        return {"use_smote": self.use_smote, "column_transformer": self.column_transformer}

    def split(self, target_col: str = 'is_fraud'):
        """Chronological train/validation/test split on transaction_time."""
        if 'transaction_time' not in self.df.columns:
            raise ValueError("transaction_time is required for the chronological split")
        df = self.df.sort_values('transaction_time', kind="mergesort").reset_index(drop=True)
        train_end = int(len(df) * TRAIN_FRACTION)
        val_end = int(len(df) * (TRAIN_FRACTION + VAL_FRACTION))
        X = df.drop(columns=[target_col])
        y = df[target_col]
        self.X_train, self.y_train = X.iloc[:train_end], y.iloc[:train_end]
        self.X_val, self.y_val = X.iloc[train_end:val_end].reset_index(drop=True), y.iloc[train_end:val_end]
        self.X_test, self.y_test = X.iloc[val_end:].reset_index(drop=True), y.iloc[val_end:]
        # Untransformed test rows, used to score the current production model fairly.
        self.X_test_raw = self.X_test.copy()

    def preprocess(self):
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler, OneHotEncoder
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer

        numeric_features     = NUMERIC_FEATURES
        categorical_features = CATEGORICAL_FEATURES

        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])

        self.column_transformer = ColumnTransformer(transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features),
        ])

        self.X_train = self.column_transformer.fit_transform(self.X_train)
        self.X_test  = self.column_transformer.transform(self.X_test)
        self.X_val   = self.column_transformer.transform(self.X_val)
        return self.X_train, self.X_test, self.X_val

    def inbalance_handling(self):
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=42)
        self.X_train, self.y_train = smote.fit_resample(self.X_train, self.y_train)
        return self.X_train, self.y_train

    def get_feature_names_out(self) -> list:
        num_features = self.column_transformer.named_transformers_['num'].get_feature_names_out().tolist()
        cat_transformer = self.column_transformer.named_transformers_.get('cat')
        if cat_transformer is not None and hasattr(cat_transformer, 'named_steps'):
            cat_features = cat_transformer['onehot'].get_feature_names_out(CATEGORICAL_FEATURES).tolist()
        else:
            cat_features = []
        return num_features + cat_features

    def transform(self, X: pd.DataFrame):
        """Transform new data using the already-fitted column_transformer."""
        return self.column_transformer.transform(X)

    def run(self, target_col: str = 'is_fraud'):
        self.split(target_col)
        X_train, X_test, X_val = self.preprocess()
        if self.use_smote:
            X_train, self.y_train = self.inbalance_handling()
        return X_train, X_test, X_val, self.y_train, self.y_test, self.y_val
    

class InferenceFeatureEngineer(FeatureEngineerPort):
    """
    Lightweight feature engineering for real-time inference.
    Skips Pandera validation, quantile computation, deduplication
    and null checks — all unnecessary for single transactions
    already validated by Pydantic at the API layer.
    """

    def __init__(self, df: pd.DataFrame, clip_bounds: dict = None):
        self.df = df.copy()
        self.clip_bounds = clip_bounds

    def cleaning(self, amount_col: str = 'transaction_amount') -> pd.DataFrame:

        if self.clip_bounds is None:
            from minio_storage import StorageSingleton, clip_boundary_key
            self.clip_bounds = StorageSingleton.get().load(clip_boundary_key())

        self.AMOUNT_LOWER = self.clip_bounds['lower']
        self.AMOUNT_UPPER = self.clip_bounds['upper']
        # Skip: validation, deduplication, dropna — not needed at inference
        self.df.columns = [c.lower().strip() for c in self.df.columns]
        self.df[amount_col] = self.df[amount_col].clip(
            self.AMOUNT_LOWER, self.AMOUNT_UPPER
        )
        return self.df

    def transform(self) -> pd.DataFrame:
        # Skip: _validate_engineered() — Pydantic already validated input
        self.df['log_transaction_amount'] = np.log1p(self.df['transaction_amount'])
        self.df['transaction_time'] = pd.to_datetime(self.df['transaction_time'])
        self.df['transaction_year']        = self.df['transaction_time'].dt.year
        self.df['transaction_month']       = self.df['transaction_time'].dt.month
        self.df['transaction_day']         = self.df['transaction_time'].dt.day
        self.df['transaction_hour']        = self.df['transaction_time'].dt.hour
        self.df['transaction_day_of_week'] = self.df['transaction_time'].dt.dayofweek
        self.df['amount_by_device'] = self.df['transaction_amount'] * (
            self.df['device_type'] == 'mobile').astype(int)
        return self.df