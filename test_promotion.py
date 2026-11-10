"""Tests for the evaluation setup, decision threshold and promotion gate."""
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import minio_storage
from minio_storage import (
    LocalFileStorage,
    StorageSingleton,
    candidate_key,
    model_key,
    preprocessor_key,
    production_pointer_key,
)
from preprocessing import CATEGORICAL_FEATURES, FeatureEngineer, NUMERIC_FEATURES, Preprocessor
from promotion import save_candidate_preprocessing, should_promote, validate_and_promote
from validate import ThresholdedClassifier, threshold_for_recall

DATA = Path(__file__).parent / "data" / "transactions.csv"
NAME = "LogisticRegression"


@pytest.fixture
def storage(tmp_path):
    previous = StorageSingleton._instance
    StorageSingleton._instance = LocalFileStorage(str(tmp_path / "artifacts"))
    yield StorageSingleton._instance
    StorageSingleton._instance = previous


@pytest.fixture
def tracking(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    yield
    mlflow.set_tracking_uri(None)


@pytest.fixture(scope="module")
def prepared():
    fe = FeatureEngineer(pd.read_csv(DATA, nrows=20000))
    fe.cleaning()
    df = fe.transform()
    preprocessor = Preprocessor(df)
    X_train, X_test, X_val, y_train, y_test, y_val = preprocessor.run()
    return dict(preprocessor=preprocessor, clip=fe.clip_bounds, X_train=X_train, X_val=X_val,
                X_test=X_test, y_train=y_train, y_val=y_val, y_test=y_test)


class TestEvaluationSetup:

    def test_split_is_chronological(self, prepared):
        fe = FeatureEngineer(pd.read_csv(DATA, nrows=5000))
        fe.cleaning()
        p = Preprocessor(fe.transform())
        p.split()
        assert p.X_train["transaction_time"].max() <= p.X_val["transaction_time"].min()
        assert p.X_val["transaction_time"].max() <= p.X_test["transaction_time"].min()

    def test_id_columns_are_not_features(self, prepared):
        names = prepared["preprocessor"].get_feature_names_out()
        assert not any("transaction_id" in n or "customer_id" in n for n in names)
        assert prepared["X_train"].shape[1] == len(names) > len(NUMERIC_FEATURES)

    def test_categorical_names_are_readable(self, prepared):
        names = prepared["preprocessor"].get_feature_names_out()
        assert any(n.startswith(CATEGORICAL_FEATURES[0]) for n in names)

    def test_clip_bounds_ignore_the_test_period(self):
        df = pd.read_csv(DATA, nrows=2000)
        times = pd.to_datetime(df["transaction_time"], utc=True)
        latest = times.sort_values().index[-100:]
        df.loc[latest, "transaction_amount"] = 1e12
        fe = FeatureEngineer(df)
        fe.cleaning()
        assert fe.clip_bounds["upper"] < 1e12

    def test_smote_is_off_by_default(self, prepared):
        assert prepared["preprocessor"].use_smote is False
        assert np.mean(prepared["y_train"]) < 0.1

    def test_saved_preprocessor_contains_no_data(self, prepared, storage):
        storage.save(prepared["preprocessor"], preprocessor_key())
        loaded = storage.load(preprocessor_key())
        assert not hasattr(loaded, "df") and not hasattr(loaded, "X_test_raw")
        assert loaded.get_feature_names_out() == prepared["preprocessor"].get_feature_names_out()


class TestThreshold:

    def test_threshold_meets_recall_floor(self):
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        p = np.array([.1, .2, .6, .3, .4, .7, .8, .9])
        chosen = threshold_for_recall(y, p, min_recall=0.75)
        assert ((p >= chosen)[y == 1]).mean() >= 0.75

    def test_predict_uses_chosen_threshold(self):
        class Fixed:
            def predict_proba(self, X):
                return np.array([[.7, .3], [.4, .6]])
        model = ThresholdedClassifier(Fixed(), threshold=0.5)
        assert model.predict(None).tolist() == [0, 1]
        assert ThresholdedClassifier(Fixed(), threshold=0.2).predict(None).tolist() == [1, 1]


class TestShouldPromote:

    @pytest.mark.parametrize("candidate,production,expected", [
        (0.70, None, True),    # nothing in production yet
        (0.81, 0.80, True),    # better
        (0.80, 0.80, False),   # a tie keeps production
        (0.79, 0.80, False),   # worse
    ])
    def test_decision(self, candidate, production, expected):
        assert should_promote(candidate, production) is expected

    def test_min_improvement(self):
        assert should_promote(0.805, 0.80, min_improvement=0.01) is False


class TestPromotionGate:

    def _run(self, prepared, model):
        """Stage a candidate as the trainer does, then run the gate."""
        minio_storage.save(model, candidate_key(model_key(NAME)))
        save_candidate_preprocessing(prepared["preprocessor"], prepared["clip"])
        return validate_and_promote(
            [NAME], prepared["X_train"], prepared["y_train"], prepared["X_val"], prepared["y_val"],
            prepared["X_test"], prepared["y_test"], prepared["preprocessor"].X_test_raw,
            prepared["preprocessor"].get_feature_names_out(), do_tuning=False,
        )

    def _good(self, prepared):
        return LogisticRegression(max_iter=1000).fit(prepared["X_train"], prepared["y_train"])

    def _bad(self, prepared):
        # Labels shuffled: this model has learned nothing useful.
        y = np.random.default_rng(0).permutation(prepared["y_train"].to_numpy())
        return LogisticRegression(max_iter=1000).fit(prepared["X_train"], y)

    def test_first_model_is_promoted(self, prepared, storage, tracking):
        outcome = self._run(prepared, self._good(prepared))
        assert outcome["promoted"] is True and outcome["production_pr_auc"] is None
        assert storage.load(production_pointer_key())["model_name"] == NAME

    def test_worse_model_leaves_production_untouched(self, prepared, storage, tracking):
        self._run(prepared, self._good(prepared))
        before = storage.load(production_pointer_key())

        outcome = self._run(prepared, self._bad(prepared))

        assert outcome["promoted"] is False
        assert outcome["metrics"]["pr_auc"] < outcome["production_pr_auc"]
        assert storage.load(production_pointer_key()) == before
        served = storage.load(model_key(NAME)).predict_proba(prepared["X_test"])[:, 1]
        from sklearn.metrics import average_precision_score
        assert average_precision_score(prepared["y_test"], served) == pytest.approx(outcome["production_pr_auc"])

    def test_better_model_replaces_production(self, prepared, storage, tracking):
        self._run(prepared, self._bad(prepared))
        outcome = self._run(prepared, self._good(prepared))
        assert outcome["promoted"] is True
        assert outcome["metrics"]["pr_auc"] > outcome["production_pr_auc"]

    def test_training_cannot_overwrite_production(self, prepared, storage, tracking):
        self._run(prepared, self._good(prepared))
        served_before = storage.load(model_key(NAME)).threshold
        minio_storage.save(self._bad(prepared), candidate_key(model_key(NAME)))
        assert storage.load(model_key(NAME)).threshold == served_before


class TestStorageHelpers:

    def test_parquet_round_trip(self, storage):
        df = pd.DataFrame({"a": [1, 2]})
        minio_storage.save_parquet(df, "reference/x.parquet")
        pd.testing.assert_frame_equal(minio_storage.load_parquet("reference/x.parquet"), df)

    def test_exists(self, storage):
        assert storage.exists("nope.pkl") is False
        storage.save({"a": 1}, "yes.pkl")
        assert storage.exists("yes.pkl") is True
