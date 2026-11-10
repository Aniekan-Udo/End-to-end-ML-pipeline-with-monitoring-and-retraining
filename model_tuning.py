from abc import ABC, abstractmethod
import optuna
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


class ModelBuilder(ABC):
    """
    Public contract — every model must implement this.
    build_model() is the Factory Method each strategy owns.
    Adding a new model = adding a new builder. Nothing else changes.
    """

    @abstractmethod
    def build_model(self, trial: optuna.Trial):
        """
        Define hyperparameter search space.
        Return a freshly instantiated model for this trial.
        """
        ...


class BaseTuner(ModelBuilder):
    """
    Owns the tuning algorithm.
    Pipeline only ever calls tune() — everything else is internal.
    """

    def _objective(self, trial: optuna.Trial, X_train, y_train, X_val, y_val):
        """
        Internal — only called by tune().
        No validation needed — tune() already validated inputs.
        """
        model = self.build_model(trial)
        model.fit(X_train, y_train)
        y_proba = model.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, y_proba)

    def tune(self, X_train, y_train, X_val, y_val, n_trials: int = 50):
        """
        Public — only method pipeline ever calls.
        Returns best_params, best_score, study, fitted best model.
        """
        if X_train is None:
            raise ValueError("X_train cannot be None")
        if y_train is None:
            raise ValueError("y_train cannot be None")
        if X_val is None:
            raise ValueError("X_val cannot be None")
        if y_val is None:
            raise ValueError("y_val cannot be None")
        if not isinstance(n_trials, int) or n_trials < 1:
            raise ValueError("n_trials must be a positive integer")

        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
        )
        study.optimize(
            lambda trial: self._objective(trial, X_train, y_train, X_val, y_val),
            n_trials=n_trials,
            show_progress_bar=True
        )
        best_model = self.build_model(study.best_trial)
        best_model.fit(X_train, y_train)

        return study.best_params, study.best_value, study, best_model


class XGBoostTuner(BaseTuner):
    def build_model(self, trial: optuna.Trial):
        return XGBClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 600),
            max_depth=trial.suggest_int("max_depth", 2, 8),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            min_child_weight=trial.suggest_float("min_child_weight", 1, 20),
            random_state=42,
            n_jobs=-1,
        )


class RandomForestTuner(BaseTuner):
    def build_model(self, trial: optuna.Trial):
        return RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 500),
            max_depth=trial.suggest_int("max_depth", 3, 20),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 5),
            random_state=42,
            n_jobs=-1,
        )


class LogisticRegressionTuner(BaseTuner):
    def build_model(self, trial: optuna.Trial):
        return LogisticRegression(
            C=trial.suggest_float("C", 0.01, 10.0, log=True),
            max_iter=trial.suggest_int("max_iter", 100, 500),
            random_state=42
        )