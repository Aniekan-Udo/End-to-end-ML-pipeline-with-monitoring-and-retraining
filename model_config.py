from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from model_tuning import XGBoostTuner, RandomForestTuner, LogisticRegressionTuner



_MODEL_REGISTRY = {
    "RandomForest": {
        "model": lambda: RandomForestClassifier(random_state=42, n_jobs=-1),
        "tuner": lambda: RandomForestTuner(),
        "supports_feature_importance": True,
        "supports_predict_proba": True,
    },
    "XGBoost": {
        "model": lambda: XGBClassifier(random_state=42, n_jobs=-1),
        "tuner": lambda: XGBoostTuner(),
        "supports_feature_importance": True,
        "supports_predict_proba": True,
    },
    "LogisticRegression": {
        "model": lambda: LogisticRegression(random_state=42, max_iter=1000),
        "tuner": lambda: LogisticRegressionTuner(),
        "supports_feature_importance": False,
        "supports_predict_proba": True,
    },
}



class ModelFactory:
    
    def create_model(self, model_name: str):
        self._validate(model_name)
        return _MODEL_REGISTRY[model_name]["model"]()

    def create_tuner(self, model_name: str):
        self._validate(model_name)
        return _MODEL_REGISTRY[model_name]["tuner"]()

    def supports_feature_importance(self, model_name: str) -> bool:
        self._validate(model_name)
        return _MODEL_REGISTRY[model_name]["supports_feature_importance"]

    def supports_predict_proba(self, model_name: str) -> bool:
        self._validate(model_name)
        return _MODEL_REGISTRY[model_name]["supports_predict_proba"]

    def available_models(self) -> list[str]:
        return list(_MODEL_REGISTRY.keys())

    def _validate(self, model_name: str):
        if model_name not in _MODEL_REGISTRY:
            raise ValueError(f"Model '{model_name}' is not registered. "
                             f"Available models: {list(_MODEL_REGISTRY.keys())}")