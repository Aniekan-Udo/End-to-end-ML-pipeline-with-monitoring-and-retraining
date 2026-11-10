import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from minio_storage import StorageSingleton, model_key, candidate_key

# Matches the recall level at which monitoring raises an alert.
MIN_RECALL = 0.70


def threshold_for_recall(y_true, y_proba, min_recall: float = MIN_RECALL) -> float:
    """Highest-precision threshold whose recall is at least min_recall."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    eligible = [i for i in range(len(thresholds)) if recall[i] >= min_recall]
    return float(thresholds[max(eligible, key=lambda i: precision[i])])


class ThresholdedClassifier:
    """Wraps a calibrated model so predict() applies the chosen threshold."""

    def __init__(self, model, threshold: float):
        self.model = model
        self.threshold = threshold

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


class Validator:

    def __init__(self, model_names, X_val, y_val, X_test, y_test):
        self.model_names = model_names
        self.X_val  = X_val
        self.y_val  = y_val
        self.X_test = X_test   
        self.y_test = y_test

    def evaluate(self) -> dict:
        """
        Calibrates each candidate and chooses its threshold on the validation
        set, then reports test-set metrics. Model selection uses val_pr_auc, so
        the test set stays independent of that choice.

        NOTE — Why we evaluate on the calibrated model, not the raw model:
        SMOTE oversamples the minority (fraud) class during training, which
        artificially inflates the model's predicted probabilities. Without
        calibration, predict_proba() scores are systematically overconfident
        and cannot be interpreted as true fraud probabilities.
        CalibratedClassifierCV (isotonic) corrects this — so when the model
        outputs 0.8, it genuinely means 80% fraud likelihood. This makes
        thresholding decisions, precision-recall tradeoffs, and SHAP explanations
        all grounded in real probabilities rather than distorted scores.

        NOTE — Why we use FrozenEstimator:
        FrozenEstimator wraps the pre-trained model so that CalibratedClassifierCV
        does not re-fit the base model during calibration. This preserves the
        model trained on SMOTE-augmented data and only learns the calibration
        mapping on the clean validation set.
        """
        results = {}
        for name in self.model_names:
            if np.sum(self.y_val) == 0:
                raise ValueError("Validation set has no fraud cases; cannot calibrate.")

            # Load raw candidate from MinIO
            key = candidate_key(model_key(name))
            model = StorageSingleton.get().load(key)
            val_pr_auc = average_precision_score(self.y_val, model.predict_proba(self.X_val)[:, 1])

            # Calibrate on validation set — FrozenEstimator prevents base model re-fitting
            calibrated_model = CalibratedClassifierCV(
                FrozenEstimator(model),
                method='isotonic',
            )
            calibrated_model.fit(self.X_val, self.y_val)

            threshold = threshold_for_recall(
                self.y_val, calibrated_model.predict_proba(self.X_val)[:, 1]
            )
            final_model = ThresholdedClassifier(calibrated_model, threshold)

            # Evaluate on X_test — never on X_val which was used for calibration
            y_pred  = final_model.predict(self.X_test)
            y_proba = final_model.predict_proba(self.X_test)[:, 1]

            results[name] = {
                "f1":        f1_score(self.y_test, y_pred),
                "recall":    recall_score(self.y_test, y_pred),
                "precision": precision_score(self.y_test, y_pred),
                "roc_auc":   roc_auc_score(self.y_test, y_proba),
                "pr_auc":    average_precision_score(self.y_test, y_proba),
                "val_pr_auc": val_pr_auc,
                "threshold": threshold,
            }
            print(f"\n{name}:")
            print(classification_report(self.y_test, y_pred))

            # Save the calibrated candidate; promotion copies it to production
            StorageSingleton.get().save(final_model, key)

        return results

    def best_model(self, results: dict, metric: str = "val_pr_auc") -> str:
        best = max(results, key=lambda name: results[name][metric])
        print(f"\nBest model: {best} ({metric}={results[best][metric]:.4f})")
        return best