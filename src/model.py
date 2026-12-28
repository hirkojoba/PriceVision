"""
Model Training and Evaluation Module.
Handles chronological splitting, scikit-learn classification, evaluation, and persistence.
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

logger = logging.getLogger(__name__)

CLASS_LABELS: List[int] = [-1, 0, 1]
CLASS_NAMES: List[str] = ["DOWN", "FLAT", "UP"]


def time_series_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and labels chronologically without shuffling."""
    split_idx = int(len(X) * (1 - test_size))
    if split_idx <= 0 or split_idx >= len(X):
        raise ValueError(
            f"Not enough samples ({len(X)}) for test_size={test_size}."
        )

    X_train = X.iloc[:split_idx].copy()
    X_test = X.iloc[split_idx:].copy()
    y_train = y.iloc[:split_idx].copy()
    y_test = y.iloc[split_idx:].copy()

    return X_train, X_test, y_train, y_test


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str = "random_forest",
    **kwargs: Any,
) -> Any:
    """Train a Random Forest or Gradient Boosting classifier."""
    if model_type == "random_forest":
        model = RandomForestClassifier(
            n_estimators=kwargs.get("n_estimators", 200),
            max_depth=kwargs.get("max_depth", None),
            min_samples_split=kwargs.get("min_samples_split", 5),
            min_samples_leaf=kwargs.get("min_samples_leaf", 2),
            random_state=kwargs.get("random_state", 42),
            n_jobs=kwargs.get("n_jobs", -1),
        )
    elif model_type == "gradient_boosting":
        model = GradientBoostingClassifier(
            n_estimators=kwargs.get("n_estimators", 200),
            learning_rate=kwargs.get("learning_rate", 0.1),
            max_depth=kwargs.get("max_depth", 5),
            random_state=kwargs.get("random_state", 42),
        )
    else:
        raise ValueError(f"Unknown model type: '{model_type}'")

    model.fit(X_train, y_train)
    return model


def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Any]:
    """
    Evaluate model performance on the chronological holdout set.

    Explicitly locks labels=[-1, 0, 1] so evaluation remains stable even if
    a short test window omits one of the three classes.
    """
    y_pred = model.predict(X_test)

    accuracy = float(accuracy_score(y_test, y_pred))
    conf_matrix = confusion_matrix(y_test, y_pred, labels=CLASS_LABELS)
    class_report = classification_report(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        target_names=CLASS_NAMES,
        output_dict=False,
        zero_division=0,
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        average=None,
        zero_division=0,
    )

    return {
        "accuracy": accuracy,
        "classification_report": class_report,
        "confusion_matrix": conf_matrix,
        "precision": {name: float(precision[i]) for i, name in enumerate(CLASS_NAMES)},
        "recall": {name: float(recall[i]) for i, name in enumerate(CLASS_NAMES)},
        "f1_score": {name: float(f1[i]) for i, name in enumerate(CLASS_NAMES)},
        "support": {name: int(support[i]) for i, name in enumerate(CLASS_NAMES)},
        "test_size_count": int(len(y_test)),
        "test_index": X_test.index.tolist(),
        "test_actuals": y_test.tolist(),
        "test_predictions": np.asarray(y_pred).tolist(),
    }


def get_feature_importance(
    model: Any,
    feature_names: List[str],
) -> pd.DataFrame:
    """Return a DataFrame of feature importances sorted descending."""
    if not hasattr(model, "feature_importances_"):
        raise ValueError("Model does not support feature importance extraction.")

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False, ignore_index=True)

    return importance_df


def save_model(
    model: Any,
    path: str,
    feature_names: Optional[List[str]] = None,
) -> None:
    """Persist trained model and its expected feature list to disk."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    joblib.dump({"model": model, "feature_names": feature_names}, path)


def load_model(path: str) -> Tuple[Any, Optional[List[str]]]:
    """Load a persisted model and optional feature list from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")

    model_data = joblib.load(path)
    if isinstance(model_data, dict):
        return model_data["model"], model_data.get("feature_names")
    return model_data, None


def train_and_evaluate_pipeline(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    model_type: str = "random_forest",
    save_path: Optional[str] = None,
    **model_kwargs: Any,
) -> Tuple[Any, Dict[str, Any]]:
    """Run chronological split, model training, evaluation, and optional saving."""
    X_train, X_test, y_train, y_test = time_series_train_test_split(
        X, y, test_size=test_size
    )

    logger.info(
        "Training %s on %d samples (holdout: %d samples).",
        model_type,
        len(X_train),
        len(X_test),
    )

    model = train_model(X_train, y_train, model_type=model_type, **model_kwargs)
    metrics = evaluate_model(model, X_test, y_test)
    metrics["train_size_count"] = int(len(X_train))

    if save_path:
        save_model(model, save_path, X.columns.tolist())
        logger.info("Saved trained model to %s.", save_path)

    return model, metrics
