"""
Prediction Module.
Generates next-trading-day trend forecasts with probability distributions and market context.
"""

from typing import Any, Dict, List, Optional

import pandas as pd

from src.features import add_technical_indicators, get_latest_features
from src.utils import get_business_days_ahead

_CLASS_TO_TREND = {-1: "DOWN", 0: "FLAT", 1: "UP"}


def prepare_latest_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract the most recent single-row feature DataFrame for prediction."""
    return get_latest_features(df)


def predict_next_day(
    model: Any,
    latest_features: pd.DataFrame,
    feature_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Predict the next trading day's trend using a trained classifier.

    Returns a dictionary containing trend ('UP', 'DOWN', 'FLAT'),
    confidence probabilities per class, predicted_class, and raw probabilities.
    """
    if feature_names is not None:
        missing_features = set(feature_names) - set(latest_features.columns)
        if missing_features:
            raise ValueError(f"Missing required features: {sorted(missing_features)}")
        latest_features = latest_features[feature_names]

    prediction = int(model.predict(latest_features)[0])
    probabilities = model.predict_proba(latest_features)[0]

    prob_dict: Dict[str, float] = {"DOWN": 0.0, "FLAT": 0.0, "UP": 0.0}
    for cls, prob in zip(model.classes_, probabilities):
        trend_name = _CLASS_TO_TREND.get(int(cls))
        if trend_name:
            prob_dict[trend_name] = float(prob)

    return {
        "trend": _CLASS_TO_TREND.get(prediction, "FLAT"),
        "confidence": prob_dict,
        "predicted_class": prediction,
        "probabilities": probabilities.tolist(),
    }


def predict_with_context(
    model: Any,
    df: pd.DataFrame,
    feature_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Make a next-trading-day prediction enriched with latest price and indicator context."""
    if "ma_5" not in df.columns:
        df = add_technical_indicators(df)

    latest_features = prepare_latest_features(df)
    prediction_result = predict_next_day(model, latest_features, feature_names)

    latest_row = df.iloc[-1]

    if "Date" in df.columns:
        last_date = pd.to_datetime(latest_row["Date"])
        next_date = get_business_days_ahead(last_date.to_pydatetime(), days=1)
        latest_date_str = str(last_date.date())
        next_date_str = str(next_date.date())
    else:
        latest_date_str = None
        next_date_str = None

    return {
        **prediction_result,
        "latest_close": float(latest_row["Close"]) if "Close" in latest_row else None,
        "latest_date": latest_date_str,
        "next_day_prediction_date": next_date_str,
        "latest_volume": float(latest_row["Volume"]) if "Volume" in latest_row else None,
        "latest_rsi": float(latest_row["rsi_14"]) if "rsi_14" in latest_row else None,
        "latest_volatility_10": (
            float(latest_row["volatility_10"]) if "volatility_10" in latest_row else None
        ),
        "latest_daily_return": (
            float(latest_row["daily_return"]) if "daily_return" in latest_row else None
        ),
        "latest_close_to_ma20": (
            float(latest_row["close_to_ma20"]) if "close_to_ma20" in latest_row else None
        ),
    }


def batch_predict(
    model: Any,
    X: pd.DataFrame,
    feature_names: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Generate trend predictions and aligned class probabilities for multiple rows."""
    if feature_names is not None:
        X = X[feature_names]

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    classes_list = list(model.classes_)

    def _class_prob(cls_value: int) -> Any:
        if cls_value in classes_list:
            return probabilities[:, classes_list.index(cls_value)]
        return 0.0

    return pd.DataFrame(
        {
            "prediction": predictions,
            "trend": [_CLASS_TO_TREND.get(int(p), "FLAT") for p in predictions],
            "prob_DOWN": _class_prob(-1),
            "prob_FLAT": _class_prob(0),
            "prob_UP": _class_prob(1),
        }
    )


def get_prediction_confidence_level(confidence: Dict[str, float]) -> str:
    """Categorize top-class probability into HIGH, MEDIUM, or LOW conviction."""
    if not confidence:
        return "LOW"
    max_prob = max(confidence.values())
    if max_prob >= 0.6:
        return "HIGH"
    if max_prob >= 0.4:
        return "MEDIUM"
    return "LOW"
