"""
Unit tests for PDF report generation and edge-case model/feature handling.
"""

import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.features import add_technical_indicators, compute_rsi
from src.model import evaluate_model, train_model
from src.report import create_simple_report, generate_pdf_report


def test_generate_pdf_report_creates_valid_pdf():
    metrics = {
        "accuracy": 0.58,
        "precision": {"UP": 0.61, "DOWN": 0.55, "FLAT": 0.52},
        "recall": {"UP": 0.64, "DOWN": 0.50, "FLAT": 0.48},
        "f1_score": {"UP": 0.62, "DOWN": 0.52, "FLAT": 0.50},
    }
    prediction = {
        "trend": "UP",
        "confidence": {"UP": 0.64, "FLAT": 0.21, "DOWN": 0.15},
        "latest_close": 195.42,
        "latest_date": "2024-06-14",
        "next_day_prediction_date": "2024-06-17",
    }

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        pdf_path = tmp.name

    try:
        generate_pdf_report(
            ticker="AAPL",
            start_date="2020-01-01",
            end_date="2024-06-14",
            metrics=metrics,
            prediction=prediction,
            output_path=pdf_path,
            model_type="Random Forest",
        )
        assert os.path.exists(pdf_path)
        assert os.path.getsize(pdf_path) > 1000
        with open(pdf_path, "rb") as f:
            assert f.read(4) == b"%PDF"
    finally:
        if os.path.exists(pdf_path):
            os.unlink(pdf_path)


def test_create_simple_report():
    prediction = {
        "trend": "FLAT",
        "confidence": {"UP": 0.30, "FLAT": 0.45, "DOWN": 0.25},
    }
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        pdf_path = tmp.name

    try:
        create_simple_report("MSFT", prediction, pdf_path)
        assert os.path.exists(pdf_path)
        with open(pdf_path, "rb") as f:
            assert f.read(4) == b"%PDF"
    finally:
        if os.path.exists(pdf_path):
            os.unlink(pdf_path)


def test_rsi_handles_monotonic_and_flat_prices():
    rising = pd.Series(np.linspace(100, 140, 30))
    rsi_rising = compute_rsi(rising, window=14).dropna()
    assert (rsi_rising == 100.0).all()

    flat = pd.Series([100.0] * 30)
    rsi_flat = compute_rsi(flat, window=14).dropna()
    assert (rsi_flat == 50.0).all()


def test_zero_volume_does_not_produce_infinities():
    dates = pd.date_range("2023-01-01", periods=60, freq="B")
    prices = 100 + np.cumsum(np.random.default_rng(7).normal(0, 1, size=60))
    volumes = np.full(60, 1_000_000)
    volumes[25] = 0
    df = pd.DataFrame(
        {
            "Date": dates,
            "Open": prices,
            "High": prices + 1.0,
            "Low": prices - 1.0,
            "Close": prices,
            "Volume": volumes,
        }
    )
    out = add_technical_indicators(df)
    numeric = out.select_dtypes(include=[np.number])
    assert not np.isinf(numeric.to_numpy()).any()


def test_evaluate_model_with_missing_class_in_holdout():
    rng = np.random.default_rng(123)
    X_train = pd.DataFrame(rng.normal(size=(90, 4)), columns=["a", "b", "c", "d"])
    y_train = pd.Series(rng.choice([-1, 0, 1], size=90))
    model = train_model(X_train, y_train, n_estimators=20)

    # Holdout set contains only UP and DOWN (no FLAT rows)
    X_test = pd.DataFrame(rng.normal(size=(20, 4)), columns=["a", "b", "c", "d"])
    y_test = pd.Series([-1, 1] * 10)
    metrics = evaluate_model(model, X_test, y_test)
    assert metrics["confusion_matrix"].shape == (3, 3)
    assert set(metrics["precision"].keys()) == {"DOWN", "FLAT", "UP"}
