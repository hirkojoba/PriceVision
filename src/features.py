"""
Feature Engineering Module.
Computes technical indicators and next-day trend labels for stock classification.
"""

from typing import List, Tuple

import numpy as np
import pandas as pd

FEATURE_EXCLUDE_COLUMNS: List[str] = [
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "label",
    "next_close",
    "next_return",
]


def compute_rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """
    Compute the Relative Strength Index (RSI) on a closing price series.

    Handles zero-loss (all-gain) and flat windows safely without generating
    spurious infinities or NaNs.
    """
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=window).mean()

    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))

    # Where loss == 0 and gain > 0, RSI is 100; where both are 0 (flat), RSI is 50
    rsi = rsi.where(loss != 0.0, np.where(gain > 0.0, 100.0, 50.0))
    # Preserve initial warmup NaNs
    rsi = rsi.where(gain.notna() & loss.notna(), np.nan)
    return rsi


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute 19 technical indicators from OHLCV stock data.

    Indicators:
    - Daily return and lagged close/return/volume
    - Moving averages (5, 10, 20-day) and relative price distances
    - Rolling return volatility (5 and 10-day)
    - Volume change, 5-day volume MA, and volume ratio
    - Intraday high-low range
    - 5-day and 10-day cumulative returns
    - 14-day Relative Strength Index (RSI)
    """
    df = df.copy()

    # Daily returns
    df["daily_return"] = df["Close"].pct_change()

    # Moving averages
    df["ma_5"] = df["Close"].rolling(window=5).mean()
    df["ma_10"] = df["Close"].rolling(window=10).mean()
    df["ma_20"] = df["Close"].rolling(window=20).mean()

    # Rolling volatility
    df["volatility_5"] = df["daily_return"].rolling(window=5).std()
    df["volatility_10"] = df["daily_return"].rolling(window=10).std()

    # Volume features
    df["volume_change"] = df["Volume"].pct_change()
    df["volume_ma_5"] = df["Volume"].rolling(window=5).mean()
    df["volume_ratio"] = df["Volume"] / df["volume_ma_5"].replace(0.0, np.nan)

    # Price position relative to moving averages
    df["close_to_ma5"] = (df["Close"] - df["ma_5"]) / df["ma_5"]
    df["close_to_ma10"] = (df["Close"] - df["ma_10"]) / df["ma_10"]
    df["close_to_ma20"] = (df["Close"] - df["ma_20"]) / df["ma_20"]

    # Intraday range
    df["high_low_range"] = (df["High"] - df["Low"]) / df["Close"]

    # Lagged signals
    df["prev_close"] = df["Close"].shift(1)
    df["prev_return"] = df["daily_return"].shift(1)
    df["prev_volume"] = df["Volume"].shift(1)

    # Multi-day cumulative returns
    df["return_5d"] = df["Close"].pct_change(periods=5)
    df["return_10d"] = df["Close"].pct_change(periods=10)

    # Momentum
    df["rsi_14"] = compute_rsi(df["Close"], window=14)

    # Guard against +/-inf (e.g., zero-volume days) before dropping incomplete warmup rows
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    return df


def create_labels(
    df: pd.DataFrame,
    up_threshold: float = 0.005,
    down_threshold: float = -0.005,
) -> pd.DataFrame:
    """
    Create next-day trend labels:
    -  1 (UP):   next-day return >= up_threshold (default +0.5%)
    - -1 (DOWN): next-day return <= down_threshold (default -0.5%)
    -  0 (FLAT): otherwise
    """
    df = df.copy()
    next_close = df["Close"].shift(-1)
    next_return = (next_close - df["Close"]) / df["Close"]

    df["label"] = 0
    df.loc[next_return >= up_threshold, "label"] = 1
    df.loc[next_return <= down_threshold, "label"] = -1

    # Drop the final row which has no known next-day close
    return df.iloc[:-1].copy()


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return engineered feature column names present in df."""
    return [col for col in df.columns if col not in FEATURE_EXCLUDE_COLUMNS]


def prepare_dataset(
    df: pd.DataFrame,
    up_threshold: float = 0.005,
    down_threshold: float = -0.005,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Run the full feature engineering and labeling pipeline, returning (X, y)."""
    df_features = add_technical_indicators(df)
    df_labeled = create_labels(df_features, up_threshold, down_threshold)

    feature_columns = get_feature_columns(df_labeled)
    X = df_labeled[feature_columns].copy()
    y = df_labeled["label"].copy()

    return X, y


def get_latest_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract the most recent single-row feature vector for inference."""
    if "ma_5" not in df.columns:
        df = add_technical_indicators(df)

    feature_columns = get_feature_columns(df)
    return df[feature_columns].iloc[[-1]].copy()
