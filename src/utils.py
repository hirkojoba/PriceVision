"""
Utility functions for formatting, ticker validation, date math, and semantic colors.
"""

import os
import re
from datetime import datetime, timedelta
from typing import Tuple

import pandas as pd

# Valid ticker pattern: letters, digits, and Yahoo Finance symbols (., -, ^)
_TICKER_PATTERN = re.compile(r"^[A-Z0-9\.\-\^]{1,12}$")

# Veyra-inspired semantic trend palette
TREND_COLORS = {
    "UP": "#788C5D",      # Muted sage green
    "DOWN": "#B4553A",    # Deep terracotta / rust
    "FLAT": "#73726C",    # Warm muted ink
}

FEATURE_LABELS = {
    "daily_return": "Daily Return",
    "ma_5": "5-Day Moving Avg",
    "ma_10": "10-Day Moving Avg",
    "ma_20": "20-Day Moving Avg",
    "volatility_5": "5-Day Volatility",
    "volatility_10": "10-Day Volatility",
    "volume_change": "Volume % Change",
    "volume_ma_5": "5-Day Avg Volume",
    "volume_ratio": "Volume Ratio (vs 5d)",
    "close_to_ma5": "Close vs 5d MA",
    "close_to_ma10": "Close vs 10d MA",
    "close_to_ma20": "Close vs 20d MA",
    "high_low_range": "Intraday High-Low Range",
    "prev_close": "Previous Close",
    "prev_return": "Previous Day Return",
    "prev_volume": "Previous Volume",
    "return_5d": "5-Day Cumulative Return",
    "return_10d": "10-Day Cumulative Return",
    "rsi_14": "RSI (14-Day)",
}


def get_default_date_range(years: int = 5) -> Tuple[str, str]:
    """Return default (start_date, end_date) strings in YYYY-MM-DD format."""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=years * 365)
    return start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")


def validate_ticker(ticker: str) -> str:
    """
    Validate and normalize a stock ticker symbol.

    Supports standard equity tickers (AAPL, MSFT), share classes (BRK-B),
    international exchange suffixes (SHOP.TO), and index symbols (^GSPC).
    """
    if not ticker or not ticker.strip():
        raise ValueError("Ticker cannot be empty.")

    normalized = ticker.strip().upper()

    if len(normalized) > 12:
        raise ValueError("Ticker is too long (maximum 12 characters).")

    if not _TICKER_PATTERN.match(normalized):
        raise ValueError(
            "Ticker may only contain letters, numbers, dots (.), hyphens (-), or caret (^)."
        )

    return normalized


def ensure_directory(path: str) -> None:
    """Ensure a directory exists, creating it if needed."""
    if path:
        os.makedirs(path, exist_ok=True)


def get_model_path(ticker: str, models_dir: str = "models") -> str:
    """Return the persisted model file path for a given ticker."""
    ensure_directory(models_dir)
    safe_ticker = re.sub(r"[^A-Za-z0-9_\-]", "_", ticker.upper())
    return os.path.join(models_dir, f"{safe_ticker}_model.pkl")


def format_currency(value: float) -> str:
    """Format a numeric value as USD currency."""
    return f"${value:,.2f}"


def format_percentage(value: float, signed: bool = False) -> str:
    """Format a decimal ratio as a percentage string."""
    if signed:
        return f"{value:+.2%}"
    return f"{value:.2%}"


def format_compact_number(value: float) -> str:
    """Format large counts (e.g. trading volume) compactly (54.2M, 1.3B)."""
    abs_val = abs(value)
    if abs_val >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    if abs_val >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if abs_val >= 1_000:
        return f"{value / 1_000:.1f}K"
    return f"{value:,.0f}"


def format_feature_name(feature: str) -> str:
    """Convert an internal feature column name into a clean display label."""
    return FEATURE_LABELS.get(feature, feature.replace("_", " ").title())


def get_trend_emoji(trend: str) -> str:
    """Return a directional glyph for a trend label."""
    glyph_map = {
        "UP": "↗",
        "DOWN": "↘",
        "FLAT": "→",
    }
    return glyph_map.get(trend, "·")


def get_trend_color(trend: str) -> str:
    """Return the Veyra semantic hex color for a trend label."""
    return TREND_COLORS.get(trend, "#6A9BCC")


def calculate_data_quality_score(df: pd.DataFrame) -> float:
    """Compute a 0..1 data completeness and uniqueness score."""
    if df.empty:
        return 0.0

    missing_ratio = df.isnull().sum().sum() / (len(df) * len(df.columns))
    duplicate_ratio = (
        df["Date"].duplicated().sum() / len(df) if "Date" in df.columns else 0.0
    )
    score = 1.0 - (missing_ratio + duplicate_ratio)
    return float(max(0.0, min(1.0, score)))


def get_business_days_ahead(start_date: datetime, days: int = 1) -> datetime:
    """Advance a date by N business days, skipping weekends."""
    current = start_date
    business_days_count = 0

    while business_days_count < days:
        current += timedelta(days=1)
        if current.weekday() < 5:
            business_days_count += 1

    return current
