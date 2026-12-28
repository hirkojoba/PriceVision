"""
Unit tests for utility functions and date/ticker validation.
"""

import os
import sys
from datetime import datetime

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_loader import validate_date_range
from src.utils import (
    calculate_data_quality_score,
    format_compact_number,
    format_currency,
    format_feature_name,
    format_percentage,
    get_business_days_ahead,
    get_trend_color,
    validate_ticker,
)


def test_validate_ticker_standard_and_special():
    assert validate_ticker("aapl") == "AAPL"
    assert validate_ticker("  msft ") == "MSFT"
    assert validate_ticker("brk-b") == "BRK-B"
    assert validate_ticker("shop.to") == "SHOP.TO"
    assert validate_ticker("^gspc") == "^GSPC"


def test_validate_ticker_rejects_invalid():
    with pytest.raises(ValueError):
        validate_ticker("")
    with pytest.raises(ValueError):
        validate_ticker("   ")
    with pytest.raises(ValueError):
        validate_ticker("AAPL MSFT")
    with pytest.raises(ValueError):
        validate_ticker("THIS_TICKER_IS_WAY_TOO_LONG")


def test_formatting_helpers():
    assert format_currency(1234.5) == "$1,234.50"
    assert format_percentage(0.1234) == "12.34%"
    assert format_percentage(0.1234, signed=True) == "+12.34%"
    assert format_compact_number(1_500_000_000) == "1.50B"
    assert format_compact_number(54_200_000) == "54.20M"
    assert format_compact_number(8_500) == "8.5K"
    assert format_feature_name("rsi_14") == "RSI (14-Day)"
    assert get_trend_color("UP") == "#788C5D"
    assert get_trend_color("DOWN") == "#B4553A"


def test_business_days_ahead_skips_weekend():
    # 2024-01-05 is a Friday; 1 business day ahead must be Monday 2024-01-08
    friday = datetime(2024, 1, 5)
    next_day = get_business_days_ahead(friday, days=1)
    assert next_day == datetime(2024, 1, 8)


def test_data_quality_score():
    df_clean = pd.DataFrame(
        {"Date": pd.date_range("2024-01-01", periods=5), "Close": [100, 101, 102, 103, 104]}
    )
    assert calculate_data_quality_score(df_clean) == 1.0
    assert calculate_data_quality_score(pd.DataFrame()) == 0.0


def test_validate_date_range():
    assert validate_date_range("2022-01-01", "2024-01-01") is True
    with pytest.raises(ValueError):
        validate_date_range("2024-01-01", "2022-01-01")
    with pytest.raises(ValueError):
        validate_date_range("not-a-date", "2024-01-01")
