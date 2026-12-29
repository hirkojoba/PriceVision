"""
Data Loader Module.
Downloads and validates historical OHLCV market data via Yahoo Finance (yfinance).
"""

import logging
import time
from typing import List

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

REQUIRED_OHLCV_COLUMNS: List[str] = ["Date", "Open", "High", "Low", "Close", "Volume"]


def load_stock_data(
    ticker: str,
    start: str,
    end: str,
    retry_count: int = 3,
) -> pd.DataFrame:
    """
    Load historical OHLCV stock data for a given ticker.

    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'MSFT', 'BRK-B').
        start: Start date in 'YYYY-MM-DD' format.
        end: End date in 'YYYY-MM-DD' format.
        retry_count: Number of retry attempts with linear backoff.

    Returns:
        Clean DataFrame with timezone-naive Date, Open, High, Low, Close, Volume.

    Raises:
        ValueError: If ticker is invalid or no data is available.
        RuntimeError: If all download retries fail.
    """
    last_error: Exception | None = None

    for attempt in range(retry_count):
        try:
            ticker_obj = yf.Ticker(ticker)
            data = ticker_obj.history(start=start, end=end, auto_adjust=False)

            if data.empty:
                # Fallback to yf.download for transient Yahoo Finance empty responses
                dl_data = yf.download(
                    ticker,
                    start=start,
                    end=end,
                    auto_adjust=False,
                    progress=False,
                    threads=False,
                )
                if dl_data is not None and not dl_data.empty:
                    if isinstance(dl_data.columns, pd.MultiIndex):
                        dl_data.columns = dl_data.columns.get_level_values(0)
                    data = dl_data

            if data.empty:
                if attempt < retry_count - 1:
                    time.sleep((attempt + 1) * 1.5)
                    continue
                raise ValueError(
                    f"No data available for ticker '{ticker}' between {start} and {end}."
                )

            data = data.reset_index()

            # Handle occasional 'Datetime' index name from yfinance
            if "Date" not in data.columns and "Datetime" in data.columns:
                data = data.rename(columns={"Datetime": "Date"})

            missing = [col for col in REQUIRED_OHLCV_COLUMNS if col not in data.columns]
            if missing:
                raise ValueError(f"Missing required OHLCV columns: {missing}")

            data = data[REQUIRED_OHLCV_COLUMNS].copy()
            data["Date"] = pd.to_datetime(data["Date"])

            # Normalize to timezone-naive timestamps for consistent plotting & date math
            if getattr(data["Date"].dt, "tz", None) is not None:
                data["Date"] = data["Date"].dt.tz_localize(None)

            data = data.sort_values("Date").dropna().reset_index(drop=True)

            if data.empty:
                raise ValueError(f"No valid OHLCV rows returned for ticker '{ticker}'.")

            return data

        except ValueError:
            raise
        except Exception as exc:
            last_error = exc
            if attempt < retry_count - 1:
                wait_time = (attempt + 1) * 2
                logger.warning(
                    "Attempt %d/%d failed for %s (%s). Retrying in %ds...",
                    attempt + 1,
                    retry_count,
                    ticker,
                    exc,
                    wait_time,
                )
                time.sleep(wait_time)
            else:
                error_str = str(exc)
                if any(
                    hint in error_str
                    for hint in ("No data found", "No timezone found", "symbol may be delisted")
                ):
                    raise ValueError(
                        f"Invalid ticker symbol '{ticker}' or no market data available."
                    ) from exc
                raise RuntimeError(
                    f"Failed to download market data for {ticker} after {retry_count} attempts: {last_error}"
                ) from exc

    raise RuntimeError(f"Failed to download data for {ticker}: {last_error}")


def validate_date_range(start: str, end: str) -> bool:
    """
    Validate that start and end dates are parseable, ordered, and not in the future.

    Raises:
        ValueError: If dates are malformed, inverted, or end is in the future.
    """
    try:
        start_date = pd.to_datetime(start)
        end_date = pd.to_datetime(end)
    except Exception as exc:
        raise ValueError(f"Invalid date format. Use 'YYYY-MM-DD'. ({exc})") from exc

    if start_date >= end_date:
        raise ValueError("Start date must be strictly before end date.")

    if end_date > pd.Timestamp.now().normalize() + pd.Timedelta(days=1):
        raise ValueError("End date cannot be in the future.")

    return True
