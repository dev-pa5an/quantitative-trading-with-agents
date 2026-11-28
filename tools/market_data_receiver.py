"""Loads recent market data for a stock ticker from its CSV file.

For ticker "NVDA" it looks for NVDA_market_data.csv in data/market_data/ (then in
data/). The match on the file name is case-insensitive.

Expected CSV columns (header names are matched case-insensitively):
  - a time column:  timestamp, datetime, date_time, date or time
  - a price column: close, adj close, price or last
  - optional:       open, high, low, volume
Timestamps without a timezone are treated as UTC, and timezone-aware ones are
converted to UTC. News timestamps are treated the same way.
"""

import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MARKET_DATA_DIRS = (DATA_DIR / "market_data", DATA_DIR)

_TIME_COLUMNS = ("timestamp", "datetime", "date_time", "date", "time")
_PRICE_COLUMNS = ("close", "adj close", "adj_close", "price", "last")
_OPTIONAL_COLUMNS = ("open", "high", "low", "volume")


class MarketDataNotFound(FileNotFoundError):
    """No market data CSV exists for the requested ticker."""


def find_market_file(ticker: str):
    """Return the path of <TICKER>_market_data.csv, or None if there is none."""
    ticker = (ticker or "").strip()
    # The ticker comes from an LLM, so only allow plain symbols (no paths).
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,15}", ticker):
        raise ValueError(f"Invalid ticker symbol: {ticker!r}")

    wanted = f"{ticker}_market_data.csv".lower()
    for folder in MARKET_DATA_DIRS:
        if folder.is_dir():
            for path in folder.glob("*.csv"):
                if path.name.lower() == wanted:
                    return path
    return None


def _find_column(columns, candidates):
    lowered = {c.strip().lower(): c for c in columns}
    for name in candidates:
        if name in lowered:
            return lowered[name]
    return None


def _to_utc_naive(value):
    """Parse a timestamp into a timezone-naive UTC pd.Timestamp (None if unparseable)."""
    if value is None or value == "":
        return None
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError):
        return None
    if pd.isna(ts):
        return None
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def _load_csv(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    t_col = _find_column(raw.columns, _TIME_COLUMNS)
    p_col = _find_column(raw.columns, _PRICE_COLUMNS)
    if not t_col or not p_col:
        raise ValueError(
            f"{path.name} needs a time column ({', '.join(_TIME_COLUMNS)}) and a price "
            f"column ({', '.join(_PRICE_COLUMNS)}); found: {list(raw.columns)}"
        )

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(raw[t_col], errors="coerce", utc=True).dt.tz_localize(None),
            "close": pd.to_numeric(raw[p_col], errors="coerce"),
        }
    )
    for name in _OPTIONAL_COLUMNS:
        col = _find_column(raw.columns, (name,))
        if col:
            df[name] = pd.to_numeric(raw[col], errors="coerce")

    df = df.dropna(subset=["timestamp", "close"]).sort_values("timestamp").reset_index(drop=True)
    if df.empty:
        raise ValueError(f"{path.name} has no usable rows.")
    return df


def market_data_receiver(ticker: str, end=None, hours: float = 48) -> dict:
    """Get the last `hours` hours of market data for a ticker.

    Args:
        ticker: stock symbol, e.g. "NVDA".
        end:    end of the window, usually the news timestamp. Defaults to the
                latest row in the file.
        hours:  window length in hours.

    Returns a dict with:
        ticker, file, data (DataFrame: timestamp, close, + open/high/low/volume if present),
        start, end, news_time (parsed `end` argument or None), last_price, change_pct (first to last close in the window),
        used_fallback_window (True when the file had no data in the requested window,
        so the most recent `hours` of the file are returned instead).

    Raises:
        MarketDataNotFound (a FileNotFoundError) if there is no CSV for the ticker.
        ValueError if the ticker is invalid or the CSV can't be read.
    """
    path = find_market_file(ticker)
    if path is None:
        raise MarketDataNotFound(f"No market data file found for {ticker!r}")

    df = _load_csv(path)
    window = pd.Timedelta(hours=hours)
    latest = df["timestamp"].max()

    end_ts = _to_utc_naive(end)
    news_ts = end_ts  # kept so the chart can mark the news time
    used_fallback = False
    window_df = None
    if end_ts is not None:
        window_df = df[(df["timestamp"] > end_ts - window) & (df["timestamp"] <= end_ts)]
    if window_df is None or len(window_df) < 2:
        used_fallback = end_ts is not None  # asked for a specific window but it has no data
        end_ts = latest
        window_df = df[(df["timestamp"] > end_ts - window) & (df["timestamp"] <= end_ts)]

    window_df = window_df.reset_index(drop=True)
    first, last = float(window_df["close"].iloc[0]), float(window_df["close"].iloc[-1])
    return {
        "ticker": ticker.upper(),
        "file": str(path),
        "data": window_df,
        "start": window_df["timestamp"].iloc[0],
        "end": window_df["timestamp"].iloc[-1],
        "news_time": news_ts,
        "last_price": last,
        "change_pct": (last - first) / first * 100 if first else 0.0,
        "used_fallback_window": used_fallback,
    }