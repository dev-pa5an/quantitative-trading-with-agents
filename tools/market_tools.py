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
"""Tools for the market analysis agent.

All numbers come from data/market_data/<TICKER>_market_data.csv (through
market_data_receiver), so the LLM works from real figures instead of guessing.

The analysis is "as of" the news time: only data up to that moment is used, so the
agent never sees prices from after the news. The ticker and the as-of time are read
from the ADK session state (set by agents/runner.py), not taken from the LLM.
"""

import math

import numpy as np
import pandas as pd
from google.adk.tools.tool_context import ToolContext

from tools.market_data_receiver import find_market_file, market_data_receiver

HISTORY_HOURS = 168  # one week of context for volatility
RECENT_HOURS = 48
HISTORY_POINTS = 24  # max points returned by get_price_history


def has_market_data(ticker) -> bool:
    """True when a market data CSV exists for this ticker (False for invalid symbols)."""
    try:
        return find_market_file(ticker) is not None
    except ValueError:
        return False


def _r(value, digits=2):
    """Round to a plain float; None for missing/NaN values."""
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) else round(value, digits)


def compute_snapshot(ticker: str, as_of=None) -> dict:
    """Price, recent moves, range, volatility and volume for a ticker, as of `as_of`.

    Raises MarketDataNotFound / ValueError like market_data_receiver.
    """
    md = market_data_receiver(ticker, end=as_of, hours=HISTORY_HOURS)
    df = md["data"]
    ts = df["timestamp"]
    last_ts = ts.iloc[-1]
    current = float(df["close"].iloc[-1])

    def change_over(hours):
        target = last_ts - pd.Timedelta(hours=hours)
        if ts.iloc[0] > target:  # the file doesn't reach back that far
            return None
        idx = ts.searchsorted(target, side="right") - 1
        ref = float(df["close"].iloc[idx])
        return _r((current / ref - 1) * 100) if ref else None

    recent = df[ts > last_ts - pd.Timedelta(hours=RECENT_HOURS)]
    change_48h = None
    if len(recent) >= 2 and float(recent["close"].iloc[0]):
        change_48h = _r((current / float(recent["close"].iloc[0]) - 1) * 100)

    high_col = "high" if "high" in recent.columns else "close"
    low_col = "low" if "low" in recent.columns else "close"
    high, low = float(recent[high_col].max()), float(recent[low_col].min())
    position = _r((current - low) / (high - low) * 100, 1) if high > low else None

    vol_recent = (recent["close"].pct_change().dropna() * 100).std() if len(recent) > 2 else None
    vol_full = (df["close"].pct_change().dropna() * 100).std() if len(df) > 2 else None
    bar_minutes = ts.diff().median().total_seconds() / 60 if len(ts) > 1 else None

    snapshot = {
        "ticker": md["ticker"],
        "as_of": last_ts.isoformat(),
        "current_price": _r(current),
        "change_percent": {
            "1h": change_over(1),
            "6h": change_over(6),
            "24h": change_over(24),
            "48h": change_48h,
        },
        "high_48h": _r(high),
        "low_48h": _r(low),
        "position_in_48h_range_percent": position,
        "volatility_pct_per_bar_48h": _r(vol_recent, 3),
        "volatility_pct_per_bar_full_history": _r(vol_full, 3),
        "bar_interval_minutes": _r(bar_minutes, 1),
        "history_start": ts.iloc[0].isoformat(),
        "bars_used": int(len(df)),
    }

    if "volume" in df.columns and df["volume"].notna().any():
        base = recent["volume"].mean()
        last_6h = df[ts > last_ts - pd.Timedelta(hours=6)]["volume"].mean()
        if base and not math.isnan(base) and not math.isnan(last_6h):
            snapshot["volume_last_6h_vs_48h_avg"] = _r(last_6h / base, 2)

    if md["used_fallback_window"]:
        snapshot["note"] = "No data before the news time; figures use the latest data available."
    return snapshot


def _context(ticker: str, tool_context):
    """Return (ticker, as_of) from session state, rejecting tickers outside scope."""
    state = tool_context.state if tool_context is not None else {}
    assigned = state.get("ticker")
    req_upper = str(ticker).strip().upper()
    if assigned and req_upper != str(assigned).strip().upper():
        raise ValueError(f"Only {assigned} is available in this analysis, not {ticker!r}.")
    allowed = state.get("allowed_tickers")
    if not assigned and isinstance(allowed, (list, tuple, set)):
        allowed_set = {str(t).strip().upper() for t in allowed}
        if allowed_set and req_upper not in allowed_set:
            raise ValueError(f"Ticker {ticker!r} is not in allowed_tickers {sorted(allowed_set)}.")
    return (assigned or req_upper or ticker), state.get("as_of")


def get_market_snapshot(ticker: str, tool_context: ToolContext) -> dict:
    """Get the current price and recent price behaviour of a stock, as of the news time.

    Call this first. It reads the stock's market data file and returns the latest price,
    percent changes over 1h/6h/24h/48h (null when the data doesn't reach back that far),
    the 48h high/low and where the price sits in that range, volatility (standard deviation
    of bar-to-bar returns in percent), and volume compared with the 48h average when available.

    Args:
        ticker: Stock symbol, e.g. "NVDA".

    Returns:
        A dict of price statistics, or {"error": "..."} if the data can't be read.
    """
    try:
        symbol, as_of = _context(ticker, tool_context)
        return compute_snapshot(symbol, as_of)
    except (FileNotFoundError, ValueError) as e:
        return {"error": str(e)}


def get_price_history(ticker: str, hours: int, tool_context: ToolContext) -> dict:
    """Get a down-sampled series of closing prices, to see the shape of the recent move.

    Use it after get_market_snapshot when you want to check whether the price already fell
    or rose sharply before the news (which suggests the news may be priced in).

    Args:
        ticker: Stock symbol, e.g. "NVDA".
        hours: How many hours back from the news time to include, from 1 to 168 (use 48).

    Returns:
        {"ticker", "hours", "points": [{"time", "close"}, ...]} with at most 24 points,
        oldest first, or {"error": "..."} if the data can't be read.
    """
    try:
        symbol, as_of = _context(ticker, tool_context)
        hours = max(1, min(int(hours), HISTORY_HOURS))
        df = market_data_receiver(symbol, end=as_of, hours=hours)["data"]
    except (FileNotFoundError, ValueError, TypeError) as e:
        return {"error": str(e)}

    if len(df) > HISTORY_POINTS:
        idx = np.unique(np.linspace(0, len(df) - 1, HISTORY_POINTS).round().astype(int))
        df = df.iloc[idx]
    points = [
        {"time": t.isoformat(), "close": _r(c)} for t, c in zip(df["timestamp"], df["close"])
    ]
    return {"ticker": symbol.upper(), "hours": hours, "points": points}


def compute_technical_indicators(ticker: str, as_of=None) -> dict:
    """Compute technical indicators from the CSV price history strictly up to `as_of`.

    Uses a 30-day (720h) window from market_data_receiver so all indicators remain
    point-in-time safe and work even when external AI Trading APIs are unavailable.
    """
    md = market_data_receiver(ticker, end=as_of, hours=720)
    df = md["data"].copy()
    closes = df["close"].astype(float)
    current = float(closes.iloc[-1])
    n = len(closes)

    def sma(window: int):
        return _r(closes.tail(window).mean()) if n >= window else None

    def ema(span: int):
        return _r(closes.ewm(span=span, adjust=False).mean().iloc[-1]) if n >= span else None

    def rsi(period: int):
        if n < period + 1:
            return None
        delta = closes.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
        last_loss = float(loss.iloc[-1])
        if last_loss == 0:
            return 100.0 if float(gain.iloc[-1]) > 0 else 50.0
        rs = float(gain.iloc[-1]) / last_loss
        return _r(100.0 - (100.0 / (1.0 + rs)))

    sma_5 = sma(5)
    sma_10 = sma(10)
    sma_20 = sma(20)
    ema_5 = ema(5)
    ema_12 = ema(12)
    rsi_14 = rsi(14)
    rsi_7 = rsi(7)

    macd_val, macd_sig, macd_hist = None, None, None
    if n >= 26:
        ema12_s = closes.ewm(span=12, adjust=False).mean()
        ema26_s = closes.ewm(span=26, adjust=False).mean()
        macd_series = ema12_s - ema26_s
        sig_series = macd_series.ewm(span=9, adjust=False).mean()
        macd_val = _r(macd_series.iloc[-1], 3)
        macd_sig = _r(sig_series.iloc[-1], 3)
        macd_hist = _r(macd_series.iloc[-1] - sig_series.iloc[-1], 3)

    bb_window = 20 if n >= 20 else (10 if n >= 10 else None)
    bb_upper = bb_lower = bb_pct_b = None
    if bb_window:
        tail = closes.tail(bb_window)
        mean = float(tail.mean())
        std = float(tail.std(ddof=0))
        bb_upper = _r(mean + 2 * std)
        bb_lower = _r(mean - 2 * std)
        if std > 0:
            bb_pct_b = _r((current - (mean - 2 * std)) / (4 * std), 3)

    atr_14 = None
    if n >= 15 and {"high", "low"}.issubset(df.columns):
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        prev_close = closes.shift(1)
        tr = pd.concat(
            [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        atr_14 = _r(tr.rolling(14).mean().iloc[-1])

    trend = "neutral"
    ref_ma = sma_10 or sma_5
    if ref_ma is not None:
        if current > ref_ma * 1.01:
            trend = "bullish"
        elif current < ref_ma * 0.99:
            trend = "bearish"

    return {
        "ticker": md["ticker"],
        "as_of": df["timestamp"].iloc[-1].isoformat(),
        "bars_available": int(n),
        "current_price": _r(current),
        "sma_5": sma_5,
        "sma_10": sma_10,
        "sma_20": sma_20,
        "ema_5": ema_5,
        "ema_12": ema_12,
        "rsi_7": rsi_7,
        "rsi_14": rsi_14,
        "macd": macd_val,
        "macd_signal": macd_sig,
        "macd_hist": macd_hist,
        "bollinger_window": bb_window,
        "bollinger_upper": bb_upper,
        "bollinger_lower": bb_lower,
        "bollinger_pct_b": bb_pct_b,
        "atr_14": atr_14,
        "short_term_trend": trend,
    }


def get_technical_indicators(ticker: str, tool_context: ToolContext) -> dict:
    """Compute technical indicators (SMA, EMA, RSI, Bollinger Bands, ATR, MACD) from local CSV data.

    All calculations are strictly capped at the news timestamp. Missing longer-window
    indicators return null when the CSV history has fewer bars than the window.

    Args:
        ticker: Stock symbol, e.g. "NVDA".
    """
    try:
        symbol, as_of = _context(ticker, tool_context)
        return compute_technical_indicators(symbol, as_of)
    except (FileNotFoundError, ValueError) as e:
        return {"error": str(e)}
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