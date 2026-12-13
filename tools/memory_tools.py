"""Episodic & working memory tools for Quantara agents.

Provides read-only access to:
1. Episodic memory: past executed and rejected trades in data/trade_history.csv.
2. Session working memory: prior news items and decisions seen in the active user session.
"""

from __future__ import annotations

from google.adk.tools.tool_context import ToolContext

from tools.trade_execution import load_trade_history


def read_recent_trades(ticker: str | None = None, limit: int = 5) -> dict:
    """Read recent executed and rejected proposals from data/trade_history.csv."""
    symbol = (ticker or "").strip().upper() or None
    max_rows = max(1, min(int(limit or 5), 20))

    history = load_trade_history()
    if history.empty:
        return {
            "ticker": symbol,
            "total_records": 0,
            "executed_count": 0,
            "rejected_count": 0,
            "recent_trades": [],
        }

    if symbol:
        ticker_col = history["ticker"].astype(str).str.strip().str.upper()
        history = history[ticker_col == symbol]

    if history.empty:
        return {
            "ticker": symbol,
            "total_records": 0,
            "executed_count": 0,
            "rejected_count": 0,
            "recent_trades": [],
        }

    status_series = history["status"].astype(str).str.strip().str.upper()
    executed_count = int((status_series == "EXECUTED").sum())
    rejected_count = int((status_series == "REJECTED").sum())

    recent_df = history.iloc[::-1].head(max_rows)
    records = []
    for _, row in recent_df.iterrows():
        records.append(
            {
                "timestamp": str(row.get("timestamp", "")),
                "status": str(row.get("status", "")),
                "news_id": str(row.get("news_id", "")),
                "news_timestamp": str(row.get("news_timestamp", "")),
                "ticker": str(row.get("ticker", "")),
                "decision": str(row.get("decision", "")),
                "quantity": int(float(row["quantity"])) if str(row.get("quantity", "")).strip() else 0,
                "price_per_share": float(row["price_per_share"]) if str(row.get("price_per_share", "")).strip() else None,
            }
        )

    return {
        "ticker": symbol,
        "total_records": int(len(history)),
        "executed_count": executed_count,
        "rejected_count": rejected_count,
        "recent_trades": records,
    }


def get_recent_trade_history(
    ticker: str = "", limit: int = 5, tool_context: ToolContext = None
) -> dict:
    """Retrieve episodic trade memory and recent session context for a stock ticker.

    Use this to see whether the user recently executed or cancelled trades on this stock
    (avoiding repetitive or whipsaw proposals on duplicate/follow-up headlines).

    Args:
        ticker: Stock symbol, e.g. "NVDA". Defaults to the assigned ticker in session state.
        limit: Maximum number of recent trade records to return (1 to 20).

    Returns:
        Dict containing recent executed/rejected trades and any recent session news summaries.
    """
    state = tool_context.state if tool_context is not None else {}
    assigned = state.get("ticker")
    req_upper = str(ticker).strip().upper()
    symbol = str(assigned or req_upper).strip().upper()
    if assigned and req_upper and req_upper != str(assigned).strip().upper():
        return {"error": f"Only {assigned} is available in this analysis, not {ticker!r}."}
    allowed = state.get("allowed_tickers")
    if not assigned and req_upper and isinstance(allowed, (list, tuple, set)):
        allowed_set = {str(t).strip().upper() for t in allowed}
        if allowed_set and req_upper not in allowed_set:
            return {"error": f"Ticker {req_upper} is outside allowed scope."}

    try:
        memory = read_recent_trades(symbol or None, limit=limit)
    except OSError as exc:
        return {"error": f"Could not read trade history: {exc}"}

    recent_news = state.get("session_recent_news") if isinstance(state, dict) else None
    if isinstance(recent_news, list) and recent_news:
        memory["session_recent_news"] = recent_news[-5:]
    else:
        memory["session_recent_news"] = []
    return memory
