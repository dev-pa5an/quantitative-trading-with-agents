"""Executes (or rejects) an approved trading proposal in the simulated portfolio.

`execute_trade` is what the "Proceed with Trade" button runs:
  1. revalidate the proposal against the latest wallet, risk limits and market data
  2. (inside that) check there is enough cash for a buy / enough shares for a sell
  3. update the wallet CSV: the holding and the cash balance
  4. record the transaction in data/trade_history.csv

Nothing is written unless the revalidation passes. `reject_trade` (the "Cancel Trade" button)
changes nothing in the wallet and only records the rejection.

The simulation's "now" is the news time, so the market price is the price as of the news
timestamp, the same moment the proposal was priced at.
"""

import csv
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from tools.market_tools import compute_snapshot
from tools.portfolio_tools import apply_trade_to_wallet
from tools.trading_tools import TRADE_DECISIONS, ProposalRejected, validate_proposal

HISTORY_FILE = Path(__file__).resolve().parent.parent / "data" / "trade_history.csv"
HISTORY_COLUMNS = [
    "timestamp", "status", "news_id", "news_timestamp", "ticker", "decision", "quantity",
    "price_per_share", "estimated_total", "confidence", "risk_level", "reason",
    "cash_before", "cash_after", "shares_before", "shares_after",
]


def revalidate_proposal(proposal: dict, as_of=None) -> list:
    """Re-run every check against the latest wallet and market data. Returns the errors."""
    if not isinstance(proposal, dict):
        return ["There is no proposal to execute."]
    if proposal.get("decision") not in TRADE_DECISIONS:
        return [f"A {proposal.get('decision')} proposal has nothing to execute."]

    errors = validate_proposal(proposal, as_of)  # ticker, quantity, shares, cash, risk limits
    if errors:
        return errors

    try:
        current = compute_snapshot(proposal["ticker"], as_of)["current_price"]
    except (FileNotFoundError, ValueError) as e:
        return [f"The latest market price could not be read: {e}"]
    if abs(current - proposal["price_per_share"]) > 0.005:
        return [
            f"The market price changed from {proposal['price_per_share']:,.2f} to "
            f"{current:,.2f} since the proposal was made."
        ]
    return []


def _history_row(status: str, proposal: dict, as_of, change: dict = None) -> dict:
    change = change or {}
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": status,
        "news_id": proposal.get("news_id", ""),
        "news_timestamp": as_of or "",
        "ticker": proposal.get("ticker", ""),
        "decision": proposal.get("decision", ""),
        "quantity": proposal.get("quantity", ""),
        "price_per_share": proposal.get("price_per_share", ""),
        "estimated_total": proposal.get("estimated_total", ""),
        "confidence": proposal.get("confidence", ""),
        "risk_level": proposal.get("risk_level", ""),
        "reason": proposal.get("reason", ""),
        "cash_before": change.get("cash_before", ""),
        "cash_after": change.get("cash_after", ""),
        "shares_before": change.get("shares_before", ""),
        "shares_after": change.get("shares_after", ""),
    }


def record_history(row: dict) -> None:
    """Append one row to the trade history (creates the file with a header if needed)."""
    new_file = not HISTORY_FILE.exists() or HISTORY_FILE.stat().st_size == 0
    with HISTORY_FILE.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def _record(row: dict) -> dict:
    """Record a history row; a failure is reported in the result, not raised."""
    result = dict(row)
    try:
        record_history(row)
        result["history_recorded"] = True
    except OSError as e:
        result["history_recorded"] = False
        result["history_error"] = str(e)
    return result


def execute_trade(proposal: dict, as_of=None) -> dict:
    """Revalidate, execute the simulated transaction and record it.

    Returns the history row of the executed trade (with cash/shares before and after).
    Raises ProposalRejected (with `errors`) if revalidation fails or the wallet can't be
    updated. In that case the wallet and the history are untouched.
    """
    errors = revalidate_proposal(proposal, as_of)
    if errors:
        raise ProposalRejected(errors)

    quantity, price = proposal["quantity"], proposal["price_per_share"]
    total = round(quantity * price, 2)
    try:
        change = apply_trade_to_wallet(proposal["ticker"], proposal["decision"], quantity, total)
    except (FileNotFoundError, ValueError) as e:
        raise ProposalRejected([f"The wallet could not be updated: {e}"])

    row = _history_row("EXECUTED", {**proposal, "estimated_total": total}, as_of, change)
    return _record(row)


def reject_trade(proposal: dict, as_of=None) -> dict:
    """Record that the user rejected the proposal. The wallet is not touched."""
    proposal = proposal if isinstance(proposal, dict) else {}
    return _record(_history_row("REJECTED", proposal, as_of))


def load_trade_history() -> pd.DataFrame:
    """The recorded trades, oldest first (an empty table if there are none yet)."""
    if not HISTORY_FILE.exists() or HISTORY_FILE.stat().st_size == 0:
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    return pd.read_csv(HISTORY_FILE, dtype={"news_id": str, "ticker": str})