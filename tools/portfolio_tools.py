"""Tools for the portfolio & risk agent.

Reads the user's wallet from data/wallet.csv (or data/portfolio.csv) and the risk
limits from data/risk_limits.json, values the holdings with the latest price from
each stock's market data file (as of the news time), and checks proposed trades
against the limits. All checks are plain code, so the LLM can't talk its way past them.

wallet.csv columns (header names are matched case-insensitively, comma or tab separated):
  Asset     ticker symbol, or CASH for the cash balance
  Quantity  number of shares (or the cash amount for the CASH row)
  Type      Stock or Cash
  Price     optional: price to use for a stock that has no market data file
"""

import json
import math
import os
from pathlib import Path

import pandas as pd
from google.adk.tools.tool_context import ToolContext

from tools.market_tools import _context, compute_snapshot

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
WALLET_FILES = (DATA_DIR / "wallet.csv", DATA_DIR / "portfolio.csv")
RISK_LIMITS_FILE = DATA_DIR / "risk_limits.json"

DEFAULT_RISK_LIMITS = {
    "max_position_weight_percent": 30.0,  # one stock may be at most this % of the portfolio
    "max_trade_size_percent": 10.0,       # one trade may move at most this % of the portfolio
    "min_cash_reserve_percent": 5.0,      # cash that must stay after a buy, % of the portfolio
}

_ASSET_COLUMNS = ("asset", "ticker", "symbol")
_QTY_COLUMNS = ("quantity", "qty", "shares", "amount")
_TYPE_COLUMNS = ("type", "asset_type", "asset type")
_PRICE_COLUMNS = ("price", "last_price", "last price")


def find_wallet_file():
    for path in WALLET_FILES:
        if path.exists():
            return path
    return None


def has_wallet() -> bool:
    return find_wallet_file() is not None


def _col(columns, candidates):
    lowered = {str(c).strip().lower(): c for c in columns}
    for name in candidates:
        if name in lowered:
            return lowered[name]
    return None


def load_wallet() -> dict:
    """Read the wallet. Returns {"holdings": {ticker: qty}, "cash": float, "prices": {ticker: price}}.

    Raises FileNotFoundError if there is no wallet file, ValueError if it can't be read.
    """
    path = find_wallet_file()
    if path is None:
        raise FileNotFoundError("No wallet file found (expected data/wallet.csv)")

    raw = pd.read_csv(path, sep=None, engine="python")  # sniffs comma / tab separators
    a_col = _col(raw.columns, _ASSET_COLUMNS)
    q_col = _col(raw.columns, _QTY_COLUMNS)
    t_col = _col(raw.columns, _TYPE_COLUMNS)
    p_col = _col(raw.columns, _PRICE_COLUMNS)
    if not a_col or not q_col:
        raise ValueError(
            f"{path.name} needs an Asset and a Quantity column; found: {list(raw.columns)}"
        )

    holdings, prices, cash = {}, {}, 0.0
    for _, row in raw.iterrows():
        asset = str(row[a_col]).strip().upper()
        qty = pd.to_numeric(row[q_col], errors="coerce")
        if not asset or asset == "NAN" or pd.isna(qty):
            continue
        if qty < 0:
            raise ValueError(f"{path.name}: negative quantity for {asset}")
        kind = str(row[t_col]).strip().lower() if t_col else ""
        if kind == "cash" or asset == "CASH":
            cash += float(qty)
            continue
        holdings[asset] = holdings.get(asset, 0.0) + float(qty)
        if p_col:
            price = pd.to_numeric(row[p_col], errors="coerce")
            if not pd.isna(price) and price > 0:
                prices[asset] = float(price)
    return {"holdings": holdings, "cash": cash, "prices": prices}


def load_risk_limits() -> dict:
    """Risk limits from data/risk_limits.json, filled in with defaults for missing keys."""
    limits = dict(DEFAULT_RISK_LIMITS)
    if RISK_LIMITS_FILE.exists():
        try:
            custom = json.loads(RISK_LIMITS_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"{RISK_LIMITS_FILE.name} is not valid JSON: {e}")
        for key in DEFAULT_RISK_LIMITS:
            if key in custom:
                try:
                    limits[key] = float(custom[key])
                except (TypeError, ValueError):
                    raise ValueError(f"{RISK_LIMITS_FILE.name}: {key} must be a number")
    return limits


def _r(value, digits=2):
    return None if value is None else round(float(value), digits)


def _price(ticker: str, as_of, wallet_prices: dict):
    """Latest price as of the news time: market data file first, then the wallet's Price column."""
    try:
        return compute_snapshot(ticker, as_of)["current_price"], "market_data"
    except (FileNotFoundError, ValueError):
        pass
    if ticker in wallet_prices:
        return wallet_prices[ticker], "wallet_price_column"
    return None, None


def compute_portfolio(as_of=None) -> dict:
    """Holdings valued at the latest price, allocation, concentration and limit breaches."""
    wallet, limits = load_wallet(), load_risk_limits()
    cash = wallet["cash"]

    holdings, unpriced = [], []
    for ticker, qty in sorted(wallet["holdings"].items()):
        price, source = _price(ticker, as_of, wallet["prices"])
        if price is None:
            unpriced.append(ticker)
            holdings.append({"ticker": ticker, "quantity": qty, "price": None, "value": None,
                             "weight_percent": None, "price_source": None})
        else:
            holdings.append({"ticker": ticker, "quantity": qty, "price": _r(price),
                             "value": price * qty, "weight_percent": None, "price_source": source})

    invested = sum(h["value"] for h in holdings if h["value"] is not None)
    total = cash + invested
    for h in holdings:
        if h["value"] is not None:
            h["weight_percent"] = _r(h["value"] / total * 100, 1) if total else None
            h["value"] = _r(h["value"])

    weights = sorted(
        ((h["weight_percent"], h["ticker"]) for h in holdings if h["weight_percent"] is not None),
        reverse=True,
    )
    max_w = limits["max_position_weight_percent"]
    return {
        "holdings": holdings,
        "cash": _r(cash),
        "cash_weight_percent": _r(cash / total * 100, 1) if total else None,
        "invested_value": _r(invested),
        "total_value": _r(total),
        "valuation_complete": not unpriced,
        "unpriced_holdings": unpriced,
        "largest_position": ({"ticker": weights[0][1], "weight_percent": weights[0][0]}
                             if weights else None),
        "top3_weight_percent": _r(sum(w for w, _ in weights[:3]), 1) if weights else None,
        "positions_over_limit": [t for w, t in weights if w > max_w],
        "risk_limits": limits,
    }


def evaluate_trade(ticker: str, action: str, quantity, as_of=None) -> dict:
    """Check a BUY/SELL of whole shares against the wallet and risk limits.

    Returns the checks plus "max_allowed_quantity": the largest quantity that passes every
    limit (0 if none). Raises FileNotFoundError / ValueError when the wallet, limits or the
    price can't be read.
    """
    ticker = str(ticker).strip().upper()
    action = str(action).strip().upper()
    if action not in ("BUY", "SELL"):
        raise ValueError(f"action must be BUY or SELL, not {action!r}")
    try:
        quantity = int(quantity)
    except (TypeError, ValueError):
        raise ValueError(f"quantity must be a whole number, not {quantity!r}")
    if quantity < 0:
        raise ValueError("quantity can't be negative")

    wallet, limits = load_wallet(), load_risk_limits()
    price, source = _price(ticker, as_of, wallet["prices"])
    if price is None:
        raise ValueError(f"No price available for {ticker}")

    portfolio = compute_portfolio(as_of)
    total = portfolio["total_value"]
    if not total:
        raise ValueError("The portfolio has no value")
    cash = wallet["cash"]
    owned = wallet["holdings"].get(ticker, 0.0)
    position_value = owned * price
    trade_value = quantity * price

    max_weight = limits["max_position_weight_percent"]
    max_trade = limits["max_trade_size_percent"]
    reserve = limits["min_cash_reserve_percent"] / 100 * total
    eps = 1e-9

    by_trade_size = max_trade / 100 * total / price
    if action == "BUY":
        by_cash = (cash - reserve) / price
        by_position = (max_weight / 100 * total - position_value) / price
        max_qty = max(0, math.floor(min(by_cash, by_position, by_trade_size) + eps))
        cash_after = cash - trade_value
        position_after = position_value + trade_value
    else:
        max_qty = max(0, min(math.floor(owned + eps), math.floor(by_trade_size + eps)))
        cash_after = cash + trade_value
        position_after = position_value - trade_value

    violations = []
    if action == "BUY":
        if trade_value > cash + eps:
            violations.append(f"Not enough cash: the buy costs {trade_value:,.2f} but only {cash:,.2f} is available.")
        elif cash_after < reserve - eps:
            violations.append(f"Would leave {cash_after:,.2f} in cash, below the {limits['min_cash_reserve_percent']:g}% reserve ({reserve:,.2f}).")
        if position_after / total * 100 > max_weight + eps:
            violations.append(f"{ticker} would be {position_after / total * 100:.1f}% of the portfolio, above the {max_weight:g}% limit.")
    elif quantity > owned + eps:
        violations.append(f"Only {owned:g} shares of {ticker} are owned; short selling is not allowed.")
    if trade_value > max_trade / 100 * total + eps:
        violations.append(f"The trade is {trade_value / total * 100:.1f}% of the portfolio, above the {max_trade:g}% per-trade limit.")

    return {
        "ticker": ticker,
        "action": action,
        "quantity": quantity,
        "price": _r(price),
        "price_source": source,
        "trade_value": _r(trade_value),
        "allowed": not violations,
        "violations": violations,
        "max_allowed_quantity": int(max_qty),
        "shares_owned": owned,
        "cash_before": _r(cash),
        "cash_after": _r(cash_after),
        "position_weight_before_percent": _r(position_value / total * 100, 1),
        "position_weight_after_percent": _r(position_after / total * 100, 1),
        "valuation_complete": portfolio["valuation_complete"],
    }


def _fmt_number(value: float) -> str:
    """2500.0 -> "2500", 2500.5 -> "2500.5" (how quantities are written to the wallet CSV)."""
    text = format(round(float(value), 4), "f").rstrip("0").rstrip(".")
    return text or "0"


def apply_trade_to_wallet(ticker: str, action: str, quantity: float, value: float) -> dict:
    """Apply an executed BUY/SELL to the wallet CSV and return the before/after figures.

    BUY adds `quantity` shares and takes `value` out of cash; SELL does the opposite. The file
    keeps its own layout (column order, separator, other columns). A holding sold down to zero
    has its row removed, and a new holding gets a new row. The file is replaced atomically, so
    a failure can't leave a half-written wallet.

    Raises FileNotFoundError / ValueError (nothing is written) if there is no wallet, it can't
    be read, or the trade would make cash or shares negative.
    """
    ticker = str(ticker).strip().upper()
    action = str(action).strip().upper()
    if action not in ("BUY", "SELL"):
        raise ValueError(f"action must be BUY or SELL, not {action!r}")
    if not quantity or quantity <= 0 or value < 0:
        raise ValueError("The quantity must be greater than zero and the value can't be negative.")

    path = find_wallet_file()
    if path is None:
        raise FileNotFoundError("No wallet file found (expected data/wallet.csv)")
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    header = lines[0] if lines else ""
    sep = "\t" if header.count("\t") > header.count(",") else ","
    raw = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False, encoding="utf-8-sig")

    a_col = _col(raw.columns, _ASSET_COLUMNS)
    q_col = _col(raw.columns, _QTY_COLUMNS)
    t_col = _col(raw.columns, _TYPE_COLUMNS)
    if not a_col or not q_col:
        raise ValueError(f"{path.name} needs an Asset and a Quantity column")

    assets = raw[a_col].str.strip().str.upper()
    kinds = raw[t_col].str.strip().str.lower() if t_col else pd.Series("", index=raw.index)
    is_cash = (kinds == "cash") | (assets == "CASH")
    cash_idx = list(raw.index[is_cash])
    stock_idx = list(raw.index[(assets == ticker) & ~is_cash])

    def total(idx):
        if not idx:
            return 0.0
        return float(pd.to_numeric(raw.loc[idx, q_col], errors="coerce").fillna(0).sum())

    cash_before, shares_before = total(cash_idx), total(stock_idx)
    if action == "BUY":
        cash_after, shares_after = cash_before - value, shares_before + quantity
    else:
        cash_after, shares_after = cash_before + value, shares_before - quantity
    cash_after = round(cash_after, 2)
    if cash_after < 0:
        raise ValueError(f"Not enough cash: {cash_before:,.2f} available, {value:,.2f} needed.")
    if shares_after < -1e-9:
        raise ValueError(f"Not enough shares: {shares_before:g} owned, {quantity:g} to sell.")
    shares_after = max(0.0, round(shares_after, 6))

    drop = []
    if cash_idx:  # keep one cash row (merge duplicates)
        raw.at[cash_idx[0], q_col] = _fmt_number(cash_after)
        drop += cash_idx[1:]
    if shares_after == 0:  # fully sold: remove the holding
        drop += stock_idx
    elif stock_idx:
        raw.at[stock_idx[0], q_col] = _fmt_number(shares_after)
        drop += stock_idx[1:]
    raw = raw.drop(index=drop).reset_index(drop=True)

    new_rows = []
    if not cash_idx:
        new_rows.append({a_col: "CASH", q_col: _fmt_number(cash_after), t_col: "Cash"})
    if shares_after > 0 and not stock_idx:
        new_rows.append({a_col: ticker, q_col: _fmt_number(shares_after), t_col: "Stock"})
    for new in new_rows:
        row = {c: "" for c in raw.columns}
        row.update({k: v for k, v in new.items() if k})  # t_col is None when there is no Type column
        raw.loc[len(raw)] = [row[c] for c in raw.columns]

    tmp = path.with_name(path.name + ".tmp")
    raw.to_csv(tmp, sep=sep, index=False)
    os.replace(tmp, path)  # atomic: the wallet is either the old file or the new one

    return {
        "shares_before": _r(shares_before, 6),
        "shares_after": _r(shares_after, 6),
        "cash_before": _r(cash_before),
        "cash_after": _r(cash_after),
    }


def portfolio_table(portfolio: dict) -> pd.DataFrame:
    """Rows for displaying the wallet: one per holding plus a CASH row.

    Columns: Asset, Quantity, Price, Value, Weight (%). Price/Value/Weight are empty for
    holdings that could not be priced.
    """

    def qty(value):
        return int(value) if float(value).is_integer() else value

    rows = [
        {
            "Asset": h["ticker"],
            "Quantity": qty(h["quantity"]),
            "Price": h["price"],
            "Value": h["value"],
            "Weight (%)": h["weight_percent"],
        }
        for h in portfolio["holdings"]
    ]
    rows.append(
        {
            "Asset": "CASH",
            "Quantity": qty(portfolio["cash"]),
            "Price": None,
            "Value": portfolio["cash"],
            "Weight (%)": portfolio["cash_weight_percent"],
        }
    )
    return pd.DataFrame(rows, columns=["Asset", "Quantity", "Price", "Value", "Weight (%)"])


# -------------------------------------------------------------- ADK tool wrappers
def get_portfolio_summary(tool_context: ToolContext) -> dict:
    """Get the user's current portfolio: holdings, cash, allocation and concentration.

    Call this first. It reads the wallet and values each stock at its latest price as of the
    news time. For every holding it gives quantity, price, value and its weight as a percent of
    the whole portfolio (cash included). It also gives the cash balance, the total value, the
    largest position, positions already above the position limit, and any holdings that could
    not be priced (then the weights are incomplete).

    Returns:
        A dict describing the portfolio, or {"error": "..."} if the wallet can't be read.
    """
    try:
        state = tool_context.state if tool_context is not None else {}
        return compute_portfolio(state.get("as_of"))
    except (FileNotFoundError, ValueError) as e:
        return {"error": str(e)}


def get_risk_limits(tool_context: ToolContext) -> dict:
    """Get the configured risk limits that every trade must respect.

    Returns:
        A dict with max_position_weight_percent (largest share of the portfolio one stock may
        have), max_trade_size_percent (largest share of the portfolio one trade may move) and
        min_cash_reserve_percent (cash that must remain after a buy), or {"error": "..."}.
    """
    try:
        return load_risk_limits()
    except ValueError as e:
        return {"error": str(e)}


def check_trade(ticker: str, action: str, quantity: int, tool_context: ToolContext) -> dict:
    """Check a proposed trade against the wallet and the risk limits.

    Use it to test a trade before recommending it. It checks that there is enough cash (buys),
    that enough shares are owned (sells, no short selling), the position size after the trade,
    the cash reserve, and the trade size. It tells you whether the trade is allowed, which limits
    it breaks, and the largest quantity that would be allowed.

    Args:
        ticker: Stock symbol, e.g. "NVDA".
        action: "BUY" or "SELL".
        quantity: Number of whole shares.

    Returns:
        {"allowed", "violations", "max_allowed_quantity", "trade_value", "cash_after",
        "position_weight_after_percent", ...}, or {"error": "..."}.
    """
    try:
        symbol, as_of = _context(ticker, tool_context)
        return evaluate_trade(symbol, action, quantity, as_of)
    except (FileNotFoundError, ValueError) as e:
        return {"error": str(e)}