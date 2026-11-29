"""Portfolio & Risk Management Agent (Google ADK).

A constraint-checking agent: it decides whether, and how large, a trade makes sense for
the user's actual wallet (data/wallet.csv) and risk limits (data/risk_limits.json). It
does not just agree with the trading idea. Quantities are checked in code and capped
at the limits after the model answers.

Final output (stored in session state under "portfolio_notes"):
{
  "ticker": "NVDA",
  "action": "SELL",
  "recommended_quantity": 5,
  "portfolio_risk": "medium",
  "cash_available": 2500,
  "reasoning": "..."
}
"""

import math

from google.adk.agents import LlmAgent

from agents.sentiment_agent import parse_json_object
from config import model
from tools.portfolio_tools import (
    check_trade,
    evaluate_trade,
    get_portfolio_summary,
    get_risk_limits,
    load_wallet,
)

OUTPUT_KEY = "portfolio_notes"

ACTIONS = {"BUY", "SELL", "HOLD"}
RISK_LEVELS = {"low", "medium", "high"}

PORTFOLIO_INSTRUCTION = """You are a portfolio and risk manager. You are the risk gate between a \
trading idea and the user's money. You receive one news item, its sentiment analysis, a market \
analysis for one stock, and sometimes a proposed trade. Decide what, if anything, the user should \
do with this stock, given their actual wallet and risk limits.

You are a constraint checker, not a cheerleader. Do not simply agree with the trading idea. \
Push back, shrink the trade, or recommend HOLD whenever the wallet or the limits call for it.

Work with your tools; never guess numbers.
1. Call get_portfolio_summary: holdings, shares owned, cash, allocation, concentration.
2. Call get_risk_limits: the maximum position size, maximum trade size and minimum cash reserve.
3. Decide on a trade, then call check_trade with the ticker, action and quantity to test it. If \
it is not allowed, lower the quantity to at most max_allowed_quantity, or choose HOLD.

How to decide:
- If a proposed trade is given, evaluate that one. You may reduce it, reverse it or reject it. \
If none is given, form a first idea from the news_impact, time_horizon and confidence of the \
market analysis: potentially negative or negative news points to reducing, positive news \
to adding, neutral or low-confidence news to HOLD.
- Concentration: if the stock is already a large share of the portfolio (or above the position \
limit), do not add to it, even on good news; trimming is more reasonable on negative news.
- Cash: a BUY needs enough cash above the reserve. A SELL needs enough shares; short selling \
is not allowed.
- Size: scale the quantity to the strength of the signal (impact and confidence), and to how \
large the position already is. A weak or uncertain signal justifies a small trade or HOLD. \
The quantity must never exceed what check_trade allows.
- If some holdings could not be priced (valuation_complete is false), the weights are \
incomplete. Say so and be more cautious.

Output fields:
- ticker: the ticker you were given.
- action: BUY, SELL or HOLD.
- recommended_quantity: whole number of shares; 0 for HOLD.
- portfolio_risk: low, medium or high. This is the risk of the portfolio's exposure to this \
news: high if the position is above the limit, very concentrated or the valuation is \
incomplete, low if the position is small and the portfolio is diversified.
- cash_available: the cash balance from the wallet.
- reasoning: two or three sentences covering the exposure, the cash and the limits that shaped \
the decision.

When you are finished, reply with ONLY one JSON object and no other text, in exactly this shape:
{
  "ticker": "string",
  "action": "BUY | SELL | HOLD",
  "recommended_quantity": 0,
  "portfolio_risk": "low | medium | high",
  "cash_available": 0.0,
  "reasoning": "string"
}"""


def portfolio_instruction(context) -> str:
    """Instruction provider (skips ADK's {state} placeholder substitution, see sentiment_agent)."""
    return PORTFOLIO_INSTRUCTION


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _whole(value) -> int:
    number = _number(value)
    if number is None or math.isnan(number) or number < 0:
        return 0
    return int(math.floor(number))


def normalize_portfolio_analysis(raw: dict, ticker: str = None, as_of=None) -> dict:
    """Validate the model output and enforce the limits in code.

    The ticker and cash balance come from the wallet, not the model. A BUY or SELL is
    re-checked against the limits and its quantity is capped at the largest allowed
    quantity. If the trade can't be verified at all, no trade is recommended.
    """
    symbol = str(ticker or raw.get("ticker") or "").strip().upper()
    action = str(raw.get("action", "")).strip().upper()
    if action not in ACTIONS:
        action = "HOLD"
    quantity = 0 if action == "HOLD" else _whole(raw.get("recommended_quantity"))
    if action != "HOLD" and quantity == 0:
        action = "HOLD"

    risk = str(raw.get("portfolio_risk", "")).strip().lower()
    if risk not in RISK_LEVELS:
        risk = "medium"
    reasoning = str(raw.get("reasoning", "")).strip()

    try:
        cash = load_wallet()["cash"]
    except (FileNotFoundError, ValueError):
        cash = _number(raw.get("cash_available"))

    if action in ("BUY", "SELL"):
        try:
            check = evaluate_trade(symbol, action, quantity, as_of)
        except (FileNotFoundError, ValueError) as e:
            action, quantity = "HOLD", 0
            reasoning += f" [Risk check: the trade could not be verified ({e}), so no trade is recommended.]"
        else:
            if not check["allowed"]:
                capped = min(quantity, check["max_allowed_quantity"])
                reasoning += (
                    f" [Risk check: quantity reduced from {quantity} to {capped}. "
                    + " ".join(check["violations"]) + "]"
                )
                quantity = capped
                if quantity == 0:
                    action = "HOLD"

    return {
        "ticker": symbol,
        "action": action,
        "recommended_quantity": quantity,
        "portfolio_risk": risk,
        "cash_available": None if cash is None else round(cash, 2),
        "reasoning": reasoning.strip(),
    }


def normalize_portfolio_output(callback_context):
    """after_agent_callback: replace the raw JSON text in state with the checked result."""
    state = callback_context.state
    raw = state.get(OUTPUT_KEY)
    if isinstance(raw, str):
        try:
            state[OUTPUT_KEY] = normalize_portfolio_analysis(
                parse_json_object(raw), state.get("ticker"), state.get("as_of")
            )
        except ValueError:  # includes json.JSONDecodeError; leave the raw text for the caller
            pass
    return None  # keep the agent's own reply


portfolio_agent = LlmAgent(
    name="portfolioAgent",
    model=model,
    description="Checks a possible trade against the user's wallet and risk limits and "
    "recommends an action and quantity.",
    instruction=portfolio_instruction,
    tools=[get_portfolio_summary, get_risk_limits, check_trade],
    include_contents="none",
    after_agent_callback=normalize_portfolio_output,
    output_key=OUTPUT_KEY,
)