"""Trading Decision Agent (Google ADK).

The final decision layer: combines the news, sentiment, market and portfolio/risk
analyses into one structured trading proposal for the human user.

Final output (stored in session state under "trading_proposal"):
{
  "news_id": "news_001",
  "ticker": "NVDA",
  "decision": "SELL",
  "quantity": 5,
  "price_per_share": 180.50,
  "estimated_total": 902.50,
  "confidence": 0.78,
  "reason": "...",
  "risk_level": "medium",
  "requires_human_approval": true
}

The proposal must pass validation (tools/trading_tools.py) before it reaches the dashboard.
"""

import math

from google.adk.agents import LlmAgent

from agents.sentiment_agent import parse_json_object
from config import model
from tools.market_tools import compute_snapshot, get_market_snapshot
from tools.portfolio_tools import check_trade, evaluate_trade, get_portfolio_summary
from tools.trading_tools import TRADE_DECISIONS, ProposalRejected, validate_proposal

OUTPUT_KEY = "trading_proposal"
RISK_LEVELS = {"low", "medium", "high"}

TRADING_INSTRUCTION = """You are the trading decision maker. You are the last automated step \
before a recommendation goes to a human who will approve or reject it. You receive one news \
item and the results of earlier analyses: the sentiment analysis (including the companies and \
tickers found), the market analysis for one stock, and the portfolio and risk analysis. \
Combine them into one trading proposal for that stock.

Use your tools; never guess numbers.
1. Call get_market_snapshot with the ticker for the current price per share.
2. Call get_portfolio_summary for the holdings, shares owned, cash balance and allocation.
3. Decide, then call check_trade with the ticker, action and quantity to test a BUY or SELL. \
If it is not allowed, lower the quantity to at most max_allowed_quantity, or do not trade.

Decisions:
- BUY: buy shares of the stock.
- SELL: sell shares the user owns.
- HOLD: the news matters, but the best move is to keep the position unchanged (for example \
the signal is uncertain, the risk analysis advises against trading, or the limits block a trade).
- NO_ACTION: the news is not a meaningful trading opportunity for this stock.

How to decide:
- Is there a meaningful opportunity? Weigh the sentiment (score and impact), the market \
analysis (news_impact, time_horizon, confidence, recent move, whether it is already priced \
in) and the portfolio analysis (exposure, risk). Weak, unconfirmed or already priced-in news \
is usually HOLD or NO_ACTION.
- Respect the portfolio and risk analysis. It is a risk gate: do not trade in the opposite \
direction of its action, and do not trade more shares than its recommended_quantity. If it \
says HOLD, do not propose a trade.
- You cannot sell more shares than are owned, buy without enough cash, or break the risk \
limits. The proposal is checked in code after you answer, and anything that breaks the \
rules is cut down or rejected.
- For BUY or SELL, quantity is a whole number greater than zero. For HOLD and NO_ACTION it is 0.

Output fields:
- news_id: the id of the news item.
- ticker: the ticker you were given.
- decision: BUY, SELL, HOLD or NO_ACTION.
- quantity: whole number of shares.
- price_per_share: the current price from get_market_snapshot.
- estimated_total: quantity times price_per_share.
- confidence: a number from 0.0 to 1.0 for how sure you are of this decision. Lower it for \
rumours, conflicting signals or a thin data history.
- reason: two or three sentences tying together the news, the market data, the portfolio \
exposure and the limits.
- risk_level: low, medium or high, the risk of acting on this proposal.
- requires_human_approval: true for BUY and SELL, false for HOLD and NO_ACTION.

When you are finished, reply with ONLY one JSON object and no other text, in exactly this shape:
{
  "news_id": "string",
  "ticker": "string",
  "decision": "BUY | SELL | HOLD | NO_ACTION",
  "quantity": 0,
  "price_per_share": 0.0,
  "estimated_total": 0.0,
  "confidence": 0.0,
  "reason": "string",
  "risk_level": "low | medium | high",
  "requires_human_approval": true
}"""


def trading_instruction(context) -> str:
    """Instruction provider (skips ADK's {state} placeholder substitution, see sentiment_agent)."""
    return TRADING_INSTRUCTION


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


def normalize_trading_proposal(
    raw: dict, ticker: str = None, news_id: str = None, as_of=None
) -> dict:
    """Clean the model output, enforce the rules in code and validate the result.

    - news_id and ticker come from the run (not the model); the price comes from the
      market data file, and the estimated total is calculated.
    - A BUY/SELL that breaks the cash, shares-owned or risk-limit rules has its quantity
      reduced to the largest allowed amount (HOLD if that is zero), and the reason says so.
    - requires_human_approval is true exactly for BUY and SELL.

    Raises ProposalRejected if the final proposal still fails validation.
    """
    symbol = str(ticker or raw.get("ticker") or "").strip().upper()
    decision = str(raw.get("decision", "")).strip().upper().replace(" ", "_")
    quantity = 0 if decision in ("HOLD", "NO_ACTION") else _whole(raw.get("quantity"))
    reason = str(raw.get("reason", "")).strip()

    confidence = _number(raw.get("confidence"))
    confidence = 0.5 if confidence is None else max(0.0, min(1.0, round(confidence, 2)))
    risk = str(raw.get("risk_level", "")).strip().lower()
    if risk not in RISK_LEVELS:
        risk = "medium"

    try:
        price = compute_snapshot(symbol, as_of)["current_price"]
    except (FileNotFoundError, ValueError):
        price = _number(raw.get("price_per_share"))
    price = 0.0 if price is None else price

    if decision in TRADE_DECISIONS and quantity > 0 and symbol:
        try:
            check = evaluate_trade(symbol, decision, quantity, as_of)
        except (FileNotFoundError, ValueError):
            pass  # validation below reports why the trade can't be checked
        else:
            if not check["allowed"]:
                capped = min(quantity, check["max_allowed_quantity"])
                reason += (
                    f" [Validation: quantity reduced from {quantity} to {capped}. "
                    + " ".join(check["violations"]) + "]"
                )
                quantity = capped
                if quantity == 0:
                    decision = "HOLD"

    proposal = {
        "news_id": str(news_id if news_id is not None else raw.get("news_id", "")),
        "ticker": symbol,
        "decision": decision,
        "quantity": quantity,
        "price_per_share": round(price, 2),
        "estimated_total": round(quantity * price, 2),
        "confidence": confidence,
        "reason": reason.strip(),
        "risk_level": risk,
        "requires_human_approval": decision in TRADE_DECISIONS,
    }

    errors = validate_proposal(proposal, as_of)
    if errors:
        raise ProposalRejected(errors)
    return proposal


def normalize_trading_output(callback_context):
    """after_agent_callback: replace the raw JSON text in state with the validated proposal.

    If the proposal is rejected or isn't valid JSON, the raw text is left in state and the
    runner re-runs the same validation to report the reason.
    """
    state = callback_context.state
    raw = state.get(OUTPUT_KEY)
    if isinstance(raw, str):
        try:
            state[OUTPUT_KEY] = normalize_trading_proposal(
                parse_json_object(raw), state.get("ticker"), state.get("news_id"), state.get("as_of")
            )
        except ValueError:  # includes ProposalRejected and json.JSONDecodeError
            pass
    return None  # keep the agent's own reply


trading_agent = LlmAgent(
    name="tradingAgent",
    model=model,
    description="Combines the news, sentiment, market and portfolio analyses into one "
    "validated trading proposal for the human user.",
    instruction=trading_instruction,
    tools=[get_market_snapshot, get_portfolio_summary, check_trade],
    include_contents="none",
    after_agent_callback=normalize_trading_output,
    output_key=OUTPUT_KEY,
)