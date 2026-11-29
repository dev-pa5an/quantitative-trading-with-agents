"""Validation of trading proposals.

A proposal only reaches the dashboard if `validate_proposal` finds no errors. The checks
are plain code, so the LLM that wrote the proposal can't talk its way past them:

  - the decision is one of BUY, SELL, HOLD, NO_ACTION
  - the ticker is supported by the simulated market database (has a market data file)
  - a BUY or SELL has a quantity greater than zero (HOLD / NO_ACTION have none)
  - a SELL doesn't exceed the shares owned (no short selling)
  - a BUY is covered by the available cash
  - the trade respects the risk limits (position size, trade size, cash reserve)
  - the price and the estimated total are consistent
"""

from tools.market_tools import has_market_data
from tools.portfolio_tools import evaluate_trade

DECISIONS = ("BUY", "SELL", "HOLD", "NO_ACTION")
TRADE_DECISIONS = ("BUY", "SELL")


class ProposalRejected(ValueError):
    """The proposal failed validation. `errors` lists every reason."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__(" ".join(self.errors))


def validate_proposal(proposal: dict, as_of=None) -> list:
    """Return a list of validation errors (empty when the proposal is valid)."""
    decision = proposal.get("decision")
    ticker = proposal.get("ticker")
    quantity = proposal.get("quantity")
    price = proposal.get("price_per_share")
    total = proposal.get("estimated_total")

    if decision not in DECISIONS:
        return [f"The decision {decision!r} is not one of {', '.join(DECISIONS)}."]
    if not ticker or not has_market_data(ticker):
        return [f"The ticker {ticker!r} is not supported by the simulated market database."]

    errors = []
    if decision in TRADE_DECISIONS:
        valid_qty = isinstance(quantity, int) and not isinstance(quantity, bool) and quantity > 0
        if not valid_qty:
            errors.append("The quantity must be greater than zero.")
        else:
            try:
                check = evaluate_trade(ticker, decision, quantity, as_of)
            except (FileNotFoundError, ValueError) as e:
                errors.append(f"The trade could not be checked against the portfolio: {e}")
            else:
                errors.extend(check["violations"])  # shares owned, cash, risk limits

        if not isinstance(price, (int, float)) or price <= 0:
            errors.append("The price per share must be greater than zero.")
        elif valid_qty and (not isinstance(total, (int, float)) or abs(total - quantity * price) > 0.01):
            errors.append("The estimated total does not match quantity times price.")
    elif quantity != 0:
        errors.append(f"A {decision} proposal must have a quantity of 0.")

    return errors