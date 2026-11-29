"""What happens when the user presses "Proceed with Trade" or "Cancel Trade".

These functions work on the Streamlit session state (any dict-like object, so they can be
tested without Streamlit) and are used as button callbacks. State used:

  decisions[key]       {"status": "executed" | "rejected", "result": history row}
                       where key = "<news index>:<ticker>"
  decision_errors[key] reasons the last Proceed attempt failed (the user can retry or cancel)
  news_status[i]       "processed" (a trade was executed) or "rejected" (everything cancelled),
                       set once every proposal that needs approval has been decided
"""

from tools.trade_execution import execute_trade, reject_trade
from tools.trading_tools import ProposalRejected

_ANALYSIS_KEYS = ("analyses", "market_analyses", "portfolio_analyses", "trading_proposals")


def decision_key(news_index: int, ticker: str) -> str:
    return f"{news_index}:{ticker}"


def init_review_state(state) -> None:
    for name in ("decisions", "decision_errors", "news_status"):
        if name not in state:
            state[name] = {}


def approve_proposal(state, news_index: int, run: dict, news_item: dict) -> None:
    """Proceed with Trade: revalidate and execute, then update the news item's status."""
    key = decision_key(news_index, run["ticker"])
    if key in state["decisions"] or news_index in state["news_status"]:
        return  # already decided (for example a double click)

    try:
        result = execute_trade(run.get("result"), as_of=news_item.get("timestamp"))
    except ProposalRejected as e:
        state["decision_errors"][key] = e.errors  # nothing changed; the user can retry or cancel
        return
    except Exception as e:  # unexpected: nothing is assumed executed
        state["decision_errors"][key] = [f"The trade could not be executed: {e}"]
        return

    state["decision_errors"].pop(key, None)
    state["decisions"][key] = {"status": "executed", "result": result}
    _close_if_done(state, news_index)


def cancel_proposal(state, news_index: int, run: dict, news_item: dict) -> None:
    """Cancel Trade: reject the proposal (no wallet change), record it, update the status."""
    key = decision_key(news_index, run["ticker"])
    if key in state["decisions"] or news_index in state["news_status"]:
        return

    result = reject_trade(run.get("result"), as_of=news_item.get("timestamp"))
    state["decision_errors"].pop(key, None)
    state["decisions"][key] = {"status": "rejected", "result": result}
    _close_if_done(state, news_index)


def _close_if_done(state, news_index: int) -> None:
    """Once every proposal that needs approval is decided, mark the news item as closed."""
    runs = state["trading_proposals"].get(news_index, [])
    keys = [
        decision_key(news_index, r["ticker"])
        for r in runs
        if "result" in r and r["result"].get("requires_human_approval")
    ]
    if not keys or any(k not in state["decisions"] for k in keys):
        return

    executed = any(state["decisions"][k]["status"] == "executed" for k in keys)
    state["news_status"][news_index] = "processed" if executed else "rejected"

    if not executed:
        # Everything was cancelled: reset the analysis and approval state for this item.
        # The recorded decisions stay, so the item can still say what was rejected.
        for name in _ANALYSIS_KEYS:
            state[name].pop(news_index, None)
        for k in keys:
            state["decision_errors"].pop(k, None)