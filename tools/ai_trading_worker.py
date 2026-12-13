"""Standalone worker executed with TradingAgents' Python virtualenv.

Invoked by tools/ai_trading_adapter.py via subprocess so Quantara (google-adk)
and TradingAgents (langgraph/langchain) remain isolated in separate virtualenvs.
All progress/warnings are routed to stderr so stdout contains strictly one JSON object.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path


def _extract_debate(debate_state: dict | None) -> dict:
    if not isinstance(debate_state, dict):
        return {"bull_case": "", "bear_case": "", "rounds": 0}
    return {
        "bull_case": str(debate_state.get("bull_history", "")).strip(),
        "bear_case": str(debate_state.get("bear_history", "")).strip(),
        "rounds": int(debate_state.get("count", 0) or 0),
    }


def _extract_risk(risk_state: dict | None) -> dict:
    if not isinstance(risk_state, dict):
        return {"aggressive": "", "conservative": "", "neutral": "", "rounds": 0}
    return {
        "aggressive": str(risk_state.get("current_aggressive_response", "")).strip(),
        "conservative": str(risk_state.get("current_conservative_response", "")).strip(),
        "neutral": str(risk_state.get("current_neutral_response", "")).strip(),
        "rounds": int(risk_state.get("count", 0) or 0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TradingAgentsGraph for one ticker/date.")
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--date", required=True, help="Trade date in YYYY-MM-DD format")
    parser.add_argument(
        "--analysts",
        default="market,fundamentals",
        help="Comma-separated analyst keys (market,fundamentals,social,news)",
    )
    parser.add_argument("--debate-rounds", type=int, default=1)
    parser.add_argument("--risk-rounds", type=int, default=1)
    parser.add_argument("--repo-dir", required=True, help="Path to TradingAgents checkout")
    args = parser.parse_args()

    repo_dir = Path(args.repo_dir).resolve()
    env_file = repo_dir / ".env"

    with contextlib.redirect_stdout(sys.stderr):
        from dotenv import load_dotenv

        if env_file.exists():
            load_dotenv(env_file, override=False)

        os.chdir(repo_dir)
        from tradingagents.default_config import build_default_config
        from tradingagents.graph.trading_graph import TradingAgentsGraph

        cfg = build_default_config()
        cfg["max_debate_rounds"] = max(1, args.debate_rounds)
        cfg["max_risk_discuss_rounds"] = max(1, args.risk_rounds)

        analysts = [a.strip() for a in args.analysts.split(",") if a.strip()]
        t0 = time.time()
        graph = TradingAgentsGraph(selected_analysts=analysts, debug=False, config=cfg)
        final_state, signal = graph.propagate(args.ticker.strip().upper(), args.date.strip())
        elapsed = round(time.time() - t0, 2)

    debate = _extract_debate(final_state.get("investment_debate_state"))
    risk = _extract_risk(final_state.get("risk_debate_state"))

    payload = {
        "available": True,
        "ticker": args.ticker.strip().upper(),
        "trade_date": args.date.strip(),
        "analysts": analysts,
        "elapsed_seconds": elapsed,
        "signal": str(signal or "").strip(),
        "final_rating": str(final_state.get("final_rating", signal or "")).strip(),
        "market_report": str(final_state.get("market_report", "")).strip(),
        "fundamentals_report": str(final_state.get("fundamentals_report", "")).strip(),
        "sentiment_report": str(final_state.get("sentiment_report", "")).strip(),
        "news_report": str(final_state.get("news_report", "")).strip(),
        "investment_plan": str(final_state.get("investment_plan", "")).strip(),
        "trader_investment_plan": str(final_state.get("trader_investment_plan", "")).strip(),
        "final_trade_decision": str(final_state.get("final_trade_decision", "")).strip(),
        "bull_case": debate["bull_case"],
        "bear_case": debate["bear_case"],
        "risk_debate": risk,
        "model_config": {
            "provider": cfg.get("llm_provider"),
            "quick_think_llm": cfg.get("quick_think_llm"),
            "deep_think_llm": cfg.get("deep_think_llm"),
        },
    }
    sys.stdout.write(json.dumps(payload, ensure_ascii=False))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
