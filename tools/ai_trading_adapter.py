"""Adapter between Quantara (Google ADK) and external TradingAgents (LangGraph).

Runs TradingAgents in its isolated virtualenv (../TradingAgents/.venv) via
tools/ai_trading_worker.py and caches structured outputs in data/ai_trading_cache/
so Streamlit reruns and evaluation scripts remain fast, reproducible, and resilient.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

from google.adk.tools.tool_context import ToolContext

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO_DIR = PROJECT_ROOT.parent / "TradingAgents"
CACHE_DIR = PROJECT_ROOT / "data" / "ai_trading_cache"
WORKER_SCRIPT = Path(__file__).resolve().parent / "ai_trading_worker.py"

DEFAULT_ANALYSTS = ("market", "fundamentals")
_EXCERPT_LIMIT = 900


def get_tradingagents_paths() -> tuple[Path, Path]:
    """Return (repo_dir, python_executable) for the external TradingAgents clone."""
    repo_dir = Path(os.environ.get("TRADINGAGENTS_REPO_DIR") or DEFAULT_REPO_DIR).resolve()
    python_env = os.environ.get("TRADINGAGENTS_PYTHON")
    python_bin = Path(python_env).resolve() if python_env else (repo_dir / ".venv" / "bin" / "python")
    return repo_dir, python_bin


def is_ai_trading_configured() -> bool:
    """True when the external TradingAgents repo and Python venv exist."""
    repo_dir, python_bin = get_tradingagents_paths()
    return repo_dir.is_dir() and python_bin.is_file()


def normalize_trade_date(as_of=None) -> str:
    """Convert an ISO timestamp or date string to YYYY-MM-DD capped at today."""
    today = date.today()
    if not as_of:
        return today.isoformat()
    text = str(as_of).strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        try:
            parsed = date.fromisoformat(text[:10])
        except ValueError:
            return today.isoformat()
    return min(parsed, today).isoformat()


def _safe_ticker(ticker: str) -> str:
    symbol = (ticker or "").strip().upper()
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,15}", symbol):
        raise ValueError(f"Invalid ticker symbol: {ticker!r}")
    return symbol


def _cache_path(ticker: str, trade_date: str, analysts: tuple[str, ...]) -> Path:
    tag = "-".join(analysts)
    return CACHE_DIR / f"{ticker}_{trade_date}_{tag}.json"


def _excerpt(text: str, limit: int = _EXCERPT_LIMIT) -> str:
    clean = (text or "").strip()
    if len(clean) <= limit:
        return clean
    return clean[:limit].rstrip() + "..."


def summarize_ai_trading_for_llm(result: dict) -> dict:
    """Compact summary of an AI Trading run suitable for an ADK agent tool response."""
    if not result.get("available"):
        return {
            "available": False,
            "ticker": result.get("ticker"),
            "trade_date": result.get("trade_date"),
            "reason": result.get("error", "AI Trading analysis unavailable."),
        }

    return {
        "available": True,
        "ticker": result.get("ticker"),
        "trade_date": result.get("trade_date"),
        "source": "cache" if result.get("from_cache") else "live",
        "signal": result.get("signal"),
        "analysts": result.get("analysts"),
        "market_technical_summary": _excerpt(result.get("market_report", ""), 1100),
        "fundamentals_summary": _excerpt(result.get("fundamentals_report", ""), 1100),
        "bull_bear_synthesis": _excerpt(result.get("investment_plan", ""), 900),
        "trader_plan": _excerpt(result.get("trader_investment_plan", ""), 700),
        "final_trade_decision": _excerpt(result.get("final_trade_decision", ""), 900),
    }


def run_ai_trading_analysis(
    ticker: str,
    as_of=None,
    analysts: Iterable[str] = DEFAULT_ANALYSTS,
    use_cache: bool = True,
    force_refresh: bool = False,
    timeout: int = 180,
) -> dict:
    """Run (or read cached) TradingAgentsGraph analysis for one ticker and date."""
    symbol = _safe_ticker(ticker)
    trade_date = normalize_trade_date(as_of)
    analyst_tuple = tuple(dict.fromkeys(a.strip().lower() for a in analysts if a.strip()))
    if not analyst_tuple:
        analyst_tuple = DEFAULT_ANALYSTS

    cache_file = _cache_path(symbol, trade_date, analyst_tuple)
    if use_cache and not force_refresh and cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("available"):
                cached["from_cache"] = True
                return cached
        except (OSError, json.JSONDecodeError):
            pass

    repo_dir, python_bin = get_tradingagents_paths()
    if not repo_dir.is_dir() or not python_bin.is_file():
        return {
            "available": False,
            "ticker": symbol,
            "trade_date": trade_date,
            "error": f"TradingAgents not found at {repo_dir} (expected python at {python_bin}).",
        }

    cmd = [
        str(python_bin),
        str(WORKER_SCRIPT),
        "--ticker",
        symbol,
        "--date",
        trade_date,
        "--analysts",
        ",".join(analyst_tuple),
        "--repo-dir",
        str(repo_dir),
    ]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "available": False,
            "ticker": symbol,
            "trade_date": trade_date,
            "error": f"TradingAgents timed out after {timeout}s.",
        }
    except OSError as exc:
        return {
            "available": False,
            "ticker": symbol,
            "trade_date": trade_date,
            "error": f"Failed to launch TradingAgents worker: {exc}",
        }

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        return {
            "available": False,
            "ticker": symbol,
            "trade_date": trade_date,
            "error": f"TradingAgents worker exited with code {proc.returncode}: {err[-500:]}",
        }

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {
            "available": False,
            "ticker": symbol,
            "trade_date": trade_date,
            "error": f"Invalid JSON from TradingAgents worker: {exc}",
        }

    payload["from_cache"] = False
    if payload.get("available") and use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return payload


def get_ai_trading_insights(ticker: str, tool_context: ToolContext) -> dict:
    """Get structured financial analysis from AI Trading (TradingAgents) as of the news date.

    Returns technical/market analysis, SEC EDGAR / financial fundamentals, Bull vs. Bear
    research synthesis, and TradingAgents' rating (Buy / Overweight / Hold / Underweight / Sell).
    Falls back cleanly with {"available": False, ...} if disabled or if the ticker has no
    public market/fundamental coverage (for example mock tickers).

    Args:
        ticker: Stock symbol, e.g. "NVDA".
    """
    state = tool_context.state if tool_context is not None else {}
    assigned = state.get("ticker")
    req_upper = str(ticker).strip().upper()
    if assigned and req_upper != str(assigned).strip().upper():
        return {"available": False, "error": f"Only {assigned} is available in this analysis."}
    allowed = state.get("allowed_tickers")
    if not assigned and isinstance(allowed, (list, tuple, set)):
        allowed_set = {str(t).strip().upper() for t in allowed}
        if allowed_set and req_upper not in allowed_set:
            return {"available": False, "error": f"Ticker {req_upper} is outside allowed scope."}

    symbol = str(assigned or req_upper).strip().upper()
    if not state.get("use_ai_trading", True):
        return {
            "available": False,
            "ticker": symbol,
            "reason": "AI Trading deep analysis is disabled for this run (CSV-only mode).",
        }

    # Reuse pre-fetched result from session state if the runner/orchestrator already loaded it.
    preloaded = state.get(f"ai_trading_raw_{symbol}") or state.get("ai_trading_raw")
    if isinstance(preloaded, dict) and preloaded.get("ticker") == symbol:
        return summarize_ai_trading_for_llm(preloaded)

    result = run_ai_trading_analysis(
        symbol,
        as_of=state.get("as_of"),
        use_cache=state.get("use_ai_trading_cache", True),
        force_refresh=state.get("force_refresh_ai_trading", False),
    )
    return summarize_ai_trading_for_llm(result)
