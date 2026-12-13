"""Controlled scenario & Buy-and-Hold baseline evaluation for Quantara.

Replays timestamped news items from data/news_feed.json chronologically against an
isolated copy of data/portfolio.csv and compares three strategies:
  1. Passive Buy-and-Hold
  2. Quantara Baseline (CSV-only Market Agent)
  3. Quantara + AI Trading (TradingAgents integration)

Usage:
    .venv/bin/python eval/evaluate_quantara.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tools.portfolio_tools as pt  # noqa: E402
from agents.runner import (  # noqa: E402
    compact_market_for_prompt,
    run_quantara_pipeline,
)
from tools.news_tools import load_news_feed  # noqa: E402


def _sorted_actionable_news(limit: int | None = None) -> list[dict]:
    items = load_news_feed()
    items.sort(key=lambda x: str(x.get("timestamp", "")))
    if limit is not None:
        items = items[:limit]
    return items


def _apply_simulated_trade(wallet_path: Path, ticker: str, decision: str, quantity: int, price: float) -> None:
    """Apply an approved BUY/SELL to the temporary evaluation wallet CSV."""
    import pandas as pd

    df = pd.read_csv(wallet_path)
    df["Asset_norm"] = df["Asset"].astype(str).str.strip().str.upper()

    cash_mask = df["Asset_norm"] == "CASH"
    cash = float(df.loc[cash_mask, "Quantity"].iloc[0])
    total_cost = round(quantity * price, 2)

    if decision == "BUY":
        df.loc[cash_mask, "Quantity"] = round(cash - total_cost, 2)
        t_mask = df["Asset_norm"] == ticker
        if t_mask.any():
            df.loc[t_mask, "Quantity"] = float(df.loc[t_mask, "Quantity"].iloc[0]) + quantity
            df.loc[t_mask, "Price"] = price
        else:
            df = pd.concat(
                [
                    df.drop(columns=["Asset_norm"]),
                    pd.DataFrame(
                        [{"Asset": ticker, "Quantity": quantity, "Type": "Stock", "Price": price}]
                    ),
                ],
                ignore_index=True,
            )
            df.to_csv(wallet_path, index=False)
            return
    elif decision == "SELL":
        df.loc[cash_mask, "Quantity"] = round(cash + total_cost, 2)
        t_mask = df["Asset_norm"] == ticker
        if t_mask.any():
            new_qty = max(0.0, float(df.loc[t_mask, "Quantity"].iloc[0]) - quantity)
            df.loc[t_mask, "Quantity"] = new_qty
            df.loc[t_mask, "Price"] = price

    df.drop(columns=["Asset_norm"]).to_csv(wallet_path, index=False)


def _run_strategy(
    name: str,
    news_items: list[dict],
    use_ai_trading: bool,
    start_ts: str,
    end_ts: str,
) -> dict:
    source_wallet = pt.find_wallet_file()
    if source_wallet is None:
        raise FileNotFoundError("No wallet file found in data/")

    with tempfile.TemporaryDirectory() as tmpdir:
        sim_wallet = Path(tmpdir) / "wallet.csv"
        shutil.copy2(source_wallet, sim_wallet)
        orig_wallet_files = pt.WALLET_FILES
        pt.WALLET_FILES = (sim_wallet,)
        try:
            start_port = pt.compute_portfolio(as_of=start_ts)
            records = []
            session_id = f"eval-{name}"
            for item in news_items:
                out = run_quantara_pipeline(
                    item,
                    use_ai_trading=use_ai_trading,
                    use_ai_trading_cache=True,
                    session_id=session_id,
                )
                sent_box = out.get("sentiment") or {}
                sent = sent_box.get("result") or {}
                market_by_t = {r["ticker"]: r for r in out.get("market_runs", [])}
                port_by_t = {r["ticker"]: r for r in out.get("portfolio_runs", [])}

                for tr in out.get("trading_runs", []):
                    ticker = tr["ticker"]
                    m_res = (market_by_t.get(ticker) or {}).get("result") or {}
                    p_res = (port_by_t.get(ticker) or {}).get("result") or {}
                    entry = {
                        "news_id": item.get("id"),
                        "timestamp": item.get("timestamp"),
                        "ticker": ticker,
                        "sentiment": sent.get("sentiment"),
                        "orchestration_trace": out.get("orchestration_trace", []),
                        "market": compact_market_for_prompt(m_res),
                        "portfolio": p_res,
                    }
                    if "blocked" in tr:
                        entry["decision"] = "BLOCKED"
                        entry["blocked_reasons"] = tr["blocked"]
                    elif "error" in tr:
                        entry["decision"] = "ERROR"
                        entry["error"] = tr["error"]
                    else:
                        prop = tr["result"]
                        entry["proposal"] = prop
                        entry["decision"] = prop["decision"]
                        if prop["decision"] in ("BUY", "SELL") and prop["quantity"] > 0:
                            _apply_simulated_trade(
                                sim_wallet,
                                ticker,
                                prop["decision"],
                                prop["quantity"],
                                prop["price_per_share"],
                            )
                            entry["executed"] = True
                    records.append(entry)

            end_port = pt.compute_portfolio(as_of=end_ts)
        finally:
            pt.WALLET_FILES = orig_wallet_files

    start_val = start_port["total_value"]
    end_val = end_port["total_value"]
    ret_pct = round((end_val - start_val) / start_val * 100, 3) if start_val else 0.0
    return {
        "strategy": name,
        "start_value": start_val,
        "end_value": end_val,
        "pnl": round(end_val - start_val, 2),
        "return_percent": ret_pct,
        "end_cash": end_port["cash"],
        "end_holdings": end_port["holdings"],
        "decisions": records,
    }


def _run_buy_and_hold(start_ts: str, end_ts: str) -> dict:
    start_port = pt.compute_portfolio(as_of=start_ts)
    end_port = pt.compute_portfolio(as_of=end_ts)
    start_val = start_port["total_value"]
    end_val = end_port["total_value"]
    ret_pct = round((end_val - start_val) / start_val * 100, 3) if start_val else 0.0
    return {
        "strategy": "buy_and_hold",
        "start_value": start_val,
        "end_value": end_val,
        "pnl": round(end_val - start_val, 2),
        "return_percent": ret_pct,
        "end_cash": end_port["cash"],
        "end_holdings": end_port["holdings"],
        "decisions": [],
    }


def _write_markdown_report(summary: dict, out_path: Path) -> None:
    lines = [
        "# Quantara Evaluation Report: Baseline vs. Quantara + AI Trading",
        "",
        f"- **Evaluation Window:** `{summary['start_timestamp']}` → `{summary['end_timestamp']}`",
        f"- **News Items Evaluated:** {summary['news_count']}",
        "",
        "## Portfolio Performance Comparison",
        "",
        "| Strategy | Start Value ($) | End Value ($) | P&L ($) | Return (%) | Alpha vs. Buy & Hold (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    bh_ret = summary["strategies"]["buy_and_hold"]["return_percent"]
    for key in ("buy_and_hold", "csv_only", "ai_trading"):
        if key not in summary["strategies"]:
            continue
        s = summary["strategies"][key]
        alpha = round(s["return_percent"] - bh_ret, 3)
        lines.append(
            f"| `{key}` | {s['start_value']:,.2f} | {s['end_value']:,.2f} | "
            f"{s['pnl']:+,.2f} | {s['return_percent']:+.3f}% | {alpha:+.3f}% |"
        )

    for key in ("csv_only", "ai_trading"):
        if key not in summary["strategies"]:
            continue
        s = summary["strategies"][key]
        lines.extend(["", f"## Decisions: `{key}`", ""])
        if not s["decisions"]:
            lines.append("_No supported-ticker decisions triggered._")
            continue
        lines.append("| News ID | Timestamp | Ticker | AI Trading Signal | Decision | Qty | Price | Confidence |")
        lines.append("|---|---|---|---|---|---:|---:|---:|")
        for d in s["decisions"]:
            prop = d.get("proposal") or {}
            sig = d["market"].get("ai_trading_signal") or "-"
            lines.append(
                f"| {d['news_id']} | {d['timestamp']} | {d['ticker']} | {sig} | "
                f"{d['decision']} | {prop.get('quantity', 0)} | "
                f"{prop.get('price_per_share', '-')} | {prop.get('confidence', '-')} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Quantara against Buy-and-Hold.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of news items")
    args = parser.parse_args()

    news_items = _sorted_actionable_news(args.limit)
    if not news_items:
        print("No news items found.")
        return 1

    start_ts = str(news_items[0].get("timestamp", "2026-11-23T00:00:00"))
    end_ts = "2026-11-30T23:59:59"

    strategies = {"buy_and_hold": _run_buy_and_hold(start_ts, end_ts)}
    print("Running Quantara Baseline (CSV-only ADK multi-agent pipeline)...")
    strategies["csv_only"] = _run_strategy(
        "csv_only", news_items, False, start_ts, end_ts
    )
    print("Running Quantara + AI Trading (ADK + TradingAgents pipeline)...")
    strategies["ai_trading"] = _run_strategy(
        "ai_trading", news_items, True, start_ts, end_ts
    )

    summary = {
        "start_timestamp": start_ts,
        "end_timestamp": end_ts,
        "news_count": len(news_items),
        "strategies": strategies,
    }
    eval_dir = PROJECT_ROOT / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    json_path = eval_dir / "results.json"
    md_path = eval_dir / "evaluation_report.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_markdown_report(summary, md_path)

    print(f"\nSaved {json_path} and {md_path}")
    for k, s in strategies.items():
        print(f"  {k}: start=${s['start_value']:,.2f} end=${s['end_value']:,.2f} return={s['return_percent']:+.3f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
