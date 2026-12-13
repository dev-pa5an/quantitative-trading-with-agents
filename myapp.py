import html
import uuid
from datetime import datetime

import streamlit as st

from agents.runner import (
    compact_market_for_prompt,
    run_quantara_pipeline,
)
from tools.ai_trading_adapter import is_ai_trading_configured
from tools.market_chart import build_price_chart
from tools.market_data_receiver import market_data_receiver
from tools.market_tools import has_market_data
from tools.news_tools import news_receiver
from tools.portfolio_tools import compute_portfolio, has_wallet, portfolio_table
from tools.review_flow import approve_proposal, cancel_proposal, decision_key, init_review_state
from tools.trade_execution import load_trade_history
from tools.trading_tools import ProposalRejected

MARKET_WINDOW_HOURS = 48


def format_timestamp(ts: str) -> str:
    """Turn '2026-11-27T18:30:00' into '27 Nov 2026, 18:30' (falls back to raw text)."""
    try:
        return datetime.fromisoformat(ts).strftime("%d %b %Y, %H:%M")
    except (TypeError, ValueError):
        return html.escape(str(ts))


def identified_tickers(sentiment_result: dict) -> list:
    """Unique tickers the sentiment agent found, in order."""
    tickers = []
    for entity in sentiment_result.get("entities", []):
        ticker = entity.get("ticker")
        if ticker and ticker not in tickers:
            tickers.append(ticker)
    return tickers


def tickers_with_data(sentiment_result: dict) -> list:
    """Identified tickers that have a market data CSV (the market agent only runs for these)."""
    return [t for t in identified_tickers(sentiment_result) if has_market_data(t)]


def show_news_sidebar():
    with st.sidebar:
        st.subheader("🤖 Analysis Mode")
        configured = is_ai_trading_configured()
        st.session_state.use_ai_trading = st.toggle(
            "Enable AI Trading (TradingAgents)",
            value=st.session_state.get("use_ai_trading", configured),
            disabled=not configured,
            help="Combines local CSV data with TradingAgents technicals, SEC fundamentals, and Bull/Bear debate.",
        )
        st.session_state.use_ai_trading_cache = st.checkbox(
            "Use cached AI Trading reports",
            value=st.session_state.get("use_ai_trading_cache", True),
            disabled=not st.session_state.use_ai_trading,
        )
        if not configured:
            st.caption("TradingAgents clone not detected at ../TradingAgents (.venv missing).")
        st.divider()

        st.title("📰 News History")
        st.caption(f"{len(st.session_state.shown_news)} news articles")

        if not st.session_state.shown_news:
            st.info("No news read yet.")
            return

        for i in reversed(range(len(st.session_state.shown_news))):
            item = st.session_state.shown_news[i]

            source = item.get("source", "Unknown source")
            status = st.session_state.news_status.get(i)
            is_current = i == len(st.session_state.shown_news) - 1

            if status == "processed":
                icon = "✅"
            elif status == "rejected":
                icon = "❌"
            else:
                icon = "📰"

            title = f"{icon} {source}"

            if is_current:
                title += " · Current"

            with st.container(border=True):
                st.markdown(title)
                st.caption(format_timestamp(item.get("timestamp", "")))

                content = item.get("content", "")
                st.markdown(
                    content[:120] + ("..." if len(content) > 120 else "")
                )

# ------------------------------------------------------------------ row 1: chart
def show_ticker_chart(ticker: str, news_item: dict):
    """Metric + price chart for one ticker, covering the 48h up to the news time."""
    try:
        md = market_data_receiver(
            ticker, end=news_item.get("timestamp"), hours=MARKET_WINDOW_HOURS
        )
    except FileNotFoundError:
        st.info(f"No market data file found for {ticker}.")
        return
    except ValueError as e:
        st.warning(f"Could not read market data for {ticker}: {e}")
        return

    st.metric(
        f"{md['ticker']} · last price",
        f"{md['last_price']:,.2f}",
        f"{md['change_pct']:+.2f}% over the window",
    )
    st.altair_chart(
        build_price_chart(md["data"], md["ticker"], md["news_time"], MARKET_WINDOW_HOURS)
    )
    if md["used_fallback_window"]:
        st.caption(
            f"No data in the {MARKET_WINDOW_HOURS}h before this news, "
            "showing the most recent data available."
        )


def show_market_charts(sentiment_result: dict, news_item: dict):
    """One chart per ticker the agent identified (tabs when there are several)."""
    tickers = identified_tickers(sentiment_result)
    if not tickers:
        st.info("No stock ticker identified for this news, so there is no chart.")
    elif len(tickers) == 1:
        show_ticker_chart(tickers[0], news_item)
    else:
        for ticker, tab in zip(tickers, st.tabs(tickers)):
            with tab:
                show_ticker_chart(ticker, news_item)


# ----------------------------------------------------------------- row 2: results
def show_sentiment(result: dict, expanded: bool):
    icon = {"positive": "🟢", "negative": "🔴", "neutral": "⚪"}[result["sentiment"]]
    with st.expander(f"{icon} Sentiment analysis · {result['sentiment']}", expanded=expanded):
        c1, c2, c3 = st.columns(3)
        c1.metric("Sentiment", result["sentiment"].title())
        c2.metric("Score", f"{result['sentiment_score']:+.2f}")
        c3.metric("Impact", result["impact_level"].title())
        st.json(result)


def show_one_market_result(run: dict):
    if "error" in run:
        st.warning(f"Market analysis for {run['ticker']} failed: {run['error']}")
        return
    r = run["result"]
    c1, c2, c3, c4 = st.columns(4)
    price, change = r.get("current_price"), r.get("recent_change_percent")
    c1.metric(
        "Price",
        "n/a" if price is None else f"{price:,.2f}",
        None if change is None else f"{change:+.2f}%",
    )
    c2.metric("News impact", r["news_impact"].replace("_", " ").title())
    c3.metric("Horizon", r["time_horizon"].replace("_", " ").title())
    c4.metric("AI Trading", r.get("ai_trading_signal") or "CSV-only")
    st.progress(r["confidence"], text=f"Confidence {r['confidence']:.0%}")
    st.write(r["reasoning"])

    if r.get("bull_bear_summary") and r["bull_bear_summary"] != "Not available":
        st.caption(f"Bull/Bear synthesis: {r['bull_bear_summary']}")

    tech = r.get("technical_indicators") or {}
    ai = r.get("ai_trading") or {}
    tabs_to_show = []
    if tech:
        tabs_to_show.append("CSV Technicals")
    if ai.get("available"):
        tabs_to_show.extend(["Bull/Bear & Decision", "TradingAgents Technicals", "SEC Fundamentals"])
    tabs_to_show.append("Raw JSON")

    for label, tab in zip(tabs_to_show, st.tabs(tabs_to_show)):
        with tab:
            if label == "CSV Technicals":
                t1, t2, t3 = st.columns(3)
                t1.metric("Outlook", str(r.get("technical_outlook", "neutral")).title())
                t2.metric("RSI (14)", "n/a" if tech.get("rsi_14") is None else f"{tech['rsi_14']:.1f}")
                t3.metric("SMA (10)", "n/a" if tech.get("sma_10") is None else f"{tech['sma_10']:,.2f}")
                st.json(tech)
            elif label == "Bull/Bear & Decision":
                src = "cached" if ai.get("from_cache") else f"live ({ai.get('elapsed_seconds', '?')}s)"
                st.caption(f"TradingAgents · {ai.get('trade_date')} · {src} · Rating: {ai.get('signal')}")
                if ai.get("final_trade_decision"):
                    st.markdown("**Final Trade Decision**")
                    st.markdown(ai["final_trade_decision"])
                if ai.get("investment_plan"):
                    st.markdown("**Research Manager Synthesis**")
                    st.markdown(ai["investment_plan"])
                if ai.get("bull_case"):
                    with st.expander("Bull Researcher Case"):
                        st.markdown(ai["bull_case"])
                if ai.get("bear_case"):
                    with st.expander("Bear Researcher Case"):
                        st.markdown(ai["bear_case"])
            elif label == "TradingAgents Technicals":
                st.markdown(ai.get("market_report") or "_No technical report._")
            elif label == "SEC Fundamentals":
                st.markdown(ai.get("fundamentals_report") or "_No fundamentals report._")
            else:
                st.json(compact_market_for_prompt(r))


def show_market_analysis(runs: list, sentiment_result: dict, expanded: bool):
    if not runs:
        identified = identified_tickers(sentiment_result)
        if identified:
            st.info(
                "Market analysis skipped: no market data file for "
                + ", ".join(identified) + "."
            )
        else:
            st.info("Market analysis skipped: no stock ticker identified for this news.")
        return

    label = "📈 Market analysis · " + ", ".join(run["ticker"] for run in runs)
    with st.expander(label, expanded=expanded):
        if len(runs) == 1:
            show_one_market_result(runs[0])
        else:
            for run, tab in zip(runs, st.tabs([run["ticker"] for run in runs])):
                with tab:
                    show_one_market_result(run)


def show_one_portfolio_result(run: dict):
    if "error" in run:
        st.warning(f"Portfolio analysis for {run['ticker']} failed: {run['error']}")
        return
    r = run["result"]
    icon = {"BUY": "🟢", "SELL": "🔴", "HOLD": "⚪"}[r["action"]]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Action", f"{icon} {r['action']}")
    c2.metric("Quantity", f"{r['recommended_quantity']:,}")
    c3.metric("Portfolio risk", r["portfolio_risk"].title())
    cash = r.get("cash_available")
    c4.metric("Cash available", "n/a" if cash is None else f"{cash:,.2f}")
    st.write(r["reasoning"])
    with st.expander("Raw result"):
        st.json(r)


def show_portfolio_analysis(runs: list, market_runs: list, expanded: bool):
    if not runs:
        if not any("result" in m for m in market_runs):
            st.info("Portfolio analysis skipped: it needs a successful market analysis first.")
        elif not has_wallet():
            st.info("Portfolio analysis skipped: no wallet file found (data/wallet.csv).")
        else:
            st.info("Portfolio analysis skipped.")
        return

    label = "💼 Portfolio & risk · " + ", ".join(
        f"{run['ticker']} {run['result']['action']}"
        + (f" {run['result']['recommended_quantity']}" if run["result"]["action"] != "HOLD" else "")
        if "result" in run
        else run["ticker"]
        for run in runs
    )
    with st.expander(label, expanded=expanded):
        if len(runs) == 1:
            show_one_portfolio_result(runs[0])
        else:
            for run, tab in zip(runs, st.tabs([run["ticker"] for run in runs])):
                with tab:
                    show_one_portfolio_result(run)


def show_decision_controls(run: dict, news_index: int, news_item: dict, active: bool):
    """Proceed / Cancel buttons for a proposal that needs approval, or what was decided.

    The buttons are callbacks, so they run before the page reruns: the wallet in the header
    and the trade history are already up to date when the page is drawn again.
    """
    proposal = run["result"]
    if not proposal.get("requires_human_approval"):
        return

    key = decision_key(news_index, run["ticker"])
    decided = st.session_state.decisions.get(key)
    if decided:
        done = decided["result"]
        if decided["status"] == "executed":
            st.success(
                f"✅ Trade executed: {proposal['decision']} {proposal['quantity']:,} {run['ticker']} "
                f"at {proposal['price_per_share']:,.2f} (total {proposal['estimated_total']:,.2f}). "
                f"Cash {done['cash_before']:,.2f} → {done['cash_after']:,.2f}; "
                f"shares {done['shares_before']:g} → {done['shares_after']:g}."
            )
        else:
            st.info("❌ Trade cancelled. The wallet was not changed.")
        if not done.get("history_recorded", True):
            st.warning(f"The trade history could not be updated: {done.get('history_error', '')}")
        return

    if not active:
        st.caption("No decision was made on this proposal.")
        return

    errors = st.session_state.decision_errors.get(key)
    if errors:
        st.error(
            "🚫 The trade was not executed. It no longer passes validation, and the wallet "
            "was not changed:\n\n" + "\n".join(f"- {e}" for e in errors)
        )

    proceed_col, cancel_col = st.columns(2)
    proceed_col.button(
        "Proceed with Trade",
        type="primary",
        key=f"proceed_{key}",
        on_click=approve_proposal,
        args=(st.session_state, news_index, run, news_item),
    )
    cancel_col.button(
        "Cancel Trade",
        key=f"cancel_{key}",
        on_click=cancel_proposal,
        args=(st.session_state, news_index, run, news_item),
    )


def show_one_trading_proposal(run: dict, news_index: int, news_item: dict, active: bool):
    if "blocked" in run:
        st.error(f"🚫 The trading proposal for {run['ticker']} was blocked by validation:")
        for reason in run["blocked"]:
            st.write(f"- {reason}")
        return
    if "error" in run:
        st.warning(f"Trading proposal for {run['ticker']} failed: {run['error']}")
        return

    p = run["result"]
    icon = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡", "NO_ACTION": "⚪"}[p["decision"]]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Decision", f"{icon} {p['decision'].replace('_', ' ')}")
    c2.metric("Quantity", f"{p['quantity']:,}")
    c3.metric("Price per share", f"{p['price_per_share']:,.2f}")
    c4.metric("Estimated total", f"{p['estimated_total']:,.2f}")
    c5.metric("Confidence", f"{p['confidence']:.0%}")
    st.write(p["reason"])
    approval = "Requires human approval" if p["requires_human_approval"] else "No trade, nothing to approve"
    st.caption(f"Risk level: {p['risk_level'].title()} · {approval}")
    with st.expander("Raw proposal"):
        st.json(p)
    show_decision_controls(run, news_index, news_item, active)


def show_trading_proposal(
    runs: list, portfolio_runs: list, news_index: int, news_item: dict, active: bool
):
    if not runs:
        if not any("result" in r for r in portfolio_runs):
            st.info("Trading proposal skipped: it needs a successful portfolio analysis first.")
        else:
            st.info("Trading proposal skipped.")
        return

    def part(run):
        if "result" not in run:
            return run["ticker"]
        p = run["result"]
        trade = f" {p['quantity']}" if p["decision"] in ("BUY", "SELL") else ""
        return f"{run['ticker']} {p['decision'].replace('_', ' ')}{trade}"

    # `active` is True for the current news item, the only one that can still be decided.
    with st.expander("🎯 Trading proposal · " + ", ".join(part(r) for r in runs), expanded=active):
        if len(runs) == 1:
            show_one_trading_proposal(runs[0], news_index, news_item, active)
        else:
            for run, tab in zip(runs, st.tabs([r["ticker"] for r in runs])):
                with tab:
                    show_one_trading_proposal(run, news_index, news_item, active)


def show_trade_history():
    """The audit trail: every executed and rejected proposal, newest first."""
    history = load_trade_history()
    with st.expander(f"🧾 Trade history ({len(history)})"):
        if history.empty:
            st.caption("No trades recorded yet.")
            return
        columns = ["timestamp", "status", "news_id", "ticker", "decision", "quantity",
                   "price_per_share", "estimated_total", "cash_after"]
        st.dataframe(history.iloc[::-1][columns], hide_index=True)


def show_wallet(as_of=None):
    """The user's wallet: totals, holdings and allocation, valued at the news time."""
    st.subheader("💼 Wallet")
    try:
        portfolio = compute_portfolio(as_of)
    except FileNotFoundError:
        st.info("No wallet file found (data/wallet.csv).")
        return
    except ValueError as e:
        st.warning(f"Could not read the wallet: {e}")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Total value", f"{portfolio['total_value']:,.2f}")
    c2.metric("Cash", f"{portfolio['cash']:,.2f}")
    largest = portfolio["largest_position"]
    c3.metric(
        "Largest position",
        f"{largest['ticker']} · {largest['weight_percent']:.1f}%" if largest else "n/a",
    )

    st.dataframe(
        portfolio_table(portfolio),
        hide_index=True,
        column_config={
            "Price": st.column_config.NumberColumn(format="%.2f"),
            "Value": st.column_config.NumberColumn(format="%.2f"),
            "Weight (%)": st.column_config.NumberColumn(format="%.1f"),
        },
    )

    note = (
        f"Prices as of the news at {format_timestamp(as_of)}"
        if as_of
        else "Prices from the latest market data"
    )
    if portfolio["unpriced_holdings"]:
        note += " · not priced (no market data): " + ", ".join(portfolio["unpriced_holdings"])
    st.caption(note)
    if portfolio["positions_over_limit"]:
        st.warning(
            "Above the position limit of "
            f"{portfolio['risk_limits']['max_position_weight_percent']:g}%: "
            + ", ".join(portfolio["positions_over_limit"])
        )


st.set_page_config(page_title="News Reader", page_icon="📰", layout="wide")

# Session state: the list of news already revealed
if "shown_news" not in st.session_state:
    st.session_state.shown_news = []
if "no_more_news" not in st.session_state:
    st.session_state.no_more_news = False
# Results keyed by the news item's position in shown_news:
#   analyses[i]        -> {"result": sentiment dict} or {"error": "..."}
#   market_analyses[i] -> list of {"ticker", "result"|"error"}; empty if nothing could be analyzed
if "analyses" not in st.session_state:
    st.session_state.analyses = {}
if "market_analyses" not in st.session_state:
    st.session_state.market_analyses = {}
#   portfolio_analyses[i] -> same shape as market_analyses; only for tickers whose market
#   analysis succeeded
if "portfolio_analyses" not in st.session_state:
    st.session_state.portfolio_analyses = {}
#   trading_proposals[i] -> list of {"ticker", "result" | "blocked": [errors] | "error"}; only for
#   tickers whose market and portfolio analyses succeeded
if "trading_proposals" not in st.session_state:
    st.session_state.trading_proposals = {}
if "orchestration_traces" not in st.session_state:
    st.session_state.orchestration_traces = {}
if "guardrail_alerts" not in st.session_state:
    st.session_state.guardrail_alerts = {}
if "adk_session_id" not in st.session_state:
    st.session_state.adk_session_id = f"streamlit-{uuid.uuid4().hex}"
#   decisions / decision_errors / news_status: the user's Proceed / Cancel choices (tools/review_flow.py)
init_review_state(st.session_state)

show_news_sidebar()

st.markdown(
    """
    <style>
    .news-card {
        padding: 14px 18px;
        border-radius: 10px;
        margin-bottom: 12px;
        border: 1px solid rgba(128,128,128,0.3);
        opacity: 0.65;
    }
    .news-card.current {
        border: 2px solid #ff4b4b;
        background: rgba(255, 75, 75, 0.10);
        opacity: 1;
        box-shadow: 0 2px 10px rgba(255, 75, 75, 0.25);
    }
    .news-card h4 { margin: 0 0 6px 0; }
    .news-card .meta { font-size: 0.8rem; opacity: 0.7; margin-bottom: 6px; }
    .badge {
        background: #ff4b4b; color: white; font-size: 0.7rem;
        padding: 2px 8px; border-radius: 999px; margin-left: 8px;
    }
    .badge.processed { background: #21a366; }
    .badge.rejected { background: #6b7280; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header: title and the Read news button on the left, the user's wallet on the right
header_left, header_right = st.columns([1, 1.4])

with header_left:
    st.title("📰 News Reader")

    # Button: fetch the next news item (it is analyzed below, after the news is on screen)
    if st.button("Read news", type="primary"):
        try:
            item = news_receiver(len(st.session_state.shown_news))
        except (FileNotFoundError, ValueError) as e:
            st.error(str(e))
        else:
            if item is None:
                st.session_state.no_more_news = True
            else:
                st.session_state.shown_news.append(item)

    if st.session_state.no_more_news:
        st.info("You're all caught up — no more news.")

# The wallet is valued as of the latest news shown (or the latest market data before any news)
with header_right:
    news_so_far = st.session_state.shown_news
    show_wallet(news_so_far[-1].get("timestamp") if news_so_far else None)

# Render: previous news dimmed, current (latest) highlighted.
# Row 1: news card (left) and market chart (right).
# Row 2: sentiment analysis (left) and market analysis (right).
shown = st.session_state.shown_news[-1:]

for i, item in enumerate(shown, start=len(st.session_state.shown_news) - 1):
    is_current = i == len(st.session_state.shown_news) - 1
    source = html.escape(str(item.get("source", "Unknown source")))
    content = html.escape(str(item.get("content", "")))
    news_id = html.escape(str(item.get("id", "")))
    timestamp = format_timestamp(item.get("timestamp", ""))
    status = st.session_state.news_status.get(i)  # None, "processed" or "rejected"
    badge = '<span class="badge">CURRENT</span>' if is_current else ""
    if status:
        badge += f' <span class="badge {status}">{status.upper()}</span>'
    css_class = "news-card current" if is_current else "news-card"

    news_col, chart_col = st.columns([1, 1.4])
    chart_box = chart_col.container()

    with news_col:
        st.markdown(
            f"""
            <div class="{css_class}">
                <h4>{source}{badge}</h4>
                <div class="meta">{timestamp} &nbsp;·&nbsp; {news_id}</div>
                <div>{content}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Cancelled: the analysis and approval state were reset, so don't run the agents again.
    # The item stays as a closed card until the user reads the next news.
    if status == "rejected":
        with chart_box:
            st.info(
                "❌ Trade cancelled for this news. The wallet and holdings were not changed, "
                "and the analysis was cleared. Press “Read news” for the next item."
            )
        continue

    sentiment_col, market_col = st.columns(2)
    portfolio_box = st.container()  # row 3, full width
    trading_box = st.container()  # row 4, full width

    # Single ADK multi-agent orchestration run (Coordinator -> Sentiment -> Parallel/Sequential -> Loop).
    if i not in st.session_state.analyses:
        with chart_box:
            with st.spinner("Running ADK multi-agent pipeline..."):
                try:
                    orchestrated = run_quantara_pipeline(
                        item,
                        use_ai_trading=st.session_state.get("use_ai_trading", True),
                        use_ai_trading_cache=st.session_state.get("use_ai_trading_cache", True),
                        session_id=st.session_state.adk_session_id,
                        on_sentiment=lambda s: show_market_charts(s, item),
                    )
                except Exception as e:
                    orchestrated = {
                        "sentiment": {"error": str(e)},
                        "market_runs": [],
                        "portfolio_runs": [],
                        "trading_runs": [],
                        "orchestration_trace": ["quantaraCoordinator"],
                        "prompt_injection_blocked": False,
                        "guardrail_reasons": [],
                    }
        st.session_state.analyses[i] = orchestrated["sentiment"]
        st.session_state.market_analyses[i] = orchestrated["market_runs"]
        st.session_state.portfolio_analyses[i] = orchestrated["portfolio_runs"]
        st.session_state.trading_proposals[i] = orchestrated["trading_runs"]
        st.session_state.orchestration_traces[i] = orchestrated.get("orchestration_trace", [])
        if orchestrated.get("prompt_injection_blocked"):
            st.session_state.guardrail_alerts[i] = orchestrated.get("guardrail_reasons", [])
    else:
        analysis = st.session_state.analyses.get(i)
        if isinstance(analysis, dict) and "result" in analysis:
            with chart_box:
                show_market_charts(analysis["result"], item)

    analysis = st.session_state.analyses.get(i)
    if "error" in analysis:
        with chart_box:
            st.caption("No chart: the news analysis did not complete.")
        with sentiment_col:
            st.warning(f"Sentiment analysis failed: {analysis['error']}")
        with market_col:
            st.info("Market analysis skipped: it needs the sentiment analysis first.")
        continue

    if i in st.session_state.guardrail_alerts:
        reasons = ", ".join(st.session_state.guardrail_alerts[i])
        st.error(f"🛡️ Input safety guardrail blocked suspected prompt injection ({reasons}).")

    sentiment = analysis["result"]
    with sentiment_col:
        show_sentiment(sentiment, expanded=is_current)

    market_runs = st.session_state.market_analyses.get(i, [])
    with market_col:
        show_market_analysis(market_runs, sentiment, expanded=is_current)

    portfolio_runs = st.session_state.portfolio_analyses.get(i, [])
    with portfolio_box:
        show_portfolio_analysis(portfolio_runs, market_runs, expanded=is_current)

    trading_runs = st.session_state.trading_proposals.get(i, [])
    with trading_box:
        show_trading_proposal(trading_runs, portfolio_runs, i, item, active=is_current)
        trace = st.session_state.orchestration_traces.get(i)
        if trace:
            st.caption("ADK orchestration flow: " + " → ".join(trace))

if not shown and not st.session_state.no_more_news:
    st.caption("Press “Read news” to load the first story.")

show_trade_history()