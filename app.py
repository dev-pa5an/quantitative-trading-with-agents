import html
from datetime import datetime

import streamlit as st

from agents.runner import analyze_market, analyze_news
from tools.market_chart import build_price_chart
from tools.market_data_receiver import market_data_receiver
from tools.market_tools import has_market_data
from tools.news_tools import news_receiver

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
    c1, c2, c3 = st.columns(3)
    price, change = r.get("current_price"), r.get("recent_change_percent")
    c1.metric(
        "Price",
        "n/a" if price is None else f"{price:,.2f}",
        None if change is None else f"{change:+.2f}%",
    )
    c2.metric("News impact", r["news_impact"].replace("_", " ").title())
    c3.metric("Horizon", r["time_horizon"].replace("_", " ").title())
    st.progress(r["confidence"], text=f"Confidence {r['confidence']:.0%}")
    st.json(r)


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


st.set_page_config(page_title="News Reader", page_icon="📰", layout="wide")
st.title("📰 News Reader")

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
    </style>
    """,
    unsafe_allow_html=True,
)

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

# Render: previous news dimmed, current (latest) highlighted.
# Row 1: news card (left) and market chart (right).
# Row 2: sentiment analysis (left) and market analysis (right).
shown = st.session_state.shown_news
for i, item in enumerate(shown):
    is_current = i == len(shown) - 1
    source = html.escape(str(item.get("source", "Unknown source")))
    content = html.escape(str(item.get("content", "")))
    news_id = html.escape(str(item.get("id", "")))
    timestamp = format_timestamp(item.get("timestamp", ""))
    badge = '<span class="badge">CURRENT</span>' if is_current else ""
    css_class = "news-card current" if is_current else "news-card"

    news_col, chart_col = st.columns([1, 1.4])
    sentiment_col, market_col = st.columns(2)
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

    # Step 1: the news card is already on screen. The sentiment agent runs now; the chart
    # can only be drawn once it has identified the company/ticker.
    analysis = st.session_state.analyses.get(i)
    if analysis is None:
        with chart_box:
            with st.spinner("Analyzing the news and identifying companies..."):
                try:
                    analysis = {"result": analyze_news(item)}
                except Exception as e:  # missing API key, network error, bad model output...
                    analysis = {"error": str(e)}
        st.session_state.analyses[i] = analysis

    if "error" in analysis:
        with chart_box:
            st.caption("No chart: the news analysis did not complete.")
        with sentiment_col:
            st.warning(f"Sentiment analysis failed: {analysis['error']}")
        with market_col:
            st.info("Market analysis skipped: it needs the sentiment analysis first.")
        continue

    sentiment = analysis["result"]
    with chart_box:
        show_market_charts(sentiment, item)
    with sentiment_col:
        show_sentiment(sentiment, expanded=is_current)

    # Step 2: the market agent runs only for tickers that have a market data file.
    runs = st.session_state.market_analyses.get(i)
    if runs is None:
        runs = []
        valid = tickers_with_data(sentiment)
        if valid:
            with market_col:
                with st.spinner(f"Analyzing market impact for {', '.join(valid)}..."):
                    for ticker in valid:
                        try:
                            runs.append(
                                {"ticker": ticker, "result": analyze_market(item, sentiment, ticker)}
                            )
                        except Exception as e:  # missing key, network error, bad model output...
                            runs.append({"ticker": ticker, "error": str(e)})
        st.session_state.market_analyses[i] = runs
    with market_col:
        show_market_analysis(runs, sentiment, expanded=is_current)

if not shown and not st.session_state.no_more_news:
    st.caption("Press “Read news” to load the first story.")