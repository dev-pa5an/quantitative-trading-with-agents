import html
from datetime import datetime

import streamlit as st

from agents.runner import analyze_news
from tools.news_tools import news_receiver


def format_timestamp(ts: str) -> str:
    """Turn '2026-11-27T18:30:00' into '27 Nov 2026, 18:30' (falls back to raw text)."""
    try:
        return datetime.fromisoformat(ts).strftime("%d %b %Y, %H:%M")
    except (TypeError, ValueError):
        return html.escape(str(ts))

st.set_page_config(page_title="News Reader", page_icon="📰")
st.title("📰 News Reader")

# Session state: the list of news already revealed
if "shown_news" not in st.session_state:
    st.session_state.shown_news = []
if "no_more_news" not in st.session_state:
    st.session_state.no_more_news = False
# Sentiment results, keyed by the news item's position in shown_news
if "analyses" not in st.session_state:
    st.session_state.analyses = {}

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

# Button: fetch the next news item
if st.button("Read news", type="primary"):
    try:
        item = news_receiver(len(st.session_state.shown_news))
    except (FileNotFoundError, ValueError) as e:
        st.error(str(e))
        item = None
    else:
        if item is None:
            st.session_state.no_more_news = True
        else:
            st.session_state.shown_news.append(item)
            position = len(st.session_state.shown_news) - 1
            # Send the new item to the sentiment agent
            with st.spinner("Analyzing sentiment..."):
                try:
                    st.session_state.analyses[position] = {"result": analyze_news(item)}
                except Exception as e:  # missing API key, network error, bad model output...
                    st.session_state.analyses[position] = {"error": str(e)}

if st.session_state.no_more_news:
    st.info("You're all caught up — no more news.")

# Render: previous news dimmed, current (latest) highlighted
shown = st.session_state.shown_news
for i, item in enumerate(shown):
    is_current = i == len(shown) - 1
    source = html.escape(str(item.get("source", "Unknown source")))
    content = html.escape(str(item.get("content", "")))
    news_id = html.escape(str(item.get("id", "")))
    timestamp = format_timestamp(item.get("timestamp", ""))
    badge = '<span class="badge">CURRENT</span>' if is_current else ""
    css_class = "news-card current" if is_current else "news-card"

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

    # Sentiment analysis for this item (open for the current one, collapsed for older ones)
    analysis = st.session_state.analyses.get(i)
    if analysis and "error" in analysis:
        st.warning(f"Sentiment analysis failed: {analysis['error']}")
    elif analysis:
        result = analysis["result"]
        icon = {"positive": "🟢", "negative": "🔴", "neutral": "⚪"}[result["sentiment"]]
        with st.expander(f"{icon} Sentiment analysis · {result['sentiment']}", expanded=is_current):
            c1, c2, c3 = st.columns(3)
            c1.metric("Sentiment", result["sentiment"].title())
            c2.metric("Score", f"{result['sentiment_score']:+.2f}")
            c3.metric("Impact", result["impact_level"].title())
            st.json(result)

if not shown and not st.session_state.no_more_news:
    st.caption("Press “Read news” to load the first story.")