"""Runs the sentiment and market agents. Used by the Streamlit app."""

import asyncio
import json
import uuid

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agents.market_agent import OUTPUT_KEY as MARKET_KEY
from agents.market_agent import market_agent, normalize_market_analysis
from agents.sentiment_agent import OUTPUT_KEY as SENTIMENT_KEY
from agents.sentiment_agent import normalize_analysis, parse_json_object, sentiment_agent
from tools.market_data_receiver import MarketDataNotFound
from tools.market_tools import has_market_data

APP_NAME = "news_sentiment"
USER_ID = "streamlit_user"


def format_news(item: dict) -> str:
    return (
        "Analyze this news item.\n\n"
        f"id: {item.get('id', '')}\n"
        f"source: {item.get('source', '')}\n"
        f"timestamp: {item.get('timestamp', '')}\n"
        f"content: {item.get('content', '')}"
    )


def format_market_request(item: dict, sentiment: dict, ticker: str) -> str:
    return (
        f"Assess the market impact of this news for the stock {ticker}.\n\n"
        f"ticker: {ticker}\n"
        f"news id: {item.get('id', '')}\n"
        f"news source: {item.get('source', '')}\n"
        f"news timestamp: {item.get('timestamp', '')}\n"
        f"news content: {item.get('content', '')}\n\n"
        "Sentiment analysis of the news:\n"
        f"{json.dumps(sentiment, indent=2)}"
    )


async def _run(agent, text: str, output_key: str, parse_fallback, state: dict = None) -> dict:
    """Run one agent once and return its cleaned result dict.

    `state` becomes the initial session state (the market tools read the ticker and the
    as-of time from it).
    """
    session_service = InMemorySessionService()
    runner = Runner(agent=agent, app_name=APP_NAME, session_service=session_service)
    session_id = f"{agent.name}-{uuid.uuid4().hex}"
    create_kwargs = {"app_name": APP_NAME, "user_id": USER_ID, "session_id": session_id}
    if state:
        create_kwargs["state"] = state
    await session_service.create_session(**create_kwargs)

    message = types.Content(role="user", parts=[types.Part(text=text)])
    final_text = ""
    async for event in runner.run_async(user_id=USER_ID, session_id=session_id, new_message=message):
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(p.text or "" for p in event.content.parts)

    # Preferred: the cleaned result the after_agent_callback stored in session state.
    session = await session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id
    )
    notes = session.state.get(output_key) if session else None
    if isinstance(notes, dict):
        return notes
    # Fallback: parse the final reply text ourselves.
    return parse_fallback(final_text or str(notes or ""))


def analyze_news(news_item: dict) -> dict:
    """Run the sentiment agent on one news item and return its result dict."""
    return asyncio.run(
        _run(
            sentiment_agent,
            format_news(news_item),
            SENTIMENT_KEY,
            lambda text: normalize_analysis(parse_json_object(text)),
        )
    )


def analyze_market(news_item: dict, sentiment: dict, ticker: str) -> dict:
    """Run the market agent for one ticker and return its result dict.

    Only runs when data/market_data/<ticker>_market_data.csv exists; otherwise raises
    MarketDataNotFound without calling the LLM.
    """
    ticker = (ticker or "").strip().upper()
    if not has_market_data(ticker):
        raise MarketDataNotFound(f"No market data file found for {ticker!r}")

    as_of = str(news_item.get("timestamp", ""))
    return asyncio.run(
        _run(
            market_agent,
            format_market_request(news_item, sentiment, ticker),
            MARKET_KEY,
            lambda text: normalize_market_analysis(parse_json_object(text), ticker, as_of),
            state={"ticker": ticker, "as_of": as_of},
        )
    )