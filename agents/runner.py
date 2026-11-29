"""Runs the sentiment and market agents. Used by the Streamlit app."""

import asyncio
import json
import uuid

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agents.market_agent import OUTPUT_KEY as MARKET_KEY
from agents.market_agent import market_agent, normalize_market_analysis
from agents.portfolio_agent import OUTPUT_KEY as PORTFOLIO_KEY
from agents.portfolio_agent import normalize_portfolio_analysis, portfolio_agent
from agents.sentiment_agent import OUTPUT_KEY as SENTIMENT_KEY
from agents.sentiment_agent import normalize_analysis, parse_json_object, sentiment_agent
from agents.trading_agent import OUTPUT_KEY as TRADING_KEY
from agents.trading_agent import normalize_trading_proposal, trading_agent
from tools.market_data_receiver import MarketDataNotFound
from tools.market_tools import has_market_data
from tools.portfolio_tools import has_wallet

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


def format_portfolio_request(
    item: dict, sentiment: dict, market: dict, ticker: str, proposed_trade: dict = None
) -> str:
    if proposed_trade:
        proposal = (
            f"Proposed trade: {proposed_trade.get('action', '')} "
            f"{proposed_trade.get('quantity', '')} shares of {ticker}"
        )
    else:
        proposal = "Proposed trade: none given. Form your own first idea from the market analysis."
    return (
        f"Check what the user should do with {ticker} given this news, using their wallet and risk limits.\n\n"
        f"ticker: {ticker}\n"
        f"news id: {item.get('id', '')}\n"
        f"news timestamp: {item.get('timestamp', '')}\n"
        f"news content: {item.get('content', '')}\n\n"
        f"{proposal}\n\n"
        "Sentiment analysis:\n"
        f"{json.dumps(sentiment, indent=2)}\n\n"
        "Market analysis:\n"
        f"{json.dumps(market, indent=2)}"
    )


def format_trading_request(
    item: dict, sentiment: dict, market: dict, portfolio: dict, ticker: str
) -> str:
    return (
        f"Make a trading proposal for {ticker} based on this news and the analyses below.\n\n"
        f"ticker: {ticker}\n"
        f"news id: {item.get('id', '')}\n"
        f"news source: {item.get('source', '')}\n"
        f"news timestamp: {item.get('timestamp', '')}\n"
        f"news content: {item.get('content', '')}\n\n"
        "Sentiment analysis (includes the identified companies and tickers):\n"
        f"{json.dumps(sentiment, indent=2)}\n\n"
        "Market analysis:\n"
        f"{json.dumps(market, indent=2)}\n\n"
        "Portfolio and risk analysis:\n"
        f"{json.dumps(portfolio, indent=2)}"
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


def analyze_portfolio(
    news_item: dict, sentiment: dict, market: dict, ticker: str, proposed_trade: dict = None
) -> dict:
    """Run the portfolio & risk agent for one ticker and return its result dict.

    Needs the ticker's market data file (for the price) and a wallet file; otherwise raises
    FileNotFoundError without calling the LLM. `proposed_trade` is optional, for example
    {"action": "BUY", "quantity": 5}; without it the agent forms its own first idea.
    """
    ticker = (ticker or "").strip().upper()
    if not has_market_data(ticker):
        raise MarketDataNotFound(f"No market data file found for {ticker!r}")
    if not has_wallet():
        raise FileNotFoundError("No wallet file found (expected data/wallet.csv)")

    as_of = str(news_item.get("timestamp", ""))
    return asyncio.run(
        _run(
            portfolio_agent,
            format_portfolio_request(news_item, sentiment, market, ticker, proposed_trade),
            PORTFOLIO_KEY,
            lambda text: normalize_portfolio_analysis(parse_json_object(text), ticker, as_of),
            state={"ticker": ticker, "as_of": as_of},
        )
    )


def analyze_trade(
    news_item: dict, sentiment: dict, market: dict, portfolio: dict, ticker: str
) -> dict:
    """Run the trading decision agent for one ticker and return the validated proposal.

    Needs the ticker's market data file and a wallet file; otherwise raises
    FileNotFoundError without calling the LLM. Raises ProposalRejected (a ValueError with an
    `errors` list) when the proposal fails validation, so it never reaches the dashboard.
    """
    ticker = (ticker or "").strip().upper()
    if not has_market_data(ticker):
        raise MarketDataNotFound(f"No market data file found for {ticker!r}")
    if not has_wallet():
        raise FileNotFoundError("No wallet file found (expected data/wallet.csv)")

    as_of = str(news_item.get("timestamp", ""))
    news_id = str(news_item.get("id", ""))
    return asyncio.run(
        _run(
            trading_agent,
            format_trading_request(news_item, sentiment, market, portfolio, ticker),
            TRADING_KEY,
            lambda text: normalize_trading_proposal(parse_json_object(text), ticker, news_id, as_of),
            state={"ticker": ticker, "as_of": as_of, "news_id": news_id},
        )
    )