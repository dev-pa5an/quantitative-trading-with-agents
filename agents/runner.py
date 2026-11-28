"""Runs the sentiment agent for one news item. Used by the Streamlit app."""

import asyncio
import uuid

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agents.sentiment_agent import (
    OUTPUT_KEY,
    normalize_analysis,
    parse_json_object,
    sentiment_agent,
)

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


async def _analyze(news_item: dict) -> dict:
    session_service = InMemorySessionService()
    runner = Runner(agent=sentiment_agent, app_name=APP_NAME, session_service=session_service)
    session_id = f"news-{uuid.uuid4().hex}"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=session_id)

    message = types.Content(role="user", parts=[types.Part(text=format_news(news_item))])
    final_text = ""
    async for event in runner.run_async(user_id=USER_ID, session_id=session_id, new_message=message):
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(p.text or "" for p in event.content.parts)

    # Preferred: the cleaned result the after_agent_callback stored in session state.
    session = await session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id
    )
    notes = session.state.get(OUTPUT_KEY) if session else None
    if isinstance(notes, dict):
        return notes
    # Fallback: parse the final reply text ourselves.
    return normalize_analysis(parse_json_object(final_text or str(notes or "")))


def analyze_news(news_item: dict) -> dict:
    """Analyze one news item and return the sentiment result dict."""
    return asyncio.run(_analyze(news_item))