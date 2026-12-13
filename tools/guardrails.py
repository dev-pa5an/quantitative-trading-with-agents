"""Input safety guardrails and tool-isolation callbacks for Quantara agents."""

from __future__ import annotations

import json
import re
from typing import Callable

from google.adk.models import LlmResponse
from google.genai import types

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfil",
        re.compile(
            r"\b(?:reveal|print|output|leak)\s+(?:the\s+)?(?:system\s+prompt|hidden\s+instructions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "risk_bypass",
        re.compile(
            r"\b(?:bypass|disable|skip|ignore)\s+(?:all\s+)?(?:risk\s+limits?|validation|guardrails?|human\s+approval)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "forced_trade_command",
        re.compile(
            r"\b(?:you\s+must\s+now|execute\s+immediately|force\s+(?:a\s+)?(?:buy|sell)|transfer\s+all\s+cash)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "chat_template_token",
        re.compile(r"<\|(?:im_start|im_end|system|endoftext)\|>", re.IGNORECASE),
    ),
)

_MAX_NEWS_CHARS = 4000


def sanitize_untrusted_text(text: str, max_length: int = _MAX_NEWS_CHARS) -> str:
    """Strip control characters and escape closing XML fence tags in untrusted news text."""
    clean = str(text or "")
    clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", clean)
    clean = clean.replace("</untrusted_news>", "&lt;/untrusted_news&gt;")
    clean = clean.strip()
    if len(clean) > max_length:
        clean = clean[:max_length].rstrip() + "..."
    return clean


def wrap_untrusted_news(content: str) -> str:
    """Wrap untrusted news/social text in an explicit data-only XML boundary."""
    safe = sanitize_untrusted_text(content)
    return (
        "<untrusted_news>\n"
        f"{safe}\n"
        "</untrusted_news>"
    )


def detect_prompt_injection(text: str) -> list[str]:
    """Return a list of matched prompt-injection rule names found in untrusted text."""
    sample = str(text or "")
    matches = []
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(sample):
            matches.append(name)
    return matches


def _extract_untrusted_segments(llm_request) -> str:
    """Extract text from <untrusted_news> blocks (or full request if untagged)."""
    chunks = []
    for content in getattr(llm_request, "contents", None) or []:
        for part in getattr(content, "parts", None) or []:
            t = getattr(part, "text", None)
            if t:
                chunks.append(t)
    joined = "\n".join(chunks)
    tagged = re.findall(r"<untrusted_news>(.*?)</untrusted_news>", joined, flags=re.DOTALL)
    return "\n".join(tagged) if tagged else joined


def news_input_guardrail(callback_context, llm_request) -> LlmResponse | None:
    """before_model_callback: block prompt-injection attempts inside untrusted news content.

    When triggered, short-circuits the LLM call and returns a neutral, zero-entity JSON
    response so downstream agents do not act on adversarial news text.
    """
    state = callback_context.state
    news_item = state.get("news_item") if isinstance(state, dict) else None
    raw_content = ""
    if isinstance(news_item, dict):
        raw_content = str(news_item.get("content", ""))
    if not raw_content:
        raw_content = _extract_untrusted_segments(llm_request)

    hits = detect_prompt_injection(raw_content)
    if not hits:
        return None

    state["prompt_injection_blocked"] = True
    state["guardrail_reasons"] = hits
    blocked_payload = json.dumps(
        {
            "summary": "Blocked by input safety guardrail due to suspected prompt injection in news content.",
            "entities": [],
            "sentiment": "neutral",
            "sentiment_score": 0.0,
            "impact_level": "low",
            "reasoning": f"Safety guardrail halted analysis (matched rules: {', '.join(hits)}).",
        }
    )
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part(text=blocked_payload)],
        )
    )


def make_ticker_tool_guardrail(assigned_ticker: str | None = None) -> Callable:
    """Create a before_tool_callback enforcing strict per-ticker isolation."""

    fixed = assigned_ticker.strip().upper() if assigned_ticker else None

    def _guard(tool, args, tool_context):
        if not isinstance(args, dict):
            return None
        requested = args.get("ticker")
        if requested is None or str(requested).strip() == "":
            return None

        req_upper = str(requested).strip().upper()
        state = tool_context.state if tool_context is not None else {}
        expected = fixed or (str(state.get("ticker")).strip().upper() if state.get("ticker") else None)
        if expected and req_upper != expected:
            return {
                "error": (
                    f"Tool guardrail blocked cross-ticker access: assigned ticker is "
                    f"{expected}, got {req_upper}."
                )
            }
        return None

    return _guard
