"""Market Analysis Agent (Google ADK).

Evaluates the potential financial impact of a news item on one stock, using that
stock's market data (data/market_data/<TICKER>_market_data.csv) through the tools in
tools/market_tools.py. It only runs for tickers that have a market data file.

Final output (stored in session state under "market_notes"):
{
  "ticker": "NVDA",
  "current_price": 180.50,
  "recent_change_percent": -2.4,
  "news_impact": "potentially_negative",
  "time_horizon": "short_term",
  "confidence": 0.76,
  "reasoning": "..."
}
"""

from google.adk.agents import LlmAgent

from agents.sentiment_agent import parse_json_object
from config import model
from tools.market_tools import compute_snapshot, get_market_snapshot, get_price_history

OUTPUT_KEY = "market_notes"

NEWS_IMPACTS = {"negative", "potentially_negative", "neutral", "potentially_positive", "positive"}
TIME_HORIZONS = {"short_term", "medium_term", "long_term"}

MARKET_INSTRUCTION = """You are a market analyst. You receive one news item, the result of a \
sentiment analysis of it, and one stock ticker. Assess what the news could mean for that \
stock, using the stock's real market data.

You MUST get the data with your tools before answering. Never invent prices or percentages.
1. Call get_market_snapshot with the ticker. It gives the current price, percent changes over \
1h/6h/24h/48h, the 48h high/low, volatility and volume. All figures are as of the news time.
2. If useful, call get_price_history (hours=48) to see how the price moved into the news.

Then evaluate:
- Relevance: how directly does the news concern this company? Is it central or incidental?
- Severity: use the sentiment, its score and the impact level from the sentiment analysis, \
and remember rumours ("reportedly") are weaker than confirmed facts.
- Recent movement and volatility: is the recent change large or small compared with the \
normal volatility? Is the price near the top or bottom of its 48h range?
- Already priced in? If the price already moved sharply in the direction the news points \
before the news time, or volume was unusually high, part of the impact may already be \
reflected, which lowers the expected further move. If the price barely moved, the news may \
not be priced in yet.
- Time horizon: short_term for uncertainty or sentiment-driven moves that fade within days or \
weeks (rumours, a single event), medium_term for effects over a few months (guidance, \
leadership change, regulation), long_term for lasting changes to the business.

Output fields:
- ticker: the ticker you were given.
- current_price: the current_price from the snapshot.
- recent_change_percent: the 48h change_percent from the snapshot.
- news_impact: one of negative, potentially_negative, neutral, potentially_positive, positive. \
Use the "potentially_" forms when the effect is uncertain or the news is unconfirmed.
- time_horizon: one of short_term, medium_term, long_term.
- confidence: a number from 0.0 to 1.0. Lower it for rumours, a thin or short data history, \
or conflicting signals.
- reasoning: two or three sentences that tie the news, the price data and whether it may \
already be priced in together.

When you are finished, reply with ONLY one JSON object and no other text, in exactly this shape:
{
  "ticker": "string",
  "current_price": 0.0,
  "recent_change_percent": 0.0,
  "news_impact": "negative | potentially_negative | neutral | potentially_positive | positive",
  "time_horizon": "short_term | medium_term | long_term",
  "confidence": 0.0,
  "reasoning": "string"
}"""


def market_instruction(context) -> str:
    """Instruction provider (skips ADK's {state} placeholder substitution, see sentiment_agent)."""
    return MARKET_INSTRUCTION


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def normalize_market_analysis(raw: dict, ticker: str = None, as_of=None) -> dict:
    """Validate the model output. The ticker and the price figures are taken from the CSV
    data (not from the model), so the model can't misreport them."""
    symbol = str(ticker or raw.get("ticker") or "").strip().upper()
    price = _number(raw.get("current_price"))
    change = _number(raw.get("recent_change_percent"))

    try:
        snap = compute_snapshot(symbol, as_of)
    except (FileNotFoundError, ValueError):
        snap = None
    if snap:
        price = snap["current_price"]
        if snap["change_percent"]["48h"] is not None:
            change = snap["change_percent"]["48h"]

    impact = str(raw.get("news_impact", "")).lower().replace(" ", "_")
    if impact not in NEWS_IMPACTS:
        impact = "neutral"
    horizon = str(raw.get("time_horizon", "")).lower().replace(" ", "_")
    if horizon not in TIME_HORIZONS:
        horizon = "short_term"
    confidence = _number(raw.get("confidence"))
    confidence = 0.5 if confidence is None else max(0.0, min(1.0, round(confidence, 2)))

    return {
        "ticker": symbol,
        "current_price": None if price is None else round(price, 2),
        "recent_change_percent": None if change is None else round(change, 2),
        "news_impact": impact,
        "time_horizon": horizon,
        "confidence": confidence,
        "reasoning": str(raw.get("reasoning", "")).strip(),
    }


def normalize_market_output(callback_context):
    """after_agent_callback: replace the raw JSON text in state with the cleaned dict."""
    state = callback_context.state
    raw = state.get(OUTPUT_KEY)
    if isinstance(raw, str):
        try:
            state[OUTPUT_KEY] = normalize_market_analysis(
                parse_json_object(raw), state.get("ticker"), state.get("as_of")
            )
        except ValueError:  # includes json.JSONDecodeError; leave the raw text for the caller
            pass
    return None  # keep the agent's own reply


market_agent = LlmAgent(
    name="marketAgent",
    model=model,
    description="Assesses the likely market impact of a news item on one stock using that "
    "stock's recent price data.",
    instruction=market_instruction,
    tools=[get_market_snapshot, get_price_history],
    include_contents="none",
    after_agent_callback=normalize_market_output,
    output_key=OUTPUT_KEY,
)