# Quantara — Your All-in-One End-to-End Trading Partner

**Quantara** is an event-driven, human-in-the-loop multi-agent trading assistant built with **Google ADK**, **Python**, and **Streamlit**. Instead of juggling news feeds, price charts, technical indicators, fundamental reports, and spreadsheet risk checks by hand, Quantara takes a breaking headline from raw text to a **risk-checked, human-approved trade execution** in one unified dashboard.

> **Important:** Quantara is a simulated research and decision-support prototype. It never places live brokerage orders or executes trades without explicit human confirmation.

## Dashboard Preview

![Quantara Dashboard](images/dashboard.png)

---

## Why Quantara Beats Manual Research

- **Context Over Keywords:** Traditional scanners trigger false alerts whenever a word looks like a ticker. Quantara understands meaning—separating *Apple Inc.* (`AAPL`) from *apple orchards*, and *Amazon.com* (`AMZN`) from the *Amazon rainforest*.
- **Zero Lookahead Bias:** Every price snapshot and technical indicator is strictly capped at the news timestamp (`as_of`), preventing accidental peeking at future market prices.
- **Built-In Risk Discipline:** Even if news sounds exciting, Python-enforced portfolio guardrails cap position weights, protect cash reserves, block short selling, and recall your recent trade history before any proposal reaches your screen.
- **Seconds Instead of Tabs:** Sentiment, 48-hour price action, technicals (`RSI`, `SMA`, `EMA`, `MACD`, Bollinger Bands, `ATR`), optional `TradingAgents` Bull/Bear debate, and position sizing are synthesized automatically—leaving you to make the final **Proceed** or **Cancel** call.

---

## How AI Reads the News (Sample Headlines)

### Sample 1 — Actionable Corporate Catalyst (`news_001`)
> *"NVIDIA is reportedly facing major leadership uncertainty following unexpected developments involving its CEO."*
- **AI Entity & Ticker Resolution:** Identifies **NVIDIA** (`NVDA`, `company`), flags speculative wording (*"reportedly"*), and scores sentiment negative.
- **Downstream Flow:** Pulls `NVDA` point-in-time prices/technicals (plus optional `TradingAgents` Bull/Bear & SEC fundamentals), checks your `NVDA` exposure against portfolio limits, and produces a sized `SELL` / `HOLD` proposal for your review.

### Sample 2 — Smart Homonym Disambiguation (`news_012`)
> *"Apple futures tumbled this morning after unseasonable frost wiped out harvest yields across Washington orchards, sending pie makers scrambling ahead of the holiday rush."*
- **AI Entity & Ticker Resolution:** Recognizes this is **agriculture / fruit**, not **Apple Inc.** (`AAPL`).
- **Downstream Flow:** Keeps `ticker: null` and short-circuits cleanly—no wasted market analysis, no false `AAPL` trade proposal.

![Quantara Dashboard](assets/sample2.png)

---

## Multi-Agent Team & Responsibilities

Quantara coordinates specialized Google ADK agents over a shared session (`agents/orchestrator.py`) using a **Coordinator + Parallel Fan-Out + Sequential Pipeline + Generator–Critic Loop** pattern:

| Agent | Role & Brief Task Summary |
| :--- | :--- |
| **`quantaraCoordinator`** | **Orchestrator / Router:** Runs sentiment first, filters supported stocks, short-circuits non-financial stories, fans out multiple tickers in parallel (`ParallelAgent`), and aggregates results. |
| **`sentimentAgent`** | **News & Disambiguation Analyst:** Summarizes headlines, separates real companies from homonyms, resolves tickers via `stock_ticker_finder`, scores sentiment/impact, and blocks prompt injection. |
| **`marketAgent`** | **Market & Technical Analyst:** Analyzes point-in-time CSV prices, volatility, and technicals (`RSI`, `SMA`, `EMA`, `MACD`, `ATR`, Bollinger Bands), optionally enriched by `TradingAgents` (SEC fundamentals & Bull/Bear debate). |
| **`portfolioAgent`** | **Portfolio & Risk Gate:** Inspects wallet holdings, cash reserves, risk limits, and episodic trade history (`trade_history.csv`) to recommend a bounded `BUY`, `SELL`, or `HOLD` size. |
| **`tradingAgent`** | **Proposal Synthesizer:** Combines sentiment, market, portfolio, and recent trade context into one structured trade proposal inside a bounded retry loop. |
| **`proposalValidator`** | **Deterministic Critic:** Verifies schema, prices, math, and hard risk limits in Python—giving `tradingAgent` one chance to self-correct before blocking invalid proposals. |

---

## Data Used

All sample data lives in `data/`:
- `data/news_feed.json` — Timestamped mock news & social posts (`news_001`–`news_015`).
- `data/stock_tickers.csv` — Company-to-ticker reference table.
- `data/market_data/<TICKER>_market_data.csv` — Historical OHLCV bars (`NVDA`, `AAPL`, `AMZN`, `ANT`).
- `data/portfolio.csv` — Simulated holdings and `CASH` balance.
- `data/risk_limits.json` — Risk caps (`max_position_weight_percent: 30%`, `max_trade_size_percent: 10%`, `min_cash_reserve_percent: 5%`).
- `data/trade_history.csv` — Audit log of executed and rejected proposals (also used as episodic memory).
- `data/ai_trading_cache/` — Cached `TradingAgents` technical, fundamental, and Bull/Bear debate reports.

---

## Order Execution & Human-in-the-Loop

Quantara never executes a `BUY` or `SELL` automatically (`requires_human_approval: true`):
1. Review the news card, 48h price chart, agent analyses, and proposed quantity/price on the Streamlit dashboard.
2. Click **Proceed with Trade** to execute, or **Cancel Trade** to reject:
   - **On Proceed:** `execute_trade` revalidates the proposal against current cash, shares owned, risk limits, and point-in-time market price, atomically updates `data/portfolio.csv`, and appends an `EXECUTED` record to `data/trade_history.csv`.
   - **On Cancel:** The wallet stays untouched and a `REJECTED` entry is logged to `data/trade_history.csv`.

![Quantara Dashboard](assets/orderExecution.png)

---

## How to Run

### 1. Clone the Quantara Repository

```bash
git clone https://github.com/dev-pa5an/quantitative-trading-with-agents.git
cd quantitative-trading-with-agents
```

### 2. Configure Quantara Environment

Create a virtual environment and install the required dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Configure your `.env` file.

Contents of [`.env.example`](.env.example):

```dotenv
# Required LLM configuration (LiteLLM / Google ADK)
MODEL=openai/jwwqblcgkizlhxjjbkcp
API_BASE_URL=https://api.lehmus-ai.oulu.fi/v1
LEHMUS_API_KEY=your-api-key-here

# Optional: override auto-detected sibling TradingAgents checkout (../TradingAgents)
# TRADINGAGENTS_REPO_DIR=../TradingAgents
# TRADINGAGENTS_PYTHON=../TradingAgents/.venv/bin/python
```

**Important:** Quantara works independently using CSV-based technical indicators and cached AI trading reports in `data/ai_trading_cache/`. The following TradingAgents setup is optional and only required if you want to run live AI trading scenarios.

### 3. (Optional) Set Up TradingAgents for Live AI Trading

If you want to explore live AI trading scenarios, clone the TradingAgents repository alongside Quantara.

From the parent directory:

```bash
cd ..
git clone https://github.com/TauricResearch/TradingAgents.git
cd TradingAgents
```

Set up its Python environment and install its dependencies according to the [TradingAgents repository instructions](https://github.com/TauricResearch/TradingAgents).

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

Create a separate `.env` file inside the `TradingAgents/` directory and configure your credentials (the following models have been tested):

```dotenv
TRADINGAGENTS_LLM_PROVIDER=openai_compatible
TRADINGAGENTS_LLM_BACKEND_URL=https://api.nano-gpt.com/api/v1
OPENAI_COMPATIBLE_API_KEY=your-api-key

# Pick tool-calling-capable model IDs
# Available models: https://api.nano-gpt.com/api/v1/models
TRADINGAGENTS_QUICK_THINK_LLM=openai/gpt-4o-mini
TRADINGAGENTS_DEEP_THINK_LLM=openai/gpt-4o
```

Make sure the model IDs you select support tool calling.

Once configured, the directory structure should look like this:

```text
projects/
├── quantitative-trading-with-agents/
│   ├── .env
│   ├── .venv/
│   ├── myapp.py
│   └── ...
│
└── TradingAgents/
    ├── .env
    ├── .venv/
    └── ...
```

Quantara automatically detects the sibling TradingAgents repository. If necessary, you can explicitly configure its location and Python interpreter using `TRADINGAGENTS_REPO_DIR` and `TRADINGAGENTS_PYTHON` in Quantara's `.env` file.

### 2. Launch the Dashboard
From `quantitative-trading-with-agents/`:

```bash
streamlit run myapp.py
```

Click **Read news** to step through the news feed and approve or cancel proposals in real time.

### 3. Run Tests & Evaluation
```bash
# Deterministic unit & ADK orchestration tests (offline)
python -m unittest discover -s tests -v

# Chronological strategy evaluation vs. Buy-and-Hold (requires live LLM access)
python eval/evaluate_quantara.py --limit 5
```
