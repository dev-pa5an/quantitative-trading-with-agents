# Quantara × AI Trading (`TradingAgents`) Implementation Plan

This plan translates **`Research Plan HI.pdf` ("Quantara: Agent-Driven Quantitative Trading")** into concrete engineering steps to:
1. Clone and reproduce **AI Trading** (`TauricResearch/TradingAgents`, arXiv:2412.20138) locally in isolation.
2. Evaluate its architecture, outputs, latency, cost, and data vendors.
3. Integrate its structured financial analysis (technical indicators, fundamentals, and bull/bear/risk reasoning) into the current **Quantara** Google ADK + Streamlit system (`myapp.py`, `agents/`, `tools/`).
4. Run controlled walkthroughs and evaluate against buy-and-hold baselines.

---

## 1. Current Baseline Assessment (What Already Exists)

Your repository already implements **Milestone 1 (2–5 Dec)** of `Research Plan HI.pdf`:

| Module in Research Plan | Current Implementation | Current Capabilities & Gaps |
|---|---|---|
| **1. News & Social Feed** | `data/news_feed.json`, `tools/news_tools.py` | Step-by-step mock feed (`news_001`, etc.) triggered from Streamlit. |
| **2. News & Sentiment Agent** | `agents/sentiment_agent.py`, `tools/ticker_tools.py` | Semantic entity/ticker disambiguation (avoids naive matches like `F` vs. Ford or fruit `Apple` vs. `AAPL`), sentiment score, impact level. |
| **3. Market Analysis Agent** | `agents/market_agent.py`, `tools/market_tools.py`, `tools/market_data_receiver.py` | **Gap:** Only reads local CSVs (`data/market_data/<TICKER>_market_data.csv`) for 48h/168h price, % change, range, volatility, and volume. **Missing:** technical indicators, company fundamentals, news/macro context, and multi-perspective (Bull/Bear) debate from `TradingAgents`. |
| **4. Portfolio & Risk Agent** | `agents/portfolio_agent.py`, `tools/portfolio_tools.py` | Reads `data/portfolio.csv` and `data/risk_limits.json` (`max_position_weight_percent: 30%`, `max_trade_size_percent: 10%`, `min_cash_reserve_percent: 5%`) and enforces hard limits in Python. |
| **5. Trading Decision Agent** | `agents/trading_agent.py`, `tools/trading_tools.py` | Combines upstream outputs into a validated JSON trade proposal (`BUY`/`SELL`/`HOLD`/`NO_ACTION`). |
| **6. Human-in-the-Loop UI** | `myapp.py` (and `app.py`), `tools/review_flow.py`, `tools/trade_execution.py` | Streamlit dashboard with news history sidebar (`myapp.py`), Altair price chart, agent expanders, Proceed/Cancel approval buttons, and `data/trade_history.csv`. |
| **LLM & Runtime** | `config.py`, `.env`, `.venv/` (Python 3.13.0) | Configured via `LiteLlm` using `LEHMUS_API_KEY`, `API_BASE_URL`, and `MODEL`. |

---

## 2. API Keys & Environment Prerequisites

Before cloning and running `TradingAgents`, check what credentials are needed:

### A. LLM Provider Key (Required)
`TradingAgents` uses two model slots (`quick_think_llm` for analyst/tool calls and `deep_think_llm` for research/risk debates). Per your instruction, **do not use the Lehmus endpoint** for `TradingAgents`—use a dedicated provider API key instead:
  - `OPENAI_API_KEY` (default upstream setup)
  - `GOOGLE_API_KEY` / `GEMINI_API_KEY`
  - `ANTHROPIC_API_KEY`
  - Or local **Ollama** (no key required, requires local hardware).

### B. Financial Data Vendor Keys (Optional / Recommended)
Recent versions of `TauricResearch/TradingAgents` route data via `DEFAULT_CONFIG["data_vendors"]`:
- **No-key baseline (`yfinance` + `sec_edgar`):** Price history, technical indicators, basic news, and SEC fundamentals can run via `yfinance` / `sec_edgar` without paid keys (subject to Yahoo Finance rate limits and historical date coverage).
- **Optional free-tier keys for higher reliability:**
  - `ALPHA_VANTAGE_API_KEY` (free tier available; strongly recommended by upstream for reliable news, fundamentals, and technical indicators)
  - `FINNHUB_API_KEY` (needed if running older vendor modules or Finnhub news/insider data)

> **Action for User:** Confirm whether you want to test Option 1 (`LEHMUS_API_KEY` + `API_BASE_URL`) first or also provide `OPENAI_API_KEY` / `GOOGLE_API_KEY` and `ALPHA_VANTAGE_API_KEY` / `FINNHUB_API_KEY`.

---

## 3. Step-by-Step Execution Plan

### Phase 1 — Clone & Reproduce `TradingAgents` (`0.7.x` Python Branch) in Isolation
**Goal:** Get `TauricResearch/TradingAgents` running standalone without breaking Quantara's `.venv` dependencies.

> **Important Repository Note:** Upstream `main` (v1.0.2+) was rewritten into a TypeScript/Node interactive finance research CLI (`@tauric/tradingagents`). The **Python + LangGraph multi-agent trading framework** described in `Research Plan HI.pdf` (Analyst Team, Bull/Bear Debate, Risk Debate, `TradingAgentsGraph`, point-in-time backtesting) lives on the **`0.7.x` branch**. Therefore, Phase 1 checks out **`0.7.x`** at `../TradingAgents`.

1. **Clone the repository and checkout `0.7.x`** into `../TradingAgents` (sibling to `quantitative-trading-with-agents`).
2. **Create a separate Python virtual environment** (`../TradingAgents/.venv`, Python `>=3.11`) to avoid LangChain/LangGraph/OpenAI version conflicts with Quantara's `google-adk==2.15.1` environment:
   - `python3 -m venv ../TradingAgents/.venv && ../TradingAgents/.venv/bin/pip install -e ../TradingAgents`
3. **Configure `.env` and `DEFAULT_CONFIG`**:
   - Copy `../TradingAgents/.env.example` to `../TradingAgents/.env` and populate your dedicated LLM API key (e.g., `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`, or `OPENROUTER_API_KEY` — **without** using the Lehmus endpoint) plus optional `SEC_EDGAR_USER_AGENT` and `FRED_API_KEY`.
   - Inspect `tradingagents/default_config.py`, `tradingagents/graph/trading_graph.py`, and `cli/main.py` to confirm exact supported values for `llm_provider`, `quick_think_llm`, `deep_think_llm`, and `data_vendors` (`yfinance`, `sec_edgar`, `alpha_vantage`, etc.).
4. **Smoke-test reproduction**:
   - Run the upstream CLI (`python -m cli.main`) or a minimal Python script calling `TradingAgentsGraph(debug=True, config=config).propagate("NVDA", "<test-date>")`.
   - Note: Check date alignment! `data/news_feed.json` uses November 2026 timestamps (`2026-11-23` to `2026-11-28`), while Yahoo Finance only has real data up to today's real-world date. Verify whether a date like `2026-11-27` works live or if we need historical/mocked alignment.
5. **Document reproduction findings**:
   - Record runtime per ticker, token usage / API calls per run, output structure (`final_trade_decision`, analyst reports, debate transcripts), and any vendor failures.

---

### Phase 2 — Gap Analysis & Integration Design
**Goal:** Design how `TradingAgents` strengthens Quantara without sacrificing Quantara's strengths (event-driven news disambiguation, as-of time guardrails, deterministic portfolio/risk gates, and human approval).

1. **Inspect `TradingAgentsGraph` state & outputs** returned by `propagate(ticker, trade_date)`:
   - Market / Technical Analyst report (RSI, MACD, Bollinger Bands, ATR, SMAs)
   - Fundamentals Analyst report (valuation, cash flow, income/balance sheet health)
   - Sentiment & News Analyst reports
   - Bull vs. Bear investment debate + Research Manager conclusion
   - Risk debate (Risky / Safe / Neutral) + Trader proposal
2. **Design the Integration Pattern (Recommended: Modular Adapter + Subprocess/Library Bridge)**:
   - **Why:** `TradingAgents` relies on LangGraph/LangChain whereas Quantara uses `google-adk` + `LiteLlm`. Bridging through a clean adapter module (e.g., `tools/ai_trading_adapter.py`) keeps Quantara cleanly decoupled and lets us swap or disable `TradingAgents` cleanly if an API is down or slow.
   - **Two integration modes to support:**
     1. **Full `TradingAgents` Research Enrichment (Live/Historical Dates):** Invokes `TradingAgentsGraph` (with configurable depth, e.g., `max_debate_rounds=1` for interactive Streamlit latency) to produce structured technical, fundamental, and bull/bear summary signals for `agents/market_agent.py`.
     2. **Offline / Mock-Data Compatibility Mode (Anti-Lookahead Safe):** Computes technical indicators directly from `data/market_data/<TICKER>_market_data.csv` (strictly `<= news_timestamp`) and caches/maps `TradingAgents` structured reports so mock scenarios (`news_001`–`news_013`) never suffer from future data leakage or missing tickers (like `ANT`).
3. **Preserve Quantara's Guardrails:**
   - **Never** let `TradingAgents` bypass `agents/portfolio_agent.py`, `tools/portfolio_tools.py` (`evaluate_trade`), or `tools/trading_tools.py` (`validate_proposal`).
   - Keep **Human-in-the-Loop approval** in `myapp.py` (`Proceed with Trade` / `Cancel Trade`).
   - Decide whether `app.py` and `myapp.py` should be consolidated so there is a single canonical Streamlit entrypoint.

---

### Phase 3 — Implement the Integration in Quantara (Milestone 2: 6–10 Dec)
**Goal:** Upgrade Quantara's market & decision pipeline with AI Trading insights and surface them in Streamlit.

1. **Create `tools/ai_trading_adapter.py`** (and optional worker script if isolated venv is needed):
   - Expose a clean function, e.g. `get_ai_trading_analysis(ticker: str, as_of_date: str, mode: str = "live" | "cached") -> dict`, returning normalized fields:
     - `technical_signals` (trend, RSI, MACD, volatility/ATR)
     - `fundamental_summary`
     - `bull_case`, `bear_case`, `debate_verdict`
     - `ai_trading_signal` (`BUY` / `SELL` / `HOLD`), `confidence`, `source_mode`
2. **Enhance `tools/market_tools.py`**:
   - Add deterministic technical indicators computed from the CSV history (`SMA`, `EMA`, `RSI`, `MACD`, `ATR`, Bollinger Band position) strictly capped at `as_of` news timestamp.
3. **Upgrade `agents/market_agent.py` & `agents/runner.py`**:
   - Give `market_agent` access to the AI Trading enrichment summary alongside `get_market_snapshot` and `get_price_history`.
   - Extend the `market_notes` JSON schema (backward-compatible) to include `ai_trading_signals`, `bull_bear_summary`, and `technical_outlook`.
   - Pass these richer signals downstream into `agents/portfolio_agent.py` and `agents/trading_agent.py` so the final proposal synthesizes news sentiment + AI Trading fundamentals/technicals/debate + wallet risk limits.
4. **Upgrade Streamlit UI (`myapp.py`)**:
   - Add a sidebar toggle: **Analysis Mode** (`Fast CSV Mode` vs. `AI Trading Deep Analysis`) and cache results per `(news_id, ticker)` in `st.session_state` (or disk cache) so Streamlit reruns do not re-trigger expensive multi-agent runs.
   - Display AI Trading's Technicals, Fundamentals, and Bull vs. Bear debate in expandable sections inside the Market Analysis panel.

---

### Phase 4 — Controlled Experiments & Buy-and-Hold Baseline Evaluation (Milestone 3: 11–15 Dec)
**Goal:** Satisfy Goal 3 of `Research Plan HI.pdf` with reproducible evaluation scripts and metrics.

1. **Single-item walkthroughs:**
   - Run `news_001` (NVDA CEO uncertainty), `news_002` (NVDA reinstatement), `news_003` (AAPL 31% YTD gain), `news_012` (Apple frost/pie disambiguation), and `news_004` (AMZN $215B AI capex).
   - Compare JSON outputs of **Baseline Quantara (CSV-only)** vs. **Quantara + AI Trading**: check entity disambiguation, hallucination rate, risk-limit adherence, and reasoning quality.
2. **Multi-item scenario & Buy-and-Hold Backtest Script** (e.g., `eval/backtest_baseline.py`):
   - Replay a sequence of timestamped news items across sample tickers (`NVDA`, `AAPL`, `AMZN`, etc.) and dates against a starting portfolio (`data/portfolio.csv`).
   - Compare:
     1. **Passive Buy-and-Hold**
     2. **Quantara Baseline (CSV-only Market Agent)**
     3. **Quantara + AI Trading**
   - Compute metrics: total return %, max drawdown, Sharpe/return-to-volatility (where applicable), number of trades proposed vs. blocked by risk limits, and decision accuracy.
3. **Prompt & Guardrail Refinement:**
   - Tune prompts in `agents/*.py` and `TradingAgents` config (`max_debate_rounds`, `quick_think_llm` vs. `deep_think_llm`) based on error logs and validation rejections.

---

### Phase 5 — Final Documentation & Demo Preparation (16–18 Dec)
1. Update `README.md` with setup, `.env` keys, how to run `TradingAgents` + Quantara, and architecture diagram.
2. Export evaluation tables/charts for the presentation slides and verify end-to-end live Streamlit demo (`streamlit run myapp.py`) with cached fallback in case live APIs rate-limit during presentation.

---

## 4. Immediate Next Step Checklist (Before Writing Code)
- [ ] Confirm where to clone `TauricResearch/TradingAgents` (e.g., `../TradingAgents` vs. `./external/TradingAgents`).
- [ ] Confirm which LLM API key(s) to use for `TradingAgents` (test `LEHMUS_API_KEY` + `API_BASE_URL` first, or use `OPENAI_API_KEY` / `GOOGLE_API_KEY` / `ANTHROPIC_API_KEY`).
- [ ] Provide/confirm financial data keys if desired (`ALPHA_VANTAGE_API_KEY` and/or `FINNHUB_API_KEY`, or start keyless with `yfinance` + `sec_edgar`).
- [ ] Approve starting **Phase 1** (cloning `TradingAgents`, setting up its isolated venv, and running a first test propagation).
