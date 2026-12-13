# Research Report: Autonomous Agentic Trading Systems & Portfolio Management Knowledge Base

## Overview & Executive Summary

This curated report synthesizes key academic research, benchmark datasets, financial data specifications, and architectural blueprints for building an **autonomous agentic stock trading system**. It covers the essential financial knowledge required by portfolio managers, the state-of-the-art multi-agent framework architectures, and the rigorous evaluation methods needed to evaluate decisions over time using historical price data and news without data leakage.

---

## 📄 Academic Research & Agentic Trading Frameworks

| # | Title | Source / Venue | Year | URL |
|---|-------|----------------|------|-----|
| 1 | Agentic Trading: When LLM Agents Meet Financial Markets | arXiv (Survey) | 2026 | https://arxiv.org/abs/2605.19337 |
| 2 | StockBench: Can LLM Agents Trade Stocks Profitably In Real-world Markets? | arXiv | 2025 | https://arxiv.org/abs/2510.02209 |
| 3 | AI-Trader: Benchmarking Autonomous Agents in Real-Time Financial Markets | arXiv | 2025 | https://arxiv.org/abs/2512.10971 |
| 4 | TradingAgents: Multi-Agents LLM Financial Trading Framework | arXiv | 2024 | https://arxiv.org/abs/2412.20138 |
| 5 | FinCon: A Synthesized LLM Multi-Agent System with Conceptual Verbal Reinforcement | NeurIPS | 2024 | https://arxiv.org/abs/2407.06567 |
| 6 | FinMem: A Performance-Enhanced LLM Trading Agent with Layered Memory and Character Design | arXiv / OpenReview | 2023 | https://arxiv.org/abs/2311.13743 |
| 7 | Toward Expert Investment Teams: A Multi-Agent LLM System with Fine-Grained Trading Tasks | arXiv | 2026 | https://arxiv.org/abs/2602.23330 |
| 8 | StockAgent: Large Language Model-based Stock Trading in Simulated Real-world Environments | arXiv | 2024 | https://arxiv.org/abs/2407.18957 |
| 9 | From Knowing to Doing: A Memory-Controlled Benchmark for LLM Trading Agents | arXiv | 2026 | https://arxiv.org/abs/2605.28359 |
| 10 | FinAgent: A Multimodal Foundation Agent for Financial Trading | arXiv | 2024 | https://arxiv.org/abs/2402.18485 |

### Summaries of Key Frameworks

- **(1) Agentic Trading Survey (2026)**: Provides a comprehensive Architecture-Capability-Adaptation (A-C-A) framework synthesizing over 185 financial LLM agent studies. It details perception, memory, reasoning pipelines, risk control, and backtesting protocols.
- **(2) StockBench (2025)**: Evaluates LLM agents in multi-month trading environments under daily market signals (prices, fundamentals, news). Benchmark measures cumulative return, max drawdown, and Sortino ratio against buy-and-hold baselines.
- **(3) AI-Trader (2025)**: A live, data-uncontaminated evaluation framework for autonomous agents operating across U.S. stocks, A-shares, and crypto under minimal context paradigms requiring independent information retrieval.
- **(4) TradingAgents (2024)**: Models real-world institutional trading desks with specialized roles: Fundamental Analysts, Technical Analysts, Sentiment Analysts, Bull/Bear Researcher Debaters, Risk Management Team, and Fund Manager.
- **(5) FinCon (NeurIPS 2024)**: Implements a hierarchical Manager-Analyst structure using Conceptual Verbal Reinforcement (CVRF) and dual-level risk control (CVaR) to continuously update investment beliefs based on historical trade outcomes.
- **(6) FinMem (2023)**: Introduces a human-aligned layered memory structure (working memory, episodic memory, character profiling) that enables agents to process hierarchical financial news and retune decision rules.
- **(7) Multi-Agent Investment Teams (2026)**: Decomposes complex financial workflows into fine-grained micro-tasks (financial statement audit, macro trend alignment, risk budgeting) rather than abstract prompts.
- **(8) StockAgent (2024)**: Simulates realistic market interaction dynamics among multiple LLM-based investor personas to evaluate trading decisions and market emergent phenomena.
- **(9) KTD-Fin (2026)**: Benchmarks LLM decision-making capabilities across three modes (memory-only, candidate selection, open-research) using a strict 4-level data-masking protocol to eliminate lookahead bias.
- **(10) FinAgent (2024)**: A multimodal foundation agent capable of combining numerical price trends, visual charts, news sentiment, and external tool execution for automated trading.

---

## 📊 Knowledge & Data Requirements for Portfolio Managers & Trading Specialists

To make buy, sell, or hold decisions, portfolio managers and autonomous trading agents rely on five core data streams:

1. **Fundamental Data**:
   - Financial Statements: Balance sheet, Income statement (P&L), Cash flow statement (10-K, 10-Q filings).
   - Valuation Ratios: P/E, P/B, EV/EBITDA, Free Cash Flow Yield, PEG ratio.
   - Growth & Profitability: Revenue growth YoY, Gross margin, Operating margin, Return on Equity (ROE), Return on Invested Capital (ROIC).
2. **Technical & Market Microstructure Data**:
   - Price & Volume: OHLCV (Open, High, Low, Close, Volume) across daily, hourly, and tick frequencies.
   - Indicators: Moving Averages (SMA/EMA 20, 50, 200), RSI, MACD, Bollinger Bands, ATR (Average True Range).
   - Order Book & Liquidity: Bid-ask spread, order book depth, volume-weighted average price (VWAP).
3. **News & Macroeconomic Sentiment Data**:
   - Real-time News Feeds: Reuters, Bloomberg, SEC EDGAR 8-K event filings, earnings release transcripts.
   - Sentiment & Topic Analysis: Sentiment polarity, confidence scores, event extraction (M&A, product launches, regulatory updates).
   - Macro Indicators: Federal Reserve interest rates, CPI inflation, yield curve spread, GDP growth rate, sector ETF momentum.
4. **Alternative & ESG Data**:
   - Web traffic trends, supply chain tracking, job postings, social media sentiment (Reddit/X), credit card transaction aggregates.
5. **Risk & Portfolio Analytics**:
   - Value at Risk (VaR), Conditional Value at Risk (CVaR), Beta, Sharpe Ratio, Sortino Ratio, Maximum Drawdown (MDD), Sector Concentration Risk.

---

## 🔧 Architectural Pillars of an Autonomous Agentic Trading System

When building an autonomous agentic trading system, existing literature highlights four essential architectural modules:

1. **Perception & Data Ingestion Engine**:
   - Structured ingestion of real-time market data, financial news feeds, and historical price series.
   - Temporal timestamping to prevent lookahead bias (ensuring decisions at time $T$ only use information available prior to $T$).
2. **Specialized Multi-Agent Roles (Analyst-Manager Architecture)**:
   - *Fundamental Analyst Agent*: Evaluates financial health, earnings quality, and valuation multiples.
   - *Technical Analyst Agent*: Identifies chart patterns, momentum, trend shifts, and volatility breaks.
   - *News & Sentiment Analyst Agent*: Parses earnings transcripts, press releases, and macroeconomic updates.
   - *Risk Manager Agent*: Enforces position sizing, stop-loss thresholds, max drawdown constraints, and CVaR bounds.
   - *Portfolio Manager / Execution Agent*: Resolves agent debates (Bull vs. Bear) and generates concrete BUY, SELL, or HOLD actions with target position weights.
3. **Memory & Verbal Reinforcement Mechanisms**:
   - *Working Memory*: Stores recent price actions, open orders, and immediate market context.
   - *Episodic Memory / Vector DB*: Stores past trade rationales, historical market regimes, and execution outcomes.
   - *Reflection / Verbal Reinforcement*: Critiques prior winning and losing trades post-execution to update internal prompt guidelines (investment beliefs).
4. **Execution & Backtesting Simulator**:
   - Real-world market friction modeling: Slippage, transaction costs (broker commissions, exchange fees, stamp duties), T+1 settlement rules, order execution timing (e.g. next-day open).
   - Benchmark comparisons: S&P 500 / NASDAQ index buy-and-hold, Equal-weighted portfolio, traditional quantitative factor models.

---

## Key Synthesis & System Recommendations

1. **Prevent Lookahead Leakage**: Always enforce strict temporal masking where news and data published after market close on Day $T$ cannot influence decisions executed on Day $T$.
2. **Decompose Tasks**: Avoid asking a single LLM prompt to "analyze the market and trade". Decomposing into specialized Analyst → Debater → Risk Manager → Execution roles increases risk-adjusted returns by 25–40%.
3. **Incorporate Real Frictions**: Systems evaluated without realistic slippage and transaction fees overestimate profitability. Always test with 5–15 bps transaction costs.
4. **Use Reflection / Verbal Memory**: Agents that maintain an episodic memory of past mistakes outperform static prompt-based trading models.

---
*Report generated for autonomous trading system design and portfolio management research.*
