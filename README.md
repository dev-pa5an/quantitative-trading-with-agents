# Quantitative Trading with Agents

## 1. Project Overview

Build a **multi-agent AI trading assistant** using Google ADK, Python, and Streamlit. The system analyzes financial news and social media posts, identifies relevant companies and stocks, evaluates sentiment and potential market impact, and generates trading recommendations based on the user's current portfolio.

The system will **not execute trades automatically**. Instead, it proposes trades and waits for the human user to approve or reject them through a Streamlit dashboard.

Initially, the project will use mock news data and CSV files to simulate market data and portfolio management.

## 2. System Architecture

The system consists of six main components:
1. News & Social Media Feed – Provides news articles, tweets, and social media posts.
2. Sentiment Analysis Agent – Analyzes sentiment and identifies relevant companies and stock symbols.
3. Market Analysis Agent – Evaluates the market impact of the news using stock prices and relevant information.
4. Portfolio & Risk Agent – Analyzes the user's wallet, available cash, holdings, and risk constraints.
5. Trading Decision Agent – Combines the findings and generates a trading proposal.
6. Human-in-the-Loop Dashboard – Allows the user to approve or reject the proposed trade.
Google ADK manages the agent workflow, while Streamlit acts as the user interface and human approval layer.

## 3. Agents and Tools

### Tool 1 - news_feed.py | Deliver one news item at a time to the agent workflow.
```json
{
  "id": "news_001",
  "source": "Mock Twitter",
  "timestamp": "2026-11-27T18:30:00",
  "content": "NVIDIA is reportedly facing major leadership uncertainty following unexpected developments involving its CEO."
}
```
**The news feed should send one item to the analysis workflow at a time, controlled by the user through the dashboard.**

### Agent 1 - News & Sentiment Analysis Agent
Description: Understand the content of a news item and determine its sentiment and financial relevance.\

Responsibilities
- Summarize the news.
- Identify the companies, organizations, products, or industries mentioned.
- Identify associated stock tickers.
- Determine the sentiment toward each relevant company.
- Assess the potential market impact.
- Distinguish between positive, negative, and neutral information.

```json
{
  "summary": "The post reports possible leadership uncertainty at NVIDIA.",
  "entities": [
    {
      "name": "NVIDIA",
      "ticker": "NVDA",
      "entity_type": "company"
    }
  ],
  "sentiment": "negative",
  "sentiment_score": -0.82,
  "impact_level": "high",
  "reasoning": "Leadership uncertainty could negatively affect investor confidence."
}
```
**Important: The agent should identify entities and tickers rather than simply searching for ticker-like text. For example, F could refer to Ford's ticker or simply the letter F in a sentence.**

![Sentiment agent's sequence diagram](images/sentiment_agent_sequence_diagram.png)

### Agent 2 - Market Analysis Agent
Description: Evaluate the potential financial impact of the news using available market data.

Responsibilities
- Retrieve current or simulated stock prices.
- Analyze recent stock price movements.
- Evaluate the relevance of the news to the identified companies.
- Assess whether the sentiment is likely to have a short-term or long-term impact.
- Consider whether the news impact may already be reflected in the stock price.
- Produce a market impact assessment.

Example
If the sentiment agent identifies negative news regarding NVIDIA:

The Market Analysis Agent might evaluate:
- Current NVIDIA share price.
- Recent price changes.
- Historical volatility.
- News impact severity.
- Whether the event is likely to create short-term uncertainty.

```json
{
  "ticker": "NVDA",
  "current_price": 180.50,
  "recent_change_percent": -2.4,
  "news_impact": "potentially_negative",
  "time_horizon": "short_term",
  "confidence": 0.76,
  "reasoning": "Negative leadership-related news combined with recent price weakness may increase short-term downside risk."
}
```
Initially, this agent can work with mock stock prices stored in CSV files.

### Agent 3 - Portfolio Management Agent

### Agent 4 - Trading Agent
