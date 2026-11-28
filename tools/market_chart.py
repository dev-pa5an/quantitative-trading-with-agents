"""Builds the price chart shown next to a news item."""

import altair as alt
import pandas as pd


def build_price_chart(df: pd.DataFrame, ticker: str, news_time=None, hours: float = 48, height: int = 260):
    """Line chart of closing price, with a dashed red line at the news time.

    Args:
        df:        DataFrame with "timestamp" and "close" columns.
        ticker:    symbol shown in the chart title.
        news_time: timestamp of the news item (drawn as a marker if it is inside the data).
        hours:     window length, only used in the title.
    """
    line = (
        alt.Chart(df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("timestamp:T", title=None, axis=alt.Axis(format="%d %b %H:%M", labelAngle=-30)),
            y=alt.Y("close:Q", title="Price", scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("timestamp:T", title="Time", format="%d %b %Y %H:%M"),
                alt.Tooltip("close:Q", title="Close", format=",.2f"),
            ],
        )
    )
    layers = [line]

    if news_time is not None and df["timestamp"].min() <= news_time <= df["timestamp"].max():
        marker = pd.DataFrame({"timestamp": [news_time], "label": ["News"]})
        layers.append(
            alt.Chart(marker)
            .mark_rule(color="#ff4b4b", strokeDash=[5, 4], strokeWidth=2)
            .encode(x="timestamp:T")
        )
        layers.append(
            alt.Chart(marker)
            .mark_text(align="left", dx=5, dy=8, color="#ff4b4b", fontWeight="bold")
            .encode(x="timestamp:T", y=alt.value(0), text="label:N")
        )

    return alt.layer(*layers).properties(
        width="container", height=height, title=f"{ticker} · {hours:g}h price"
    )