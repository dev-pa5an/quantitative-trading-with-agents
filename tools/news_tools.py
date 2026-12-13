import json
from pathlib import Path

# If this file is <project_root>/src/fetcher.py:
ROOT_DIR = Path(__file__).resolve().parent.parent
NEWS_FILE = ROOT_DIR / "data" / "news_feed.json"


def load_news_feed(path: Path = NEWS_FILE) -> list[dict]:
    """Load all news items from the JSON feed as a list of dicts."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"News feed not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Accept either a plain list or {"news": [...]}
    if isinstance(data, dict):
        items = data["news"] if "news" in data else [data]
    else:
        items = data
    if not isinstance(items, list):
        raise ValueError("news_feed.json must contain a list of news items")
    return items


def news_receiver(index: int, path: Path = NEWS_FILE):
    """Fetch a single news item from the JSON feed.

    Args:
        index: position of the news item to fetch (0-based).
        path:  location of the JSON feed.

    Returns:
        The news item (dict) at `index`, or None when there are no more items.

    Raises:
        FileNotFoundError / ValueError if the feed is missing or invalid.
    """
    items = load_news_feed(path)
    if 0 <= index < len(items):
        return items[index]
    return None