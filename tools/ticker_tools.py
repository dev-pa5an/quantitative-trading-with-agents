"""Ticker lookup tool for the sentiment agent.

`stock_ticker_finder` is the function the LLM calls (through ADK) when it is not
sure about a company's ticker. It searches data/stock_tickers.csv.
"""

import csv
import difflib
import re
from pathlib import Path

TICKERS_FILE = Path(__file__).resolve().parent.parent / "data" / "stock_tickers.csv"

# Words that don't help identify a company ("Apple Inc." == "Apple")
_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "ltd",
    "limited", "plc", "holdings", "holding", "group", "sa", "ag", "nv", "llc",
}

_TICKER_COLUMNS = ("ticker", "symbol")
_NAME_COLUMNS = ("company_name", "company", "name", "security", "description")


def _normalize(text: str) -> str:
    words = re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split()
    return " ".join(w for w in words if w not in _SUFFIXES)


def _pick_column(fieldnames, candidates):
    lowered = {f.strip().lower(): f for f in fieldnames}
    for c in candidates:
        if c in lowered:
            return lowered[c]
    for c in candidates:  # partial match, e.g. "Company Name"
        for low, original in lowered.items():
            if c in low.replace(" ", "_") or c in low:
                return original
    return None


def _load_rows(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Ticker file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return []
        t_col = _pick_column(reader.fieldnames, _TICKER_COLUMNS)
        n_col = _pick_column(reader.fieldnames, _NAME_COLUMNS)
        if not t_col or not n_col:
            raise ValueError(
                f"{path.name} needs a ticker/symbol column and a company name column "
                f"(found: {reader.fieldnames})"
            )
        rows = []
        for r in reader:
            ticker = (r.get(t_col) or "").strip().upper()
            name = (r.get(n_col) or "").strip()
            if ticker and name:
                rows.append({"ticker": ticker, "name": name, "norm": _normalize(name)})
        return rows


def search_tickers(query: str, max_results: int = 3, path: Path = TICKERS_FILE) -> dict:
    """Core search used by the tool and by tests. Raises if the CSV is missing/invalid."""
    query = (query or "").strip()
    result = {"query": query, "matches": []}
    if not query:
        return result

    rows = _load_rows(Path(path))
    q_norm = _normalize(query)
    q_upper = query.upper()
    scored = []

    for row in rows:
        score, kind = 0.0, None
        if q_norm and row["norm"] == q_norm:
            score, kind = 1.0, "exact_name"
        elif q_upper == row["ticker"]:
            score, kind = 0.95, "ticker_symbol"
        elif q_norm and (
            row["norm"].startswith(q_norm + " ") or q_norm.startswith(row["norm"] + " ")
        ):
            score, kind = 0.85, "partial_name"
        else:
            ratio = difflib.SequenceMatcher(None, q_norm, row["norm"]).ratio()
            if ratio >= 0.8:
                score, kind = round(ratio * 0.8, 2), "fuzzy_name"
        if kind:
            scored.append((score, row, kind))

    scored.sort(key=lambda s: s[0], reverse=True)
    for score, row, kind in scored[:max_results]:
        result["matches"].append(
            {
                "ticker": row["ticker"],
                "company_name": row["name"],
                "match_type": kind,
                "confidence": round(score, 2),
            }
        )
    return result


def stock_ticker_finder(company_name: str) -> dict:
    """Look up the stock ticker of a company in the local list of popular tickers.

    Use this ONLY after verifying from context that the entity is a publicly traded
    company (NOT a fruit/crop/agricultural commodity, geographic region, or common word).
    An empty "matches" list means no ticker was found, so the ticker should be null.

    Args:
        company_name: Name of the company to look up, e.g. "NVIDIA" or "Ford Motor".

    Returns:
        A dict with "query", "matches", and a "disambiguation_note". Each match has "ticker",
        "company_name", "match_type" and "confidence" (0 to 1).
    """
    try:
        res = search_tickers(company_name)
        if res.get("matches"):
            res["disambiguation_note"] = (
                "Verify from the news context that the text actually refers to the listed "
                "corporation (and its business sector), not a homonym such as a fruit, "
                "agricultural commodity, river/rainforest, or common English word."
            )
        return res
    except (FileNotFoundError, ValueError) as e:
        return {"query": company_name, "matches": [], "error": str(e)}