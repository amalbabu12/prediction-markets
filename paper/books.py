"""Order-book snapshots and size-aware fill simulation.

Asks are returned as ascending [(price, quantity)] for the side being bought.
Kalshi publishes only bids, so YES asks come from NO bids (1 - p) and vice
versa. Polymarket CLOB lists asks worst-first; they are re-sorted here.
"""
from __future__ import annotations

from typing import Optional

import requests

from arb.pricing import to_float

CLOB_BOOK_URL = "https://clob.polymarket.com/book"
Levels = list[tuple[float, float]]


def _levels(raw) -> Levels:
    out = []
    for lvl in raw or []:
        if isinstance(lvl, dict):
            p, q = to_float(lvl.get("price")), to_float(lvl.get("size"))
        else:
            p, q = to_float(lvl[0]), to_float(lvl[1])
        if p is not None and q:
            out.append((p / 100.0 if p > 1 else p, q))
    return out


def kalshi_asks(orderbook: dict) -> dict[str, Levels]:
    """{'yes': asks, 'no': asks} from a Kalshi orderbook response."""
    book = orderbook.get("orderbook_fp") or orderbook.get("orderbook") or orderbook
    yes_bids = _levels(book.get("yes_dollars") or book.get("yes"))
    no_bids = _levels(book.get("no_dollars") or book.get("no"))
    return {"yes": sorted((round(1 - p, 4), q) for p, q in no_bids),
            "no": sorted((round(1 - p, 4), q) for p, q in yes_bids)}


def poly_asks(book: dict) -> Levels:
    return sorted(_levels(book.get("asks")))


def fetch_kalshi(client, ticker: str) -> dict[str, Levels]:
    return kalshi_asks(client._get(f"/markets/{ticker}/orderbook", {}))


def fetch_poly(session: requests.Session, token_id: str) -> Levels:
    r = session.get(CLOB_BOOK_URL, params={"token_id": token_id}, timeout=20)
    r.raise_for_status()
    return poly_asks(r.json())


def vwap(asks: Levels, qty: float) -> Optional[float]:
    """Average price to buy ``qty`` by walking the book; None if too thin."""
    left, cost = qty, 0.0
    for price, size in asks:
        take = min(left, size)
        cost += take * price
        left -= take
        if left <= 1e-9:
            return cost / qty
    return None
