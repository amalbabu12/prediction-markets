"""Normalise quotes from both platforms into [0, 1] dollar prices.

Kalshi moved from integer-cent fields (``yes_ask: 62``) to dollar strings
(``yes_ask_dollars: "0.6200"``) in 2026, and its WebSocket ``ticker`` channel
only carries the YES side. Everything that reads a Kalshi price should go
through :func:`kalshi_quote` so both shapes keep working.

Polymarket order books list levels as ``{"price": "...", "size": "..."}`` or
``[price, size]``, and the asks arrive worst-first, so the best level is the
min/max over the list rather than ``levels[0]``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Optional


@dataclass(frozen=True)
class Quote:
    """Executable prices for one binary market, all in [0, 1]."""

    yes_ask: Optional[float]
    no_ask: Optional[float]
    yes_bid: Optional[float] = None
    no_bid: Optional[float] = None

    @property
    def complete(self) -> bool:
        return self.yes_ask is not None and self.no_ask is not None


def to_float(value: Any) -> Optional[float]:
    """Parse an API number (int, float or numeric string); None if missing/NaN."""
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(out) else out


def _complement(price: Optional[float]) -> Optional[float]:
    return None if price is None else round(1.0 - price, 6)


def _kalshi_field(market: dict, name: str) -> Optional[float]:
    """Read ``<name>_dollars`` if present, else legacy ``<name>`` in cents."""
    dollars = to_float(market.get(f"{name}_dollars"))
    if dollars is not None:
        return dollars
    cents = to_float(market.get(name))
    return None if cents is None else cents / 100.0


def kalshi_quote(market: dict) -> Quote:
    """Build a Quote from a Kalshi REST market or WS ticker payload.

    A NO ask is the complement of the YES bid (selling YES == buying NO), which
    is the only way to get it from the WS ticker channel.
    """
    yes_ask = _kalshi_field(market, "yes_ask")
    yes_bid = _kalshi_field(market, "yes_bid")
    no_ask = _kalshi_field(market, "no_ask")
    no_bid = _kalshi_field(market, "no_bid")
    if no_ask is None:
        no_ask = _complement(yes_bid) if yes_bid else None
    if no_bid is None:
        no_bid = _complement(yes_ask)
    # A zero bid means an empty book side: there is no NO ask to buy.
    return Quote(yes_ask=_valid(yes_ask), no_ask=_valid(no_ask),
                 yes_bid=yes_bid, no_bid=no_bid)


def _valid(price: Optional[float]) -> Optional[float]:
    """Asks of 0 or >= 1 are not buyable prices."""
    if price is None or price <= 0.0 or price >= 1.0:
        return None
    return price


def kalshi_cents(market: dict, name: str) -> Optional[int]:
    """Legacy integer-cent value for DB columns (``yes_ask`` etc.)."""
    value = _kalshi_field(market, name)
    return None if value is None else int(round(value * 100))


def kalshi_volume(market: dict, name: str = "volume") -> Optional[float]:
    """Volume from ``<name>_fp`` (fixed-point string) or legacy ``<name>``."""
    value = to_float(market.get(f"{name}_fp"))
    return value if value is not None else to_float(market.get(name))


def _level_price(level: Any) -> Optional[float]:
    if isinstance(level, dict):
        return to_float(level.get("price"))
    if isinstance(level, (list, tuple)) and level:
        return to_float(level[0])
    return None


def best_ask(levels: Iterable[Any]) -> Optional[float]:
    prices = [p for p in (_level_price(lv) for lv in levels or []) if p is not None]
    return min(prices) if prices else None


def best_bid(levels: Iterable[Any]) -> Optional[float]:
    prices = [p for p in (_level_price(lv) for lv in levels or []) if p is not None]
    return max(prices) if prices else None


_CENT_FIELDS = ("yes_bid", "yes_ask", "no_bid", "no_ask", "last_price",
                "previous_yes_bid", "previous_yes_ask", "previous_price")
_COUNT_FIELDS = ("volume", "volume_24h", "open_interest")


def kalshi_db_fields(market: dict) -> dict:
    """Legacy kalshi_markets column values (cents / counts) from either API shape."""
    out: dict = {name: kalshi_cents(market, name) for name in _CENT_FIELDS}
    out.update({name: kalshi_volume(market, name) for name in _COUNT_FIELDS})
    liquidity = to_float(market.get("liquidity_dollars"))
    out["liquidity"] = (int(round(liquidity * 100)) if liquidity is not None
                        else to_float(market.get("liquidity")))
    return out
