"""Decide what a paper trade would have filled at, given both books."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from paper.books import Levels, vwap

SIZES = (10, 25, 50, 100, 250, 500, 1000)
MIN_NET_EDGE = 0.01   # per contract, after fees, at the chosen size


@dataclass(frozen=True)
class Fill:
    contracts: int
    price_a: float
    price_b: float
    fees: float          # per contract
    net_edge: float      # per contract

    @property
    def cost(self) -> float:
        return self.contracts * (self.price_a + self.price_b + self.fees)

    @property
    def profit(self) -> float:
        return self.contracts * self.net_edge


def size_ladder(asks_a: Levels, asks_b: Levels,
                fee_fn: Callable[[str, float, int], float]) -> list[Fill]:
    """Net edge at each size both books can fully fill."""
    out = []
    for n in SIZES:
        pa, pb = vwap(asks_a, n), vwap(asks_b, n)
        if pa is None or pb is None:
            break
        fees = fee_fn("a", pa, n) + fee_fn("b", pb, n)
        out.append(Fill(n, round(pa, 4), round(pb, 4), round(fees, 5), round(1 - pa - pb - fees, 5)))
    return out


def best_fill(ladder: list[Fill], min_edge: float = MIN_NET_EDGE) -> Optional[Fill]:
    """Most total profit among sizes that still clear ``min_edge`` per contract."""
    ok = [f for f in ladder if f.net_edge >= min_edge]
    return max(ok, key=lambda f: f.profit) if ok else None
