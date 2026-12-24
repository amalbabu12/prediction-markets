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


@dataclass(frozen=True)
class SetFill:
    """Fill for a multi-leg same-venue set (NO-set or ladder)."""
    contracts: int
    prices: tuple[float, ...]     # VWAP per leg
    fees: float                   # per set
    cost_per_set: float           # sum(prices) + fees
    min_payout: float             # guaranteed per set
    net_edge: float               # min_payout - cost_per_set

    @property
    def cost(self) -> float:
        return self.contracts * self.cost_per_set

    @property
    def profit(self) -> float:
        return self.contracts * self.net_edge

    @property
    def return_on_capital(self) -> float:
        return self.net_edge / self.cost_per_set if self.cost_per_set else 0.0


def set_ladder(asks: list[Levels], fee_fns: list[Callable[[float, int], float]],
               min_payout: float) -> list[SetFill]:
    """Net edge per set at each size every leg's book can fully fill."""
    out = []
    for n in SIZES:
        prices = [vwap(a, n) for a in asks]
        if any(p is None for p in prices):
            break
        fees = sum(f(p, n) for f, p in zip(fee_fns, prices, strict=True))
        cost = sum(prices) + fees
        out.append(SetFill(n, tuple(round(p, 4) for p in prices), round(fees, 5), round(cost, 5),
                           min_payout, round(min_payout - cost, 5)))
    return out


def best_set_fill(ladder: list[SetFill], min_edge: float = MIN_NET_EDGE,
                  min_roc: float = 0.005) -> Optional[SetFill]:
    ok = [f for f in ladder if f.net_edge >= min_edge and f.return_on_capital >= min_roc]
    return max(ok, key=lambda f: f.profit) if ok else None
