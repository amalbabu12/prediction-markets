"""Taker fee models for both platforms.

Kalshi: fee per order = ceil_to_cent(0.07 x contracts x P x (1 - P)).
Polymarket: most markets charge 0; fee-enabled markets publish
``fee_rate_bps``. We approximate fee per share as
``fee_rate_bps / 10_000 x min(P, 1 - P)``, which matches the shape of the
published schedule (highest at 50c, zero at the edges).
"""
from __future__ import annotations

import math

KALSHI_TAKER_RATE = 0.07
DEFAULT_CONTRACTS = 100


def kalshi_taker_fee(price: float, contracts: int = DEFAULT_CONTRACTS) -> float:
    """Total dollars of fee for buying ``contracts`` at ``price``."""
    if contracts <= 0 or not 0.0 < price < 1.0:
        return 0.0
    raw = KALSHI_TAKER_RATE * contracts * price * (1.0 - price)
    return math.ceil(round(raw * 100, 9)) / 100.0


def polymarket_taker_fee(price: float, fee_rate_bps: float = 0.0,
                         contracts: int = DEFAULT_CONTRACTS) -> float:
    if contracts <= 0 or fee_rate_bps <= 0 or not 0.0 < price < 1.0:
        return 0.0
    return contracts * (fee_rate_bps / 10_000.0) * min(price, 1.0 - price)


def fee_per_contract(platform: str, price: float, fee_rate_bps: float = 0.0,
                     contracts: int = DEFAULT_CONTRACTS) -> float:
    """Fee for one contract, amortised over an order of ``contracts``."""
    if platform == "kalshi":
        total = kalshi_taker_fee(price, contracts)
    elif platform == "polymarket":
        total = polymarket_taker_fee(price, fee_rate_bps, contracts)
    else:
        raise ValueError(f"unknown platform: {platform}")
    return total / contracts
