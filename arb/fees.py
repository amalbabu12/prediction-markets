"""Taker fee models for both platforms.

Kalshi: fee per order = ceil_to_cent(0.07 x contracts x P x (1 - P)).
Polymarket (docs.polymarket.com/trading/fees): taker fee =
C x rate x P x (1 - P), rounded to 5 dp, on markets with ``feesEnabled``;
``feeSchedule.rate`` is e.g. 0.05 (sports, politics, finance) or 0.01
(crypto, culture, economics). We carry it as basis points (rate x 10_000).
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
    return round(contracts * (fee_rate_bps / 10_000.0) * price * (1.0 - price), 5)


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
