"""Same-venue arbitrage scans, all from the venue's own market structure (no LLM).

1. NO-set: in a mutually exclusive event at most one market resolves YES, so
   buying NO on any k of its markets pays at least k - 1. Profit per set =
   sum(1 - no_ask_i - fee_i) - 1 over the chosen legs, so the best subset is
   every leg whose term is positive. Exact even if the outcome list is not
   exhaustive. (YES-sets need exhaustiveness, which neither venue guarantees,
   so they are not traded.)
2. Ladder (Kalshi): two markets of one event with strike_type greater /
   greater_or_equal; the higher floor implies the lower one. Buying YES on
   the lower and NO on the higher pays at least 1. Mirrored for less / less_or_equal.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

import requests

from arb.fees import fee_per_contract
from arb.pricing import to_float

log = logging.getLogger("paper.intra")
GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/events"
FeeFn = Callable[[str, float], float]   # (market_id, price) -> fee per contract


@dataclass(frozen=True)
class Leg:
    market_id: str        # Kalshi ticker or Polymarket condition id
    side: str             # "yes" | "no"
    ask: float            # top-of-book ask for that side
    token: str = ""       # Polymarket token bought ("" on Kalshi)
    token_yes: str = ""   # Polymarket YES token, for settlement
    fee_bps: float = 0.0
    label: str = ""


@dataclass(frozen=True)
class Opportunity:
    kind: str             # "no_set" | "ladder"
    venue: str            # "kalshi" | "polymarket"
    event_id: str
    title: str
    legs: tuple[Leg, ...]
    min_payout: float     # guaranteed dollars per set
    quote_edge: float     # per set, after fees, at top of book
    extra: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.venue}:{self.event_id}:" + ",".join(
            f"{l.market_id}/{l.side}" for l in self.legs)


def leg_fee(venue: str, leg: Leg, price: float, contracts: int = 100) -> float:
    return fee_per_contract(venue, price, leg.fee_bps, contracts)


def no_set(venue: str, event_id: str, title: str, legs: Iterable[Leg]) -> Optional[Opportunity]:
    """Best NO-set from candidate NO legs of one mutually exclusive event."""
    chosen = [l for l in legs if 0 < l.ask < 1 and 1 - l.ask - leg_fee(venue, l, l.ask) > 0]
    if len(chosen) < 2:
        return None
    cost = sum(l.ask + leg_fee(venue, l, l.ask) for l in chosen)
    edge = (len(chosen) - 1) - cost
    return Opportunity("no_set", venue, event_id, title, tuple(chosen), len(chosen) - 1.0,
                       round(edge, 5))


# ── Kalshi ──────────────────────────────────────────────────────────────────

def kalshi_events(client, max_pages: int = 200) -> list[dict]:
    out, cursor = [], None
    for _ in range(max_pages):
        params = {"status": "open", "with_nested_markets": "true", "limit": 200}
        if cursor:
            params["cursor"] = cursor
        data = client._get("/events", params)
        out.extend(e for e in data.get("events", [])
                   if not str(e.get("event_ticker", "")).startswith("KXMV"))
        cursor = data.get("cursor")
        if not cursor:
            break
    return out


def _active(markets: list[dict]) -> list[dict]:
    return [m for m in markets if m.get("status") in ("active", "open", None)]


def kalshi_opportunities(event: dict) -> list[Opportunity]:
    markets = _active(event.get("markets") or [])
    eid, title = event.get("event_ticker", ""), event.get("title", "")
    out: list[Opportunity] = []
    if event.get("mutually_exclusive") and len(markets) >= 2:
        legs = [Leg(m["ticker"], "no", to_float(m.get("no_ask_dollars")) or 0.0,
                    label=m.get("yes_sub_title") or m["ticker"]) for m in markets]
        opp = no_set("kalshi", eid, title, legs)
        if opp:
            out.append(opp)
    out.extend(kalshi_ladders(eid, title, markets))
    return out


_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def rules_template(m: dict, strike: float) -> str:
    """Resolution rules with only the market's own strike blanked (numbers within
    1 of it, e.g. "100+" for floor 99.5). Rungs of one ladder then match exactly;
    a different player, stat, game or deadline year does not."""
    def blank(match: re.Match) -> str:
        value = to_float(match.group(0).replace(",", ""))
        return "#" if value is not None and abs(value - strike) <= 1 else match.group(0)
    return _NUMBER.sub(blank, " ".join((m.get("rules_primary") or "").split()))


def _one_sided_strike(m: dict) -> float | None:
    """The strike of a pure threshold market; None for ranges or exact values
    (some "less" markets are really "exactly N", with floor == cap)."""
    kind, lo, hi = m.get("strike_type"), to_float(m.get("floor_strike")), to_float(m.get("cap_strike"))
    if kind in ("greater", "greater_or_equal") and lo is not None and hi is None:
        return lo
    if kind in ("less", "less_or_equal") and hi is not None and lo is None:
        return hi
    return None


def kalshi_ladders(eid: str, title: str, markets: list[dict]) -> list[Opportunity]:
    """Adjacent-strike implication pairs: same event, strike type and rules template."""
    groups: dict[tuple[str, str], list[tuple[float, dict]]] = {}
    for m in markets:
        strike = _one_sided_strike(m)
        if strike is not None and m.get("rules_primary"):
            groups.setdefault((m["strike_type"], rules_template(m, strike)), []).append((strike, m))
    out = []
    for (kind, _), group in groups.items():
        rungs = sorted(group, key=lambda r: r[0])
        for (s1, m1), (s2, m2) in zip(rungs, rungs[1:]):
            if s1 == s2:
                continue
            # "greater": X > s2 implies X > s1, so buy YES on s1 (looser) + NO on s2 (stricter).
            loose, strict = (m1, m2) if kind.startswith("greater") else (m2, m1)
            ya, na = to_float(loose.get("yes_ask_dollars")), to_float(strict.get("no_ask_dollars"))
            if not (ya and na and 0 < ya < 1 and 0 < na < 1):
                continue
            legs = (Leg(loose["ticker"], "yes", ya, label=loose.get("yes_sub_title") or ""),
                    Leg(strict["ticker"], "no", na, label=strict.get("yes_sub_title") or ""))
            edge = 1 - sum(l.ask + leg_fee("kalshi", l, l.ask) for l in legs)
            out.append(Opportunity("ladder", "kalshi", eid, title, legs, 1.0, round(edge, 5),
                                   {"strike_type": kind, "strikes": [s1, s2]}))
    return out


# ── Polymarket ──────────────────────────────────────────────────────────────

def poly_events(session: requests.Session, max_pages: int = 20) -> list[dict]:
    """Active neg-risk (mutually exclusive) events, most traded first."""
    out = []
    for page in range(max_pages):
        r = session.get(GAMMA_EVENTS_URL, params={
            "active": "true", "closed": "false", "order": "volume24hr", "ascending": "false",
            "limit": 100, "offset": page * 100}, timeout=60)
        if r.status_code == 422:
            break
        r.raise_for_status()
        rows = r.json()
        if not rows:
            break
        out.extend(e for e in rows if e.get("negRisk") or e.get("enableNegRisk"))
    return out


def _poly_fee_bps(m: dict) -> float:
    if not m.get("feesEnabled"):
        return 0.0
    return float((m.get("feeSchedule") or {}).get("rate") or 0) * 10_000


def poly_opportunities(event: dict) -> list[Opportunity]:
    legs = []
    for m in event.get("markets") or []:
        if m.get("closed") or not m.get("active", True) or not m.get("enableOrderBook", True):
            continue
        try:
            tokens = json.loads(m.get("clobTokenIds") or "[]")
        except ValueError:
            continue
        bid = to_float(m.get("bestBid"))
        if len(tokens) != 2 or not bid:
            continue
        legs.append(Leg(m["conditionId"], "no", round(1 - bid, 4), token=tokens[1],
                        token_yes=tokens[0], fee_bps=_poly_fee_bps(m),
                        label=m.get("groupItemTitle") or m.get("question", "")))
    opp = no_set("polymarket", str(event.get("id")), event.get("title", ""), legs)
    return [opp] if opp else []
