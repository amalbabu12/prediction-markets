"""Paper trader: the live watcher, with every alert re-priced against real
order-book depth on both venues and recorded as a paper position.

    python -m paper.trader                # run until stopped
    python -m paper.trader --hours 12

Only pairs labelled by the new relation pipeline (watched_pairs.relation set,
Kalshi on side A, Polymarket on side B) are watched. Positions are held to
settlement; ``settle_open`` checks results every --settle-minutes.
"""
from __future__ import annotations

import argparse
import logging
import threading
import time
from typing import Optional

import requests

import config
from arb.fees import fee_per_contract
from arb.relations import Arb, payout
from clients.kalshi import KalshiClient
from db.models import init_db
from detect_arbitrage import ArbitrageWatcher
from history.backfill import kalshi_market, poly_resolution
from paper import books, store
from paper.fills import best_fill, size_ladder

log = logging.getLogger("paper")
GAMMA_MARKETS_URL = "https://gamma-api.polymarket.com/markets"
UNKNOWN_FEE_BPS = 500.0
# Cross-venue edges this large have so far always been a rules mismatch or bad
# data (e.g. "trace counts" vs ">= 0.1 inch" snow markets). Logged, not traded.
MAX_BELIEVABLE_EDGE = 0.15


def is_paper_pair(pair: dict) -> bool:
    return bool(pair.get("relation")) and pair.get("platform_a") == "kalshi" \
        and pair.get("platform_b") == "polymarket"


class PaperTrader:
    def __init__(self, kalshi: KalshiClient, conn, session: Optional[requests.Session] = None):
        self._kalshi = kalshi
        self._conn = conn
        self._session = session or requests.Session()
        self._lock = threading.Lock()   # one alert at a time: sqlite + no double entries
        self._fee_bps: dict[str, float] = {}

    # ── fees ────────────────────────────────────────────────────────────────
    def poly_fee_bps(self, cid: str) -> float:
        if cid not in self._fee_bps:
            try:
                r = self._session.get(GAMMA_MARKETS_URL, params={"condition_ids": cid}, timeout=20)
                r.raise_for_status()
                rows = r.json()
                m = rows[0] if rows else {}
                rate = (m.get("feeSchedule") or {}).get("rate") if m.get("feesEnabled") else 0
                self._fee_bps[cid] = float(rate or 0) * 10_000 if m else UNKNOWN_FEE_BPS
            except Exception as exc:
                log.warning("fee lookup failed for %s: %s", cid, exc)
                return UNKNOWN_FEE_BPS
        return self._fee_bps[cid]

    # ── alert hook ──────────────────────────────────────────────────────────
    def on_alert(self, pair: dict, arb: Arb, prices: dict) -> None:
        if not is_paper_pair(pair):
            return
        with self._lock:
            if store.has_position(self._conn, pair["id_a"], pair["id_b"]):
                return
            if arb.net_edge > MAX_BELIEVABLE_EDGE:
                if not store.alerted_recently(self._conn, pair["id_a"], pair["id_b"], "edge too large"):
                    store.record_alert(self._conn, pair, arb, [], None, "edge too large to trust")
                    log.info("PAPER SKIP %s/%s: edge %.3f too large to trust",
                             pair["id_a"], pair["id_b"][:12], arb.net_edge)
                return
            asks_a = books.fetch_kalshi(self._kalshi, pair["id_a"])[arb.side_a]
            token = pair["token_id_b"] if arb.side_b == "yes" else pair["token_id_no_b"]
            asks_b = books.fetch_poly(self._session, token)
            bps = self.poly_fee_bps(pair["id_b"])

            def fee_fn(leg: str, price: float, n: int) -> float:
                if leg == "a":
                    return fee_per_contract("kalshi", price, 0.0, n)
                return fee_per_contract("polymarket", price, bps, n)

            ladder = size_ladder(asks_a, asks_b, fee_fn)
            fill = best_fill(ladder)
            reason = None if fill else ("books too thin" if not ladder else "edge gone at depth")
            alert_id = store.record_alert(self._conn, pair, arb, ladder, fill, reason)
            if fill:
                store.open_trade(self._conn, alert_id, pair, arb, fill)
                log.info("PAPER OPEN %s/%s %s+%s x%d @ %.3f+%.3f edge %.3f (profit $%.2f)",
                         pair["id_a"], pair["id_b"][:12], arb.side_a, arb.side_b, fill.contracts,
                         fill.price_a, fill.price_b, fill.net_edge, fill.profit)
            else:
                log.info("PAPER SKIP %s/%s: %s (top-of-book edge %.3f)",
                         pair["id_a"], pair["id_b"][:12], reason, arb.net_edge)

    # ── settlement ──────────────────────────────────────────────────────────
    def settle_open(self) -> int:
        n = 0
        for t in store.open_trades(self._conn):
            try:
                market, _ = kalshi_market(self._kalshi, t["id_a"])
                ra = (market.get("result") or "").lower() or None
                rb = poly_resolution(self._session, t["id_b"], t["token_b"])
            except Exception as exc:
                log.warning("settle check failed for trade %s: %s", t["id"], exc)
                continue
            if ra not in ("yes", "no") or rb is None:
                if ra in ("void", "scalar") or market.get("status") == "voided":
                    store.settle(self._conn, t["id"], "void", ra, rb, t["cost"], 0.0)
                    n += 1
                continue
            arb = Arb(t["side_a"], t["side_b"], t["price_a"], t["price_b"], t["fees"])
            pay = payout(arb, ra, rb) * t["contracts"]
            store.settle(self._conn, t["id"], "settled", ra, rb, round(pay, 4),
                         round(pay - t["cost"], 4))
            log.info("PAPER SETTLE trade %s: %s/%s payout $%.2f pnl $%.2f",
                     t["id"], ra, rb, pay, pay - t["cost"])
            n += 1
        return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="./data/markets.db")
    ap.add_argument("--paper-db", default=store.DEFAULT_PATH)
    ap.add_argument("--hours", type=float, default=0, help="0 = run forever")
    ap.add_argument("--spread", type=float, default=0.01,
                    help="top-of-book net edge that triggers a depth check")
    ap.add_argument("--settle-minutes", type=float, default=30)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    kalshi = KalshiClient(api_key_id=config.KALSHI_API_KEY_ID,
                          private_key_pem=config.KALSHI_PRIVATE_KEY,
                          rate_limit=config.KALSHI_RATE_LIMIT)
    trader = PaperTrader(kalshi, store.connect(args.paper_db))
    watcher = ArbitrageWatcher(sf=init_db(args.db), kalshi_client=kalshi,
                               spread_threshold=args.spread, sync_interval=120,
                               on_alert=trader.on_alert, pair_filter=is_paper_pair)
    deadline = time.monotonic() + args.hours * 3600 if args.hours else float("inf")

    def settle_loop():
        while time.monotonic() < deadline:
            try:
                trader.settle_open()
            except Exception as exc:
                log.warning("settle loop: %s", exc)
            time.sleep(args.settle_minutes * 60)

    threading.Thread(target=settle_loop, daemon=True, name="settle").start()
    log.info("paper trader started (spread trigger %.3f)", args.spread)
    watcher.run(deadline)


if __name__ == "__main__":
    main()
