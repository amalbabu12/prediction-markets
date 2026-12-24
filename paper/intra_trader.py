"""Paper trader for same-venue sets: scan every --minutes, depth-check anything
with a positive quoted edge, record fills, settle when every leg resolves.

    python -m paper.intra_trader              # run forever
    python -m paper.intra_trader --once       # one scan, for testing
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict

import requests

import config
from arb.fees import fee_per_contract
from clients.kalshi import KalshiClient
from history.backfill import kalshi_market, poly_resolution
from paper import books, store
from paper import intra_scan as scan
from paper.fills import best_set_fill, set_ladder

log = logging.getLogger("paper.intra")
NEAR_EDGE = -0.01     # within 1c of breakeven counts as "near" in scan stats


class IntraTrader:
    def __init__(self, kalshi: KalshiClient, conn, session: requests.Session | None = None,
                 min_edge: float = 0.01, min_roc: float = 0.005):
        self._kalshi, self._conn = kalshi, conn
        self._session = session or requests.Session()
        self._min_edge, self._min_roc = min_edge, min_roc

    # ── scanning ────────────────────────────────────────────────────────────
    def scan(self) -> list[scan.Opportunity]:
        opps: list[scan.Opportunity] = []
        try:
            opps += [o for e in scan.kalshi_events(self._kalshi) for o in scan.kalshi_opportunities(e)]
        except Exception as exc:
            log.warning("kalshi scan failed: %s", exc)
        try:
            opps += [o for e in scan.poly_events(self._session) for o in scan.poly_opportunities(e)]
        except Exception as exc:
            log.warning("polymarket scan failed: %s", exc)
        self._record_scan(opps)
        return opps

    def _record_scan(self, opps: list[scan.Opportunity]) -> None:
        groups: dict[tuple[str, str], list[float]] = {}
        for o in opps:
            groups.setdefault((o.venue, o.kind), []).append(o.quote_edge)
        ts = store.now_iso()
        self._conn.executemany(
            "INSERT INTO intra_scans (ts, venue, kind, evaluated, positive, near, best_edge) VALUES (?,?,?,?,?,?,?)",
            [(ts, v, k, len(e), sum(x > 0 for x in e), sum(NEAR_EDGE < x <= 0 for x in e), max(e))
             for (v, k), e in groups.items()])
        self._conn.commit()

    # ── depth check + paper fill ────────────────────────────────────────────
    def _asks(self, opp: scan.Opportunity) -> list[books.Levels]:
        if opp.venue == "kalshi":
            return [books.fetch_kalshi(self._kalshi, l.market_id)[l.side] for l in opp.legs]
        return [books.fetch_poly(self._session, l.token) for l in opp.legs]

    def _fee_fns(self, opp: scan.Opportunity):
        return [lambda p, n, leg=leg: fee_per_contract(opp.venue, p, leg.fee_bps, n) for leg in opp.legs]

    def check(self, opp: scan.Opportunity) -> bool:
        if self._conn.execute("SELECT 1 FROM intra_trades WHERE opp_key=?", (opp.key,)).fetchone():
            return False
        ladder = set_ladder(self._asks(opp), self._fee_fns(opp), opp.min_payout)
        fill = best_set_fill(ladder, self._min_edge, self._min_roc)
        reason = None if fill else ("books too thin" if not ladder else "edge/return too small at depth")
        self._conn.execute(
            "INSERT INTO intra_checks (ts, opp_key, quote_edge, ladder, filled, reason) VALUES (?,?,?,?,?,?)",
            (store.now_iso(), opp.key, opp.quote_edge, json.dumps([asdict(f) for f in ladder]),
             int(fill is not None), reason))
        if fill:
            legs = [dict(asdict(l), price=p) for l, p in zip(opp.legs, fill.prices, strict=True)]
            self._conn.execute(
                """INSERT INTO intra_trades (opened_at, opp_key, kind, venue, event_id, title, legs, contracts,
                   cost_per_set, min_payout, net_edge, cost) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (store.now_iso(), opp.key, opp.kind, opp.venue, opp.event_id, opp.title, json.dumps(legs),
                 fill.contracts, fill.cost_per_set, fill.min_payout, fill.net_edge, round(fill.cost, 4)))
            log.info("PAPER OPEN %s %s %s x%d edge/set %.3f roc %.2f%% profit $%.2f",
                     opp.venue, opp.kind, opp.title[:50], fill.contracts, fill.net_edge,
                     100 * fill.return_on_capital, fill.profit)
        self._conn.commit()
        return fill is not None

    def run_once(self) -> int:
        opps = self.scan()
        opened = 0
        for o in sorted((o for o in opps if o.quote_edge > 0), key=lambda o: -o.quote_edge):
            try:
                opened += self.check(o)
            except Exception as exc:
                log.warning("depth check failed for %s: %s", o.key, exc)
        log.info("scan: %d evaluated, %d positive at quote, %d opened",
                 len(opps), sum(o.quote_edge > 0 for o in opps), opened)
        return opened

    # ── settlement ──────────────────────────────────────────────────────────
    def _leg_result(self, venue: str, leg: dict) -> str | None:
        if venue == "kalshi":
            market, _ = kalshi_market(self._kalshi, leg["market_id"])
            r = (market.get("result") or "").lower()
            return r if r in ("yes", "no", "void") else None
        return poly_resolution(self._session, leg["market_id"], leg["token_yes"])

    def settle_open(self) -> int:
        n = 0
        rows = self._conn.execute("SELECT id, venue, legs, contracts, cost FROM intra_trades WHERE status='open'").fetchall()
        for tid, venue, legs_json, contracts, cost in rows:
            legs = json.loads(legs_json)
            try:
                results = [self._leg_result(venue, l) for l in legs]
            except Exception as exc:
                log.warning("settle check failed for intra trade %s: %s", tid, exc)
                continue
            if any(r is None for r in results):
                continue
            if "void" in results:
                self._conn.execute("UPDATE intra_trades SET status='void', payout=?, pnl=0, settled_at=? WHERE id=?",
                                   (cost, store.now_iso(), tid))
            else:
                pay = contracts * sum(1.0 for l, r in zip(legs, results, strict=True) if l["side"] == r)
                self._conn.execute("UPDATE intra_trades SET status='settled', payout=?, pnl=?, settled_at=? WHERE id=?",
                                   (round(pay, 4), round(pay - cost, 4), store.now_iso(), tid))
                log.info("PAPER SETTLE intra %s payout $%.2f pnl $%.2f", tid, pay, pay - cost)
            self._conn.commit()
            n += 1
        return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-db", default=store.DEFAULT_PATH)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--min-edge", type=float, default=0.01, help="dollars per set")
    ap.add_argument("--min-roc", type=float, default=0.005, help="edge / cost per set")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    kalshi = KalshiClient(api_key_id=config.KALSHI_API_KEY_ID, private_key_pem=config.KALSHI_PRIVATE_KEY,
                          rate_limit=config.KALSHI_RATE_LIMIT)
    trader = IntraTrader(kalshi, store.connect(args.paper_db), min_edge=args.min_edge, min_roc=args.min_roc)
    while True:
        t0 = time.monotonic()
        try:
            trader.run_once()
            trader.settle_open()
        except Exception as exc:
            log.warning("intra loop error: %s", exc)
        if args.once:
            return
        time.sleep(max(0.0, args.minutes * 60 - (time.monotonic() - t0)))


if __name__ == "__main__":
    main()
