"""Polymarket trade history -> hourly bars.

The data-api /v2/prices-history buckets turned out to be unusable for
backtesting: older markets only return 4h buckets, and thin markets report
the 0.50 launch placeholder for days while real trades print at 0.96. This
module rebuilds Polymarket prices from executed trades instead, so every
backtest entry is backed by a trade in the same hour.

Usage:
    python -m history.trades            # trades for every labelled pair
    python -m history.trades --all      # every candidate pair
"""
from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable, Optional

import requests

from arb.pricing import to_float
from history.db import DEFAULT_PATH, connect

log = logging.getLogger(__name__)

TRADES_URL = "https://data-api.polymarket.com/v2/trades"
PAGE_LIMIT = 500
MAX_PAGES = 40        # 20k trades per market; newest first, so very old trades may be cut
HOUR = 3600


def fetch_trades(session: requests.Session, cid: str,
                 max_pages: int = MAX_PAGES) -> tuple[list[dict], bool]:
    """All trades for a market (newest first) and whether the cap cut it short."""
    out: list[dict] = []
    cursor: Optional[str] = None
    for _ in range(max_pages):
        params = {"condition": cid, "limit": PAGE_LIMIT}
        if cursor:
            params["cursor"] = cursor
        r = session.get(TRADES_URL, params=params, timeout=60)
        r.raise_for_status()
        body = r.json()
        out.extend(body.get("data") or [])
        page = body.get("pagination") or {}
        cursor = page.get("next_cursor")
        if not page.get("has_more") or not cursor:
            return out, False
    return out, True


def yes_price(trade: dict, token_yes: str) -> Optional[float]:
    """The trade's price expressed as the YES token's price."""
    price = to_float(trade.get("price"))
    if price is None or not 0.0 < price < 1.0:
        return None
    return price if str(trade.get("token_id")) == str(token_yes) else 1.0 - price


def hourly_bars(trades: Iterable[dict], token_yes: str) -> list[tuple]:
    """(token_id, hour_start, last_price, vwap, volume_usd, n_trades) rows."""
    buckets: dict[int, list[tuple[int, float, float]]] = {}
    for t in trades:
        p = yes_price(t, token_yes)
        ts = int(to_float(t.get("timestamp")) or 0)
        size = to_float(t.get("size")) or 0.0
        if p is None or ts <= 0:
            continue
        buckets.setdefault(ts - ts % HOUR, []).append((ts, p, size))
    rows = []
    for hour, items in sorted(buckets.items()):
        items.sort()
        shares = sum(s for _, _, s in items)
        vwap = sum(p * s for _, p, s in items) / shares if shares else items[-1][1]
        # volume in dollars actually paid, whichever side was traded
        volume = sum(s * p for _, p, s in items)
        rows.append((token_yes, hour, items[-1][1], round(vwap, 6), round(volume, 2), len(items)))
    return rows


def backfill_market(session: requests.Session, cid: str, token_yes: str) -> tuple:
    try:
        trades, truncated = fetch_trades(session, cid)
        return cid, hourly_bars(trades, token_yes), ("truncated" if truncated else None)
    except Exception as exc:
        return cid, [], str(exc)[:300]


def store(conn, cid: str, token_yes: str, bars: list[tuple], error: Optional[str]) -> None:
    conn.execute("DELETE FROM poly_trade_bars WHERE token_id=?", (token_yes,))
    conn.executemany("INSERT INTO poly_trade_bars VALUES (?,?,?,?,?,?)", bars)
    conn.execute("INSERT OR REPLACE INTO fetch_log (kind, market_id, n_rows, error) VALUES (?,?,?,?)",
                 ("poly_trades", cid, len(bars), error))
    conn.commit()


def targets(conn, fetch_all: bool) -> list[tuple[str, str]]:
    where = "" if fetch_all else (
        "WHERE p.id IN (SELECT pair_id FROM labels WHERE relation != 'unrelated')")
    rows = conn.execute(f"""SELECT DISTINCT p.poly_cid, p.poly_token_yes FROM pairs p {where}""").fetchall()
    done = {r[0] for r in conn.execute(
        "SELECT market_id FROM fetch_log WHERE kind='poly_trades' AND (error IS NULL OR error='truncated')")}
    return [(c, t) for c, t in rows if c not in done and t]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DEFAULT_PATH)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    conn = connect(args.db)
    todo = targets(conn, args.all)
    log.info("polymarket trade history for %d markets", len(todo))
    session = requests.Session()
    tokens = dict(todo)
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(backfill_market, session, c, t) for c, t in todo]
        for i, f in enumerate(futures, 1):
            cid, bars, err = f.result()
            store(conn, cid, tokens[cid], bars, err)
            if err and err != "truncated":
                log.warning("%s: %s", cid, err)
            if i % 50 == 0:
                log.info("trades %d/%d", i, len(todo))
    log.info("trade backfill complete")


if __name__ == "__main__":
    main()
