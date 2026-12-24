"""Stage 3: fetch resolutions and price history for labelled pairs.

Kalshi: settled markets move to ``/historical/markets/{ticker}``; candles are
hourly with ``yes_bid`` / ``yes_ask`` OHLC (dollar strings, or cents on older
payloads). Polymarket: winners from CLOB ``/markets/{condition_id}``; prices
from the Data API v2 ``/prices-history`` (CLOB price history was retired in
2026; older markets only keep 4-hour buckets).

Only pairs that at least one labeler called something other than
``unrelated`` are fetched, unless ``--all`` is given. Resumable via fetch_log.

    python -m history.backfill
"""
from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Optional

import requests

import config
from arb.pricing import to_float
from clients.kalshi import KalshiClient
from history.db import DEFAULT_PATH, connect

log = logging.getLogger("history.backfill")

POLY_HISTORY_URL = "https://data-api.polymarket.com/v2/prices-history"
CLOB_MARKET_URL = "https://clob.polymarket.com/markets/{cid}"
GAMMA_MARKETS_URL = "https://gamma-api.polymarket.com/markets"
LOOKBACK_DAYS = 30
POLY_BUCKETS = (3600, 14400, 86400)


def _ts(value: Optional[str]) -> Optional[int]:
    if not value:
        return None
    try:
        return int(datetime.fromisoformat(value.replace("Z", "+00:00").replace(" ", "T")).timestamp())
    except ValueError:
        return None


def _price(value) -> Optional[float]:
    """Candle price as dollars; older payloads used integer cents."""
    p = to_float(value)
    if p is None:
        return None
    return p / 100.0 if p > 1.0 else p


# ── Kalshi ──────────────────────────────────────────────────────────────────

def kalshi_market(client: KalshiClient, ticker: str) -> tuple[dict, bool]:
    """Return (market, is_historical). Raises if neither endpoint has it."""
    try:
        return client._get(f"/historical/markets/{ticker}", {}).get("market", {}), True
    except Exception:
        return client._get(f"/markets/{ticker}", {}).get("market", {}), False


def kalshi_candles(client: KalshiClient, market: dict, historical: bool,
                   start: int, end: int) -> list[tuple]:
    ticker = market["ticker"]
    params = {"start_ts": start, "end_ts": end, "period_interval": 60}
    if historical:
        path = f"/historical/markets/{ticker}/candlesticks"
    else:
        series = market.get("series_ticker") or market.get("event_ticker", "").split("-")[0]
        path = f"/series/{series}/markets/{ticker}/candlesticks"
    candles = client._get(path, params).get("candlesticks", [])
    rows = []
    for c in candles:
        rows.append((ticker, int(c["end_period_ts"]),
                     _price((c.get("yes_bid") or {}).get("close")),
                     _price((c.get("yes_ask") or {}).get("close")),
                     to_float(c.get("volume_fp", c.get("volume")))))
    return rows


def backfill_kalshi(conn, client: KalshiClient, ticker: str, close: Optional[str]) -> None:
    try:
        market, hist = kalshi_market(client, ticker)
        result = market.get("result") if market.get("result") in ("yes", "no") else None
        conn.execute("INSERT OR REPLACE INTO resolutions (platform, market_id, result) VALUES ('kalshi',?,?)",
                     (ticker, result))
        end = _ts(market.get("close_time")) or _ts(close) or int(time.time())
        rows = kalshi_candles(client, market, hist, end - LOOKBACK_DAYS * 86400, end)
        conn.executemany("INSERT OR REPLACE INTO kalshi_bars VALUES (?,?,?,?,?)", rows)
        status = None if result else f"unresolved:{market.get('status')}"  # retried next run
        conn.execute("INSERT OR REPLACE INTO fetch_log VALUES ('kalshi_bars',?,?,?)", (ticker, len(rows), status))
    except Exception as exc:  # recorded, so a bad ticker never blocks the run
        log.warning("kalshi %s: %s", ticker, exc)
        conn.execute("INSERT OR REPLACE INTO fetch_log VALUES ('kalshi_bars',?,0,?)", (ticker, str(exc)[:300]))
    conn.commit()


# ── Polymarket ──────────────────────────────────────────────────────────────

def poly_resolution(session: requests.Session, cid: str, token_yes: str) -> Optional[str]:
    """'yes' if the token we treat as YES won, 'no' if another token won, None if
    unresolved. Matched by token id, since outcome labels can be Up/Down, team
    names, Over/Under and so on."""
    r = session.get(CLOB_MARKET_URL.format(cid=cid), timeout=30)
    r.raise_for_status()
    winners = [str(t.get("token_id")) for t in r.json().get("tokens", []) if t.get("winner")]
    if not winners:
        return None
    return "yes" if str(token_yes) in winners else "no"


def poly_history(session: requests.Session, token: str) -> tuple[list[tuple], int]:
    """Finest bucket size that returns data; (rows, bucket_s)."""
    for bucket in POLY_BUCKETS:
        r = session.get(POLY_HISTORY_URL, params={"token_id": token, "interval": "max",
                                                  "bucket_seconds": bucket, "limit": 10000}, timeout=60)
        if r.status_code == 400:
            continue
        r.raise_for_status()
        data = r.json().get("data", [])
        if data:
            return [(token, int(d["timestamp"]), to_float(d["price"]), bucket) for d in data], bucket
    return [], 0


def fetch_poly(cid: str, token: str) -> tuple:
    """Network part only (thread-safe); returns values to write."""
    s = requests.Session()
    try:
        result = poly_resolution(s, cid, token)
        rows, _ = poly_history(s, token)
        return cid, token, result, rows, None
    except Exception as exc:
        return cid, token, None, [], str(exc)[:300]


def store_poly(conn, fetched: tuple) -> None:
    cid, token, result, rows, err = fetched
    if err:
        log.warning("poly %s: %s", cid, err)
    else:
        conn.execute("INSERT OR REPLACE INTO resolutions (platform, market_id, result) VALUES ('polymarket',?,?)",
                     (cid, result))
        conn.executemany("INSERT OR REPLACE INTO poly_bars VALUES (?,?,?,?)", rows)
    if not err and result is None:
        err = "unresolved"  # retried on the next run
    conn.execute("INSERT OR REPLACE INTO fetch_log VALUES ('poly_bars',?,?,?)", (cid, len(rows), err))
    conn.commit()


def fee_bps_from_gamma(market: dict) -> float:
    """Taker fee rate in bps from a Gamma market (0 when fees are disabled)."""
    if not market.get("feesEnabled"):
        return 0.0
    rate = to_float((market.get("feeSchedule") or {}).get("rate"))
    return (rate or 0.0) * 10_000


def backfill_poly_fees(conn, session: requests.Session, batch: int = 50) -> int:
    """Fill resolutions.fee_rate_bps for Polymarket markets that lack it."""
    cids = [r[0] for r in conn.execute(
        "SELECT market_id FROM resolutions WHERE platform='polymarket' AND fee_rate_bps IS NULL")]
    n = 0
    for i in range(0, len(cids), batch):
        chunk = cids[i:i + batch]
        params = [("closed", "true"), ("limit", str(batch))] + [("condition_ids", c) for c in chunk]
        try:
            r = session.get(GAMMA_MARKETS_URL, params=params, timeout=60)
            r.raise_for_status()
        except Exception as exc:
            log.warning("gamma fee lookup failed: %s", exc)
            continue
        for m in r.json():
            n += conn.execute("UPDATE resolutions SET fee_rate_bps=? WHERE platform='polymarket' AND market_id=?",
                              (fee_bps_from_gamma(m), m.get("conditionId"))).rowcount
        conn.commit()
    return n


# ── Driver ──────────────────────────────────────────────────────────────────

def targets(conn, fetch_all: bool) -> tuple[list[tuple], list[tuple]]:
    where = "" if fetch_all else (
        "WHERE p.id IN (SELECT pair_id FROM labels WHERE relation != 'unrelated')")
    rows = conn.execute(f"""SELECT DISTINCT p.kalshi_ticker, p.kalshi_close, p.poly_cid, p.poly_token_yes
                            FROM pairs p {where}""").fetchall()
    done_k = {r[0] for r in conn.execute("SELECT market_id FROM fetch_log WHERE kind='kalshi_bars' AND error IS NULL")}
    done_p = {r[0] for r in conn.execute("SELECT market_id FROM fetch_log WHERE kind='poly_bars' AND error IS NULL")}
    kalshi = sorted({(t, c) for t, c, _, _ in rows if t not in done_k})
    poly = sorted({(cid, tok) for _, _, cid, tok in rows if cid not in done_p and tok})
    return kalshi, poly


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DEFAULT_PATH)
    ap.add_argument("--all", action="store_true", help="fetch every candidate pair, not just labelled ones")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    conn = connect(args.db)
    kalshi, poly = targets(conn, args.all)
    log.info("to fetch: kalshi=%d poly=%d", len(kalshi), len(poly))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, fetched in enumerate(pool.map(lambda x: fetch_poly(*x), poly), start=1):
            store_poly(conn, fetched)
            if i % 100 == 0:
                log.info("poly %d/%d", i, len(poly))

    log.info("polymarket fee schedules filled: %d", backfill_poly_fees(conn, requests.Session()))

    client = KalshiClient(api_key_id=config.KALSHI_API_KEY_ID,
                          private_key_pem=config.KALSHI_PRIVATE_KEY, rate_limit=config.KALSHI_RATE_LIMIT)
    for i, (ticker, close) in enumerate(kalshi, start=1):
        backfill_kalshi(conn, client, ticker, close)
        if i % 100 == 0:
            log.info("kalshi %d/%d", i, len(kalshi))
    log.info("backfill complete")


if __name__ == "__main__":
    main()
