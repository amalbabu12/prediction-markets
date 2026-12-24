"""Find currently open Kalshi<->Polymarket pairs, label them, and register
the related ones as watched pairs for the paper trader.

    python -m paper.discover --days 30
    python -m paper.discover --label-only --labeler v2:openai/gpt-oss-120b   # second opinion
    python -m paper.discover --promote-only

Pairs and labels live in data/live.db (same schema as data/history.db).
A pair is promoted only if every labeler that has seen it agrees on the
relation with confidence >= --min-confidence (the backtest showed two
agreeing models removed every wrong-direction implication).
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timedelta, timezone

import requests

import config
from arb.filters import is_matchable_kalshi_ticker
from arb.relations import Relation
from clients.kalshi import KalshiClient
from db.models import init_db
from history import labeler
from history.candidates import embed, match, yes_label
from history.db import connect

log = logging.getLogger("paper.discover")
LIVE_DB = "./data/live.db"
GAMMA_MARKETS_URL = "https://gamma-api.polymarket.com/markets"
MIN_POLY_VOLUME = 1000.0


def kalshi_open(client: KalshiClient, days: float, max_pages: int = 200,
                rules: dict | None = None) -> list[tuple]:
    """(ticker, question, close_time) for open, quoted, non-parlay markets.
    Fills ``rules`` (ticker -> resolution rules) when given."""
    max_close = int(time.time() + days * 86400)
    out, cursor = [], None
    for _ in range(max_pages):
        params = {"status": "open", "mve_filter": "exclude", "limit": 1000, "max_close_ts": max_close}
        if cursor:
            params["cursor"] = cursor
        data = client._get("/markets", params)
        for m in data.get("markets", []):
            t = m.get("ticker", "")
            if not is_matchable_kalshi_ticker(t) or not m.get("title"):
                continue
            if not (m.get("yes_ask_dollars") or m.get("yes_ask")):
                continue
            sub = m.get("yes_sub_title") or m.get("subtitle")
            q = f"{m['title']} — {sub}" if sub and sub not in m["title"] else m["title"]
            out.append((t, q.strip(), m.get("close_time")))
            if rules is not None:
                rules[t] = kalshi_rules_text(m)
        cursor = data.get("cursor")
        if not cursor:
            break
    return out


POLY_PAGE = 100  # Gamma caps page size at 100 regardless of ``limit``


def kalshi_rules_text(m: dict) -> str:
    return " ".join(x for x in (m.get("rules_primary"), m.get("rules_secondary")) if x)


def _gamma_pages(session, params: dict, max_pages: int):
    """Pages of one Gamma query; stops on an empty page or the offset cap (422)."""
    for page in range(max_pages):
        r = session.get(GAMMA_MARKETS_URL, params={**params, "limit": POLY_PAGE,
                                                   "offset": page * POLY_PAGE}, timeout=60)
        if r.status_code == 422:
            log.warning("gamma offset cap hit at %d for %s", page * POLY_PAGE, params)
            return
        r.raise_for_status()
        rows = r.json()
        if not rows:
            return
        yield rows


def poly_open(session: requests.Session, days: float, max_pages: int = 20) -> list[tuple]:
    """(cid, question, end, token_yes, token_no, yes_label) for liquid open markets.

    Queried one end-date day at a time so no window needs an offset beyond
    Gamma's ~2000-row cap."""
    now = datetime.now(timezone.utc)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    seen: dict[str, tuple] = {}
    for d in range(int(days) + 1):
        lo, hi = now + timedelta(days=d), now + timedelta(days=d + 1)
        params = {"active": "true", "closed": "false", "volume_num_min": MIN_POLY_VOLUME,
                  "end_date_min": lo.strftime(fmt), "end_date_max": hi.strftime(fmt)}
        for rows in _gamma_pages(session, params, max_pages):
            for m in rows:
                try:
                    tokens = json.loads(m.get("clobTokenIds") or "[]")
                except ValueError:
                    continue
                if len(tokens) != 2 or not m.get("enableOrderBook") or not m.get("question"):
                    continue
                seen[m["conditionId"]] = (m["conditionId"], m["question"], m.get("endDate"),
                                          tokens[0], tokens[1], yes_label(m.get("outcomes")),
                                          m.get("description") or "")
    return list(seen.values())


def discover(days: float, db_path: str) -> int:
    client = KalshiClient(api_key_id=config.KALSHI_API_KEY_ID,
                          private_key_pem=config.KALSHI_PRIVATE_KEY,
                          rate_limit=config.KALSHI_RATE_LIMIT)
    k_rules: dict[str, str] = {}
    kalshi = kalshi_open(client, days, rules=k_rules)
    poly = poly_open(requests.Session(), days)
    log.info("open pools: kalshi=%d poly=%d", len(kalshi), len(poly))
    if not kalshi or not poly:
        return 0
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    uniq = sorted({q for _, q, _ in kalshi})
    pos = {q: i for i, q in enumerate(uniq)}
    k_emb = embed(uniq, model)[[pos[q] for _, q, _ in kalshi]]
    p_emb = embed([p[1] for p in poly], model)
    pairs = match(kalshi, [p[:5] for p in poly], k_emb, p_emb)
    labels = {p[0]: p[5] for p in poly}
    p_rules = {p[0]: p[6] for p in poly}
    conn = connect(db_path)
    conn.executemany(
        """INSERT OR IGNORE INTO pairs (kalshi_ticker, kalshi_q, kalshi_close, poly_cid, poly_q,
           poly_end, poly_token_yes, poly_token_no, similarity, poly_yes_label,
           kalshi_rules, poly_rules)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        [(*p, labels.get(p[3]), k_rules.get(p[0]), p_rules.get(p[3])) for p in pairs])
    conn.commit()
    log.info("candidate pairs: %d new matches (total %d)", len(pairs),
             conn.execute("SELECT COUNT(*) FROM pairs").fetchone()[0])
    return len(pairs)


def fill_rules(conn, client: KalshiClient, session: requests.Session) -> int:
    """Fetch resolution rules for pairs that lack them (pairs found before rules
    were stored). Only pairs some labeler called related, to bound API calls."""
    rows = conn.execute("""SELECT DISTINCT p.kalshi_ticker, p.poly_cid FROM pairs p
        WHERE (p.kalshi_rules IS NULL OR p.poly_rules IS NULL)
          AND EXISTS (SELECT 1 FROM labels l WHERE l.pair_id = p.id AND l.relation != 'unrelated')""").fetchall()
    n = 0
    for ticker in {r[0] for r in rows}:
        try:
            text = kalshi_rules_text(client._get(f"/markets/{ticker}", {}).get("market", {}))
        except Exception as exc:
            log.warning("kalshi rules %s: %s", ticker, exc)
            continue
        n += conn.execute("UPDATE pairs SET kalshi_rules=? WHERE kalshi_ticker=?", (text, ticker)).rowcount
    cids = sorted({r[1] for r in rows})
    for i in range(0, len(cids), 50):
        chunk = cids[i:i + 50]
        try:
            r = session.get(GAMMA_MARKETS_URL, params=[("limit", "100")] +
                            [("condition_ids", c) for c in chunk], timeout=60)
            r.raise_for_status()
        except Exception as exc:
            log.warning("gamma rules: %s", exc)
            continue
        for m in r.json():
            n += conn.execute("UPDATE pairs SET poly_rules=? WHERE poly_cid=?",
                              (m.get("description") or "", m.get("conditionId"))).rowcount
    conn.commit()
    log.info("resolution rules filled on %d pair rows", n)
    return n


def drop_rule_blind_labels(conn) -> int:
    """Delete related-labels made before rules were in the prompt, so they are
    redone with the rules (unrelated labels are kept: rules can't add a link)."""
    n = conn.execute("""DELETE FROM labels WHERE relation != 'unrelated' AND rationale IS NULL
        AND pair_id IN (SELECT id FROM pairs WHERE kalshi_rules IS NOT NULL)""").rowcount
    conn.commit()
    return n


MIN_LABELERS = 2   # qwen alone mislabelled implication direction on snow markets


def agreed_pairs(conn, min_conf: float, min_labelers: int = MIN_LABELERS) -> list[tuple]:
    """Pairs where at least ``min_labelers`` labelers all agree on a
    non-unrelated relation, every one of them having seen the rules."""
    rows = conn.execute("""
        SELECT p.kalshi_ticker, p.kalshi_q, p.poly_cid, p.poly_q, p.poly_token_yes, p.poly_token_no,
               MIN(l.relation), MAX(l.relation), MIN(l.confidence), COUNT(*),
               MIN(COALESCE(l.rationale, '') = 'with-rules')
        FROM pairs p JOIN labels l ON l.pair_id = p.id
        WHERE datetime(replace(substr(p.kalshi_close,1,19),'T',' ')) > datetime('now')
        GROUP BY p.id""").fetchall()
    # Every label must have been made with both resolution rules in view.
    return [r[:10] for r in rows
            if r[6] == r[7] and r[6] != "unrelated" and (r[8] or 0) >= min_conf and r[10]
            and r[9] >= min_labelers]


def promote(db_path: str, markets_db: str, min_conf: float,
            min_labelers: int = MIN_LABELERS) -> int:
    from detect_arbitrage import _upsert_watched_pair
    conn = connect(db_path)
    sf = init_db(markets_db)
    n = 0
    for ticker, kq, cid, pq, tyes, tno, rel, _, conf, n_lab in agreed_pairs(conn, min_conf, min_labelers):
        row_a = {"id": ticker, "platform": "kalshi", "question": kq}
        row_b = {"id": cid, "platform": "polymarket", "question": pq,
                 "token_id_yes": tyes, "token_id_no": tno}
        _upsert_watched_pair(sf, row_a, row_b, Relation(rel), conf, "paper",
                             f"agreed by {n_lab} labeler(s)")
        n += 1
    keep = {(r[0], r[2]) for r in agreed_pairs(conn, min_conf, min_labelers)}
    demoted = demote(sf, keep)
    log.info("watched pairs promoted: %d, demoted: %d", n, demoted)
    return n


def demote(sf, keep: set[tuple[str, str]]) -> int:
    """Remove paper watched pairs whose labelers no longer agree."""
    from db.models import WatchedPair
    with sf() as session:
        rows = session.query(WatchedPair).filter(WatchedPair.category == "paper").all()
        gone = [r for r in rows if (r.id_a, r.id_b) not in keep]
        for r in gone:
            session.delete(r)
        session.commit()
    return len(gone)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=LIVE_DB)
    ap.add_argument("--markets-db", default="./data/markets.db")
    ap.add_argument("--days", type=float, default=30)
    ap.add_argument("--labeler", default="v2:qwen/qwen3.8-27b")
    ap.add_argument("--max-requests", type=int, default=40)
    ap.add_argument("--min-confidence", type=float, default=0.8)
    ap.add_argument("--label-only", action="store_true")
    ap.add_argument("--promote-only", action="store_true")
    ap.add_argument("--fill-rules", action="store_true",
                    help="fetch rules for older pairs and redo their related-labels")
    ap.add_argument("--batch-size", type=int, default=15)
    ap.add_argument("--min-labelers", type=int, default=MIN_LABELERS)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not (args.label_only or args.promote_only or args.fill_rules):
        discover(args.days, args.db)
    if args.fill_rules:
        conn = connect(args.db)
        fill_rules(conn, KalshiClient(api_key_id=config.KALSHI_API_KEY_ID,
                                      private_key_pem=config.KALSHI_PRIVATE_KEY,
                                      rate_limit=config.KALSHI_RATE_LIMIT), requests.Session())
        log.info("rule-blind labels dropped: %d", drop_rule_blind_labels(conn))
    if not args.promote_only:
        # Pairs with rules first: they are the ones worth a label.
        labeler.run(args.labeler, args.db, args.batch_size, args.max_requests, None)
    promote(args.db, args.markets_db, args.min_confidence, args.min_labelers)


if __name__ == "__main__":
    main()
