"""Stage 1: find Kalshi <-> Polymarket pairs among markets that have closed.

Embeds every non-parlay Kalshi market and every traded Polymarket market
whose close falls in the window, then keeps each Polymarket market's nearest
Kalshi neighbours above a similarity floor and within a close-date tolerance.
No outcome information is used here, so the labelling stage stays blind.

    python -m history.candidates --start 2026-02-20 --end 2026-06-30
"""
from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime

import numpy as np

from arb.filters import is_matchable_kalshi_ticker
from history.db import DEFAULT_PATH, connect, connect_markets_ro

log = logging.getLogger("history.candidates")

MIN_SIMILARITY = 0.70
MAX_CLOSE_GAP_DAYS = 7.0
NEIGHBOURS = 8
PER_POLY = 3
MIN_POLY_VOLUME = 1000.0


def _parse_ts(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00").replace(" ", "T")).timestamp()
    except ValueError:
        return None


def is_candidate_ticker(ticker: str) -> bool:
    return is_matchable_kalshi_ticker(ticker)


def load_kalshi(conn, start: str, end: str) -> list[tuple[str, str, str]]:
    rows = conn.execute(
        """SELECT ticker, title, subtitle, close_time FROM kalshi_markets
           WHERE close_time BETWEEN ? AND ? AND ticker NOT LIKE 'KXMV%'""",
        (start, end),
    ).fetchall()
    out = []
    for ticker, title, subtitle, close in rows:
        if not title or not is_candidate_ticker(ticker):
            continue
        q = f"{title} — {subtitle}" if subtitle else title
        out.append((ticker, q.strip(), close))
    return out


def yes_label(outcomes) -> str:
    """First outcome label (the one token_id_yes refers to); 'Yes' if unknown."""
    import json
    value = outcomes
    for _ in range(2):  # stored double-encoded on some rows
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                return "Yes"
    return str(value[0]) if isinstance(value, list) and value else "Yes"


def fill_yes_labels(dst, src) -> int:
    """Populate pairs.poly_yes_label from markets.db for rows missing it."""
    cids = [r[0] for r in dst.execute("SELECT DISTINCT poly_cid FROM pairs WHERE poly_yes_label IS NULL")]
    n = 0
    for i in range(0, len(cids), 500):
        chunk = cids[i:i + 500]
        q = ("SELECT condition_id, outcomes FROM polymarket_markets WHERE condition_id IN "
             f"({','.join('?' * len(chunk))})")
        for cid, outcomes in src.execute(q, chunk):
            n += dst.execute("UPDATE pairs SET poly_yes_label=? WHERE poly_cid=?",
                             (yes_label(outcomes), cid)).rowcount
    dst.commit()
    return n


def load_poly(conn, start: str, end: str) -> list[tuple]:
    return conn.execute(
        """SELECT condition_id, question, end_date, token_id_yes, token_id_no
           FROM polymarket_markets
           WHERE closed = 1 AND end_date BETWEEN ? AND ? AND volume >= ?
             AND question IS NOT NULL AND token_id_yes IS NOT NULL""",
        (start, end, MIN_POLY_VOLUME),
    ).fetchall()


def embed(texts: list[str], model) -> np.ndarray:
    return model.encode(texts, batch_size=256, normalize_embeddings=True,
                        show_progress_bar=True).astype(np.float32)


def match(kalshi, poly, k_emb, p_emb) -> list[tuple]:
    import faiss

    index = faiss.IndexFlatIP(k_emb.shape[1])
    index.add(k_emb)
    scores, idx = index.search(p_emb, NEIGHBOURS)
    k_close = [_parse_ts(c) for _, _, c in kalshi]
    pairs = []
    for pi, (cid, pq, pend, tyes, tno) in enumerate(poly):
        p_ts = _parse_ts(pend)
        kept = 0
        for score, ki in zip(scores[pi], idx[pi], strict=True):
            if ki < 0 or score < MIN_SIMILARITY or kept >= PER_POLY:
                continue
            kt = k_close[ki]
            if p_ts is None or kt is None or abs(p_ts - kt) > MAX_CLOSE_GAP_DAYS * 86400:
                continue
            ticker, kq, kclose = kalshi[ki]
            pairs.append((ticker, kq, kclose, cid, pq, pend, tyes, tno, float(score)))
            kept += 1
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", default="2026-02-20")
    ap.add_argument("--end", default="2026-06-30")
    ap.add_argument("--markets-db", default="./data/markets.db")
    ap.add_argument("--db", default=DEFAULT_PATH)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    src = connect_markets_ro(args.markets_db)
    t0 = time.time()
    kalshi = load_kalshi(src, args.start, args.end)
    poly = load_poly(src, args.start, args.end)
    log.info("pools: kalshi=%d poly=%d (%.0fs)", len(kalshi), len(poly), time.time() - t0)

    # Deduplicate Kalshi texts before embedding; many tickers share a title.
    uniq = sorted({q for _, q, _ in kalshi})
    pos = {q: i for i, q in enumerate(uniq)}
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    u_emb = embed(uniq, model)
    k_emb = u_emb[[pos[q] for _, q, _ in kalshi]]
    p_emb = embed([r[1] for r in poly], model)

    pairs = match(kalshi, poly, k_emb, p_emb)
    dst = connect(args.db)
    dst.executemany(
        """INSERT OR IGNORE INTO pairs (kalshi_ticker, kalshi_q, kalshi_close, poly_cid,
           poly_q, poly_end, poly_token_yes, poly_token_no, similarity)
           VALUES (?,?,?,?,?,?,?,?,?)""", pairs)
    dst.commit()
    fill_yes_labels(dst, src)
    log.info("candidate pairs: %d (total in db: %d)", len(pairs),
             dst.execute("SELECT COUNT(*) FROM pairs").fetchone()[0])


if __name__ == "__main__":
    main()
