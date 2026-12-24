"""SQLite store for paper trades (data/paper.db)."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from paper.fills import Fill

DEFAULT_PATH = "./data/paper.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id          INTEGER PRIMARY KEY,
    ts          TEXT NOT NULL,
    id_a        TEXT NOT NULL,      -- Kalshi ticker
    id_b        TEXT NOT NULL,      -- Polymarket condition id
    relation    TEXT,
    side_a      TEXT, side_b TEXT,
    quote_a     REAL, quote_b REAL, -- WS top-of-book asks that triggered the alert
    quote_edge  REAL,               -- net edge per contract at top of book
    ladder      TEXT,               -- JSON [{contracts, price_a, price_b, fees, net_edge}]
    filled      INTEGER NOT NULL,   -- 1 if a paper trade was opened
    reason      TEXT                -- why not, when filled = 0
);
CREATE TABLE IF NOT EXISTS paper_trades (
    id          INTEGER PRIMARY KEY,
    alert_id    INTEGER NOT NULL,
    opened_at   TEXT NOT NULL,
    id_a        TEXT NOT NULL, id_b TEXT NOT NULL,
    token_b     TEXT,
    question_a  TEXT, question_b TEXT,
    relation    TEXT NOT NULL,
    side_a      TEXT NOT NULL, side_b TEXT NOT NULL,
    contracts   INTEGER NOT NULL,
    price_a     REAL NOT NULL, price_b REAL NOT NULL,
    fees        REAL NOT NULL,      -- per contract
    net_edge    REAL NOT NULL,      -- per contract, locked in at entry
    cost        REAL NOT NULL,      -- dollars
    status      TEXT NOT NULL DEFAULT 'open',   -- open | settled | void | invalid
    result_a    TEXT, result_b TEXT,
    payout      REAL, pnl REAL,     -- dollars
    settled_at  TEXT,
    UNIQUE (id_a, id_b)             -- one position per pair
);
-- Same-venue sets (NO-sets on mutually exclusive events, Kalshi strike ladders)
CREATE TABLE IF NOT EXISTS intra_scans (
    id INTEGER PRIMARY KEY, ts TEXT NOT NULL, venue TEXT, kind TEXT,
    evaluated INTEGER, positive INTEGER, near INTEGER, best_edge REAL
);
CREATE TABLE IF NOT EXISTS intra_trades (
    id          INTEGER PRIMARY KEY,
    opened_at   TEXT NOT NULL,
    opp_key     TEXT NOT NULL UNIQUE,   -- kind:venue:event:legs (one position each)
    kind        TEXT NOT NULL, venue TEXT NOT NULL,
    event_id    TEXT, title TEXT,
    legs        TEXT NOT NULL,          -- JSON [{market_id, side, token, token_yes, label, price}]
    contracts   INTEGER NOT NULL,
    cost_per_set REAL NOT NULL, min_payout REAL NOT NULL, net_edge REAL NOT NULL,
    cost        REAL NOT NULL,
    status      TEXT NOT NULL DEFAULT 'open',   -- open | settled | void
    payout      REAL, pnl REAL, settled_at TEXT
);
CREATE TABLE IF NOT EXISTS intra_checks (   -- every depth check, filled or not
    id INTEGER PRIMARY KEY, ts TEXT NOT NULL, opp_key TEXT NOT NULL,
    quote_edge REAL, ladder TEXT, filled INTEGER NOT NULL, reason TEXT
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: str = DEFAULT_PATH) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=60, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    conn.executescript(SCHEMA)
    return conn


def has_position(conn, id_a: str, id_b: str) -> bool:
    return conn.execute("SELECT 1 FROM paper_trades WHERE id_a=? AND id_b=?",
                        (id_a, id_b)).fetchone() is not None


def alerted_recently(conn, id_a: str, id_b: str, reason_prefix: str, hours: float = 6) -> bool:
    """True if this pair logged a skip with this reason in the last ``hours``."""
    return conn.execute(
        """SELECT 1 FROM alerts WHERE id_a=? AND id_b=? AND reason LIKE ? AND
           ts > strftime('%Y-%m-%dT%H:%M:%S', 'now', ?)""",
        (id_a, id_b, reason_prefix + "%", f"-{hours} hours")).fetchone() is not None


def record_alert(conn, pair: dict, arb, ladder: list[Fill], fill: Optional[Fill],
                 reason: Optional[str]) -> int:
    cur = conn.execute(
        """INSERT INTO alerts (ts, id_a, id_b, relation, side_a, side_b, quote_a, quote_b,
                               quote_edge, ladder, filled, reason)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (now_iso(), pair["id_a"], pair["id_b"], pair.get("relation"), arb.side_a, arb.side_b,
         arb.price_a, arb.price_b, round(arb.net_edge, 5),
         json.dumps([f.__dict__ for f in ladder]), int(fill is not None), reason))
    conn.commit()
    return cur.lastrowid


def open_trade(conn, alert_id: int, pair: dict, arb, fill: Fill) -> None:
    token_b = pair.get("token_id_b")
    conn.execute(
        """INSERT OR IGNORE INTO paper_trades
           (alert_id, opened_at, id_a, id_b, token_b, question_a, question_b, relation,
            side_a, side_b, contracts, price_a, price_b, fees, net_edge, cost)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (alert_id, now_iso(), pair["id_a"], pair["id_b"], token_b, pair.get("question_a"),
         pair.get("question_b"), pair.get("relation"), arb.side_a, arb.side_b, fill.contracts,
         fill.price_a, fill.price_b, fill.fees, fill.net_edge, round(fill.cost, 4)))
    conn.commit()


def open_trades(conn) -> list[dict]:
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM paper_trades WHERE status='open'")]
    finally:
        conn.row_factory = None


def settle(conn, trade_id: int, status: str, result_a: Optional[str], result_b: Optional[str],
           payout: Optional[float], pnl: Optional[float]) -> None:
    conn.execute("""UPDATE paper_trades SET status=?, result_a=?, result_b=?, payout=?, pnl=?,
                    settled_at=? WHERE id=?""",
                 (status, result_a, result_b, payout, pnl, now_iso(), trade_id))
    conn.commit()
