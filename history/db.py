"""Schema and connection helpers for data/history.db.

Kept separate from markets.db so the backtest never contends with the live
collectors and the 32 GB file is only ever read.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

DEFAULT_PATH = "./data/history.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS pairs (
    id            INTEGER PRIMARY KEY,
    kalshi_ticker TEXT NOT NULL,
    kalshi_q      TEXT NOT NULL,
    kalshi_close  TEXT,
    poly_cid      TEXT NOT NULL,
    poly_q        TEXT NOT NULL,
    poly_end      TEXT,
    poly_token_yes TEXT,
    poly_token_no  TEXT,
    similarity    REAL,
    poly_yes_label TEXT,       -- outcome label of poly_token_yes ("Yes", "Over", a team...)
    UNIQUE (kalshi_ticker, poly_cid)
);
CREATE TABLE IF NOT EXISTS labels (
    pair_id    INTEGER NOT NULL,
    labeler    TEXT NOT NULL,
    relation   TEXT NOT NULL,
    confidence REAL,
    rationale  TEXT,
    PRIMARY KEY (pair_id, labeler)
);
CREATE TABLE IF NOT EXISTS resolutions (
    platform   TEXT NOT NULL,
    market_id  TEXT NOT NULL,
    result     TEXT,            -- 'yes' / 'no' / NULL when void or unknown
    fee_rate_bps REAL,
    fetched_at TEXT DEFAULT CURRENT_TIMESTAMP,
    error      TEXT,
    PRIMARY KEY (platform, market_id)
);
CREATE TABLE IF NOT EXISTS kalshi_bars (
    ticker  TEXT NOT NULL,
    ts      INTEGER NOT NULL,   -- end of the hourly candle (unix s)
    yes_bid REAL,
    yes_ask REAL,
    volume  REAL,
    PRIMARY KEY (ticker, ts)
);
CREATE TABLE IF NOT EXISTS poly_bars (
    token_id TEXT NOT NULL,
    ts       INTEGER NOT NULL,  -- bucket start (unix s)
    price    REAL,
    bucket_s INTEGER,
    PRIMARY KEY (token_id, ts)
);
-- Hourly bars built from actual Polymarket trades (data-api /v2/trades).
-- Prices are YES-token prices; a NO trade at p counts as YES at 1 - p.
CREATE TABLE IF NOT EXISTS poly_trade_bars (
    token_id   TEXT NOT NULL,     -- the pair's poly_token_yes
    ts         INTEGER NOT NULL,  -- hour start (unix seconds)
    last_price REAL NOT NULL,
    vwap       REAL NOT NULL,
    volume_usd REAL NOT NULL,
    n_trades   INTEGER NOT NULL,
    PRIMARY KEY (token_id, ts)
);
CREATE TABLE IF NOT EXISTS fetch_log (
    kind      TEXT NOT NULL,    -- 'kalshi_bars' / 'poly_bars'
    market_id TEXT NOT NULL,
    n_rows    INTEGER,
    error     TEXT,
    PRIMARY KEY (kind, market_id)
);
"""


# Columns added after the first release: (table, column, type).
LATE_COLUMNS = (("pairs", "poly_yes_label", "TEXT"),
                ("pairs", "kalshi_rules", "TEXT"),   # resolution rules text, when known
                ("pairs", "poly_rules", "TEXT"))


def connect(path: str = DEFAULT_PATH) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    conn.executescript(SCHEMA)
    for table, column, sql_type in LATE_COLUMNS:
        cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        if column not in cols:
            try:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}")
            except sqlite3.OperationalError as exc:  # another process won the race
                if "duplicate column" not in str(exc):
                    raise
    return conn


def connect_markets_ro(path: str = "./data/markets.db") -> sqlite3.Connection:
    """Read-only handle on the main collector DB."""
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=60)
