#!/usr/bin/env python3
"""Dump the small, non-regenerable tables out of a local markets.db.

Everything else (kalshi_markets, polymarket_markets, events, series) is rebuilt on
the instance by `main.py snapshot`, so there is no reason to move 32 GB. Emits
INSERT OR IGNORE statements only -- no CREATE TABLE -- so the output loads cleanly
on top of a schema that init_db() has already created.

Uses the stdlib sqlite3 module rather than the sqlite3 CLI, which is not installed
on Windows by default.

    python deploy/export_seed.py data/markets.db seed_pairs.sql
"""
from __future__ import annotations

import sqlite3
import sys

TABLES = (
    "arbitrage_pairs",
    "watched_pairs",
    "market_tags",
    "tag_dictionary",
    "candidate_pairs",
    "correlated_pairs",
)


def literal(value: object) -> str:
    """Render a Python value as a SQLite literal."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, bytes):
        return "X'" + value.hex() + "'"
    return "'" + str(value).replace("'", "''") + "'"


def main() -> int:
    db_path = sys.argv[1] if len(sys.argv) > 1 else "data/markets.db"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "seed_pairs.sql"

    # Read-only: never risk touching a database other processes may be writing.
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    total = 0

    with open(out_path, "w", encoding="utf-8") as out:
        for table in TABLES:
            try:
                rows = conn.execute(f'SELECT * FROM "{table}"').fetchall()
            except sqlite3.Error as exc:
                out.write(f"-- {table}: skipped ({exc})\n")
                print(f"  {table}: skipped ({exc})", file=sys.stderr)
                continue

            cols = [d[0] for d in conn.execute(f'SELECT * FROM "{table}" LIMIT 0').description]
            collist = ", ".join(f'"{c}"' for c in cols)
            out.write(f"-- {table}: {len(rows)} rows\n")
            for row in rows:
                values = ", ".join(literal(v) for v in row)
                out.write(f'INSERT OR IGNORE INTO "{table}" ({collist}) VALUES ({values});\n')
            total += len(rows)
            print(f"  {table}: {len(rows)} rows", file=sys.stderr)

    conn.close()
    print(f"wrote {out_path} ({total} rows)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
