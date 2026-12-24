"""One-screen paper-trading status:  python -m paper.status"""
from __future__ import annotations

import sqlite3

from paper.store import DEFAULT_PATH, connect


def report(conn: sqlite3.Connection, markets_db: str = "./data/markets.db") -> str:
    a = conn.execute("SELECT COUNT(*), COALESCE(SUM(filled),0) FROM alerts").fetchone()
    reasons = conn.execute("SELECT reason, COUNT(*) FROM alerts WHERE filled=0 GROUP BY 1").fetchall()
    o = conn.execute("""SELECT COUNT(*), COALESCE(SUM(cost),0), COALESCE(SUM(contracts*net_edge),0)
                        FROM paper_trades WHERE status='open'""").fetchone()
    s = conn.execute("""SELECT COUNT(*), COALESCE(SUM(pnl),0), COALESCE(SUM(cost),0),
                        COALESCE(SUM(pnl < 0),0) FROM paper_trades WHERE status='settled'""").fetchone()
    inv = conn.execute("SELECT COUNT(*) FROM paper_trades WHERE status='invalid'").fetchone()[0]
    lines = [f"alerts: {a[0]} (paper-filled {a[1]})"
             + (" | skipped: " + ", ".join(f"{r or '?'} {n}" for r, n in reasons) if reasons else ""),
             f"open positions: {o[0]}  capital ${o[1]:.2f}  locked-in edge ${o[2]:.2f}",
             f"settled: {s[0]}  pnl ${s[1]:+.2f}  on ${s[2]:.2f}  losers {s[3]}"
             + (f"  | invalidated (bad pair): {inv}" if inv else "")]
    try:
        m = sqlite3.connect(f"file:{markets_db}?mode=ro", uri=True)
        w = m.execute("""SELECT COUNT(*), SUM(last_checked_at > datetime('now','-30 minutes'))
                         FROM watched_pairs WHERE relation IS NOT NULL""").fetchone()
        lines.append(f"watched pairs: {w[0]}  priced in last 30m: {w[1] or 0}")
    except sqlite3.Error as exc:
        lines.append(f"watched pairs: unavailable ({exc})")
    for r in conn.execute("""SELECT opened_at, contracts, net_edge, relation, question_a
                             FROM paper_trades WHERE status != 'invalid' ORDER BY id DESC LIMIT 5"""):
        lines.append(f"  {r[0][5:16]} x{r[1]:<4} edge {r[2]:.3f} {r[3]:<12} {r[4][:60]}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(connect(DEFAULT_PATH)))
