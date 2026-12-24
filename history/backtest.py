"""Stage 4: backtest labelled pairs against real historical prices.

For every pair a labeler called arbable, walk forward through Kalshi hourly
candles, pair each with the latest *completed* Polymarket bucket (no
look-ahead), and enter once when the net edge clears the threshold. Hold to
settlement and score with the real results.

Price model:
- Kalshi: real executable asks. YES ask = candle yes_ask close; NO ask =
  1 - yes_bid close.
- Polymarket: history is a mid/last price only, so asks are modelled as
  mid +/- half of ``--poly-spread`` (default 2c wide). This is the main
  approximation; results are reported for several spreads.
- Fees: Kalshi taker schedule on a 100-contract order; Polymarket fee_rate_bps
  from markets.db when known, else 0.

    python -m history.backtest --labeler v2:openai/gpt-oss-120b
"""
from __future__ import annotations

import argparse
import bisect
import json
import logging
from dataclasses import asdict, dataclass, replace
from typing import Optional

from arb.fees import fee_per_contract
from arb.pricing import Quote
from arb.relations import Arb, Relation, best_arb, payout
from history.db import DEFAULT_PATH, connect, connect_markets_ro

log = logging.getLogger("history.backtest")

EDGE_BAND = (0.02, 0.98)       # skip prices that are effectively settled
CLOSE_BUFFER_S = 2 * 3600       # no entries in the last 2h before either close
MAX_KALSHI_SPREAD = 0.10        # ignore hours where the Kalshi book is empty/wide


@dataclass(frozen=True)
class Config:
    name: str
    labeler: str
    relations: tuple[str, ...]
    min_edge: float
    use_net_edge: bool          # False reproduces the old fee-blind entry rule
    poly_spread: float = 0.02
    min_confidence: float = 0.0
    contracts: int = 100
    # "trades": Polymarket price = last trade in the previous hour (executed
    # prices). "history": data-api prices-history buckets (kept for
    # comparison only; thin markets report stale 0.50 placeholders there).
    poly_source: str = "trades"
    poly_max_age_s: int = 3600
    min_poly_volume_usd: float = 0.0   # dollars traded in that hour


@dataclass
class Trade:
    pair_id: int
    relation: str
    confidence: float
    ts: int
    settle_ts: int
    side_k: str
    side_p: str
    price_k: float
    price_p: float
    fees: float
    entry_edge: float
    result_k: str
    result_p: str
    pnl: float
    kalshi_q: str
    poly_q: str
    kalshi_ticker: str = ""
    poly_cid: str = ""

    @property
    def cost(self) -> float:
        return self.price_k + self.price_p + self.fees

    @property
    def days_held(self) -> float:
        return max(self.settle_ts - self.ts, 3600) / 86400


def legacy_config(labeler: str, spread: float = 0.02) -> Config:
    return Config("legacy", labeler, ("same", "complement"), 0.04, False, spread, 0.8)


def v2_config(labeler: str, spread: float = 0.02, min_edge: float = 0.02) -> Config:
    rels = tuple(r.value for r in Relation if r is not Relation.UNRELATED)
    return Config("v2", labeler, rels, min_edge, True, spread, 0.7)


def load_inputs(conn, labeler: str, pair_ids: Optional[set[int]] = None):
    pairs = conn.execute(
        """SELECT p.id, p.kalshi_ticker, p.kalshi_q, p.kalshi_close, p.poly_cid, p.poly_q,
                  p.poly_end, p.poly_token_yes, l.relation, l.confidence
           FROM pairs p JOIN labels l ON l.pair_id = p.id WHERE l.labeler = ?""", (labeler,)).fetchall()
    if pair_ids is not None:
        pairs = [p for p in pairs if p[0] in pair_ids]
    res = {(r[0], r[1]): r[2] for r in conn.execute("SELECT platform, market_id, result FROM resolutions")}
    return pairs, res


def kalshi_series(conn, ticker: str) -> list[tuple]:
    return conn.execute("SELECT ts, yes_bid, yes_ask FROM kalshi_bars WHERE ticker=? ORDER BY ts",
                        (ticker,)).fetchall()


def poly_series(conn, token: str, source: str = "history",
                min_volume_usd: float = 0.0) -> list[tuple]:
    """(available_at, price): a bar is usable only once it has closed."""
    if source == "trades":
        rows = conn.execute("""SELECT ts, last_price FROM poly_trade_bars
                               WHERE token_id=? AND volume_usd >= ? ORDER BY ts""",
                            (token, min_volume_usd)).fetchall()
        return [(ts + 3600, p) for ts, p in rows]
    rows = conn.execute("SELECT ts, price, bucket_s FROM poly_bars WHERE token_id=? ORDER BY ts",
                        (token,)).fetchall()
    return [(ts + (b or 0), p) for ts, p, b in rows if p is not None]


def poly_quote(mid: float, spread: float) -> Quote:
    half = spread / 2.0
    return Quote(yes_ask=min(mid + half, 0.999), no_ask=min(1.0 - mid + half, 0.999))


def kalshi_quote_from_bar(yes_bid: Optional[float], yes_ask: Optional[float]) -> Quote:
    """Executable asks, or an empty quote when the book is one-sided or too wide."""
    if not (yes_bid and yes_ask and 0 < yes_bid < yes_ask < 1) or yes_ask - yes_bid > MAX_KALSHI_SPREAD:
        return Quote(yes_ask=None, no_ask=None)
    return Quote(yes_ask=yes_ask, no_ask=1.0 - yes_bid)


def _in_band(*prices: Optional[float]) -> bool:
    return all(p is not None and EDGE_BAND[0] <= p <= EDGE_BAND[1] for p in prices)


def find_entry(k_bars, p_bars, relation: Relation, cfg: Config, cutoff: int,
               fee_bps: float) -> Optional[tuple[int, Arb]]:
    p_times = [t for t, _ in p_bars]

    def fee_fn(leg: str, price: float) -> float:
        platform = "kalshi" if leg == "a" else "polymarket"
        return fee_per_contract(platform, price, fee_bps if leg == "b" else 0.0, cfg.contracts)

    for ts, yes_bid, yes_ask in k_bars:
        if ts > cutoff:
            break
        i = bisect.bisect_right(p_times, ts) - 1
        if i < 0:
            continue
        mid = p_bars[i][1]
        # The latest Polymarket bar must have closed recently enough.
        if not _in_band(yes_ask, mid) or ts - p_times[i] > cfg.poly_max_age_s:
            continue
        arb = best_arb(kalshi_quote_from_bar(yes_bid, yes_ask), poly_quote(mid, cfg.poly_spread),
                       relation, fee_fn)
        if arb is None:
            continue
        edge = arb.net_edge if cfg.use_net_edge else arb.gross_edge
        if edge >= cfg.min_edge:
            return ts, arb
    return None


def _close_ts(value: Optional[str]) -> Optional[int]:
    from history.backfill import _ts
    return _ts(value)


def run_config(conn, cfg: Config, fee_bps: dict[str, float],
               pair_ids: Optional[set[int]] = None) -> dict:
    pairs, res = load_inputs(conn, cfg.labeler, pair_ids)
    candidates: list[Trade] = []
    counts = {"labelled": len(pairs), "arbable": 0, "resolved": 0, "void_or_unknown": 0,
              "with_prices": 0, "entries": 0}
    for (pid, ticker, kq, kclose, cid, pq, pend, token, rel, conf) in pairs:
        if rel not in cfg.relations or (conf or 0) < cfg.min_confidence:
            continue
        counts["arbable"] += 1
        rk, rp = res.get(("kalshi", ticker)), res.get(("polymarket", cid))
        if rk not in ("yes", "no") or rp not in ("yes", "no"):
            # Voided or not-yet-fetched: a void refunds both legs, so these are
            # excluded from P&L but reported rather than silently dropped.
            counts["void_or_unknown"] += 1
            continue
        counts["resolved"] += 1
        k_bars = kalshi_series(conn, ticker)
        p_bars = poly_series(conn, token, cfg.poly_source, cfg.min_poly_volume_usd)
        if not k_bars or not p_bars:
            continue
        counts["with_prices"] += 1
        closes = [t for t in (_close_ts(kclose), _close_ts(pend)) if t]
        settle = max(closes) if closes else k_bars[-1][0]
        cutoff = (min(closes) if closes else k_bars[-1][0]) - CLOSE_BUFFER_S
        entry = find_entry(k_bars, p_bars, Relation(rel), cfg, cutoff, fee_bps.get(cid, 0.0))
        if entry is None:
            continue
        ts, arb = entry
        pnl = payout(arb, rk, rp) - arb.cost - arb.fees
        candidates.append(Trade(pid, rel, conf or 0.0, ts, settle, arb.side_a, arb.side_b,
                                arb.price_a, arb.price_b, round(arb.fees, 4), round(arb.net_edge, 4),
                                rk, rp, round(pnl, 4), kq, pq, ticker, cid))
    counts["entries"] = len(candidates)
    return summarise(cfg, counts, dedupe(candidates))


def dedupe(trades: list[Trade]) -> list[Trade]:
    """One trade per market: a Polymarket market can match several Kalshi
    tickers (ladders), and counting each would multiply the same exposure.
    Keeps the highest-confidence, then earliest, pair per market."""
    used_k: set[str] = set()
    used_p: set[str] = set()
    kept = []
    for t in sorted(trades, key=lambda t: (-t.confidence, t.ts)):
        if t.kalshi_ticker in used_k or t.poly_cid in used_p:
            continue
        used_k.add(t.kalshi_ticker)
        used_p.add(t.poly_cid)
        kept.append(t)
    return kept


def summarise(cfg: Config, counts: dict, trades: list[Trade]) -> dict:
    pnl = [t.pnl for t in trades]
    held = [t for t in trades if payout(Arb(t.side_k, t.side_p, 0, 0, 0), t.result_k, t.result_p) >= 1]
    capital = sum(t.cost for t in trades)
    capital_days = sum(t.cost * t.days_held for t in trades)
    by_rel: dict[str, dict] = {}
    for t in trades:
        b = by_rel.setdefault(t.relation, {"trades": 0, "pnl": 0.0, "held": 0})
        b["trades"] += 1
        b["pnl"] = round(b["pnl"] + t.pnl, 4)
        b["held"] += int(t in held)
    return {
        "config": asdict(cfg),
        "counts": counts,
        "trades": len(trades),
        "relation_held": len(held),
        "hold_rate": round(len(held) / len(trades), 4) if trades else None,
        "total_pnl_per_contract": round(sum(pnl), 4),
        "total_pnl_dollars": round(sum(pnl) * cfg.contracts, 2),
        "return_on_capital": round(sum(pnl) / capital, 4) if capital else None,
        # simple annualisation over capital-days actually tied up
        "annualised_return": round(sum(pnl) / capital_days * 365, 4) if capital_days else None,
        "median_days_held": round(sorted(t.days_held for t in trades)[len(trades) // 2], 2) if trades else None,
        "mean_pnl": round(sum(pnl) / len(pnl), 4) if pnl else None,
        "worst": min(pnl) if pnl else None,
        "best": max(pnl) if pnl else None,
        "by_relation": by_rel,
        "trade_list": [dict(asdict(t), cost=round(t.cost, 4), days_held=round(t.days_held, 2))
                       for t in sorted(trades, key=lambda t: t.pnl)],
    }


def label_consistency(conn, labeler: str, pair_ids: Optional[set[int]] = None) -> dict:
    """Necessary-condition check of labels against the real outcomes."""
    pairs, res = load_inputs(conn, labeler, pair_ids)
    ok: dict[str, list[int]] = {}
    for (_pid, ticker, _kq, _kc, cid, _pq, _pe, _tok, rel, _conf) in pairs:
        rk, rp = res.get(("kalshi", ticker)), res.get(("polymarket", cid))
        if rel == "unrelated" or rk not in ("yes", "no") or rp not in ("yes", "no"):
            continue
        holds = {"same": rk == rp, "complement": rk != rp,
                 "a_implies_b": not (rk == "yes" and rp == "no"),
                 "b_implies_a": not (rp == "yes" and rk == "no"),
                 "mutex": not (rk == "yes" and rp == "yes")}[rel]
        ok.setdefault(rel, []).append(int(holds))
    return {r: {"n": len(v), "consistent": round(sum(v) / len(v), 3)} for r, v in ok.items()}


def poly_fee_rates(markets_db: str, cids: list[str], conn=None,
                   unknown_bps: float = 0.0) -> dict[str, float]:
    """Taker fee bps per market: fetched Gamma schedule (history.db) first, then
    markets.db, then ``unknown_bps``."""
    out: dict[str, float] = {c: unknown_bps for c in cids}
    if conn is not None:
        for cid, bps in conn.execute(
                "SELECT market_id, fee_rate_bps FROM resolutions WHERE platform='polymarket'"
                " AND fee_rate_bps IS NOT NULL"):
            out[cid] = float(bps)
    known = {c for c, _ in conn.execute(
        "SELECT market_id, 1 FROM resolutions WHERE platform='polymarket' AND fee_rate_bps IS NOT NULL")} if conn else set()
    cids = [c for c in cids if c not in known]
    try:
        src = connect_markets_ro(markets_db)
    except Exception:
        return out
    for i in range(0, len(cids), 500):
        chunk = cids[i:i + 500]
        q = f"SELECT condition_id, fee_rate_bps FROM polymarket_markets WHERE condition_id IN ({','.join('?' * len(chunk))})"
        out.update({c: float(f) for c, f in src.execute(q, chunk) if f is not None})
    return out


def materialize_ensemble(conn, primary: str, secondary: str) -> str:
    """Write labels for 'ensemble:<primary>+<secondary>': a pair is related only
    if both labelers gave the same relation (confidence = the lower one). Pairs
    the primary called unrelated stay unrelated; pairs the secondary has not
    seen yet get no ensemble label. Returns the ensemble labeler name."""
    name = f"ensemble:{primary.split(':', 1)[1]}+{secondary.split(':', 1)[1]}"
    rows = conn.execute(
        """SELECT a.pair_id, a.relation, a.confidence, b.relation, b.confidence
           FROM labels a LEFT JOIN labels b ON b.pair_id = a.pair_id AND b.labeler = ?
           WHERE a.labeler = ?""", (secondary, primary)).fetchall()
    out = []
    for pid, ra, ca, rb, cb in rows:
        if ra == "unrelated":
            out.append((pid, name, "unrelated", ca))
        elif rb is not None:
            agree = ra == rb
            out.append((pid, name, ra if agree else "unrelated", min(ca or 0, cb or 0) if agree else 0.0))
    conn.execute("DELETE FROM labels WHERE labeler = ?", (name,))
    conn.executemany("INSERT INTO labels (pair_id, labeler, relation, confidence) VALUES (?,?,?,?)", out)
    conn.commit()
    return name


def common_pair_ids(conn, labelers: list[str]) -> set[int]:
    """Pairs labelled by every labeler, excluding non-Yes/No Polymarket markets
    unless every labeler saw the YES label (they were added to the prompt later)."""
    sets = [{r[0] for r in conn.execute("SELECT pair_id FROM labels WHERE labeler=?", (lab,))}
            for lab in labelers]
    common = set.intersection(*sets) if sets else set()
    odd = {r[0] for r in conn.execute(
        "SELECT id FROM pairs WHERE poly_yes_label IS NOT NULL AND lower(poly_yes_label) != 'yes'")}
    return common - odd


def comparison_configs(legacy: str, v2_labelers: list[str], spread: float) -> list[Config]:
    """Change one thing at a time: labels, then entry rule (fees + relations)."""
    old_rule = legacy_config(legacy, spread)
    return [
        old_rule,                                                     # the old system
        Config("legacy-labels+net-fees", legacy, old_rule.relations, 0.02, True, spread, 0.8),
        *[Config(f"v2-labels+old-relations[{l.split(':')[1]}]", l, ("same", "complement"),
                 0.02, True, spread, 0.8) for l in v2_labelers],
        *[v2_config(l, spread) for l in v2_labelers],                  # the new system
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DEFAULT_PATH)
    ap.add_argument("--markets-db", default="./data/markets.db")
    ap.add_argument("--legacy-labeler", default="legacy:openai/gpt-oss-20b")
    ap.add_argument("--labeler", action="append", default=None,
                    help="v2 labeler(s) to evaluate; repeatable")
    ap.add_argument("--spreads", default="0.02,0.04")
    ap.add_argument("--unknown-fee-bps", type=float, default=500.0,
                    help="Polymarket fee assumed when a market's schedule is unknown (conservative)")
    ap.add_argument("--ensemble", default=None,
                    help="'<primary>+<secondary>' labelers; adds an agreement-only labeler")
    ap.add_argument("--out", default="./data/backtest_real.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    conn = connect(args.db)
    cids = [r[0] for r in conn.execute("SELECT DISTINCT poly_cid FROM pairs")]
    fees = poly_fee_rates(args.markets_db, cids, conn, args.unknown_fee_bps)
    log.info("polymarket fee rates known for %d markets",
             conn.execute("SELECT COUNT(*) FROM resolutions WHERE platform='polymarket'"
                          " AND fee_rate_bps IS NOT NULL").fetchone()[0])
    v2_labelers = args.labeler or ["v2:openai/gpt-oss-20b", "v2:openai/gpt-oss-120b"]
    if args.ensemble:
        primary, secondary = args.ensemble.split("+")
        v2_labelers = v2_labelers + [materialize_ensemble(conn, primary, secondary)]
    all_labelers = [args.legacy_labeler] + v2_labelers
    common = common_pair_ids(conn, all_labelers)
    log.info("common pair set: %d pairs labelled by all of %s", len(common), all_labelers)

    results: dict = {"common_pairs": len(common), "comparison": [], "full": [], "consistency": {}}
    for spread in [float(x) for x in args.spreads.split(",")]:
        for cfg in comparison_configs(args.legacy_labeler, v2_labelers, spread):
            r = run_config(conn, cfg, fees, common)
            results["comparison"].append(r)
            log.info("[common] %-40s spread=%.2f trades=%3d held=%s pnl/contract=%+.3f roc=%s",
                     cfg.name, spread, r["trades"], r["hold_rate"], r["total_pnl_per_contract"],
                     r["return_on_capital"])
        for lab in v2_labelers:  # each labeler on everything it labelled
            r = run_config(conn, v2_config(lab, spread), fees)
            results["full"].append(r)
            log.info("[full]   %-40s spread=%.2f trades=%3d held=%s pnl/contract=%+.3f roc=%s",
                     lab, spread, r["trades"], r["hold_rate"], r["total_pnl_per_contract"],
                     r["return_on_capital"])
    results["data_source"] = []
    for lab in v2_labelers:
        base = v2_config(lab, 0.02)
        for variant in (replace(base, name="v2[price-history 4h]", poly_source="history",
                                poly_max_age_s=4 * 3600),
                        replace(base, name="v2[trades]"),
                        replace(base, name="v2[trades, >=$100/h]", min_poly_volume_usd=100.0),
                        replace(base, name="v2[trades, >=$100/h, edge>=4c]", min_poly_volume_usd=100.0,
                                min_edge=0.04)):
            r = run_config(conn, variant, fees, common)
            results["data_source"].append(r)
            log.info("[source] %-40s %-32s trades=%3d held=%s pnl/contract=%+.3f roc=%s",
                     lab, variant.name, r["trades"], r["hold_rate"], r["total_pnl_per_contract"],
                     r["return_on_capital"])
    for lab in all_labelers:
        results["consistency"][lab] = {"common": label_consistency(conn, lab, common),
                                       "all": label_consistency(conn, lab)}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
