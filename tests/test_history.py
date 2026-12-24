"""Tests for the history backfill/label/backtest pipeline (no network)."""
from __future__ import annotations

import json

import pytest

from history import backtest as bt
from history.candidates import is_candidate_ticker, match
from history.db import connect
from history.labeler import build_prompt, parse_labels


class TestCandidates:
    def test_skips_parlays_and_props(self):
        assert not is_candidate_ticker("KXMVESPORTSMULTIGAMEEXTENDED-S2026")
        assert not is_candidate_ticker("KXNBAPTS-26MAY01-LEBRON")
        assert is_candidate_ticker("KXNBAGAME-26MAY01LALBOS-LAL")
        assert is_candidate_ticker("KXFED-26APR-T4.50")

    def test_match_respects_similarity_and_close_gap(self):
        import numpy as np
        kalshi = [("K1", "q1", "2026-04-01T00:00:00Z"), ("K2", "q2", "2026-06-01T00:00:00Z")]
        poly = [("C1", "p1", "2026-04-02T00:00:00Z", "ty", "tn")]
        k_emb = np.array([[1, 0], [1, 0]], dtype=np.float32)
        p_emb = np.array([[1, 0]], dtype=np.float32)
        pairs = match(kalshi, poly, k_emb, p_emb)
        assert [p[0] for p in pairs] == ["K1"]  # K2 closes ~2 months apart


class TestLabeler:
    def test_v2_prompt_has_dates_and_rules(self):
        p = build_prompt("v2", [{"id": 1, "q_a": "A?", "q_b": "B?", "close_a": "2026-04-01T00:00Z",
                                 "close_b": "2026-04-03"}])
        assert "a_implies_b" in p and "[closes 2026-04-01]" in p

    def test_parse_v2(self):
        raw = json.dumps({"labels": [{"id": 1, "relation": "A_implies_B", "confidence": 0.9},
                                     {"id": 2, "relation": "nonsense", "confidence": 0.9},
                                     {"id": 9, "relation": "same", "confidence": 1}]})
        out = parse_labels("v2", raw, {1, 2})
        assert out == {1: ("a_implies_b", 0.9), 2: ("unrelated", 0.9)}

    def test_parse_legacy_applies_confidence_floor(self):
        raw = '{"labels": [{"id": 1, "is_same_outcome": true, "confidence": 0.95},' \
              '{"id": 2, "is_same_outcome": false, "confidence": 0.5},' \
              '{"id": 3, "is_same_outcome": null, "confidence": 0.9}]}'
        out = parse_labels("legacy", raw, {1, 2, 3})
        assert out[1][0] == "same" and out[2][0] == "unrelated" and out[3][0] == "unrelated"

    def test_parse_tolerates_wrapping_text(self):
        out = parse_labels("v2", 'here: {"labels": [{"id": 1, "relation": "same", "confidence": 1}]}', {1})
        assert out == {1: ("same", 1.0)}


@pytest.fixture()
def hdb(tmp_path):
    conn = connect(str(tmp_path / "h.db"))
    conn.execute("""INSERT INTO pairs (id, kalshi_ticker, kalshi_q, kalshi_close, poly_cid, poly_q,
                    poly_end, poly_token_yes, similarity)
                    VALUES (1,'K','Will X win?','2026-04-10T00:00:00Z','C','X wins?','2026-04-10T00:00:00Z','T',0.9)""")
    conn.execute("INSERT INTO labels VALUES (1,'v2:m','same',0.95,NULL)")
    conn.execute("INSERT INTO labels VALUES (1,'legacy:m','same',0.95,NULL)")
    conn.execute("INSERT INTO resolutions (platform, market_id, result) VALUES ('kalshi','K','yes')")
    conn.execute("INSERT INTO resolutions (platform, market_id, result) VALUES ('polymarket','C','yes')")
    base = 1775000000
    # Kalshi: yes ask 0.40, yes bid 0.38 -> no ask 0.62
    conn.executemany("INSERT INTO kalshi_bars VALUES ('K',?,?,?,1)",
                     [(base + h * 3600, 0.38, 0.40) for h in range(1, 30)])
    # Polymarket mid 0.60 in 4h buckets -> no ask 0.41 with 2c spread
    conn.executemany("INSERT INTO poly_bars VALUES ('T',?,0.60,14400)",
                     [(base + i * 14400, ) for i in range(0, 8)])
    # Same price from executed trades, hourly, $200 traded per hour
    conn.executemany("INSERT INTO poly_trade_bars VALUES ('T',?,0.60,0.60,200,3)",
                     [(base + h * 3600, ) for h in range(0, 30)])
    conn.commit()
    return conn


class TestBacktest:
    def test_no_lookahead_on_poly_buckets(self, hdb):
        p_bars = bt.poly_series(hdb, "T")
        assert p_bars[0][0] == 1775000000 + 14400  # usable only after the bucket closes

    def test_same_outcome_trade_settles_profitably(self, hdb):
        cfg = bt.v2_config("v2:m", spread=0.02, min_edge=0.02)
        r = bt.run_config(hdb, cfg, {})
        assert r["trades"] == 1
        t = r["trade_list"][0]
        # buy YES Kalshi @0.40 + NO Poly @0.41 = 0.81; both resolve yes -> YES leg pays 1
        assert (t["side_k"], t["side_p"]) == ("yes", "no")
        assert t["pnl"] == pytest.approx(1 - 0.81 - t["fees"], abs=1e-3)
        assert r["hold_rate"] == 1.0

    def test_relation_failure_loses_money(self, hdb):
        hdb.execute("UPDATE resolutions SET result='no' WHERE platform='polymarket'")
        hdb.commit()
        r = bt.run_config(hdb, bt.v2_config("v2:m"), {})
        # YES Kalshi pays 1 (K yes), NO Poly pays 1 (C no) -> both legs pay
        assert r["trade_list"][0]["pnl"] > 0
        hdb.execute("UPDATE resolutions SET result='no' WHERE platform='kalshi'")
        hdb.execute("UPDATE resolutions SET result='yes' WHERE platform='polymarket'")
        hdb.commit()
        r = bt.run_config(hdb, bt.v2_config("v2:m"), {})
        assert r["trade_list"][0]["pnl"] < -0.8 and r["hold_rate"] == 0.0

    def test_entry_needs_edge_after_fees(self, hdb):
        cfg = bt.v2_config("v2:m", spread=0.02, min_edge=0.19)
        assert bt.run_config(hdb, cfg, {})["trades"] == 0

    def test_close_buffer_blocks_late_entries(self, hdb):
        hdb.execute("UPDATE pairs SET kalshi_close='2026-03-31T23:00:00Z'")  # before any bar
        hdb.commit()
        assert bt.run_config(hdb, bt.v2_config("v2:m"), {})["trades"] == 0

    def test_legacy_ignores_implications(self, hdb):
        hdb.execute("UPDATE labels SET relation='a_implies_b' WHERE labeler='legacy:m'")
        hdb.commit()
        r = bt.run_config(hdb, bt.legacy_config("legacy:m"), {})
        assert r["counts"]["arbable"] == 0

    def test_consistency(self, hdb):
        c = bt.label_consistency(hdb, "v2:m")
        assert c == {"same": {"n": 1, "consistent": 1.0}}


class TestReviewFixes:
    def test_dedupe_keeps_one_trade_per_market(self):
        def t(pid, k, p, conf, ts):
            return bt.Trade(pid, "same", conf, ts, ts + 10, "yes", "no", 0.4, 0.4, 0.0, 0.2,
                            "yes", "yes", 0.2, "", "", k, p)
        kept = bt.dedupe([t(1, "K1", "C1", 0.9, 5), t(2, "K2", "C1", 0.95, 9), t(3, "K1", "C2", 0.8, 1)])
        assert [x.pair_id for x in kept] == [2, 3]

    def test_poly_resolution_matches_token_not_label(self):
        from unittest.mock import MagicMock
        from history.backfill import poly_resolution
        resp = MagicMock()
        resp.json.return_value = {"tokens": [{"token_id": "111", "outcome": "Over", "winner": True},
                                             {"token_id": "222", "outcome": "Under", "winner": False}]}
        session = MagicMock()
        session.get.return_value = resp
        assert poly_resolution(session, "C", "111") == "yes"
        assert poly_resolution(session, "C", "222") == "no"
        resp.json.return_value = {"tokens": [{"token_id": "111", "winner": False}]}
        assert poly_resolution(session, "C", "111") is None

    def test_common_pairs_require_all_labelers_and_skip_odd_outcomes(self, hdb):
        hdb.execute("""INSERT INTO pairs (id, kalshi_ticker, kalshi_q, poly_cid, poly_q, poly_yes_label)
                       VALUES (2,'K2','q','C2','Over 2.5?','Over')""")
        hdb.execute("INSERT INTO labels VALUES (2,'v2:m','same',0.9,NULL)")
        hdb.execute("INSERT INTO labels VALUES (2,'legacy:m','same',0.9,NULL)")
        hdb.commit()
        assert bt.common_pair_ids(hdb, ["v2:m", "legacy:m"]) == {1}
        assert bt.common_pair_ids(hdb, ["v2:m", "missing"]) == set()

    def test_wide_kalshi_book_is_not_tradable(self):
        assert not bt.kalshi_quote_from_bar(0.10, 0.60).complete
        assert not bt.kalshi_quote_from_bar(0.0, 0.40).complete
        assert bt.kalshi_quote_from_bar(0.38, 0.40).complete

    def test_summary_reports_return_on_capital(self, hdb):
        r = bt.run_config(hdb, bt.v2_config("v2:m"), {})
        assert r["return_on_capital"] == pytest.approx(r["total_pnl_per_contract"] / r["trade_list"][0]["cost"], rel=1e-3)
        assert r["counts"]["void_or_unknown"] == 0


class TestEnsemble:
    def test_agreement_only(self, hdb):
        hdb.execute("""INSERT INTO pairs (id, kalshi_ticker, kalshi_q, poly_cid, poly_q) VALUES
                       (2,'K2','q','C2','q'), (3,'K3','q','C3','q'), (4,'K4','q','C4','q')""")
        hdb.executemany("INSERT INTO labels VALUES (?,?,?,?,NULL)", [
            (1, "v2:a", "same", 0.9), (1, "v2:b", "same", 0.8),       # agree
            (2, "v2:a", "same", 0.9), (2, "v2:b", "mutex", 0.9),      # disagree
            (3, "v2:a", "unrelated", 0.9),                            # primary says no
            (4, "v2:a", "mutex", 0.9),                                # secondary missing
        ])
        hdb.commit()
        name = bt.materialize_ensemble(hdb, "v2:a", "v2:b")
        got = dict(hdb.execute("SELECT pair_id, relation FROM labels WHERE labeler=?", (name,)).fetchall())
        assert got == {1: "same", 2: "unrelated", 3: "unrelated"}
        conf = hdb.execute("SELECT confidence FROM labels WHERE labeler=? AND pair_id=1", (name,)).fetchone()[0]
        assert conf == 0.8


class TestTradeSource:
    def test_trade_bars_usable_after_hour_closes(self, hdb):
        bars = bt.poly_series(hdb, "T", "trades")
        assert bars[0] == (1775000000 + 3600, 0.60)

    def test_volume_floor_excludes_thin_hours(self, hdb):
        assert bt.poly_series(hdb, "T", "trades", min_volume_usd=500) == []
        cfg = bt.Config("v", "v2:m", ("same",), 0.02, True, min_poly_volume_usd=500)
        assert bt.run_config(hdb, cfg, {})["trades"] == 0

    def test_stale_trade_bar_rejected(self, hdb):
        hdb.execute("DELETE FROM poly_trade_bars WHERE ts > 1775000000")
        cfg = bt.Config("v", "v2:m", ("same",), 0.02, True)
        # only the hour [base, base+1h) traded: entry at base+1h ok, nothing after
        r = bt.run_config(hdb, cfg, {})
        assert r["trades"] == 1 and r["trade_list"][0]["ts"] <= 1775000000 + 2 * 3600


class TestTradesModule:
    def test_yes_price_and_hourly_bars(self):
        from history.trades import hourly_bars, yes_price
        assert yes_price({"price": "0.96", "token_id": "NO"}, "YES") == pytest.approx(0.04)
        assert yes_price({"price": "0.30", "token_id": "YES"}, "YES") == 0.30
        assert yes_price({"price": "1", "token_id": "YES"}, "YES") is None
        trades = [{"price": 0.30, "token_id": "YES", "timestamp": 7200 + 10, "size": 10},
                  {"price": 0.60, "token_id": "NO", "timestamp": 7200 + 50, "size": 10},
                  {"price": 0.50, "token_id": "YES", "timestamp": 3600 + 1, "size": 2}]
        rows = hourly_bars(trades, "YES")
        assert rows[0] == ("YES", 3600, 0.5, 0.5, 1.0, 1)
        tok, hour, last, vwap, vol, n = rows[1]
        assert (hour, n) == (7200, 2) and last == pytest.approx(0.40) and vwap == pytest.approx(0.35)
        assert vol == pytest.approx(10 * 0.30 + 10 * 0.40)

    def test_fetch_trades_follows_cursor_and_flags_truncation(self):
        from unittest.mock import MagicMock
        from history.trades import fetch_trades
        page = lambda more, cur: MagicMock(json=MagicMock(return_value={
            "data": [{"price": 0.5}], "pagination": {"has_more": more, "next_cursor": cur}}))
        s = MagicMock()
        s.get.side_effect = [page(True, "c1"), page(False, None)]
        trades, cut = fetch_trades(s, "C")
        assert len(trades) == 2 and cut is False
        assert s.get.call_args_list[1].kwargs["params"]["cursor"] == "c1"
        s.get.side_effect = [page(True, "c1"), page(True, "c2")]
        assert fetch_trades(s, "C", max_pages=2)[1] is True
