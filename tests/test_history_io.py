"""Labeler and backfill I/O paths with the network mocked out."""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from history import backfill as bf
from history import labeler as lb
from history.db import connect


@pytest.fixture()
def hdb(tmp_path):
    conn = connect(str(tmp_path / "h.db"))
    rows = [(i, f"K{i}", f"Kalshi q{i}", "2026-04-01T00:00:00Z", f"C{i}", f"Poly q{i}",
             "2026-04-01T00:00:00Z", f"T{i}", None, 1 - i / 100, "Yes") for i in range(1, 6)]
    conn.executemany("""INSERT INTO pairs (id, kalshi_ticker, kalshi_q, kalshi_close, poly_cid, poly_q,
                        poly_end, poly_token_yes, poly_token_no, similarity, poly_yes_label)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?)""", rows)
    conn.commit()
    return conn


def _resp(status=200, body=None, text="", headers=None):
    r = MagicMock(status_code=status, text=text or json.dumps(body or {}), headers=headers or {})
    r.json.return_value = body or {}
    r.raise_for_status.side_effect = None if status < 400 else Exception(f"HTTP {status}")
    return r


class TestLabelerRun:
    def test_labels_all_pairs_in_batches_and_resumes(self, hdb, tmp_path):
        def fake_groq(model, prompt, max_tokens):
            n = prompt.count("\n   B:")
            return json.dumps({"labels": [{"id": i, "relation": "same", "confidence": 0.9}
                                          for i in range(1, n + 1)]})
        db = str(tmp_path / "h.db")
        with patch("history.labeler.call_groq", side_effect=fake_groq) as groq:
            assert lb.run("v2:m", db, batch_size=2, max_requests=10, limit=None) == 5
            assert groq.call_count == 3
            assert lb.run("v2:m", db, batch_size=2, max_requests=10, limit=None) == 0  # resumable

    def test_stops_on_daily_budget(self, hdb, tmp_path):
        with patch("history.labeler.call_groq", side_effect=lb.DailyBudgetExhausted("rpd")):
            assert lb.run("v2:m", str(tmp_path / "h.db"), 2, 10, None) == 0

    def test_rejects_bad_labeler_name(self, tmp_path):
        with pytest.raises(ValueError):
            lb.run("nonsense", str(tmp_path / "h.db"), 2, 1, None)

    def test_call_groq_retries_then_raises_daily(self):
        seq = [_resp(429, text="Rate limit reached ... tokens per minute", headers={"retry-after": "0"}),
               _resp(200, {"choices": [{"message": {"content": "{}"}}]})]
        with patch("history.labeler.requests.post", side_effect=seq), patch("history.labeler.time.sleep"):
            assert lb.call_groq("openai/gpt-oss-120b", "p", 10) == "{}"
        with patch("history.labeler.requests.post",
                   return_value=_resp(429, text="Rate limit reached for requests per day (RPD)")):
            with pytest.raises(lb.DailyBudgetExhausted):
                lb.call_groq("m", "p", 10)


class TestBackfill:
    def test_poly_history_falls_back_to_coarser_buckets(self):
        s = MagicMock()
        s.get.side_effect = [_resp(200, {"data": []}),
                             _resp(200, {"data": [{"timestamp": 100, "price": "0.4"}]})]
        rows, bucket = bf.poly_history(s, "T1")
        assert bucket == 14400 and rows == [("T1", 100, 0.4, 14400)]

    def test_fetch_and_store_poly(self, hdb):
        with patch("history.backfill.poly_resolution", return_value="no"), \
             patch("history.backfill.poly_history", return_value=([("T1", 100, 0.4, 3600)], 3600)):
            fetched = bf.fetch_poly("C1", "T1")
        bf.store_poly(hdb, fetched)
        assert hdb.execute("SELECT result FROM resolutions WHERE market_id='C1'").fetchone() == ("no",)
        assert hdb.execute("SELECT error FROM fetch_log WHERE market_id='C1'").fetchone() == (None,)

    def test_unresolved_poly_is_retried(self, hdb):
        bf.store_poly(hdb, ("C2", "T2", None, [], None))
        assert hdb.execute("SELECT error FROM fetch_log WHERE market_id='C2'").fetchone() == ("unresolved",)
        hdb.execute("INSERT INTO labels VALUES (2,'v2:m','same',0.9,NULL)")
        _, poly = bf.targets(hdb, fetch_all=False)
        assert ("C2", "T2") in poly

    def test_backfill_kalshi_uses_historical_candles(self, hdb):
        client = MagicMock()
        client._get.side_effect = [
            {"market": {"ticker": "K1", "result": "yes", "close_time": "2026-04-01T00:00:00Z"}},
            {"candlesticks": [{"end_period_ts": 1775000000, "yes_bid": {"close": "0.4100"},
                               "yes_ask": {"close": "0.4300"}, "volume_fp": "12.00"},
                              {"end_period_ts": 1775003600, "yes_bid": {"close": 40},
                               "yes_ask": {"close": 44}, "volume": 3}]},
        ]
        bf.backfill_kalshi(hdb, client, "K1", None)
        assert client._get.call_args_list[1][0][0] == "/historical/markets/K1/candlesticks"
        bars = hdb.execute("SELECT yes_bid, yes_ask FROM kalshi_bars ORDER BY ts").fetchall()
        assert bars == [(0.41, 0.43), (0.40, 0.44)]  # dollar strings and legacy cents
        assert hdb.execute("SELECT result FROM resolutions WHERE market_id='K1'").fetchone() == ("yes",)

    def test_backfill_kalshi_records_errors(self, hdb):
        client = MagicMock()
        client._get.side_effect = Exception("boom")
        bf.backfill_kalshi(hdb, client, "K9", None)
        assert "boom" in hdb.execute("SELECT error FROM fetch_log WHERE market_id='K9'").fetchone()[0]

    def test_live_market_uses_series_endpoint(self):
        client = MagicMock()
        client._get.return_value = {"candlesticks": []}
        bf.kalshi_candles(client, {"ticker": "KXA-1", "event_ticker": "KXA-26"}, False, 0, 1)
        assert client._get.call_args[0][0] == "/series/KXA/markets/KXA-1/candlesticks"


class TestPolyFees:
    def test_fee_bps_from_gamma(self):
        assert bf.fee_bps_from_gamma({"feesEnabled": False}) == 0.0
        assert bf.fee_bps_from_gamma({"feesEnabled": True, "feeSchedule": {"rate": 0.05}}) == pytest.approx(500)

    def test_backfill_poly_fees_updates_rows(self, hdb):
        hdb.execute("INSERT INTO resolutions (platform, market_id, result) VALUES ('polymarket','C1','yes')")
        s = MagicMock()
        s.get.return_value = _resp(200, [{"conditionId": "C1", "feesEnabled": True,
                                          "feeSchedule": {"rate": 0.01}}])
        assert bf.backfill_poly_fees(hdb, s) == 1
        assert hdb.execute("SELECT fee_rate_bps FROM resolutions WHERE market_id='C1'").fetchone()[0] == pytest.approx(100)

    def test_backtest_fee_lookup_prefers_fetched_schedule(self, hdb, tmp_path):
        from history.backtest import poly_fee_rates
        hdb.execute("INSERT INTO resolutions (platform, market_id, result, fee_rate_bps) VALUES ('polymarket','C1','yes',100)")
        rates = poly_fee_rates(str(tmp_path / "missing.db"), ["C1", "C2"], hdb, unknown_bps=500)
        assert rates == {"C1": 100.0, "C2": 500.0}


def test_labeler_stops_cleanly_on_persistent_errors(hdb, tmp_path):
    with patch("history.labeler.call_groq", side_effect=RuntimeError("groq call failed after retries")):
        assert lb.run("v2:m", str(tmp_path / "h.db"), 2, 10, None) == 0
