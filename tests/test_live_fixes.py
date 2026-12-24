"""Regression tests for the live-path fixes, using payloads captured from the
real APIs in December 2026."""
from __future__ import annotations

import asyncio
import json
import sqlite3
from unittest.mock import MagicMock, patch

import pytest

from arb.relations import Relation

KALSHI_TICKER_MSG = {
    "type": "ticker", "sid": 1,
    "msg": {"market_ticker": "KXTEST-1", "price_dollars": "0.0000",
            "yes_bid_dollars": "0.1450", "yes_ask_dollars": "0.1570",
            "volume_fp": "0.00", "ts": 1798097693},
}
POLY_PRICE_CHANGE = {
    "market": "0xafef", "event_type": "price_change", "timestamp": "1798097707052",
    "price_changes": [
        {"asset_id": "TOK_YES", "price": "0.298", "size": "0", "side": "BUY",
         "best_bid": "0.371", "best_ask": "0.372"},
        {"asset_id": "TOK_NO", "price": "0.702", "size": "0", "side": "SELL",
         "best_bid": "0.628", "best_ask": "0.629"},
    ],
}
POLY_BOOK = {"event_type": "book", "asset_id": "TOK_YES", "market": "0xafef",
             "bids": [{"price": "0.36", "size": "10"}],
             "asks": [{"price": "0.999", "size": "242206"}, {"price": "0.38", "size": "5"}]}
POLY_LAST_TRADE = {"event_type": "last_trade_price", "asset_id": "TOK_YES", "price": "0.5"}


class _FakeWS:
    def __init__(self, messages):
        self._messages = [json.dumps(m) for m in messages]

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._messages:
            raise StopAsyncIteration
        return self._messages.pop(0)


class TestKalshiWS:
    def test_ticker_dollar_fields_emit_yes_and_no_asks(self):
        from clients.ws_kalshi import KalshiWSClient
        got = []
        client = KalshiWSClient(auth_headers_fn=dict, on_price=lambda *a: got.append(a))
        asyncio.run(client._recv_loop(_FakeWS([KALSHI_TICKER_MSG])))
        assert got[0] == ("KXTEST-1", "yes", pytest.approx(0.157))
        assert got[1] == ("KXTEST-1", "no", pytest.approx(0.855))


class TestPolymarketWS:
    def _client(self, got):
        from clients.ws_polymarket import PolymarketWSClient
        c = PolymarketWSClient(on_price=lambda *a: got.append(a))
        c._token_to_market.update({"TOK_YES": ("CID", "yes"), "TOK_NO": ("CID", "no")})
        return c

    def test_price_change_array_reports_best_asks_per_side(self):
        got = []
        self._client(got)._handle_msg(POLY_PRICE_CHANGE)
        assert got == [("CID", "yes", 0.372), ("CID", "no", 0.629)]

    def test_book_uses_lowest_ask_not_first_level(self):
        got = []
        self._client(got)._handle_msg(POLY_BOOK)
        assert got == [("CID", "yes", 0.38)]

    def test_last_trade_and_unknown_assets_are_ignored(self):
        got = []
        c = self._client(got)
        c._handle_msg(POLY_LAST_TRADE)
        c._handle_msg({"event_type": "book", "asset_id": "OTHER", "asks": [["0.4", "1"]]})
        assert got == []


class TestDetectorPrices:
    def test_kalshi_rest_dollar_fields(self):
        from detect_arbitrage import _get_prices
        m = {"yes_ask_dollars": "0.0300", "no_ask_dollars": "0.9900"}
        assert _get_prices(m, "kalshi") == (pytest.approx(0.03), pytest.approx(0.99))

    def test_polymarket_prefers_best_ask_over_mid(self):
        from detect_arbitrage import _get_prices
        m = {"bestAsk": 0.41, "bestBid": 0.39, "outcomePrices": '["0.40", "0.60"]'}
        assert _get_prices(m, "polymarket") == (0.41, pytest.approx(0.61))
        assert _get_prices({"outcomePrices": '["0.40", "0.60"]'}, "polymarket") == (0.40, 0.60)


class TestRequeue:
    def _detector(self):
        from detect_arbitrage import StreamingDetector
        with patch("detect_arbitrage.threading.Thread"):
            return StreamingDetector(backend_factory=MagicMock, sf=MagicMock())

    def test_llm_outage_requeues_batch(self):
        from forecasting.llm import LLMUnavailable
        det = self._detector()
        batch = [(None, [{"question": "q"}], 0)]
        with patch("detect_arbitrage._discover_pairs_in_batch", side_effect=LLMUnavailable("down")), \
             patch("detect_arbitrage.time.sleep"):
            det._process_batch(batch)
        assert det._llm_queue.get_nowait() == (None, [{"question": "q"}], 1)

    def test_gives_up_after_max_attempts(self):
        from detect_arbitrage import MAX_LLM_ATTEMPTS
        from forecasting.llm import LLMUnavailable
        det = self._detector()
        batch = [(None, [{"question": "q"}], MAX_LLM_ATTEMPTS - 1)]
        with patch("detect_arbitrage._discover_pairs_in_batch", side_effect=LLMUnavailable("down")), \
             patch("detect_arbitrage.time.sleep"):
            det._process_batch(batch)
        assert det._llm_queue.empty()

    def test_reversed_pair_is_flipped_to_anchor_first(self):
        det = self._detector()
        group = [{"question": "anchor", "id": "A", "platform": "kalshi", "price_yes": None, "price_no": None},
                 {"question": "nbr", "id": "B", "platform": "polymarket", "price_yes": None, "price_no": None}]
        with patch("detect_arbitrage._upsert_watched_pair") as up:
            det._handle_pair(group, "sports", {"question_a": "nbr", "question_b": "anchor",
                                               "relation": "a_implies_b", "confidence_score": 0.9})
        assert up.call_args[0][3] is Relation.B_IMPLIES_A
        assert up.call_args[0][1]["id"] == "A"

    def test_unrelated_and_low_confidence_pairs_dropped(self):
        det = self._detector()
        group = [{"question": "a", "id": "A", "platform": "kalshi"},
                 {"question": "b", "id": "B", "platform": "polymarket"}]
        with patch("detect_arbitrage._upsert_watched_pair") as up:
            det._handle_pair(group, "x", {"question_a": "a", "question_b": "b",
                                          "relation": "unrelated", "confidence_score": 1})
            det._handle_pair(group, "x", {"question_a": "a", "question_b": "b",
                                          "relation": "same", "confidence_score": 0.5})
        up.assert_not_called()


class TestLLMErrors:
    def test_model_not_found_raises_instead_of_empty_string(self):
        from forecasting.llm import LLMUnavailable, OpenAICompatibleBackend
        backend = OpenAICompatibleBackend(model="gone", api_key="k", base_url="http://x")
        fake = MagicMock()
        fake.chat.completions.create.side_effect = Exception(
            "Error code: 404 - model `gone` does not exist")

        async def _close():
            return None
        fake.close = _close
        with patch("openai.AsyncOpenAI", return_value=fake):
            with pytest.raises(LLMUnavailable):
                asyncio.run(backend.generate("hi"))


class TestMigration:
    def test_relation_column_added_to_existing_table(self, tmp_path):
        from db.models import init_db
        path = tmp_path / "old.db"
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE watched_pairs (id INTEGER PRIMARY KEY, is_same_outcome BOOLEAN NOT NULL,"
                     " id_a VARCHAR NOT NULL, platform_a VARCHAR NOT NULL, id_b VARCHAR NOT NULL,"
                     " platform_b VARCHAR NOT NULL)")
        conn.commit()
        conn.close()
        init_db(str(path))
        cols = {r[1] for r in sqlite3.connect(path).execute("PRAGMA table_info(watched_pairs)")}
        assert "relation" in cols

    def test_busy_timeout_set(self, tmp_path):
        from sqlalchemy import text
        from db.models import init_db
        sf = init_db(str(tmp_path / "x.db"))
        with sf() as s:
            assert s.execute(text("PRAGMA busy_timeout")).scalar() == 30000


class TestCloseChecker:
    def _session(self):
        s = MagicMock()
        return s

    def test_404_falls_back_to_historical(self):
        import requests
        from collectors import close_checker as cc
        resp = MagicMock(status_code=404)
        client = MagicMock()
        client.get_market.side_effect = requests.HTTPError(response=resp)
        client.get_historical_market.return_value = {"status": "finalized", "result": "no"}
        session = self._session()
        assert cc._refresh_kalshi(session, client, "KX-1") == ("updated", "finalized")
        params = session.execute.call_args[0][1]
        assert params["status"] == "finalized" and params["result"] == "no"

    def test_missing_everywhere_is_404(self):
        import requests
        from collectors import close_checker as cc
        err = requests.HTTPError(response=MagicMock(status_code=404))
        client = MagicMock()
        client.get_market.side_effect = err
        client.get_historical_market.side_effect = err
        assert cc._refresh_kalshi(self._session(), client, "KX-1") == ("404", None)


class TestKalshiDbFields:
    def test_dollar_payload_maps_to_cent_columns(self):
        from arb.pricing import kalshi_db_fields
        f = kalshi_db_fields({"yes_ask_dollars": "0.0300", "yes_bid_dollars": "0.0100",
                              "last_price_dollars": "0.0100", "volume_fp": "10.40"})
        assert f["yes_ask"] == 3 and f["yes_bid"] == 1 and f["last_price"] == 1
        assert f["volume"] == pytest.approx(10.4)
        assert f["no_ask"] is None


class TestWatcherQuotes:
    def _watcher(self):
        from detect_arbitrage import ArbitrageWatcher
        with patch("detect_arbitrage.KalshiWSClient"), patch("detect_arbitrage.PolymarketWSClient"):
            w = ArbitrageWatcher(sf=MagicMock(), kalshi_client=MagicMock(), spread_threshold=0.02)
        pair = {"db_id": 1, "is_same_outcome": True, "relation": "same",
                "id_a": "K", "platform_a": "kalshi", "question_a": "q",
                "id_b": "C", "platform_b": "polymarket", "question_b": "q",
                "confidence_score": 0.9, "category": "", "rationale": ""}
        w._pairs[("K", "C")] = pair
        w._market_to_pairs = {"K": [("K", "C")], "C": [("K", "C")]}
        return w

    def test_none_clears_cached_side(self):
        w = self._watcher()
        w._on_quote("K", {"yes": 0.4, "no": 0.62})
        w._on_quote("K", {"yes": 0.41, "no": None})
        assert set(w._prices["K"]) == {"yes"}

    def test_stale_quotes_ignored(self):
        import detect_arbitrage as da
        w = self._watcher()
        with patch("detect_arbitrage._print_opportunity") as alert, patch("detect_arbitrage._upsert_pair"), \
             patch.object(w, "_update_pair_prices"):
            w._on_quote("K", {"yes": 0.40, "no": 0.62})
            # make Kalshi quote stale
            w._prices["K"] = {s: (p, ts - da.MAX_QUOTE_AGE_S - 1) for s, (p, ts) in w._prices["K"].items()}
            w._on_price("C", "no", 0.41)
            alert.assert_not_called()
            w._on_quote("K", {"yes": 0.40, "no": 0.62})  # fresh again -> arb 1-0.40-0.41
            assert alert.call_count == 1

    def test_alerts_throttled_unless_edge_improves(self):
        w = self._watcher()
        with patch("detect_arbitrage._print_opportunity") as alert, patch("detect_arbitrage._upsert_pair"), \
             patch.object(w, "_update_pair_prices"):
            w._on_price("C", "no", 0.41)
            for _ in range(5):
                w._on_quote("K", {"yes": 0.40, "no": 0.62})
            assert alert.call_count == 1
            w._on_quote("K", {"yes": 0.35, "no": 0.62})  # edge +5c
            assert alert.call_count == 2

    def test_legacy_opposite_rows_not_traded(self):
        from detect_arbitrage import _row_relation
        assert _row_relation(False) is None
        assert _row_relation(True) is Relation.SAME
        assert _row_relation("mutex") is Relation.MUTEX

    def test_daily_limit_does_not_consume_attempts(self):
        from detect_arbitrage import StreamingDetector, MAX_LLM_ATTEMPTS
        from forecasting.llm import LLMDailyLimit
        with patch("detect_arbitrage.threading.Thread"):
            det = StreamingDetector(backend_factory=MagicMock, sf=MagicMock())
        batch = [(None, ["g"], MAX_LLM_ATTEMPTS - 1)]
        with patch("detect_arbitrage._discover_pairs_in_batch", side_effect=LLMDailyLimit("quota")), \
             patch("detect_arbitrage.time.sleep"):
            det._process_batch(batch)
        assert det._llm_queue.get_nowait() == (None, ["g"], MAX_LLM_ATTEMPTS - 1)

    def test_kalshi_ws_on_quote_sends_both_sides_at_once(self):
        from clients.ws_kalshi import KalshiWSClient
        got = []
        c = KalshiWSClient(auth_headers_fn=dict, on_price=MagicMock(), on_quote=lambda t, q: got.append((t, q)))
        asyncio.run(c._recv_loop(_FakeWS([KALSHI_TICKER_MSG])))
        assert got == [("KXTEST-1", {"yes": pytest.approx(0.157), "no": pytest.approx(0.855)})]

    def test_poly_empty_ask_side_clears(self):
        from clients.ws_polymarket import PolymarketWSClient
        got = []
        c = PolymarketWSClient(on_price=lambda *a: got.append(a))
        c._token_to_market["TOK_YES"] = ("CID", "yes")
        c._handle_msg({"event_type": "book", "asset_id": "TOK_YES", "bids": [], "asks": []})
        assert got == [("CID", "yes", None)]
