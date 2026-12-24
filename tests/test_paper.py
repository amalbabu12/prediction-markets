"""Paper trading: order books, fills, alert hook, settlement, promotion."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from arb.relations import Arb
from paper import books, store
from paper.fills import best_fill, size_ladder
from paper.trader import PaperTrader, is_paper_pair

KALSHI_BOOK = {"orderbook_fp": {"yes_dollars": [["0.3800", "50.00"], ["0.3700", "500.00"]],
                                "no_dollars": [["0.5800", "40.00"], ["0.5500", "1000.00"]]}}
POLY_BOOK = {"asks": [{"price": "0.60", "size": "1000"}, {"price": "0.41", "size": "60"}]}
PAIR = {"id_a": "K1", "id_b": "C1", "platform_a": "kalshi", "platform_b": "polymarket",
        "relation": "same", "question_a": "q", "question_b": "q",
        "token_id_b": "TY", "token_id_no_b": "TN"}
NO_FEES = lambda leg, p, n: 0.0  # noqa: E731


class TestBooks:
    def test_kalshi_asks_from_opposite_bids(self):
        asks = books.kalshi_asks(KALSHI_BOOK)
        assert asks["yes"] == [(0.42, 40.0), (0.45, 1000.0)]
        assert asks["no"] == [(0.62, 50.0), (0.63, 500.0)]

    def test_legacy_cent_levels(self):
        asks = books.kalshi_asks({"orderbook": {"yes": [[38, 5]], "no": [[58, 4]]}})
        assert asks["yes"] == [(0.42, 4.0)]

    def test_poly_asks_sorted_best_first(self):
        assert books.poly_asks(POLY_BOOK) == [(0.41, 60.0), (0.60, 1000.0)]

    def test_vwap_walks_book(self):
        asks = [(0.40, 10), (0.50, 10)]
        assert books.vwap(asks, 10) == pytest.approx(0.40)
        assert books.vwap(asks, 20) == pytest.approx(0.45)
        assert books.vwap(asks, 21) is None


class TestFills:
    def test_edge_shrinks_with_size_and_best_fill_maximises_profit(self):
        ladder = size_ladder([(0.42, 40), (0.45, 1000)], [(0.41, 60), (0.60, 1000)], NO_FEES)
        assert [f.contracts for f in ladder] == [10, 25, 50, 100, 250, 500, 1000]
        assert ladder[0].net_edge == pytest.approx(0.17)
        assert ladder[-1].net_edge < 0
        best = best_fill(ladder)
        assert best.net_edge >= 0.01 and best.profit == max(f.profit for f in ladder if f.net_edge >= 0.01)

    def test_no_fill_when_edge_gone(self):
        ladder = size_ladder([(0.60, 100)], [(0.45, 100)], NO_FEES)
        assert best_fill(ladder) is None


@pytest.fixture()
def trader(tmp_path):
    t = PaperTrader(MagicMock(), store.connect(str(tmp_path / "p.db")), session=MagicMock())
    t._fee_bps["C1"] = 0.0
    return t


class TestTrader:
    def test_only_new_pipeline_pairs(self):
        assert is_paper_pair(PAIR)
        assert not is_paper_pair({**PAIR, "relation": None})
        assert not is_paper_pair({**PAIR, "platform_a": "polymarket"})

    def test_alert_opens_one_position_using_real_depth(self, trader):
        arb = Arb("yes", "no", 0.45, 0.45, 0.0)
        with patch("paper.books.fetch_kalshi", return_value=books.kalshi_asks(KALSHI_BOOK)), \
             patch("paper.books.fetch_poly", return_value=books.poly_asks(POLY_BOOK)) as fp:
            trader.on_alert(PAIR, arb, {})
            trader.on_alert(PAIR, arb, {})  # duplicate alert: no second position
        assert fp.call_args[0][1] == "TN"   # buys the NO token
        trades = store.open_trades(trader._conn)
        assert len(trades) == 1 and trades[0]["contracts"] in (25, 50)
        assert trader._conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0] == 1

    def test_thin_book_logged_not_traded(self, trader):
        with patch("paper.books.fetch_kalshi", return_value={"yes": [], "no": []}), \
             patch("paper.books.fetch_poly", return_value=[]):
            trader.on_alert(PAIR, Arb("yes", "no", 0.45, 0.45, 0.0), {})
        row = trader._conn.execute("SELECT filled, reason FROM alerts").fetchone()
        assert row == (0, "books too thin")
        assert store.open_trades(trader._conn) == []

    def test_settlement_pays_relation_outcome(self, trader):
        with patch("paper.books.fetch_kalshi", return_value=books.kalshi_asks(KALSHI_BOOK)), \
             patch("paper.books.fetch_poly", return_value=books.poly_asks(POLY_BOOK)):
            trader.on_alert(PAIR, Arb("yes", "no", 0.45, 0.45, 0.0), {})
        t = store.open_trades(trader._conn)[0]
        with patch("paper.trader.kalshi_market", return_value=({"result": "yes"}, True)), \
             patch("paper.trader.poly_resolution", return_value="yes"):
            assert trader.settle_open() == 1
        pnl, status = trader._conn.execute("SELECT pnl, status FROM paper_trades").fetchone()
        assert status == "settled"
        assert pnl == pytest.approx(t["contracts"] - t["cost"], abs=1e-3)

    def test_unresolved_stays_open(self, trader):
        with patch("paper.books.fetch_kalshi", return_value=books.kalshi_asks(KALSHI_BOOK)), \
             patch("paper.books.fetch_poly", return_value=books.poly_asks(POLY_BOOK)):
            trader.on_alert(PAIR, Arb("yes", "no", 0.45, 0.45, 0.0), {})
        with patch("paper.trader.kalshi_market", return_value=({"result": ""}, False)), \
             patch("paper.trader.poly_resolution", return_value=None):
            assert trader.settle_open() == 0


class TestPromotion:
    def test_only_agreeing_confident_open_pairs(self, tmp_path):
        from history.db import connect
        from paper.discover import agreed_pairs
        c = connect(str(tmp_path / "l.db"))
        future, past = "2099-01-01T00:00:00Z", "2001-01-01T00:00:00Z"
        for i, close in enumerate([future, future, future, past], start=1):
            c.execute("""INSERT INTO pairs (id, kalshi_ticker, kalshi_q, kalshi_close, poly_cid, poly_q)
                         VALUES (?,?,?,?,?,?)""", (i, f"K{i}", "q", close, f"C{i}", "q"))
        c.execute("INSERT INTO pairs (id, kalshi_ticker, kalshi_q, kalshi_close, poly_cid, poly_q) "
                  "VALUES (5,'K5','q',?,'C5','q')", (future,))
        c.executemany("INSERT INTO labels VALUES (?,?,?,?,?)", [
            (1, "a", "same", 0.9, "with-rules"), (1, "b", "same", 0.85, "with-rules"),  # agree
            (2, "a", "same", 0.9, "with-rules"), (2, "b", "mutex", 0.9, "with-rules"),  # disagree
            (3, "a", "same", 0.5, "with-rules"),                                        # low conf
            (4, "a", "same", 0.9, "with-rules"),                                        # closed
            (5, "a", "same", 0.9, None),                                                # no rules seen
        ])
        assert [r[0] for r in agreed_pairs(c, 0.8, min_labelers=1)] == ["K1"]
        assert [r[0] for r in agreed_pairs(c, 0.8)] == ["K1"]          # K1 has two labelers
        c.execute("DELETE FROM labels WHERE pair_id=1 AND labeler='b'")
        assert agreed_pairs(c, 0.8) == []                              # one model is not enough

    def test_watcher_calls_alert_hook(self):
        from detect_arbitrage import ArbitrageWatcher
        hook = MagicMock()
        with patch("detect_arbitrage.KalshiWSClient"), patch("detect_arbitrage.PolymarketWSClient"):
            w = ArbitrageWatcher(sf=MagicMock(), kalshi_client=MagicMock(), spread_threshold=0.02,
                                 on_alert=hook)
        pair = {**PAIR, "is_same_outcome": True, "confidence_score": 0.9, "category": "", "rationale": ""}
        w._pairs[("K1", "C1")] = pair
        w._market_to_pairs = {"K1": [("K1", "C1")], "C1": [("K1", "C1")]}
        with patch("detect_arbitrage._print_opportunity"), patch("detect_arbitrage._upsert_pair"), \
             patch.object(w, "_update_pair_prices"), \
             patch("detect_arbitrage.threading.Thread") as th:
            th.return_value.start.side_effect = lambda: w._run_alert_hook(*th.call_args.kwargs["args"])
            w._on_price("C1", "no", 0.41)
            w._on_quote("K1", {"yes": 0.40, "no": 0.62})
        assert hook.call_count == 1 and hook.call_args[0][0] is pair


def test_poly_open_pages_and_dedupes_across_day_windows():
    import json as _json
    from paper.discover import poly_open
    mk = lambda i: {"conditionId": f"C{i}", "question": "q", "endDate": "2027-01-01T00:00:00Z",
                    "clobTokenIds": _json.dumps(["1", "2"]), "enableOrderBook": True,
                    "outcomes": '["Yes","No"]'}
    resp = lambda rows, code=200: MagicMock(status_code=code, json=MagicMock(return_value=rows))
    s = MagicMock()
    # day 0: two pages then empty; day 1: offset cap (422) right away
    s.get.side_effect = [resp([mk(i) for i in range(100)]), resp([mk(i) for i in range(100, 150)]),
                         resp([]), resp([], 422)]
    out = poly_open(s, days=1)
    assert len(out) == 150
    assert s.get.call_args_list[1].kwargs["params"]["offset"] == 100


def test_status_report(tmp_path):
    from paper.status import report
    c = store.connect(str(tmp_path / "p.db"))
    out = report(c, markets_db=str(tmp_path / "missing.db"))
    assert "alerts: 0" in out and "settled: 0" in out


class TestRules:
    def test_prompt_includes_clipped_rules(self):
        from forecasting.relation_prompts import RULES_CHARS, format_pairs
        out = format_pairs([{"id": 1, "q_a": "snow?", "q_b": "snow?", "rules_a": "trace counts\nas yes",
                             "rules_b": "x" * 1000}])
        assert "A rules: trace counts as yes" in out
        assert "x" * RULES_CHARS + "..." in out and "x" * (RULES_CHARS + 1) not in out
        assert "rules" not in format_pairs([{"id": 1, "q_a": "a", "q_b": "b"}])

    def test_rule_blind_related_labels_dropped_for_relabel(self, tmp_path):
        from history.db import connect
        from paper.discover import drop_rule_blind_labels
        c = connect(str(tmp_path / "l.db"))
        c.execute("INSERT INTO pairs (id, kalshi_ticker, kalshi_q, poly_cid, poly_q, kalshi_rules) "
                  "VALUES (1,'K','q','C','q','trace counts')")
        c.executemany("INSERT INTO labels VALUES (1,?,?,0.9,?)",
                      [("a", "same", None), ("b", "unrelated", None), ("c", "same", "with-rules")])
        assert drop_rule_blind_labels(c) == 1
        assert {r[0] for r in c.execute("SELECT labeler FROM labels")} == {"b", "c"}

    def test_demote_removes_paper_pairs_no_longer_agreed(self, tmp_path):
        from db.models import WatchedPair, init_db
        from paper.discover import demote
        sf = init_db(str(tmp_path / "m.db"))
        with sf() as s:
            for a, cat in (("K1", "paper"), ("K2", "paper"), ("K3", "other")):
                s.add(WatchedPair(is_same_outcome=True, id_a=a, platform_a="kalshi", question_a="q",
                                  id_b="C", platform_b="polymarket", question_b="q", category=cat))
            s.commit()
        assert demote(sf, {("K1", "C")}) == 1
        with sf() as s:
            assert sorted(r.id_a for r in s.query(WatchedPair)) == ["K1", "K3"]


def test_huge_edge_logged_not_traded(trader):
    with patch("paper.books.fetch_kalshi") as fk:
        trader.on_alert(PAIR, Arb("no", "yes", 0.17, 0.40, 0.01), {})
        trader.on_alert(PAIR, Arb("no", "yes", 0.17, 0.40, 0.01), {})
    fk.assert_not_called()
    assert store.open_trades(trader._conn) == []
    assert trader._conn.execute("SELECT COUNT(*), MIN(reason) FROM alerts").fetchone() == (1, "edge too large to trust")


def test_watcher_drops_pairs_removed_from_db():
    from detect_arbitrage import ArbitrageWatcher
    with patch("detect_arbitrage.KalshiWSClient"), patch("detect_arbitrage.PolymarketWSClient"):
        w = ArbitrageWatcher(sf=MagicMock(), kalshi_client=MagicMock(), spread_threshold=0.02)
    w._pairs = {("K1", "C1"): {}, ("K2", "C2"): {}}
    w._market_to_pairs = {"K1": [("K1", "C1")], "C1": [("K1", "C1")], "K2": [("K2", "C2")], "C2": [("K2", "C2")]}
    w._drop_removed({("K1", "C1")})
    assert list(w._pairs) == [("K1", "C1")] and w._market_to_pairs["K2"] == []


def test_repeat_alert_upserts_instead_of_failing(tmp_path):
    from db.models import ArbitragePair, init_db
    from detect_arbitrage import _upsert_pair
    sf = init_db(str(tmp_path / "m.db"))
    a = {"id": "K", "platform": "kalshi", "question": "q", "price_yes": 0.4}
    b = {"id": "C", "platform": "polymarket", "question": "q", "price_yes": 0.5}
    _upsert_pair(sf, a, b, 0.05, 0.9, "", "")
    _upsert_pair(sf, a, b, 0.08, 0.9, "", "")
    with sf() as s:
        rows = s.query(ArbitragePair).all()
        assert len(rows) == 1 and rows[0].spread == 0.08


def test_alert_hook_runs_even_if_alert_row_write_fails():
    from detect_arbitrage import ArbitrageWatcher
    hook = MagicMock()
    with patch("detect_arbitrage.KalshiWSClient"), patch("detect_arbitrage.PolymarketWSClient"):
        w = ArbitrageWatcher(sf=MagicMock(), kalshi_client=MagicMock(), spread_threshold=0.02, on_alert=hook)
    pair = {**PAIR, "is_same_outcome": True, "confidence_score": 0.9, "category": "", "rationale": ""}
    w._pairs[("K1", "C1")] = pair
    w._market_to_pairs = {"K1": [("K1", "C1")], "C1": [("K1", "C1")]}
    with patch("detect_arbitrage._print_opportunity"), \
         patch("detect_arbitrage._upsert_pair", side_effect=Exception("UNIQUE constraint failed")), \
         patch.object(w, "_update_pair_prices"), patch("detect_arbitrage.threading.Thread") as th:
        th.return_value.start.side_effect = lambda: w._run_alert_hook(*th.call_args.kwargs["args"])
        w._on_price("C1", "no", 0.41)
        w._on_quote("K1", {"yes": 0.40, "no": 0.62})
    assert hook.call_count == 1
