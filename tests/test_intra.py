"""Same-venue scans (NO-sets, Kalshi ladders), multi-leg fills, intra trader."""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from paper import intra_scan as s
from paper import store
from paper.fills import best_set_fill, set_ladder
from paper.intra_trader import IntraTrader

ZERO_FEE = lambda p, n: 0.0  # noqa: E731


def km(ticker, strike_type=None, floor=None, cap=None, yes_ask=None, no_ask=None, rules="", sub=""):
    return {"ticker": ticker, "status": "active", "strike_type": strike_type, "floor_strike": floor,
            "cap_strike": cap, "yes_ask_dollars": yes_ask, "no_ask_dollars": no_ask,
            "rules_primary": rules, "yes_sub_title": sub}


class TestNoSet:
    def test_picks_profitable_subset_and_pays_k_minus_1(self):
        legs = [s.Leg("A", "no", 0.70), s.Leg("B", "no", 0.75), s.Leg("C", "no", 0.999)]
        with patch("paper.intra_scan.leg_fee", return_value=0.0):
            opp = s.no_set("kalshi", "E", "t", legs)
        assert [l.market_id for l in opp.legs] == ["A", "B", "C"]
        assert opp.min_payout == 2.0 and opp.quote_edge == pytest.approx(2 - 2.449)

    def test_needs_two_legs(self):
        with patch("paper.intra_scan.leg_fee", return_value=0.0):
            assert s.no_set("kalshi", "E", "t", [s.Leg("A", "no", 0.5)]) is None

    def test_kalshi_only_mutually_exclusive_events(self):
        markets = [km("A", no_ask="0.40"), km("B", no_ask="0.45")]
        assert any(o.kind == "no_set" for o in s.kalshi_opportunities(
            {"event_ticker": "E", "mutually_exclusive": True, "markets": markets}))
        assert not s.kalshi_opportunities({"event_ticker": "E", "mutually_exclusive": False, "markets": markets})

    def test_poly_no_ask_from_yes_bid_and_no_token(self):
        ev = {"id": 7, "title": "t", "negRisk": True, "markets": [
            {"conditionId": f"C{i}", "clobTokenIds": json.dumps([f"Y{i}", f"N{i}"]), "bestBid": 0.30,
             "active": True, "enableOrderBook": True} for i in range(3)]}
        (opp,) = s.poly_opportunities(ev)
        assert opp.legs[0].ask == pytest.approx(0.70) and opp.legs[0].token == "N0"
        assert opp.legs[0].token_yes == "Y0" and opp.min_payout == 2.0


RULES = "If Blake Corum records {}+ rushing yards in the LA vs Seattle game on Dec 25, 2026, then Yes."


class TestLadders:
    def test_greater_buys_yes_low_no_high(self):
        mk = [km("K-100", "greater", 99.5, yes_ask="0.30", no_ask="0.75", rules=RULES.format(100)),
              km("K-110", "greater", 109.5, yes_ask="0.40", no_ask="0.55", rules=RULES.format(110))]
        (opp,) = s.kalshi_ladders("E", "t", mk)
        assert [(l.market_id, l.side, l.ask) for l in opp.legs] == [("K-100", "yes", 0.30), ("K-110", "no", 0.55)]
        assert opp.min_payout == 1.0

    def test_less_is_mirrored(self):
        r = "If the high is below {} degrees on Dec 25, 2026, then Yes."
        mk = [km("L-30", "less", cap=30, yes_ask="0.2", no_ask="0.7", rules=r.format(30)),
              km("L-40", "less", cap=40, yes_ask="0.5", no_ask="0.4", rules=r.format(40))]
        (opp,) = s.kalshi_ladders("E", "t", mk)
        # below 30 implies below 40: YES on 40 (looser) + NO on 30 (stricter)
        assert [(l.market_id, l.side) for l in opp.legs] == [("L-40", "yes"), ("L-30", "no")]

    def test_different_players_not_paired(self):
        mk = [km("A", "greater", 99.5, yes_ask="0.3", no_ask="0.7", rules=RULES.format(100)),
              km("B", "greater", 109.5, yes_ask="0.3", no_ask="0.7",
                 rules=RULES.format(110).replace("Blake Corum", "Sam Darnold"))]
        assert s.kalshi_ladders("E", "t", mk) == []

    def test_different_deadline_years_not_paired(self):
        r = "If US CO2 emissions are {} Mt or fewer in a year by {}, then Yes."
        mk = [km("A", "less_or_equal", cap=4909.9, yes_ask="0.08", no_ask="0.9", rules=r.format(4909.9, 2025)),
              km("B", "less_or_equal", cap=3317.5, yes_ask="0.2", no_ask="0.83", rules=r.format(3317.5, 2030))]
        assert s.kalshi_ladders("E", "t", mk) == []

    def test_exact_value_markets_excluded(self):
        r = "If exactly {} launches reach space in 2026, then Yes."
        mk = [km("A", "less", 5, 5, yes_ask="0.01", no_ask="0.01", rules=r.format(5)),
              km("B", "less", 6, 6, yes_ask="0.01", no_ask="0.5", rules=r.format(6))]
        assert s.kalshi_ladders("E", "t", mk) == []


class TestSetFills:
    def test_vwap_per_leg_and_roc_filter(self):
        asks = [[(0.45, 1000)], [(0.45, 30), (0.60, 1000)]]
        ladder = set_ladder(asks, [ZERO_FEE, ZERO_FEE], 1.0)
        assert ladder[0].net_edge == pytest.approx(0.10)
        assert ladder[-1].net_edge < 0
        best = best_set_fill(ladder)
        assert best.contracts == 25 and best.return_on_capital == pytest.approx(0.1 / 0.9)
        assert best_set_fill(ladder, min_roc=0.5) is None


@pytest.fixture()
def trader(tmp_path):
    return IntraTrader(MagicMock(), store.connect(str(tmp_path / "p.db")), session=MagicMock())


LADDER = s.Opportunity("ladder", "kalshi", "E", "t",
                       (s.Leg("K1", "yes", 0.40), s.Leg("K2", "no", 0.45)), 1.0, 0.15)


class TestIntraTrader:
    def test_opens_once_and_logs_checks(self, trader):
        asks = {"K1": {"yes": [(0.40, 500)]}, "K2": {"no": [(0.45, 500)]}}
        with patch("paper.books.fetch_kalshi", side_effect=lambda c, t: asks[t]):
            assert trader.check(LADDER) is True
            assert trader.check(LADDER) is False          # one position per opportunity
        n, contracts = trader._conn.execute("SELECT COUNT(*), MAX(contracts) FROM intra_trades").fetchone()
        assert n == 1 and contracts == 500
        assert trader._conn.execute("SELECT COUNT(*) FROM intra_checks").fetchone()[0] == 1

    def test_thin_book_not_traded(self, trader):
        with patch("paper.books.fetch_kalshi", return_value={"yes": [], "no": []}):
            assert trader.check(LADDER) is False
        assert trader._conn.execute("SELECT reason FROM intra_checks").fetchone()[0] == "books too thin"

    def test_settles_no_set_payout(self, trader):
        opp = s.Opportunity("no_set", "kalshi", "E", "t", tuple(s.Leg(f"K{i}", "no", 0.6) for i in range(3)), 2.0, 0.2)
        with patch("paper.books.fetch_kalshi", return_value={"no": [(0.6, 100)], "yes": []}):
            trader.check(opp)
        results = {"K0": "yes", "K1": "no", "K2": "no"}
        with patch("paper.intra_trader.kalshi_market", side_effect=lambda c, t: ({"result": results[t]}, True)):
            assert trader.settle_open() == 1
        pnl, cost = trader._conn.execute("SELECT pnl, cost FROM intra_trades").fetchone()
        assert pnl == pytest.approx(100 * 2 - cost)

    def test_waits_for_every_leg(self, trader):
        with patch("paper.books.fetch_kalshi", side_effect=lambda c, t: {"yes": [(0.4, 100)], "no": [(0.45, 100)]}):
            trader.check(LADDER)
        with patch("paper.intra_trader.kalshi_market", side_effect=[({"result": "yes"}, True), ({"result": ""}, False)]):
            assert trader.settle_open() == 0

    def test_scan_records_stats(self, trader):
        with patch("paper.intra_scan.kalshi_events", return_value=[]), \
             patch("paper.intra_scan.poly_events", return_value=[]):
            assert trader.run_once() == 0
