"""Unit tests for arb.pricing, arb.fees and arb.relations."""
from __future__ import annotations

import pytest

from arb.fees import fee_per_contract, kalshi_taker_fee, polymarket_taker_fee
from arb.pricing import Quote, best_ask, best_bid, kalshi_cents, kalshi_quote, kalshi_volume, to_float
from arb.relations import Relation, best_arb, flip, parse_relation, payout


class TestKalshiQuote:
    def test_dollar_fields(self):
        q = kalshi_quote({"yes_ask_dollars": "0.0300", "yes_bid_dollars": "0.0100",
                          "no_ask_dollars": "0.9900", "no_bid_dollars": "0.9700"})
        assert q.yes_ask == pytest.approx(0.03)
        assert q.no_ask == pytest.approx(0.99)

    def test_legacy_cent_fields(self):
        q = kalshi_quote({"yes_ask": 65, "no_ask": 38})
        assert (q.yes_ask, q.no_ask) == (pytest.approx(0.65), pytest.approx(0.38))

    def test_ws_ticker_derives_no_ask_from_yes_bid(self):
        q = kalshi_quote({"yes_bid_dollars": "0.1450", "yes_ask_dollars": "0.1570"})
        assert q.yes_ask == pytest.approx(0.157)
        assert q.no_ask == pytest.approx(0.855)

    def test_empty_bid_means_no_no_ask(self):
        q = kalshi_quote({"yes_bid_dollars": "0.0000", "yes_ask_dollars": "1.0000"})
        assert q.yes_ask is None and q.no_ask is None
        assert not q.complete

    def test_cents_and_volume_helpers(self):
        m = {"yes_ask_dollars": "0.6200", "volume_fp": "10.40", "volume": None}
        assert kalshi_cents(m, "yes_ask") == 62
        assert kalshi_volume(m) == pytest.approx(10.4)
        assert kalshi_volume({"volume": 7}) == 7

    def test_to_float(self):
        assert to_float("0.5") == 0.5
        assert to_float("nan") is None
        assert to_float("x") is None


class TestBook:
    def test_best_levels_ignore_order(self):
        asks = [{"price": "0.999", "size": "1"}, {"price": "0.42", "size": "5"}]
        bids = [["0.10", "3"], ["0.40", "1"]]
        assert best_ask(asks) == pytest.approx(0.42)
        assert best_bid(bids) == pytest.approx(0.40)
        assert best_ask([]) is None


class TestFees:
    def test_kalshi_fee_rounds_up_per_order(self):
        # 0.07 * 100 * 0.5 * 0.5 = 1.75 dollars
        assert kalshi_taker_fee(0.5, 100) == pytest.approx(1.75)
        # one contract at 50c: 0.0175 -> rounds up to 0.02
        assert kalshi_taker_fee(0.5, 1) == pytest.approx(0.02)
        assert kalshi_taker_fee(1.0, 10) == 0.0

    def test_polymarket_fee_zero_by_default(self):
        assert polymarket_taker_fee(0.5) == 0.0
        # 100 shares x 0.05 x 0.2 x 0.8 = 0.80 dollars
        assert polymarket_taker_fee(0.2, fee_rate_bps=500, contracts=100) == pytest.approx(0.8)

    def test_fee_per_contract(self):
        assert fee_per_contract("kalshi", 0.5, contracts=100) == pytest.approx(0.0175)
        with pytest.raises(ValueError):
            fee_per_contract("other", 0.5)


class TestRelations:
    def test_parse(self):
        assert parse_relation(True) is Relation.SAME
        assert parse_relation(False) is Relation.COMPLEMENT
        assert parse_relation("A_implies_B") is Relation.A_IMPLIES_B
        assert parse_relation("opposite") is Relation.COMPLEMENT
        assert parse_relation("weird") is None
        assert flip(Relation.A_IMPLIES_B) is Relation.B_IMPLIES_A

    def test_same_picks_cheaper_side(self):
        arb = best_arb(Quote(0.55, 0.50), Quote(0.60, 0.35), Relation.SAME)
        assert (arb.side_a, arb.side_b) == ("yes", "no")
        assert arb.gross_edge == pytest.approx(0.10)

    def test_implication_only_allows_no_a_yes_b(self):
        # French Open (A) => any Grand Slam (B)
        arb = best_arb(Quote(0.10, 0.92), Quote(0.30, 0.72), Relation.A_IMPLIES_B)
        assert (arb.side_a, arb.side_b) == ("no", "yes")
        assert arb.gross_edge == pytest.approx(1 - 0.92 - 0.30)

    def test_unrelated_has_no_arb(self):
        assert best_arb(Quote(0.1, 0.1), Quote(0.1, 0.1), Relation.UNRELATED) is None

    def test_fees_reduce_net_edge(self):
        arb = best_arb(Quote(0.45, 0.56), Quote(0.50, 0.50), Relation.SAME,
                       fee_fn=lambda leg, p: 0.02)
        assert arb.net_edge == pytest.approx(arb.gross_edge - 0.04)

    @pytest.mark.parametrize("relation,outcomes", [
        (Relation.SAME, [("yes", "yes"), ("no", "no")]),
        (Relation.COMPLEMENT, [("yes", "no"), ("no", "yes")]),
        (Relation.A_IMPLIES_B, [("yes", "yes"), ("no", "yes"), ("no", "no")]),
        (Relation.MUTEX, [("yes", "no"), ("no", "yes"), ("no", "no")]),
    ])
    def test_every_strategy_pays_at_least_one_dollar(self, relation, outcomes):
        q = Quote(0.5, 0.5)
        for side_a, side_b in __import__("arb.relations").relations.STRATEGIES[relation]:
            from arb.relations import Arb
            arb = Arb(side_a, side_b, 0.5, 0.5, 0.0)
            for ra, rb in outcomes:
                assert payout(arb, ra, rb) >= 1.0, (relation, side_a, side_b, ra, rb)
        assert best_arb(q, q, relation) is not None
