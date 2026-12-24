"""Logical relationships between two binary markets and the arbs each allows.

A risk-free arb is a pair of legs whose combined payout is at least $1 in
every reachable outcome. Which legs qualify depends on the relationship:

    SAME          A <=> B          YES A + NO B,  NO A + YES B
    COMPLEMENT    exactly one YES  YES A + YES B, NO A + NO B
    A_IMPLIES_B   A => B           NO A + YES B
    B_IMPLIES_A   B => A           YES A + NO B
    MUTEX         never both YES   NO A + NO B
    UNRELATED     -                none

The old model only had SAME and "opposite", so an implication such as
"wins the French Open" => "wins a Grand Slam" was forced into "opposite"
and produced fake spreads.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional

from arb.pricing import Quote


class Relation(str, Enum):
    SAME = "same"
    COMPLEMENT = "complement"
    A_IMPLIES_B = "a_implies_b"
    B_IMPLIES_A = "b_implies_a"
    MUTEX = "mutex"
    UNRELATED = "unrelated"


_ALIASES = {
    "same": Relation.SAME, "equivalent": Relation.SAME,
    "complement": Relation.COMPLEMENT, "opposite": Relation.COMPLEMENT,
    "a_implies_b": Relation.A_IMPLIES_B, "a=>b": Relation.A_IMPLIES_B,
    "b_implies_a": Relation.B_IMPLIES_A, "b=>a": Relation.B_IMPLIES_A,
    "mutex": Relation.MUTEX, "mutually_exclusive": Relation.MUTEX,
    "unrelated": Relation.UNRELATED, "none": Relation.UNRELATED,
}

# (side_a, side_b) leg combinations that pay >= $1 in every outcome.
STRATEGIES: dict[Relation, tuple[tuple[str, str], ...]] = {
    Relation.SAME: (("yes", "no"), ("no", "yes")),
    Relation.COMPLEMENT: (("yes", "yes"), ("no", "no")),
    Relation.A_IMPLIES_B: (("no", "yes"),),
    Relation.B_IMPLIES_A: (("yes", "no"),),
    Relation.MUTEX: (("no", "no"),),
    Relation.UNRELATED: (),
}


def parse_relation(value: object) -> Optional[Relation]:
    """Accept a relation string or the legacy ``is_same_outcome`` bool."""
    if isinstance(value, bool):
        return Relation.SAME if value else Relation.COMPLEMENT
    if isinstance(value, str):
        return _ALIASES.get(value.strip().lower().replace(" ", "_"))
    return None


def flip(relation: Relation) -> Relation:
    """The same relationship with A and B swapped."""
    if relation is Relation.A_IMPLIES_B:
        return Relation.B_IMPLIES_A
    if relation is Relation.B_IMPLIES_A:
        return Relation.A_IMPLIES_B
    return relation


@dataclass(frozen=True)
class Arb:
    side_a: str
    side_b: str
    price_a: float
    price_b: float
    fees: float

    @property
    def cost(self) -> float:
        return self.price_a + self.price_b

    @property
    def gross_edge(self) -> float:
        return 1.0 - self.cost

    @property
    def net_edge(self) -> float:
        return 1.0 - self.cost - self.fees

    def describe(self, label_a: str = "A", label_b: str = "B") -> str:
        return (f"BUY {self.side_a.upper()} {label_a} @ {self.price_a:.3f} + "
                f"BUY {self.side_b.upper()} {label_b} @ {self.price_b:.3f}"
                f" (fees {self.fees:.3f})")


FeeFn = Callable[[str, float], float]  # (leg "a"/"b", price) -> fee per contract


def _no_fees(_leg: str, _price: float) -> float:
    return 0.0


def best_arb(qa: Quote, qb: Quote, relation: Relation,
             fee_fn: FeeFn = _no_fees) -> Optional[Arb]:
    """Cheapest risk-free leg pair for ``relation``, by net edge; None if no prices."""
    best: Optional[Arb] = None
    for side_a, side_b in STRATEGIES[relation]:
        pa = qa.yes_ask if side_a == "yes" else qa.no_ask
        pb = qb.yes_ask if side_b == "yes" else qb.no_ask
        if pa is None or pb is None:
            continue
        arb = Arb(side_a, side_b, pa, pb, fee_fn("a", pa) + fee_fn("b", pb))
        if best is None or arb.net_edge > best.net_edge:
            best = arb
    return best


def payout(arb: Arb, result_a: str, result_b: str) -> float:
    """Dollars paid at settlement per contract of each leg."""
    return float(arb.side_a == result_a) + float(arb.side_b == result_b)
