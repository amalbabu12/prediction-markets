"""Prompts for classifying the logical relationship between two markets.

``RELATION_RULES`` is shared by the offline labeller (history.labeler) and the
live detector (forecasting.relationships) so both are measured on the same
definitions. ``LEGACY_*`` reproduces the original same/opposite prompt for
before/after comparisons.
"""
from __future__ import annotations

RELATIONS = ("same", "complement", "a_implies_b", "b_implies_a", "mutex", "unrelated")

RELATION_RULES = """\
Classify how market A and market B resolve relative to each other. Pick exactly one:

- same: A resolves YES if and only if B resolves YES. Same event, same threshold, \
same direction, same time window, same resolution criteria.
- complement: exactly one of A and B resolves YES (e.g. "X wins" vs "Y wins" in a \
two-way contest with no draw, or "above 5%" vs "at or below 5%").
- a_implies_b: whenever A is YES, B must be YES, but B can be YES without A \
(e.g. A "wins the French Open", B "wins any Grand Slam in 2026"; A "above $100k", \
B "above $90k" on the same date).
- b_implies_a: the reverse of a_implies_b.
- mutex: A and B can never both be YES, but both can be NO (e.g. two different \
candidates winning the same race that has other candidates).
- unrelated: none of the above holds with certainty.

Be strict. A logical relationship must hold in EVERY possible world, not just \
usually. Check carefully:
- Different time windows ("during the State of the Union" vs "before Apr 1"; \
markets closing days apart) usually break "same"; a shorter window often implies \
the longer one.
- Game/map/set winner is NOT the same as match/series winner.
- Different thresholds, dates, units, or "at least" vs "exactly" break "same".
- A draw, tie, cancellation or a third candidate breaks "complement" (use mutex).
- When resolution rules are given they override the titles. Compare the data source/station, thresholds, how a trace or tie is counted, and the cut-off time. "Any amount incl. a trace" vs "0.1 inch or more" is NOT same: the stricter market implies the looser one.
- If you are unsure, answer unrelated."""

PAIRWISE_SYSTEM = (
    "You are a careful analyst of prediction market contracts. "
    "Respond with valid JSON only."
)

PAIRWISE_V2 = """\
{rules}

For each numbered pair, A is a Kalshi market and B is a Polymarket market. \
Close dates are given in brackets.

{pairs_block}

Respond with JSON exactly like:
{{"labels": [{{"id": 1, "relation": "unrelated", "confidence": 0.9}}]}}
Include every id once. confidence is your probability (0-1) that the relation is correct."""

LEGACY_PAIRWISE = """\
Below are pairs of prediction market questions from different platforms. For each \
pair decide whether it is ARBITRAGE-WORTHY.

SAME OUTCOME (is_same_outcome=true): The two markets resolve on the EXACT SAME \
underlying event with the SAME threshold, the SAME time window, and the SAME \
direction. Both will resolve YES together or NO together with very high certainty.

DIFFERENT OUTCOME (is_same_outcome=false): Direct logical inverses where one \
resolving YES forces the other to resolve NO.

Use null if you are not highly confident (>= 0.8). It is better to miss a pair \
than to flag a false arbitrage.

{pairs_block}

Respond with JSON exactly like:
{{"labels": [{{"id": 1, "is_same_outcome": null, "confidence": 0.9}}]}}
Include every id once."""


def format_pairs(pairs: list[dict], with_dates: bool = True) -> str:
    """pairs: dicts with id, q_a, q_b and optional close_a / close_b (ISO strings)
    and yes_label_b (Polymarket outcome that counts as YES when not "Yes")."""
    lines = []
    for p in pairs:
        da = f" [closes {str(p.get('close_a') or '?')[:10]}]" if with_dates else ""
        db = f" [closes {str(p.get('close_b') or '?')[:10]}]" if with_dates else ""
        label = p.get("yes_label_b")
        yes_b = f' (B resolves YES if the outcome is "{label}")' if label and label.lower() != "yes" else ""
        line = f"{p['id']}. A: {p['q_a']}{da}\n   B: {p['q_b']}{yes_b}{db}"
        if p.get("rules_a") or p.get("rules_b"):
            line += (f"\n   A rules: {_clip(p.get('rules_a'))}"
                     f"\n   B rules: {_clip(p.get('rules_b'))}")
        lines.append(line)
    return "\n".join(lines)


RULES_CHARS = 450


def _clip(text) -> str:
    """Single-line, length-capped resolution rules (keeps prompts within token limits)."""
    if not text:
        return "(not available)"
    flat = " ".join(str(text).split())
    return flat if len(flat) <= RULES_CHARS else flat[:RULES_CHARS] + "..."
