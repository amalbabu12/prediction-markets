"""Which Kalshi markets can plausibly have a Polymarket counterpart.

Only multi-leg parlays (KXMV...) and single-player stat props are excluded.
Game-level sports, tennis, esports and fight markets are kept: they are where
most cross-platform pairs actually exist.
"""
from __future__ import annotations

import re

SKIP_PREFIXES = ("KXMV",)
PROP_SERIES = re.compile(
    r"^KX(MLB|NBA|NHL|NFL|WNBA)"
    r"(HRR|TB|HIT|HR|KS|PTS|REB|AST|3PT|GOAL|FIRSTGOAL|SOG|PASSYDS|RUSHYDS|RECYDS|TD)"
)


def is_matchable_kalshi_ticker(ticker: str) -> bool:
    return bool(ticker) and not ticker.startswith(SKIP_PREFIXES) and not PROP_SERIES.match(ticker)
