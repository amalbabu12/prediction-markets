# Real-data backtest (Dec 2026)

The older `backtest_arbitrage.py` result (-$2.37) used 32 hand-written pairs with
**simulated** prices; it is not a backtest. This one uses real data end to end.

## Pipeline

```
python -m history.candidates   # 9,083 Kalshi<->Polymarket pairs from resolved markets (Feb-Jun 2026)
python -m history.labeler --labeler v2:openai/gpt-oss-120b      # relation labels (Groq)
python -m history.backfill     # resolutions, Kalshi hourly candles, Polymarket fee schedules
python -m history.trades       # Polymarket executed trades -> hourly bars
python -m history.backtest --labeler v2:openai/gpt-oss-120b --spreads 0.02
```

Model: Kalshi = real hourly bid/ask (hours with one-sided or >10c books skipped);
Polymarket = last executed trade in the previous hour +/- 1c, no look-ahead;
no entries in the last 2h before either close; real fees on both venues
(Polymarket fee schedule from Gamma, 5% assumed when unknown); one trade per
market; 100-contract orders held to settlement.

## Results (common set of 1,678 pairs, spread 2c, trade-backed prices)

| Config | Trades | Relation held | P&L per contract | Return on capital |
|---|---|---|---|---|
| Old system (legacy labels, gross edge >= 4c) | 153 | 75.8% | +5.75 | 5.0% |
| Legacy labels + net-of-fee rule | 167 | 77.8% | +4.79 | 3.7% |
| v2 labels, same/complement only | 136 | 100% | +10.21 | 8.1% |
| **v2 labels, all relations (new system)** | 151 | 98.0% | +9.94 | 7.2% |
| v2, >= $100 traded that hour | 97 | 97.9% | +6.58 | 7.4% |

Median holding period is about 10 days.

### Price source matters

The same v2 configuration priced off data-api `prices-history` (4h buckets) shows
+19.0 per contract (13% return on capital). About half of that is fake: thin markets report the 0.50
launch placeholder while real trades print at 0.96. Use `history.trades`.

### Label ensemble (gpt-oss-120b + qwen3.8-27b must agree)

On the 1,215 pairs both models have seen, with a $100/h volume floor:

| | Trades | Losers | P&L / contract | Return on capital |
|---|---|---|---|---|
| 120b alone | 63 | 1 | +5.48 | 9.5% |
| 120b + qwen agree | 54 | 0 | +5.11 | 10.5% |
| ... edges capped at 15c | 44 | 0 | +2.35 | 5.7% |

The one loser removed was a wrong-direction implication ("Man City top 6" vs
"Man City win the league").

## Caveats: read before trusting the numbers

- **Fill size is unknown.** Kalshi candles give top-of-book only; Polymarket gives
  trades, not depth. Large edges (>15c) cluster at market launch (e.g. State of the
  Union attendance markets) where size is probably tiny. The capped row is the
  conservative estimate.
- **Labels are LLM labels.** Hold rate is measured against real outcomes, but only
  ~1.7k of the 9k candidate pairs are labelled so far (Groq free-tier daily caps).
- **Sample: Feb-Jun 2026**, about 100-150 trades, dominated by "same" pairs.
