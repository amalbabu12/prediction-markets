"""Historical backfill + real-price backtest pipeline.

Stages (each resumable, all writing to data/history.db):
    candidates -> label -> backfill -> backtest
"""
