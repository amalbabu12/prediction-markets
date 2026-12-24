"""
Streaming arbitrage detector.

On startup, bootstraps a faiss index from all markets already in the DB.
Then runs Kalshi and Polymarket pollers in background threads. For each new
market that arrives, it:
  1. Embeds the question with all-MiniLM-L6-v2
  2. Searches the faiss index for K nearest neighbors (any platform)
  3. Passes the new market + neighbors to an LLM in a single call
  4. Asks for the logical relation of each pair (same / complement /
     implication / mutex), see arb.relations
  5. Registers every related pair in watched_pairs, and alerts when the net
     edge after fees clears the threshold

ArbitrageWatcher then follows the watched pairs on both WebSockets.

Usage:
    python detect_arbitrage.py [--db PATH] [--interval SECONDS] [--duration HOURS]
                               [--spread THRESHOLD] [--lookback SECONDS] [--k K]

LLM is configured via env vars (or .env):
    LLM_MODEL     Groq model name (default: openai/gpt-oss-120b)
    GROQ_API_KEY  API key
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import math
import os
import queue
import threading
import time
from typing import Callable, Optional

import pandas as pd
import numpy as np

import config
from clients.kalshi import KalshiClient
from clients.polymarket import PolymarketGammaClient
from clients.ws_kalshi import KalshiWSClient
from clients.ws_polymarket import PolymarketWSClient
from db.models import init_db, ArbitragePair, WatchedPair
from forecasting.embedder import embed_questions
from forecasting.loader import load_markets
from arb.fees import fee_per_contract
from arb.filters import is_matchable_kalshi_ticker
from arb.pricing import Quote, kalshi_quote, to_float
from arb.relations import Arb, Relation, best_arb, parse_relation
from forecasting.llm import LLMDailyLimit, LLMUnavailable, OpenAICompatibleBackend
from forecasting.relationships import _discover_pairs_in_group, _discover_pairs_in_batch  # noqa: F401
from stream_markets import poll_kalshi, poll_polymarket, _ts

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

# Minimum net edge (after taker fees) per $1 payout to raise an alert.
ENTRY_SPREAD_THRESHOLD = 0.02
# LLM batches that fail are requeued this many times before being dropped.
MAX_LLM_ATTEMPTS = 4
LLM_RETRY_SLEEP_S = 30
LLM_DAILY_LIMIT_SLEEP_S = 900
# Order size used to amortise Kalshi's per-order fee rounding.
ORDER_CONTRACTS = 100
# Ignore a cached quote older than this (guards against a dead WS connection;
# both feeds only push on change, so quiet markets legitimately age).
MAX_QUOTE_AGE_S = 900
# Re-alert the same pair at most this often unless its edge improves by 0.5c.
ALERT_INTERVAL_S = 300
K_NEIGHBORS = 10
MIN_CONFIDENCE = 0.8
# Minimum cosine similarity for a cross-platform neighbor to trigger an LLM call.
# IndexFlatIP on L2-normalised vectors returns dot product = cosine similarity.
MIN_CROSS_PLATFORM_SIM = 0.55
# Number of new-market anchors batched into a single LLM call. Larger = fewer
# calls but bigger prompts and higher risk of the model dropping a group from
# its response.
LLM_BATCH_SIZE = 5


# ── Price / question / id extraction from raw API dicts ──────────────────────

def _get_prices(market: dict, platform: str) -> tuple[Optional[float], Optional[float]]:
    """Return (yes_ask, no_ask) as decimals in [0, 1].

    Kalshi: via arb.pricing.kalshi_quote (dollar strings or legacy cents).
    Polymarket (Gamma payload): bestAsk / 1 - bestBid when present, since
    outcomePrices are mids; falls back to outcomePrices.
    """
    if platform == "kalshi":
        q = kalshi_quote(market)
        return q.yes_ask, q.no_ask
    ask, bid = to_float(market.get("bestAsk")), to_float(market.get("bestBid"))
    if ask is not None and bid is not None and 0 < ask < 1 and 0 < bid < 1:
        return ask, round(1.0 - bid, 6)
    prices = market.get("outcomePrices") or []
    if isinstance(prices, str):
        import json as _json
        try:
            prices = _json.loads(prices)
        except ValueError:
            prices = []
    yes = to_float(prices[0]) if len(prices) > 0 else None
    no = to_float(prices[1]) if len(prices) > 1 else None
    return yes, no


def _get_question(market: dict, platform: str) -> str:
    if platform == "kalshi":
        q = market.get("title", "")
        if market.get("subtitle"):
            q = f"{q} — {market['subtitle']}"
        return q.strip()
    return (market.get("question") or "").strip()


def _get_id(market: dict, platform: str) -> str:
    if platform == "kalshi":
        return market.get("ticker", "")
    return market.get("conditionId", "")


# ── Arbitrage math ────────────────────────────────────────────────────────────

def compute_arb(
    yes_a: float, no_a: float,
    yes_b: float, no_b: float,
    is_same_outcome: bool,
) -> tuple[float, str]:
    """Fee-free arb edge for the legacy same/opposite model.

    Returns (profit, strategy) where profit > 0 means a real arb exists.
    Same outcome: YES A + NO B or YES B + NO A. Opposite: YES+YES or NO+NO.
    Kept for callers of the old API; new code uses :func:`net_arb`.
    """
    relation = Relation.SAME if is_same_outcome else Relation.COMPLEMENT
    arb = best_arb(Quote(yes_a, no_a), Quote(yes_b, no_b), relation)
    if arb is None:
        return float("-inf"), ""
    return arb.gross_edge, arb.describe("{}.A", "{}.B").split(" (fees")[0]


def net_arb(yes_a, no_a, yes_b, no_b, relation: Relation,
            platform_a: str, platform_b: str):
    """Best risk-free legs for ``relation`` after taker fees; None if unpriceable."""
    platforms = {"a": platform_a, "b": platform_b}

    def fee_fn(leg: str, price: float) -> float:
        return fee_per_contract(platforms[leg], price, 0.0, ORDER_CONTRACTS)

    return best_arb(Quote(yes_a, no_a), Quote(yes_b, no_b), relation, fee_fn)


def _row_relation(value) -> Optional[Relation]:
    """Relation from a stored/LLM value.

    Legacy rows only have is_same_outcome. True maps to SAME; False is not
    trusted (the old "opposite" label also covered implications and mutex
    pairs, which produced fake arbs), so those rows are not traded until
    re-labelled.
    """
    if value is False:
        return None
    return parse_relation(value)


# ── DB write ──────────────────────────────────────────────────────────────────

def _upsert_pair(sf, row_a: dict, row_b: dict, spread: float, conf: float,
                 category: str, rationale: str) -> None:
    """Insert or update the alert row for (id_a, id_b).

    session.merge() only matches on the primary key, so a repeat alert for the
    same pair used to violate the (id_a, id_b) unique constraint."""
    from sqlalchemy.dialects.sqlite import insert as sqlite_insert

    vals = dict(
        id_a=row_a["id"],          platform_a=row_a["platform"],
        question_a=row_a["question"], price_a=row_a.get("price_yes"),
        id_b=row_b["id"],          platform_b=row_b["platform"],
        question_b=row_b["question"], price_b=row_b.get("price_yes"),
        spread=spread, confidence_score=conf, category=category, rationale=rationale,
    )
    stmt = sqlite_insert(ArbitragePair).values(**vals).on_conflict_do_update(
        index_elements=["id_a", "id_b"],
        set_={k: vals[k] for k in ("price_a", "price_b", "spread", "confidence_score")})
    with sf() as session:
        session.execute(stmt)
        session.commit()


def _upsert_watched_pair(
    sf,
    row_a: dict,
    row_b: dict,
    relation: Relation,
    conf: float,
    category: str,
    rationale: str,
) -> None:
    """Register a logically related pair for continuous price monitoring."""
    from sqlalchemy.dialects.sqlite import insert as sqlite_insert

    yes_a = row_a.get("price_yes")
    no_a = row_a.get("price_no")
    yes_b = row_b.get("price_yes")
    no_b = row_b.get("price_no")

    if not isinstance(relation, Relation):  # legacy callers pass is_same_outcome
        relation = _row_relation(relation) or Relation.UNRELATED
    arb = net_arb(yes_a, no_a, yes_b, no_b, relation, row_a["platform"], row_b["platform"])
    spread = arb.net_edge if arb is not None else None
    is_same_outcome = relation is Relation.SAME

    vals = dict(
        is_same_outcome=is_same_outcome,
        relation=relation.value,
        id_a=row_a["id"],            platform_a=row_a["platform"],
        question_a=row_a["question"],
        token_id_a=row_a.get("token_id_yes"),
        token_id_no_a=row_a.get("token_id_no"),
        price_yes_a=yes_a,           price_no_a=no_a,
        id_b=row_b["id"],            platform_b=row_b["platform"],
        question_b=row_b["question"],
        token_id_b=row_b.get("token_id_yes"),
        token_id_no_b=row_b.get("token_id_no"),
        price_yes_b=yes_b,           price_no_b=no_b,
        spread=spread, confidence_score=conf,
        category=category, rationale=rationale,
    )
    stmt = (
        sqlite_insert(WatchedPair)
        .values(**vals)
        .on_conflict_do_update(
            index_elements=["id_a", "id_b"],
            set_={
                "is_same_outcome": is_same_outcome,
                "relation": relation.value,
                "token_id_a": vals["token_id_a"],
                "token_id_no_a": vals["token_id_no_a"],
                "token_id_b": vals["token_id_b"],
                "token_id_no_b": vals["token_id_no_b"],
                "price_yes_a": yes_a, "price_no_a": no_a,
                "price_yes_b": yes_b, "price_no_b": no_b,
                "spread": spread,
                "confidence_score": conf,
            },
        )
    )
    with sf() as session:
        session.execute(stmt)
        session.commit()


# ── Alert formatting ──────────────────────────────────────────────────────────

def _print_opportunity(
    row_a: dict, row_b: dict,
    profit: float, conf: float, strategy: str,
) -> None:
    plat_a = row_a["platform"].upper()
    plat_b = row_b["platform"].upper()
    # Fill platform names into the strategy template
    strategy_str = strategy.format(plat_a, plat_b)

    print(
        f"\n[{_ts()}] *** ARBITRAGE  profit={profit:.1%}  conf={conf:.2f} ***\n"
        f"  {strategy_str}\n"
        f"  A: {plat_a:<12} yes_ask={row_a.get('price_yes', 0):.3f}"
        f"  no_ask={row_a.get('price_no', 0):.3f}"
        f"  {row_a['question'][:70]}\n"
        f"  B: {plat_b:<12} yes_ask={row_b.get('price_yes', 0):.3f}"
        f"  no_ask={row_b.get('price_no', 0):.3f}"
        f"  {row_b['question'][:70]}\n",
        flush=True,
    )


# ── Detector ──────────────────────────────────────────────────────────────────

class StreamingDetector:
    """
    Thread-safe streaming arbitrage detector backed by a faiss index.

    For each new market, builds a group of the new market + K nearest neighbors,
    sends the group to an LLM in one call, then filters the response for
    cross-platform same-outcome pairs with sufficient spread.

    AsyncOpenAI uses httpx.AsyncClient internally, which is NOT safe to share
    across threads with separate event loops. A thread-local backend is created
    per poller thread so each gets its own httpx connection pool.
    """

    def __init__(
        self,
        backend_factory,
        sf,
        spread_threshold: float = ENTRY_SPREAD_THRESHOLD,
        k: int = K_NEIGHBORS,
        min_confidence: float = MIN_CONFIDENCE,
    ):
        # backend_factory() must return a fresh LLMBackend — called once per thread
        self._backend_factory = backend_factory
        self._thread_local = threading.local()
        self._sf = sf
        self._spread_threshold = spread_threshold
        self._k = k
        self._min_confidence = min_confidence
        self._lock = threading.Lock()
        self._index = None
        self._meta: list[dict] = []
        self._model = None
        # LLM calls run in a single background worker thread so pollers never block.
        self._llm_queue: queue.Queue = queue.Queue()
        self._llm_worker = threading.Thread(target=self._llm_loop, daemon=True, name="llm-worker")
        self._llm_worker.start()

    def _get_backend(self):
        """Return a thread-local LLMBackend instance (one per worker thread)."""
        if not hasattr(self._thread_local, "backend"):
            self._thread_local.backend = self._backend_factory()
        return self._thread_local.backend

    def _llm_loop(self) -> None:
        """Background worker: drain the queue in chunks of LLM_BATCH_SIZE anchors
        and evaluate them in one LLM call per chunk."""
        while True:
            # Block until at least one item is available, then drain up to
            # LLM_BATCH_SIZE-1 more without blocking.
            first = self._llm_queue.get()
            if first is None:  # shutdown sentinel
                break
            batch = [first]
            while len(batch) < LLM_BATCH_SIZE:
                try:
                    item = self._llm_queue.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    # Re-queue the shutdown sentinel so the outer loop sees it
                    # after this batch is processed.
                    self._llm_queue.put(None)
                    break
                batch.append(item)

            self._process_batch(batch)

    def _process_batch(self, batch: list) -> None:
        groups = [item[1] for item in batch]
        log = logging.getLogger(__name__)
        try:
            _t0 = time.time()
            print(
                f"[{_ts()}] LLM     batch_call anchors={len(groups)} "
                f"total_questions={sum(len(g) for g in groups)} "
                f"queue_remaining={self._llm_queue.qsize()}",
                flush=True,
            )
            results = asyncio.run(
                _discover_pairs_in_batch(self._get_backend(), groups)
            )
            total_pairs = sum(len(p) for _c, p in results)
            print(
                f"[{_ts()}] LLM     batch_done in {time.time()-_t0:.1f}s  "
                f"pairs={total_pairs}",
                flush=True,
            )
        except LLMUnavailable as exc:
            self._requeue(batch, exc)
            return
        except Exception as exc:
            log.error("LLM batch call failed: %s", exc)
            return

        for group, (category, raw_pairs) in zip(groups, results):
            for pair in raw_pairs:
                self._handle_pair(group, category, pair)

    def _requeue(self, batch: list, exc: Exception) -> None:
        """Put a failed batch back so an outage does not silently drop markets."""
        log = logging.getLogger(__name__)
        daily = isinstance(exc, LLMDailyLimit)
        # A spent daily quota is not the batch's fault: keep it without
        # consuming one of its attempts.
        kept = [(df, grp, attempts if daily else attempts + 1) for df, grp, attempts in batch
                if daily or attempts + 1 < MAX_LLM_ATTEMPTS]
        log.error("LLM unavailable (%s); requeueing %d/%d groups", exc, len(kept), len(batch))
        time.sleep(LLM_DAILY_LIMIT_SLEEP_S if daily else LLM_RETRY_SLEEP_S)
        for item in kept:
            self._llm_queue.put(item)

    def _handle_pair(self, group: list[dict], category: str, pair: dict) -> None:
        relation = _row_relation(pair.get("relation", pair.get("is_same_outcome")))
        if relation is None or relation is Relation.UNRELATED:
            return
        conf = float(pair.get("confidence_score", 0) or 0)
        if conf < self._min_confidence:
            return
        q_to_row = {r["question"]: r for r in group}
        anchor_q = group[0]["question"]
        q_a, q_b = pair.get("question_a", ""), pair.get("question_b", "")
        # Enforce anchor-involvement and orient the relation anchor-first.
        if q_b == anchor_q and q_a != anchor_q:
            from arb.relations import flip
            q_a, q_b, relation = q_b, q_a, flip(relation)
        if q_a != anchor_q:
            return
        row_a, row_b = q_to_row.get(q_a), q_to_row.get(q_b)
        if row_a is None or row_b is None or row_a is row_b:
            return
        rationale = pair.get("rationale", "")
        # Always register for continuous price monitoring, priced or not.
        _upsert_watched_pair(self._sf, row_a, row_b, relation, conf, category, rationale)

        prices = (row_a.get("price_yes"), row_a.get("price_no"),
                  row_b.get("price_yes"), row_b.get("price_no"))
        if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in prices):
            return
        arb = net_arb(*prices, relation, row_a["platform"], row_b["platform"])
        if arb is not None and arb.net_edge >= self._spread_threshold:
            _upsert_pair(self._sf, row_a, row_b, arb.net_edge, conf, category, rationale)
            _print_opportunity(row_a, row_b, arb.net_edge, conf,
                               arb.describe("{}.A", "{}.B"))

    def bootstrap(self, db_path: str) -> None:
        """Load all existing markets, embed them, build the faiss index."""
        import faiss
        from sentence_transformers import SentenceTransformer

        device = os.getenv("EMBEDDER_DEVICE", "cpu")
        print(f"[{_ts()}] Bootstrapping index from {db_path} (device={device}) ...")
        self._model = SentenceTransformer("all-MiniLM-L6-v2", device=device)

        sf = init_db(db_path)
        df = load_markets(sf, active_only=True)

        d = 384  # all-MiniLM-L6-v2 output dimension
        self._index = faiss.IndexFlatIP(d)

        if df.empty:
            print(f"[{_ts()}] DB empty — starting with empty index")
            self._meta = []
            return

        embeddings = embed_questions(df, model=self._model)
        self._index.add(embeddings.astype(np.float32))
        self._meta = df.to_dict("records")
        print(f"[{_ts()}] Index ready — {self._index.ntotal:,} vectors")

    def process(self, market: dict, platform: str) -> None:
        """Called for each new market from the poller threads."""
        question = _get_question(market, platform)
        market_id = _get_id(market, platform)
        price_yes, price_no = _get_prices(market, platform)

        if not question or not market_id:
            return
        # Skip parlays and player props, which have no Polymarket counterpart.
        if platform == "kalshi" and not is_matchable_kalshi_ticker(market_id):
            return

        emb = self._model.encode([question], normalize_embeddings=True).astype(np.float32)

        # Build group and update index under lock (fast ops only)
        clob_tokens = market.get("clobTokenIds") or []
        token_id_yes = clob_tokens[0] if platform == "polymarket" and clob_tokens else None
        token_id_no = clob_tokens[1] if platform == "polymarket" and len(clob_tokens) > 1 else None

        with self._lock:
            new_row = {"id": market_id, "platform": platform,
                       "question": question,
                       "price_yes": price_yes, "price_no": price_no,
                       "token_id_yes": token_id_yes, "token_id_no": token_id_no,
                       "close": market.get("close_time") or market.get("endDate")}
            group = [new_row]

            n_total = self._index.ntotal
            if n_total > 0:
                # Oversample then keep top-(K/2) per platform. Same-platform
                # clusters (esp. Polymarket sports) used to dominate top-K and
                # crowd out the cross-platform Kalshi neighbors — searching
                # wider and bucketing by platform guarantees a balanced group.
                k_per = max(1, self._k // 2)
                k_search = min(self._k * 3, n_total)
                scores, indices = self._index.search(emb, k_search)
                per_platform_count: dict[str, int] = {}
                for score, idx in zip(scores[0], indices[0]):
                    if not (0 <= idx < len(self._meta)):
                        continue
                    if score < MIN_CROSS_PLATFORM_SIM:
                        continue
                    neighbor = self._meta[idx]
                    plat = neighbor["platform"]
                    if per_platform_count.get(plat, 0) >= k_per:
                        continue
                    group.append(neighbor)
                    per_platform_count[plat] = per_platform_count.get(plat, 0) + 1

            self._index.add(emb)
            self._meta.append(new_row)

        if len(group) < 2:
            return

        # Same-platform contradictions (e.g. "Republican wins X" vs "Democrat
        # wins X" both on Polymarket) ARE valid arb pairs and we want them.
        # No cross-platform precondition here — defer to the LLM to find pairs.
        self._llm_queue.put((pd.DataFrame(group), group, 0))


# ── Arbitrage watcher (WebSocket-driven) ──────────────────────────────────────

class ArbitrageWatcher:
    """
    Subscribes to live WebSocket price feeds for all watched pairs and fires
    arbitrage alerts the moment a spread crosses the threshold.

    Architecture:
      - KalshiWSClient   runs in its own daemon thread / event loop
      - PolymarketWSClient runs in its own daemon thread / event loop
      - A sync loop (run()) polls the DB every `sync_interval` seconds for
        newly registered pairs and adds WS subscriptions for new markets.
      - on_price() is called from WS threads; all shared state is protected
        by locks so the main thread and sync loop are never blocked.

    Price updates in the DB (prices, net edge, last_checked_at) are written at
    most every 30s per pair, or sooner when the edge moves by 0.5c.
    """

    def __init__(
        self,
        sf,
        kalshi_client: KalshiClient,
        spread_threshold: float,
        sync_interval: int = 60,
        on_alert: Optional[Callable[[dict, Arb, dict], None]] = None,
        pair_filter: Optional[Callable[[dict], bool]] = None,
    ) -> None:
        """on_alert(pair, arb, prices) runs in a worker thread after each alert
        (e.g. paper trading); pair_filter limits which watched pairs are loaded."""
        self._sf = sf
        self._on_alert = on_alert
        self._pair_filter = pair_filter
        self._spread_threshold = spread_threshold
        self._sync_interval = sync_interval
        self._log = logging.getLogger("arb-watcher")

        # Price cache: market_id → {"yes": (ask, monotonic_ts), "no": (...)}
        self._prices: dict[str, dict[str, tuple[float, float]]] = {}
        self._prices_lock = threading.Lock()

        # Pair registry: (id_a, id_b) → pair dict; market_id → list of pair keys
        self._pairs: dict[tuple, dict] = {}
        self._market_to_pairs: dict[str, list[tuple]] = {}
        self._pairs_lock = threading.Lock()

        # WS clients
        self._kalshi_ws = KalshiWSClient(
            auth_headers_fn=lambda: kalshi_client._auth_headers("GET", "/trade-api/ws/v2"),
            on_price=self._on_price,
            on_quote=self._on_quote,
        )
        self._poly_ws = PolymarketWSClient(on_price=self._on_price)

        # Track which market IDs are already subscribed
        self._subscribed_kalshi: set[str] = set()
        self._subscribed_poly: set[str] = set()
        # (id_a, id_b) -> (monotonic time, edge) of the last DB write / alert
        self._last_write: dict[tuple, tuple[float, float]] = {}
        self._last_alert: dict[tuple, tuple[float, float]] = {}
        self._gate_lock = threading.Lock()

    # ── Price callback (called from WS threads) ───────────────────────────────

    def _on_price(self, market_id: str, side: str, price: Optional[float]) -> None:
        """Single-side update (Polymarket tokens); None clears the side."""
        self._on_quote(market_id, {side: price})

    def _on_quote(self, market_id: str, sides: dict) -> None:
        """Apply one or both sides of a market atomically, then re-evaluate."""
        now = time.monotonic()
        with self._prices_lock:
            cache = self._prices.setdefault(market_id, {})
            for side, price in sides.items():
                if price is None:
                    cache.pop(side, None)
                else:
                    cache[side] = (price, now)

        with self._pairs_lock:
            pair_keys = list(self._market_to_pairs.get(market_id, []))
        for key in pair_keys:
            with self._pairs_lock:
                pair = self._pairs.get(key)
            if pair is not None:
                self._evaluate(key, pair, now)

    def _fresh(self, market_id: str, now: float) -> tuple[Optional[float], Optional[float]]:
        with self._prices_lock:
            cache = dict(self._prices.get(market_id, {}))
        out = []
        for side in ("yes", "no"):
            entry = cache.get(side)
            out.append(entry[0] if entry and now - entry[1] <= MAX_QUOTE_AGE_S else None)
        return out[0], out[1]

    def _evaluate(self, key, pair: dict, now: float) -> None:
        yes_a, no_a = self._fresh(pair["id_a"], now)
        yes_b, no_b = self._fresh(pair["id_b"], now)
        relation = _row_relation(pair.get("relation") or pair["is_same_outcome"])
        if relation is None:
            return
        # Implications and mutex pairs need only two of the four asks;
        # net_arb returns None until some strategy has both of its legs.
        arb = net_arb(yes_a, no_a, yes_b, no_b, relation, pair["platform_a"], pair["platform_b"])
        if arb is None:
            return
        profit = arb.net_edge
        if self._should_persist(key, profit):
            self._update_pair_prices(pair, yes_a, no_a, yes_b, no_b, profit)
        if profit >= self._spread_threshold and self._should_alert(key, profit):
            conf = pair["confidence_score"] or 0.0
            row_a = {"id": pair["id_a"], "platform": pair["platform_a"],
                     "question": pair["question_a"], "price_yes": yes_a, "price_no": no_a}
            row_b = {"id": pair["id_b"], "platform": pair["platform_b"],
                     "question": pair["question_b"], "price_yes": yes_b, "price_no": no_b}
            try:
                _upsert_pair(self._sf, row_a, row_b, profit, conf,
                             pair["category"], pair["rationale"])
            except Exception as exc:  # never let a DB hiccup swallow the alert
                self._log.warning("alert row write failed for %s/%s: %s", pair["id_a"], pair["id_b"], exc)
            _print_opportunity(row_a, row_b, profit, conf, arb.describe("{}.A", "{}.B"))
            if self._on_alert is not None:
                prices = {"yes_a": yes_a, "no_a": no_a, "yes_b": yes_b, "no_b": no_b}
                threading.Thread(target=self._run_alert_hook, args=(pair, arb, prices),
                                 daemon=True, name="alert-hook").start()

    def _run_alert_hook(self, pair: dict, arb: Arb, prices: dict) -> None:
        try:
            self._on_alert(pair, arb, prices)
        except Exception as exc:
            self._log.warning("alert hook failed for %s/%s: %s", pair["id_a"], pair["id_b"], exc)

    def _should_alert(self, key, profit: float) -> bool:
        return self._gate(self._last_alert, key, profit, ALERT_INTERVAL_S, improve_only=True)

    def _should_persist(self, key, profit: float, min_interval: float = 30.0) -> bool:
        """Throttle DB writes: at most every 30s per pair unless the edge moved."""
        return self._gate(self._last_write, key, profit, min_interval, improve_only=False)

    def _gate(self, store: dict, key, profit: float, interval: float, improve_only: bool) -> bool:
        """True if enough time passed or the edge moved by >= 0.5c (up, if improve_only)."""
        now = time.monotonic()
        with self._gate_lock:
            last = store.get(key)
            if last and now - last[0] < interval:
                delta = profit - last[1]
                moved = delta >= 0.005 if improve_only else abs(delta) >= 0.005
                if not moved:
                    return False
            store[key] = (now, profit)
            return True

    def _update_pair_prices(
        self, pair: dict,
        yes_a: float, no_a: float,
        yes_b: float, no_b: float,
        profit: float,
    ) -> None:
        from datetime import datetime, timezone
        try:
            with self._sf() as session:
                row = session.get(WatchedPair, pair["db_id"])
                if row is not None:
                    row.price_yes_a = yes_a
                    row.price_no_a = no_a
                    row.price_yes_b = yes_b
                    row.price_no_b = no_b
                    row.spread = profit
                    row.last_checked_at = datetime.now(timezone.utc)
                    session.commit()
        except Exception as exc:
            self._log.warning("DB update error for pair %s/%s: %s",
                            pair["id_a"], pair["id_b"], exc)

    # ── Subscription sync ─────────────────────────────────────────────────────

    def _sync(self) -> None:
        """Load watched pairs from DB, subscribe to any markets not yet subscribed."""
        with self._sf() as session:
            rows = session.query(WatchedPair).all()
            db_pairs = [
                {
                    "db_id": r.id,
                    "is_same_outcome": r.is_same_outcome,
                    "relation": r.relation,
                    "id_a": r.id_a, "platform_a": r.platform_a,
                    "question_a": r.question_a,
                    "token_id_a": r.token_id_a, "token_id_no_a": r.token_id_no_a,
                    "id_b": r.id_b, "platform_b": r.platform_b,
                    "question_b": r.question_b,
                    "token_id_b": r.token_id_b, "token_id_no_b": r.token_id_no_b,
                    "confidence_score": r.confidence_score,
                    "category": r.category or "", "rationale": r.rationale or "",
                }
                for r in rows
            ]
        if self._pair_filter is not None:
            db_pairs = [p for p in db_pairs if self._pair_filter(p)]
        self._drop_removed({(p["id_a"], p["id_b"]) for p in db_pairs})

        new_kalshi: list[str] = []
        new_poly_tokens: list[str] = []
        token_to_market: dict[str, tuple[str, str]] = {}

        with self._pairs_lock:
            for p in db_pairs:
                key = (p["id_a"], p["id_b"])
                if key not in self._pairs:
                    self._pairs[key] = p
                    for mid in (p["id_a"], p["id_b"]):
                        self._market_to_pairs.setdefault(mid, []).append(key)

                # Kalshi subscriptions (WS delivers both yes_ask and no_ask per ticker)
                for platform, mid in [(p["platform_a"], p["id_a"]),
                                       (p["platform_b"], p["id_b"])]:
                    if platform == "kalshi" and mid not in self._subscribed_kalshi:
                        new_kalshi.append(mid)
                        self._subscribed_kalshi.add(mid)

                # Polymarket subscriptions — subscribe both YES and NO tokens
                for platform, cid, tid_yes, tid_no in [
                    (p["platform_a"], p["id_a"], p["token_id_a"], p["token_id_no_a"]),
                    (p["platform_b"], p["id_b"], p["token_id_b"], p["token_id_no_b"]),
                ]:
                    if platform != "polymarket":
                        continue
                    if tid_yes and tid_yes not in self._subscribed_poly:
                        new_poly_tokens.append(tid_yes)
                        self._subscribed_poly.add(tid_yes)
                        token_to_market[tid_yes] = (cid, "yes")
                    if tid_no and tid_no not in self._subscribed_poly:
                        new_poly_tokens.append(tid_no)
                        self._subscribed_poly.add(tid_no)
                        token_to_market[tid_no] = (cid, "no")

        if new_kalshi:
            self._kalshi_ws.subscribe(new_kalshi)
            print(f"[{_ts()}] WATCH   subscribed {len(new_kalshi)} Kalshi tickers "
                  f"(total {len(self._subscribed_kalshi)})", flush=True)
        if new_poly_tokens:
            self._poly_ws.subscribe(new_poly_tokens, token_to_market)
            print(f"[{_ts()}] WATCH   subscribed {len(new_poly_tokens)} Polymarket tokens "
                  f"(total {len(self._subscribed_poly)})", flush=True)

    def _drop_removed(self, live_keys: set) -> None:
        """Stop evaluating pairs deleted from watched_pairs (e.g. demoted after
        relabelling). WS subscriptions are left alone; unused quotes are harmless."""
        with self._pairs_lock:
            gone = [k for k in self._pairs if k not in live_keys]
            for key in gone:
                del self._pairs[key]
                for mid in key:
                    keys = self._market_to_pairs.get(mid, [])
                    if key in keys:
                        keys.remove(key)
        if gone:
            print(f"[{_ts()}] WATCH   dropped {len(gone)} pairs no longer watched", flush=True)

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self, deadline: float) -> None:
        self._kalshi_ws.start()
        self._poly_ws.start()

        while time.monotonic() < deadline:
            try:
                self._sync()
            except Exception as exc:
                self._log.warning("sync error: %s", exc)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(self._sync_interval, remaining))


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Streaming arbitrage detector")
    parser.add_argument("--db", default="./data/markets.db")
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--duration", type=float, default=0,
                        help="Stop after N hours (0 = run forever)")
    parser.add_argument("--spread", type=float, default=ENTRY_SPREAD_THRESHOLD,
                        help=f"Min spread to alert (default: {ENTRY_SPREAD_THRESHOLD})")
    parser.add_argument("--lookback", type=int, default=None,
                        help="Seconds back to look for new markets per poll (default: same as --interval to avoid gaps)")
    parser.add_argument("--k", type=int, default=K_NEIGHBORS,
                        help=f"Nearest neighbors per new market (default: {K_NEIGHBORS})")
    parser.add_argument("--monitor-interval", type=int, default=None,
                        help="How often (seconds) to sync DB for new watched pairs to subscribe (default: same as --interval)")
    args = parser.parse_args()
    if args.monitor_interval is None:
        args.monitor_interval = args.interval
    if args.lookback is None:
        args.lookback = args.interval

    def backend_factory():
        extra = {"reasoning_effort": "low"} if config.LLM_MODEL.startswith("openai/gpt-oss") else {}
        return OpenAICompatibleBackend(
            model=config.LLM_MODEL,
            api_key=config.GROQ_API_KEY,
            base_url="https://api.groq.com/openai/v1",
            rpm_limit=5,
            extra_body=extra,
        )

    sf = init_db(args.db)
    detector = StreamingDetector(backend_factory, sf, spread_threshold=args.spread, k=args.k)
    detector.bootstrap(args.db)

    deadline = (
        time.monotonic() + args.duration * 3600
        if args.duration > 0
        else float("inf")
    )

    kalshi_client = KalshiClient(
        api_key_id=config.KALSHI_API_KEY_ID,
        private_key_pem=config.KALSHI_PRIVATE_KEY,
        rate_limit=config.KALSHI_RATE_LIMIT,
    )
    gamma_client = PolymarketGammaClient(rate_limit=config.POLYMARKET_RATE_LIMIT)

    watcher = ArbitrageWatcher(
        sf=sf,
        kalshi_client=kalshi_client,
        spread_threshold=args.spread,
        sync_interval=args.monitor_interval,
    )

    threads = [
        threading.Thread(
            target=poll_kalshi,
            kwargs=dict(
                client=kalshi_client,
                interval=args.interval,
                deadline=deadline,
                SessionFactory=sf,
                lookback=args.lookback,
                on_new_market=lambda m: detector.process(m, "kalshi"),
                seed_first_pass=True,
            ),
            daemon=True,
            name="kalshi-poller",
        ),
        threading.Thread(
            target=poll_polymarket,
            kwargs=dict(
                client=gamma_client,
                interval=args.interval,
                deadline=deadline,
                SessionFactory=sf,
                lookback=args.lookback,
                on_new_market=lambda m: detector.process(m, "polymarket"),
                seed_first_pass=True,
            ),
            daemon=True,
            name="polymarket-poller",
        ),
        threading.Thread(
            target=watcher.run,
            args=(deadline,),
            daemon=True,
            name="arb-watcher",
        ),
    ]

    print(
        f"Streaming arbitrage detector  |  model={config.LLM_MODEL} (Groq)"
        f"  |  spread>={args.spread:.0%}  |  k={args.k}"
        f"  |  poll={args.interval}s  |  ws-sync={args.monitor_interval}s  |  Ctrl+C to stop\n"
    )

    for t in threads:
        t.start()

    try:
        for t in threads:
            t.join()
        print("\nDone.")
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
