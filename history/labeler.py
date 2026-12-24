"""Stage 2: label candidate pairs with an LLM, blind to outcomes and prices.

Each labeler is a (prompt, model) combination so prompts and models can be
compared on the same pairs. Resumable: pairs already labelled by a labeler are
skipped. Pairs are processed in descending similarity so a limited daily LLM
budget goes to the most plausible pairs first.

    python -m history.labeler --labeler v2:openai/gpt-oss-120b --max-requests 60
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from typing import Optional

import requests

import config
from arb.relations import Relation, parse_relation
from forecasting.relation_prompts import (
    LEGACY_PAIRWISE, PAIRWISE_SYSTEM, PAIRWISE_V2, RELATION_RULES, format_pairs,
)
from history.db import DEFAULT_PATH, connect

log = logging.getLogger("history.labeler")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
LEGACY_MIN_CONFIDENCE = 0.8


class DailyBudgetExhausted(RuntimeError):
    pass


def build_prompt(kind: str, batch: list[dict]) -> str:
    if kind == "legacy":
        return LEGACY_PAIRWISE.format(pairs_block=format_pairs(batch, with_dates=False))
    return PAIRWISE_V2.format(rules=RELATION_RULES, pairs_block=format_pairs(batch))


def parse_labels(kind: str, raw: str, ids: set[int]) -> dict[int, tuple[str, float]]:
    """Map pair id -> (relation, confidence). Unknown or missing ids are dropped."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return {}
        data = json.loads(m.group(0))
    out: dict[int, tuple[str, float]] = {}
    for item in data.get("labels", []) if isinstance(data, dict) else []:
        if not isinstance(item, dict) or item.get("id") not in ids:
            continue
        conf = float(item.get("confidence") or 0.0)
        if kind == "legacy":
            same = item.get("is_same_outcome")
            rel = parse_relation(same) if isinstance(same, bool) else Relation.UNRELATED
            if conf < LEGACY_MIN_CONFIDENCE:
                rel = Relation.UNRELATED
        else:
            rel = parse_relation(item.get("relation")) or Relation.UNRELATED
        out[item["id"]] = (rel.value, conf)
    return out


def call_groq(model: str, prompt: str, max_tokens: int) -> str:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": PAIRWISE_SYSTEM},
                     {"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    if model.startswith("openai/gpt-oss"):
        body["reasoning_effort"] = "low"
    elif model.startswith("qwen/"):
        body["reasoning_format"] = "hidden"
    headers = {"Authorization": f"Bearer {config.GROQ_API_KEY}"}
    for attempt in range(6):
        r = requests.post(GROQ_URL, headers=headers, json=body, timeout=120)
        if r.status_code == 200:
            return r.json()["choices"][0]["message"]["content"] or ""
        if r.status_code == 429:
            text = r.text.lower()
            if "per day" in text or "rpd" in text or "tpd" in text:
                raise DailyBudgetExhausted(r.text[:200])
            wait = float(r.headers.get("retry-after") or 10 * (attempt + 1))
            log.warning("rate limited; sleeping %.0fs", wait)
            time.sleep(min(wait, 120))
            continue
        log.warning("groq %s: %s", r.status_code, r.text[:200])
        time.sleep(5 * (attempt + 1))
    raise RuntimeError("groq call failed after retries")


def pending_pairs(conn, labeler: str, limit: Optional[int],
                  only_related_by: Optional[str] = None) -> list[dict]:
    """Unlabelled pairs, most similar first. With ``only_related_by``, only pairs
    that labeler called something other than unrelated (a second-opinion pass)."""
    sql = """SELECT p.id, p.kalshi_q, p.poly_q, p.kalshi_close, p.poly_end, p.poly_yes_label,
                    p.kalshi_rules, p.poly_rules FROM pairs p
             WHERE NOT EXISTS (SELECT 1 FROM labels l WHERE l.pair_id = p.id AND l.labeler = ?)"""
    params: list = [labeler]
    if only_related_by:
        sql += """ AND EXISTS (SELECT 1 FROM labels r WHERE r.pair_id = p.id AND r.labeler = ?
                               AND r.relation != 'unrelated')"""
        params.append(only_related_by)
    sql += " ORDER BY p.similarity DESC"
    rows = conn.execute(sql + (f" LIMIT {int(limit)}" if limit else ""), params).fetchall()
    return [{"id": r[0], "q_a": r[1], "q_b": r[2], "close_a": r[3], "close_b": r[4],
             "yes_label_b": r[5], "rules_a": r[6], "rules_b": r[7]} for r in rows]


def run(labeler: str, db_path: str, batch_size: int, max_requests: int,
        limit: Optional[int], only_related_by: Optional[str] = None) -> int:
    kind, _, model = labeler.partition(":")
    if kind not in ("legacy", "v2") or not model:
        raise ValueError("labeler must look like 'v2:<model>' or 'legacy:<model>'")
    conn = connect(db_path)
    todo = pending_pairs(conn, labeler, limit, only_related_by)
    log.info("%s: %d pairs to label", labeler, len(todo))
    done = 0
    for n_req, start in enumerate(range(0, len(todo), batch_size)):
        if n_req >= max_requests:
            break
        batch = todo[start:start + batch_size]
        local = [dict(p, id=i + 1) for i, p in enumerate(batch)]
        try:
            raw = call_groq(model, build_prompt(kind, local), max_tokens=900 + 60 * len(batch))
        except DailyBudgetExhausted as exc:
            log.warning("daily budget exhausted for %s: %s", model, exc)
            break
        except (RuntimeError, requests.RequestException) as exc:
            # Keep what was labelled so far; the run is resumable.
            log.warning("stopping %s after request %d: %s", labeler, n_req + 1, exc)
            break
        labels = parse_labels(kind, raw, {p["id"] for p in local})
        # rationale records whether the model saw resolution rules for the pair
        rows = [(batch[i - 1]["id"], labeler, rel, conf,
                 "with-rules" if (batch[i - 1].get("rules_a") or batch[i - 1].get("rules_b")) else None)
                for i, (rel, conf) in labels.items()]
        conn.executemany("INSERT OR REPLACE INTO labels (pair_id, labeler, relation, confidence, rationale)"
                         " VALUES (?,?,?,?,?)", rows)
        conn.commit()
        done += len(rows)
        log.info("%s request %d: %d/%d labelled", labeler, n_req + 1, len(rows), len(batch))
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeler", required=True, help="legacy:<model> or v2:<model>")
    ap.add_argument("--db", default=DEFAULT_PATH)
    ap.add_argument("--batch-size", type=int, default=30)
    ap.add_argument("--max-requests", type=int, default=45)
    ap.add_argument("--limit", type=int, default=None, help="only the top-N pairs by similarity")
    ap.add_argument("--only-related-by", default=None,
                    help="second opinion: only pairs this labeler called related")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    n = run(args.labeler, args.db, args.batch_size, args.max_requests, args.limit,
            args.only_related_by)
    log.info("done: %d labels written", n)


if __name__ == "__main__":
    main()
