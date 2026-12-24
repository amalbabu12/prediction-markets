# EC2 deployment

## Paper-trading mode (default, `MODE=paper`)

Runs only what the paper-trading test needs, on a **t3.medium** (~$0.042/hr,
about $30/month) with a 4 GB swap file:

| Unit | What |
|---|---|
| `predm-discover.timer` -> `.service` | at boot and 05:23 / 17:23 UTC: find open Kalshi<->Polymarket pairs, label them with resolution rules (qwen, then gpt-oss-120b as second opinion), promote pairs both agree on |
| `predm-paper-trader` | live watcher; alerts re-priced against full order books, paper positions held to settlement |
| `predm-intra-trader` | same-venue NO-sets / Kalshi strike ladders, scanned every 10 min |

Data: `/data/markets.db` (watched pairs only), `/data/live.db`, `/data/paper.db`.
Check progress with `sudo -u markets /opt/predictionmarkets/.venv/bin/python -m paper.status`
from `/opt/predictionmarkets` (set `PAPER_DB` paths via the env file or pass `--paper-db`).

The repo is private: store a read-only fine-grained GitHub token (Contents: read
on this repo only) as `/predictionmarkets/GITHUB_TOKEN` (SecureString). It is
used for the clone only.

Set `MODE=full` at the top of `user-data.sh` for the original collectors +
detector layout below.

Runs the collectors, the `close_checker`, and the streaming arbitrage detector as
four systemd units on a single Amazon Linux 2023 instance.

## Sizing

| Workload | Instance | Cost |
|---|---|---|
| Collectors + close_checker only | t3.medium (2 vCPU, 4 GB) | $0.0416/hr — ~$0.50/night |
| Everything, incl. `detect_arbitrage.py` | t3.large (2 vCPU, 8 GB) | $0.0832/hr — ~$1.00/night |

The detector is what sets the floor: `bootstrap()` loads sentence-transformers +
torch (~2–3 GB resident) and embeds every active market. The faiss index itself is
small — ~48k active markets x 384 dims x 4 B is well under 100 MB.

Stay on **x86_64**. Graviton works but you will fight torch wheels for no gain at
this size. Storage: **30 GB gp3** (~$2.40/mo) is plenty once the database is rebuilt
rather than uploaded — see below.

## Do not upload the 32 GB database

`data/markets.db` is ~32 GB, but the detector only ever reads active markets
(`load_markets(sf, active_only=True)`), and only ~48k of the 5.6M Kalshi rows are
still active. Every price-history table (`kalshi_candlesticks`, `kalshi_trades`,
`*_ob_snaps`, `polymarket_price_hist`, `polymarket_trades`) is already empty, so
there is nothing in the bulk to preserve.

`predm-snapshot.service` rebuilds the active set from both APIs on first boot.
Carry over only the small tables you cannot regenerate:

```bash
# locally
python deploy/export_seed.py data/markets.db seed_pairs.sql   # a few hundred KB

# on the instance, after predm-snapshot has finished
./deploy/import_seed.sh seed_pairs.sql
```

## Secrets

Put these in SSM Parameter Store as **SecureString** under `/predictionmarkets`:

| Parameter | Value |
|---|---|
| `/predictionmarkets/KALSHI_API_KEY_ID` | Kalshi API key id |
| `/predictionmarkets/KALSHI_PRIVATE_KEY` | full contents of `kalshi_private.pem` |
| `/predictionmarkets/GROQ_API_KEY` | Groq key for the LLM pair classifier |
| `/predictionmarkets/GITHUB_TOKEN` | read-only token to clone the private repo |

`user-data.sh` pulls them into `/etc/predictionmarkets/env` (mode 0640,
`root:markets`) and writes the PEM to `/etc/predictionmarkets/kalshi_private.pem`
(mode 0400). If the SSM lookup fails it writes a template and leaves the services
stopped rather than starting up half-configured.

## Launch

1. **IAM role** with `AmazonSSMManagedInstanceCore` plus `ssm:GetParameter` and
   `kms:Decrypt` on the `/predictionmarkets` path.
2. **Security group**: egress only. No inbound rules — use Session Manager
   (`aws ssm start-session`) instead of SSH, so there is no open port at all.
3. Launch AL2023 x86_64 with `deploy/user-data.sh` as user data. Override
   `REPO_URL` / `BRANCH` / `SSM_PREFIX` at the top if needed.

First boot installs deps, runs the snapshot, then starts the three long-running
units. The detector's first start also downloads the MiniLM model into
`/data/hf-cache`, so it persists across restarts.

## Operating

```bash
systemctl status predm-collector predm-detector predm-close-checker
journalctl -u predm-detector -f          # detector + LLM batch calls
journalctl -u predm-detector | grep 'LLM batch call failed'
```

That last one matters: both LLM failure paths only log at warning level, so a dead
Groq key looks exactly like "no arbitrage found" in the output.

All three long-running units are `Restart=always` with `StartLimitIntervalSec=0`,
so systemd will not give up on them after repeated restarts overnight.

## Concurrent SQLite writers

Several units write the same database file. `init_db()` sets `journal_mode=WAL`
and `busy_timeout=30000`, so a second writer waits up to 30s for the lock instead
of failing at once with `database is locked`.

## LLM quota

Groq's free tier allows about 100 requests a day per model (8K tokens/minute).
The detector batches 5 anchors per call and requeues batches when the quota is
spent (`LLM unavailable ... requeueing` in the journal), so a quiet detector is
expected late in the day. A paid key or a cheaper prefilter is needed for full
coverage.
