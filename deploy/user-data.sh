#!/bin/bash
# EC2 user-data bootstrap for the PredictionMarkets collectors + arbitrage detector.
#
# Target AMI : Amazon Linux 2023, x86_64
# Instance   : t3.medium (collectors only) / t3.large (with detect_arbitrage.py)
# IAM role   : needs ssm:GetParametersByPath + kms:Decrypt for SSM_PREFIX,
#              plus AmazonSSMManagedInstanceCore for Session Manager access.
#
# Secrets are pulled from SSM Parameter Store into /etc/predictionmarkets/env.
# If the SSM lookup fails, a template is written instead and the services are
# left disabled so the box never starts up half-configured.
set -euxo pipefail

REPO_URL="${REPO_URL:-https://github.com/amalbabu12/PredictionMarkets.git}"
BRANCH="${BRANCH:-master}"
SSM_PREFIX="${SSM_PREFIX:-/predictionmarkets}"
# paper: discovery + the two paper traders only (t3.medium is enough)
# full : collectors, close_checker and the streaming detector (t3.large)
MODE="${MODE:-paper}"
APP_DIR=/opt/predictionmarkets
DATA_DIR=/data
ETC_DIR=/etc/predictionmarkets

dnf -y update
dnf -y install git python3.11 python3.11-pip python3.11-devel gcc gcc-c++ sqlite awscli

id -u markets &>/dev/null || useradd --system --home-dir "$APP_DIR" --shell /sbin/nologin markets

# ── Swap (discovery embeds ~50k markets with torch; avoids OOM on 4 GB) ───────
if [ ! -f /swapfile ]; then
  dd if=/dev/zero of=/swapfile bs=1M count=4096 && chmod 600 /swapfile
  mkswap /swapfile && swapon /swapfile && echo '/swapfile swap swap defaults 0 0' >> /etc/fstab
fi

# ── Code ──────────────────────────────────────────────────────────────────────
# Private repo: a read-only token in SSM ($SSM_PREFIX/GITHUB_TOKEN) is used for
# the clone only; the remote is reset to the plain URL afterwards.
GH_TOKEN=$(aws ssm get-parameter --name "$SSM_PREFIX/GITHUB_TOKEN" --with-decryption \
           --query Parameter.Value --output text 2>/dev/null || true)
set +x
CLONE_URL="$REPO_URL"
[ -n "$GH_TOKEN" ] && CLONE_URL="${REPO_URL/https:\/\//https://x-access-token:${GH_TOKEN}@}"
if [ -d "$APP_DIR/.git" ]; then
  git -C "$APP_DIR" pull "$CLONE_URL" "$BRANCH"
else
  git clone --branch "$BRANCH" "$CLONE_URL" "$APP_DIR"
  git -C "$APP_DIR" remote set-url origin "$REPO_URL"
fi
unset GH_TOKEN CLONE_URL
set -x

python3.11 -m venv "$APP_DIR/.venv"
"$APP_DIR/.venv/bin/pip" install --upgrade pip
# CPU-only torch first, so sentence-transformers doesn't pull multi-GB CUDA wheels.
"$APP_DIR/.venv/bin/pip" install torch --index-url https://download.pytorch.org/whl/cpu
"$APP_DIR/.venv/bin/pip" install -r "$APP_DIR/requirements.txt"

# ── Data + model cache ────────────────────────────────────────────────────────
# Mount a dedicated EBS volume at $DATA_DIR before first boot if you want the DB
# to outlive the instance. Otherwise this lands on the root volume.
mkdir -p "$DATA_DIR" "$DATA_DIR/hf-cache"
chown -R markets:markets "$DATA_DIR" "$APP_DIR"

# ── Secrets ───────────────────────────────────────────────────────────────────
mkdir -p "$ETC_DIR"
write_env_from_ssm() {
  local kalshi_key_id groq_key kalshi_pem
  kalshi_key_id=$(aws ssm get-parameter --name "$SSM_PREFIX/KALSHI_API_KEY_ID" --with-decryption --query Parameter.Value --output text)
  groq_key=$(aws ssm get-parameter --name "$SSM_PREFIX/GROQ_API_KEY" --with-decryption --query Parameter.Value --output text)
  kalshi_pem=$(aws ssm get-parameter --name "$SSM_PREFIX/KALSHI_PRIVATE_KEY" --with-decryption --query Parameter.Value --output text)

  printf '%s\n' "$kalshi_pem" > "$ETC_DIR/kalshi_private.pem"
  chmod 0400 "$ETC_DIR/kalshi_private.pem"
  chown markets:markets "$ETC_DIR/kalshi_private.pem"

  cat > "$ETC_DIR/env" <<ENVEOF
DB_PATH=$DATA_DIR/markets.db
KALSHI_API_KEY_ID=$kalshi_key_id
KALSHI_PRIVATE_KEY_PATH=$ETC_DIR/kalshi_private.pem
GROQ_API_KEY=$groq_key
LLM_MODEL=openai/gpt-oss-120b
KALSHI_RATE_LIMIT=10
POLYMARKET_RATE_LIMIT=30
EMBEDDER_DEVICE=cpu
HF_HOME=$DATA_DIR/hf-cache
PAPER_DB=$DATA_DIR/paper.db
LIVE_DB=$DATA_DIR/live.db
PYTHONUNBUFFERED=1
ENVEOF
}

SECRETS_OK=1
write_env_from_ssm || SECRETS_OK=0

if [ "$SECRETS_OK" -eq 0 ]; then
  cat > "$ETC_DIR/env" <<ENVEOF
# SSM lookup failed — fill these in, then: systemctl enable --now predm-snapshot
DB_PATH=$DATA_DIR/markets.db
KALSHI_API_KEY_ID=
KALSHI_PRIVATE_KEY_PATH=$ETC_DIR/kalshi_private.pem
GROQ_API_KEY=
LLM_MODEL=openai/gpt-oss-120b
KALSHI_RATE_LIMIT=10
POLYMARKET_RATE_LIMIT=30
EMBEDDER_DEVICE=cpu
HF_HOME=$DATA_DIR/hf-cache
PAPER_DB=$DATA_DIR/paper.db
LIVE_DB=$DATA_DIR/live.db
PYTHONUNBUFFERED=1
ENVEOF
fi
chmod 0640 "$ETC_DIR/env"
chown root:markets "$ETC_DIR/env"

# ── Services ──────────────────────────────────────────────────────────────────
install -m 0644 "$APP_DIR"/deploy/systemd/*.service "$APP_DIR"/deploy/systemd/*.timer /etc/systemd/system/
systemctl daemon-reload

if [ "$SECRETS_OK" -eq 1 ] && [ "$MODE" = "paper" ]; then
  systemctl enable --now predm-discover.timer
  systemctl enable --now predm-paper-trader.service predm-intra-trader.service
elif [ "$SECRETS_OK" -eq 1 ]; then
  systemctl enable --now predm-snapshot.service
  systemctl enable --now predm-collector.service predm-close-checker.service predm-detector.service
else
  echo "SSM secrets unavailable — services installed but not started." >&2
fi
