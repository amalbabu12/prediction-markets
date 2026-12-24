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
APP_DIR=/opt/predictionmarkets
DATA_DIR=/data
ETC_DIR=/etc/predictionmarkets

dnf -y update
dnf -y install git python3.11 python3.11-pip python3.11-devel gcc gcc-c++ sqlite awscli

id -u markets &>/dev/null || useradd --system --home-dir "$APP_DIR" --shell /sbin/nologin markets

# ── Code ──────────────────────────────────────────────────────────────────────
if [ -d "$APP_DIR/.git" ]; then
  git -C "$APP_DIR" fetch --all && git -C "$APP_DIR" checkout "$BRANCH" && git -C "$APP_DIR" pull
else
  git clone --branch "$BRANCH" "$REPO_URL" "$APP_DIR"
fi

python3.11 -m venv "$APP_DIR/.venv"
"$APP_DIR/.venv/bin/pip" install --upgrade pip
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
PYTHONUNBUFFERED=1
ENVEOF
fi
chmod 0640 "$ETC_DIR/env"
chown root:markets "$ETC_DIR/env"

# ── Services ──────────────────────────────────────────────────────────────────
install -m 0644 "$APP_DIR"/deploy/systemd/*.service /etc/systemd/system/
systemctl daemon-reload

if [ "$SECRETS_OK" -eq 1 ]; then
  systemctl enable --now predm-snapshot.service
  systemctl enable --now predm-collector.service predm-close-checker.service predm-detector.service
else
  echo "SSM secrets unavailable — services installed but not started." >&2
fi
