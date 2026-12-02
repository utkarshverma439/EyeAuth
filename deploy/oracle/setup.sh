#!/usr/bin/env bash
# Copyright 2026 Utkarsh Verma
# Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# One-shot setup of Auvora EyeAuth on an Oracle Cloud "Always Free" Ampere (ARM64) VM running Ubuntu 22.04/24.04.
# Safe to run again: it only adds what is missing and never overwrites deploy/.env or your data.
#
#   sudo bash setup.sh --domain auth.example.com            # first run (asks for the model key)
#   sudo bash setup.sh --domain auth.example.com --update   # later: pull the production branch and rebuild
#
# Before running it: open TCP 80 and 443 in the VCN security list, point your domain at the VM's public IP, and
# copy the model files to /srv/eyeauth/models (see deploy/oracle/README.md and upload-models.sh).
set -euo pipefail

REPO_URL="https://github.com/utkarshverma439/EyeAuth.git"
BRANCH="production"
APP_DIR="/opt/eyeauth"
DATA_DIR="/srv/eyeauth"
MODELS_DIR="$DATA_DIR/models"
BACKUP_DIR="$DATA_DIR/backups"
DOMAIN=""
LEVEL="high"
REPLICAS=""
WORKERS=""
UPDATE=0
SWAP_GB=4

usage() {
  sed -n '5,12p' "$0" | sed 's/^# \{0,1\}//'
  cat <<'EOF'
Options:
  --domain NAME     public host name pointing at this VM (required)
  --level LEVEL     standard | high (default) | maximum
  --replicas N      app containers (default: from CPU and memory)
  --workers N       uvicorn workers per container (default 2)
  --branch NAME     git branch to deploy (default: production)
  --update          pull the latest code for the branch and rebuild
  --no-swap         do not create a swap file
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --domain) DOMAIN="${2:-}"; shift 2 ;;
    --level) LEVEL="${2:-}"; shift 2 ;;
    --replicas) REPLICAS="${2:-}"; shift 2 ;;
    --workers) WORKERS="${2:-}"; shift 2 ;;
    --branch) BRANCH="${2:-}"; shift 2 ;;
    --update) UPDATE=1; shift ;;
    --no-swap) SWAP_GB=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

say()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33mWarning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31mError:\033[0m %s\n' "$*" >&2; exit 1; }

[[ $EUID -eq 0 ]] || die "run with sudo: sudo bash $0 --domain your.domain"
[[ -n "$DOMAIN" ]] || { usage; die "--domain is required"; }
[[ "$DOMAIN" =~ ^[A-Za-z0-9.-]+$ && "$DOMAIN" == *.* ]] || die "--domain must be a plain host name like auth.example.com"
[[ "$LEVEL" =~ ^(standard|high|maximum)$ ]] || die "--level must be standard, high or maximum"
. /etc/os-release
[[ "${ID:-}" == "ubuntu" ]] || die "this script supports Ubuntu (found: ${PRETTY_NAME:-unknown})"
ARCH="$(dpkg --print-architecture)"
[[ "$ARCH" == "arm64" ]] || warn "expected an Ampere (arm64) VM; found $ARCH. Continuing."

# ---------------------------------------------------------------------------------------------------------------
say "Installing system packages and automatic security updates"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q ca-certificates curl git openssl gnupg unattended-upgrades iptables-persistent >/dev/null
dpkg-reconfigure -f noninteractive unattended-upgrades >/dev/null

if [[ "$SWAP_GB" -gt 0 ]] && ! swapon --show | grep -q .; then
  say "Creating a ${SWAP_GB} GB swap file (protects small VMs from running out of memory)"
  fallocate -l "${SWAP_GB}G" /swapfile && chmod 600 /swapfile && mkswap /swapfile >/dev/null && swapon /swapfile
  grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

# ---------------------------------------------------------------------------------------------------------------
if ! command -v docker >/dev/null || ! docker compose version >/dev/null 2>&1; then
  say "Installing Docker Engine and the compose plugin (official Docker repository)"
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  chmod a+r /etc/apt/keyrings/docker.asc
  echo "deb [arch=$ARCH signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
    > /etc/apt/sources.list.d/docker.list
  apt-get update -q
  apt-get install -y -q docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin >/dev/null
fi
systemctl enable --now docker >/dev/null
if [[ -n "${SUDO_USER:-}" && "$SUDO_USER" != "root" ]]; then usermod -aG docker "$SUDO_USER"; fi

# ---------------------------------------------------------------------------------------------------------------
say "Opening ports 80 and 443 in the VM firewall"
# Oracle's Ubuntu images ship iptables rules that reject everything except SSH.
for port in 80 443; do
  iptables -C INPUT -p tcp --dport "$port" -m conntrack --ctstate NEW -j ACCEPT 2>/dev/null \
    || iptables -I INPUT 1 -p tcp --dport "$port" -m conntrack --ctstate NEW -j ACCEPT
done
iptables -C INPUT -p udp --dport 443 -j ACCEPT 2>/dev/null || iptables -I INPUT 1 -p udp --dport 443 -j ACCEPT  # HTTP/3
netfilter-persistent save >/dev/null 2>&1 || warn "could not save firewall rules; they may reset on reboot"

# ---------------------------------------------------------------------------------------------------------------
say "Getting the code (branch: $BRANCH)"
if [[ ! -d "$APP_DIR/.git" ]]; then
  git clone --branch "$BRANCH" --depth 1 "$REPO_URL" "$APP_DIR"
elif [[ "$UPDATE" -eq 1 ]]; then
  git -C "$APP_DIR" fetch --depth 1 origin "$BRANCH"
  git -C "$APP_DIR" checkout -q -B "$BRANCH" FETCH_HEAD
fi
echo "Deploying commit $(git -C "$APP_DIR" rev-parse --short HEAD)"

# ---------------------------------------------------------------------------------------------------------------
say "Checking the model files in $MODELS_DIR"
install -d -m 0750 "$MODELS_DIR" "$BACKUP_DIR"
missing=()
for f in eyeband_ir50_v0.1.onnx.enc liveness/2.7_80x80_MiniFASNetV2.onnx liveness/4_0_0_80x80_MiniFASNetV1SE.onnx \
         insightface/models/buffalo_l/det_10g.onnx; do
  [[ -s "$MODELS_DIR/$f" ]] || missing+=("$f")
done
if [[ ${#missing[@]} -gt 0 ]]; then
  printf '  missing: %s\n' "${missing[@]}" >&2
  die "copy the model files first (from your computer: bash deploy/oracle/upload-models.sh ubuntu@<vm-ip>), then run this again"
fi
# The app runs as uid 10001 inside the container and mounts this folder read-only.
chown -R 10001:10001 "$MODELS_DIR"
find "$MODELS_DIR" -type d -exec chmod 0750 {} + && find "$MODELS_DIR" -type f -exec chmod 0640 {} +

# ---------------------------------------------------------------------------------------------------------------
ENV_FILE="$APP_DIR/deploy/.env"
if [[ ! -f "$ENV_FILE" ]]; then
  say "Creating $ENV_FILE with fresh secrets"
  MODEL_KEY="${EYEAUTH_MODEL_KEY:-}"
  if [[ -z "$MODEL_KEY" ]]; then
    read -r -s -p "Model key (64 hex characters, from .cache/keys/model.key on your computer): " MODEL_KEY; echo
  fi
  [[ "$MODEL_KEY" =~ ^[0-9a-fA-F]{64}$ ]] || die "the model key must be 64 hex characters"
  MODEL_SHA="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["eyeband_ir50_v0.1"]["sha256_plain_onnx"])' \
               "$APP_DIR/models/manifest.json")"
  mem_gb=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1024 / 1024 ))
  cpus=$(nproc)
  : "${WORKERS:=2}"
  if [[ -z "$REPLICAS" ]]; then  # about 1.5 GB per worker plus room for PostgreSQL, Valkey and Caddy
    REPLICAS=$(( cpus / WORKERS )); by_mem=$(( (mem_gb - 2) * 2 / (3 * WORKERS) ))
    (( by_mem < REPLICAS )) && REPLICAS=$by_mem
    (( REPLICAS < 1 )) && REPLICAS=1
  fi
  umask 077
  cat > "$ENV_FILE" <<EOF
# Generated by deploy/oracle/setup.sh on $(date -u +%Y-%m-%dT%H:%M:%SZ). Keep this file secret; never commit it.
EYEAUTH_DOMAIN=$DOMAIN
EYEAUTH_LEVEL=$LEVEL
WORKERS=$WORKERS
REPLICAS=$REPLICAS
EYEAUTH_MODELS_DIR=$MODELS_DIR
# Encrypts every face template. BACK IT UP somewhere safe: without it no one can sign in with Face ID again.
EYEAUTH_STORE_KEY=$(openssl rand -hex 32)
EYEAUTH_MODEL_KEY=$MODEL_KEY
EYEAUTH_MODEL_SHA256=$MODEL_SHA
POSTGRES_PASSWORD=$(openssl rand -hex 24)
REDIS_PASSWORD=$(openssl rand -hex 24)
EOF
  chmod 600 "$ENV_FILE"
  unset MODEL_KEY
else
  echo "Keeping the existing $ENV_FILE"
  current_domain="$(grep -E '^EYEAUTH_DOMAIN=' "$ENV_FILE" | cut -d= -f2-)"
  [[ "$current_domain" == "$DOMAIN" ]] || warn "$ENV_FILE has EYEAUTH_DOMAIN=$current_domain; edit it to change the domain"
  [[ -n "$REPLICAS" ]] || REPLICAS="$(grep -E '^REPLICAS=' "$ENV_FILE" | cut -d= -f2-)"
fi
: "${REPLICAS:=1}"

# ---------------------------------------------------------------------------------------------------------------
say "Checking DNS for $DOMAIN"
public_ip="$(curl -fsS --max-time 5 https://checkip.amazonaws.com 2>/dev/null | tr -d '[:space:]' || true)"
dns_ip="$(getent ahostsv4 "$DOMAIN" 2>/dev/null | awk 'NR==1 {print $1}' || true)"
if [[ -z "$dns_ip" ]]; then
  warn "$DOMAIN does not resolve yet. HTTPS certificates will fail until it points at ${public_ip:-this VM}."
elif [[ -n "$public_ip" && "$dns_ip" != "$public_ip" ]]; then
  warn "$DOMAIN points at $dns_ip but this VM's public IP is $public_ip."
else
  echo "$DOMAIN -> $dns_ip (ok)"
fi

# ---------------------------------------------------------------------------------------------------------------
say "Building and starting the stack ($REPLICAS app container(s)); the first build takes several minutes"
COMPOSE=(docker compose -f "$APP_DIR/deploy/docker-compose.yml" --env-file "$ENV_FILE")
"${COMPOSE[@]}" up -d --build --remove-orphans --scale "app=$REPLICAS"
docker image prune -f >/dev/null

say "Installing a daily database backup (03:15, keeps 14 days in $BACKUP_DIR)"
cat > /etc/cron.d/eyeauth-backup <<EOF
# Auvora EyeAuth: nightly PostgreSQL dump. The store key in $ENV_FILE is needed to read the templates; back it up separately.
15 3 * * * root cd $APP_DIR && docker compose -f deploy/docker-compose.yml --env-file deploy/.env exec -T postgres pg_dump -U eyeauth eyeauth | gzip > $BACKUP_DIR/eyeauth-\$(date +\\%F).sql.gz && find $BACKUP_DIR -name 'eyeauth-*.sql.gz' -mtime +14 -delete
EOF
chmod 0644 /etc/cron.d/eyeauth-backup

# ---------------------------------------------------------------------------------------------------------------
say "Waiting for the app to become ready"
ok=0
for _ in $(seq 1 60); do
  if curl -fsS --max-time 5 --resolve "$DOMAIN:443:127.0.0.1" "https://$DOMAIN/readyz" >/dev/null 2>&1; then ok=1; break; fi
  sleep 5
done
"${COMPOSE[@]}" ps
if [[ "$ok" -eq 1 ]]; then
  printf '\n\033[1;32mAuvora EyeAuth is live: https://%s\033[0m\n' "$DOMAIN"
else
  warn "the app did not answer over HTTPS yet. Check: ${COMPOSE[*]} logs --tail 50 app caddy"
  warn "Common causes: DNS not pointing here yet, ports 80/443 closed in the VCN security list, wrong model key."
fi
cat <<EOF

Next steps:
  - Back up EYEAUTH_STORE_KEY from $ENV_FILE to a password manager (sudo grep STORE_KEY $ENV_FILE).
  - Update later:  sudo bash $APP_DIR/deploy/oracle/setup.sh --domain $DOMAIN --update
  - Logs:          sudo ${COMPOSE[*]} logs -f --tail 100
  - Read the production checklist in deploy/README.md before inviting real users.
EOF
