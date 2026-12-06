#!/usr/bin/env bash
# Copies server/.env (the API key) from this PC to the container and restarts the service.
# The key is never in git and is never printed. Run from Git Bash:   bash deploy/send-key.sh
set -euo pipefail
HOST=${PORTFOLIO_HOST:-root@192.168.0.220}
KEY=${PORTFOLIO_KEY:-$HOME/.ssh/portfolio_ct}
cd "$(dirname "$0")/.."
[ -f server/.env ] || { echo "No server/.env here. Create it first (see server/.env.example)."; exit 1; }
scp -q -i "$KEY" -o IdentitiesOnly=yes server/.env "$HOST:/opt/portfolio/server/.env"
ssh -i "$KEY" -o IdentitiesOnly=yes "$HOST" \
  'chown root:portfolio /opt/portfolio/server/.env && chmod 640 /opt/portfolio/server/.env && systemctl restart portfolio && sleep 2 && systemctl is-active portfolio'
