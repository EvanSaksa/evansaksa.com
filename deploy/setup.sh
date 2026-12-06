#!/usr/bin/env bash
# Runs on the container. Installs what is missing, copies the site and the service out of the
# repo checkout and restarts the service. Safe to run again; update.sh calls it on every new commit.
set -euo pipefail
APP=/opt/portfolio
SRC=${1:-$APP/repo}
export DEBIAN_FRONTEND=noninteractive

# First run only: patch the system and install what the site needs.
if [ ! -f $APP/.installed ]; then
  apt-get update -q
  apt-get -y -q upgrade
  apt-get install -y -q python3-venv unattended-upgrades git rsync curl sudo ca-certificates
  printf 'APT::Periodic::Update-Package-Lists "1";\nAPT::Periodic::Unattended-Upgrade "1";\n' > /etc/apt/apt.conf.d/20auto-upgrades
  # SSH: keys only, no passwords.
  printf 'PasswordAuthentication no\nKbdInteractiveAuthentication no\nPermitRootLogin prohibit-password\nX11Forwarding no\n' \
    > /etc/ssh/sshd_config.d/10-keys-only.conf
  sshd -t && systemctl try-reload-or-restart ssh
  # The template ships a mail service nothing here uses.
  systemctl disable -q --now postfix postfix@- 2>/dev/null || true
  systemctl mask -q postfix 2>/dev/null || true
  # Cloudflare's tunnel program, from Cloudflare's signed package source. The tunnel itself is
  # connected by hand with the token from the Cloudflare dashboard; the token is never in this repo.
  curl -fsSL https://pkg.cloudflare.com/cloudflare-public-v2.gpg -o /usr/share/keyrings/cloudflare-public-v2.gpg
  echo "deb [signed-by=/usr/share/keyrings/cloudflare-public-v2.gpg] https://pkg.cloudflare.com/cloudflared any main" \
    > /etc/apt/sources.list.d/cloudflared.list
  apt-get update -q
  apt-get install -y -q cloudflared
  touch $APP/.installed
fi

# The service runs as its own user, which cannot log in.
id portfolio >/dev/null 2>&1 || useradd --system --home-dir $APP --shell /usr/sbin/nologin portfolio

# Copy the site and the service code out of the checkout. Working notes and Windows helpers are
# left out of the site. The log folder and the key file are never touched.
mkdir -p $APP/website $APP/server/logs
rsync -a --delete --exclude '_design' --exclude '*.bat' $SRC/website/ $APP/website/
rsync -a --delete --exclude 'logs' --exclude '.env' --exclude '.env.example' --exclude 'commit.txt' --exclude '__pycache__' $SRC/server/ $APP/server/
# Record which commit is live; the service reports it at /api/status.
git -C $SRC rev-parse --short HEAD > $APP/server/commit.txt

[ -x $APP/venv/bin/python ] || python3 -m venv $APP/venv
$APP/venv/bin/pip install -q --disable-pip-version-check -r $APP/server/requirements.txt

# Code is owned by root and read-only to the service; only the log folder is writable by it.
chown -R root:portfolio $APP/website $APP/server
chmod -R u=rwX,g=rX,o= $APP/website $APP/server
chown -R portfolio:portfolio $APP/server/logs
chown root:portfolio $APP
chmod 750 $APP

install -m 644 $SRC/deploy/portfolio.service $SRC/deploy/portfolio-update.service $SRC/deploy/portfolio-update.timer \
  $SRC/deploy/portfolio-selftest.service $SRC/deploy/portfolio-selftest.timer /etc/systemd/system/
systemctl daemon-reload
systemctl enable -q portfolio
systemctl enable -q --now portfolio-update.timer
# The reachability check needs its target list, which is placed by hand (see selftest-targets.example).
[ -f $APP/selftest-targets.txt ] && systemctl enable -q --now portfolio-selftest.timer
systemctl restart portfolio

sleep 3
systemctl is-active portfolio
$APP/venv/bin/python - <<'EOF'
import json, urllib.request
s = json.load(urllib.request.urlopen("http://127.0.0.1:8765/api/status", timeout=5))
print("service answers:", s)
EOF
