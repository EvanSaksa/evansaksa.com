#!/usr/bin/env bash
# Runs on the container once a minute (portfolio-update.timer).
# If the main branch on GitHub has a commit that is not live yet, check it out and run setup.sh.
# The container reaches out to GitHub; nothing reaches in, so no inbound port is needed for deploys.
main() {
  set -euo pipefail
  local app=/opt/portfolio live new
  cd $app/repo
  git fetch -q origin main
  touch $app/server/logs/checked     # the hosting page shows when the repo was last checked
  new=$(git rev-parse origin/main)
  live=$(cat $app/.live 2>/dev/null || true)
  [ "$new" = "$live" ] && exit 0
  echo "updating ${live:-nothing} -> $new"
  git reset -q --hard "$new"
  bash deploy/setup.sh
  echo "$new" > $app/.live        # only written when setup succeeded, so a failed update is tried again
  echo "now live: $(git log -1 --format='%h %s')"
}
# The whole script is read before it runs, because the update replaces this file.
main "$@"; exit
