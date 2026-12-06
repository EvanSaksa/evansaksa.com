#!/usr/bin/env python3
"""Checks what the container can reach and writes the result for the hosting page.

Runs every 15 minutes as the same locked-down user as the web service (portfolio-selftest.timer).
Targets come from /opt/portfolio/selftest-targets.txt, which is kept out of the repo because it
holds private addresses. One target per line:

    kind|label|host|port        kind is "private" or "internet"

Every private target is a service that is up and answers from other machines on the network,
so "no answer" from here means the firewall dropped the connection. The output holds labels and
outcomes only, never addresses.
"""
import json
import os
import socket
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

TARGETS = Path(os.environ.get("SELFTEST_TARGETS", "/opt/portfolio/selftest-targets.txt"))
OUT = Path(os.environ.get("SELFTEST_OUT", "/opt/portfolio/server/logs/selftest.json"))
TIMEOUT = 3.0


def probe(host, port):
    """connected: a TCP connection opened. refused: the target answered but the port is closed,
    so traffic got through. no_answer: nothing came back, which is what a dropped packet looks like."""
    try:
        with socket.create_connection((host, int(port)), timeout=TIMEOUT):
            return "connected"
    except ConnectionRefusedError:
        return "refused"
    except OSError:
        return "no_answer"


def main():
    targets = []
    for line in TARGETS.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 4 and not line.lstrip().startswith("#") and parts[0] in ("private", "internet"):
            targets.append(parts)
    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(lambda t: probe(t[2], t[3]), targets))
    result = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "timeout_seconds": TIMEOUT,
              "results": [{"kind": t[0], "label": t[1], "outcome": o} for t, o in zip(targets, outcomes)]}
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(result), encoding="utf-8")
    tmp.replace(OUT)
    for r in result["results"]:
        print(f'{r["kind"]:9} {r["outcome"]:10} {r["label"]}')


if __name__ == "__main__":
    main()
