# evansaksa.com

My personal site and one of the projects on it: an order suggestion engine for a grocery store's beer order, with a tablet-style demo.

Live at https://evansaksa.com

Everything about the store is simulated. No real sales, order or vendor data is used anywhere in this repo. This is a personal project and is not affiliated with or endorsed by Trader Joe's.

## What is here

| Folder | What it holds |
|---|---|
| `website/` | The site: plain HTML, CSS and JavaScript, no build step. |
| `website/order-demo/` | The tablet demo, the "how it works" page, and the simulated data as CSV. |
| `engine/` | The simulated store, the forecasting engine and the scoring run that produces `results.js`. |
| `server/` | A small FastAPI service that serves the site and runs the AI on the tablet. |
| `deploy/` | How it runs on my server: service files, the update script and the firewall rules. |

## The engine in short

- It works out when an item has sold out from gaps in the sales data, since nobody counts the shelf.
- It keeps its own running stock count and corrects it when the sales data disagrees.
- It forecasts each item's daily sales with gradient-boosted trees.
- It picks the smallest order that keeps the chance of running out at or under 10% until the next truck.

On six simulated stores, tested on a year the engine had not seen and holding the same amount of stock, lost sales were 15.6% of demand for a plain moving average, 8.0% for a simulated order writer and 5.5% for the engine. The "how it works" page shows the data, each step and the limits.

To rerun it (about three minutes, needs `numpy` and `scikit-learn`):

    cd engine
    python run.py

`python run.py --weeks` rebuilds only the weeks the tablet shows, in about 30 seconds.

## The AI on the tablet

The tablet can show four different Fridays from the simulated year: a sell-out, a holiday weekend, a delivery stuck in the back, and an ordinary week.

On any of them the order writer can ask a question about an item ("what if I order three cases?") or leave a note the sales data cannot know ("the cider display comes down tomorrow"). A language model (Claude) answers, but it is not handed the engine's numbers. The server gives it five lookups as tools: the whole order, the engine's full working for one item, an item's sales history, the run-out risk for any order size, and the calendar with the trucks. The model decides what to look up, the server runs each lookup, and the answer comes back with the list of lookups it made (`server/app.py`).

The API key stays on the server. Questions and notes are length-limited and rate-limited, there is a daily cap, the server checks every order the model returns, and any failure falls back to the engine's own numbers.

## How it is hosted

- One unprivileged container on my own Proxmox server, kept apart from everything else on it.
- No open ports. Visitors come in through a Cloudflare Tunnel that the container dials out to.
- The firewall lets the container reach the internet and nothing on the private network (`deploy/firewall-300.fw`).
- The web service runs as a user with no login, under a systemd sandbox, and can write to one log folder.
- Once a minute the container checks this repo. A new commit on `main` is pulled and goes live on its own (`deploy/update.sh`).
- Every 15 minutes a test tries to reach services on the private network from inside the container and records that it cannot (`deploy/selftest.py`).

https://evansaksa.com/hosting shows all of this with live figures from the server: the commit that is running, when the repo was last checked and the latest test result.

## Run it locally

    python -m venv .venv
    .venv/Scripts/pip install -r server/requirements.txt
    .venv/Scripts/python -m uvicorn server.app:app --port 8765

Then open http://localhost:8765. Without an API key the site works and the tablet shows the engine's numbers.
