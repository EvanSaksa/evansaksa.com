"""Train the engine, score it against the other ways of ordering, and write the website's data.

Run:  python run.py            the whole thing, about three minutes
      python run.py --weeks    only the weeks the tablet shows, about 30 seconds

Each simulated store runs 2024-2025 with the simulated writer ordering. The engine learns from
those two years. Then 2026 is replayed once per ordering method, with the same customers each time.
"""
import csv
import json
import sys
import time as clocktime
from datetime import timedelta
from pathlib import Path

import numpy as np

from engine import EnginePolicy, Tracker, detection_score, train
from world import (AverageRulePolicy, ITEMS, OPEN_HOURS, SCHEDULE, WEEKDAYS, Run, World, WriterPolicy, score)

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "website" / "order-demo"
SEEDS = [0, 1, 2, 3, 4, 5]
DEFAULT_RISK = 0.10
GRID = {
    "writer": [0.9, 1.0, 1.1, 1.25, 1.4, 1.6, 1.9],
    "average": [2, 3, 4, 5, 6, 7, 9],
    "detect": [0, 0.5, 1, 1.5, 2, 3, 4],
    "engine": [0.4, 0.3, 0.2, 0.15, 0.10, 0.07, 0.05, 0.03, 0.015],
}
DAYNAME = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


class Watch:
    """Wraps a policy to record the engine's stock estimate next to a plain count and the truth."""

    def __init__(self, world, policy):
        self.p, self.plain, self.rows = policy, AverageRulePolicy(world), []
        self.seconds, self.calls = 0.0, 0

    def end_of_day(self, run, day):
        self.p.end_of_day(run, day)
        self.plain.end_of_day(run, day)
        self.rows.append([(run.on_hand(i), max(0.0, self.p.t.est(i)), self.plain.count[i]) for i in range(len(ITEMS))])

    def order(self, *a):
        t0 = clocktime.perf_counter()
        out = self.p.order(*a)
        self.seconds += clocktime.perf_counter() - t0
        self.calls += 1
        return out


def clock(ts, today=None):
    day = DAYNAME[ts.weekday()]
    if today is not None and (today - ts.date()).days >= 7:
        day = ts.strftime("%b ") + str(ts.day)
    return f"{day} {ts.hour % 12 or 12}:{ts.minute:02d} {'AM' if ts.hour < 12 else 'PM'}"


def pct(p):
    r = int(100 * p + 0.5)
    return "under 1%" if r < 1 else "over 99%" if r > 99 else f"{r}%"


def cases(units, pu):
    return f"{units / pu:.1f}"


def plural(n, word):
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


# The Fridays the tablet can show, picked by hand from store 0's simulated year.
SCENARIOS = [
    ("sellout", "A sell-out", "2026-08-07"),
    ("holiday", "Holiday weekend", "2026-07-03"),
    ("back", "Stuck in the back", "2026-06-05"),
    ("ordinary", "An ordinary week", "2026-12-04"),
]
HISTORY_DAYS = 28


def nice(name):
    """SIMPLER TIMES LAGER 12PK -> Simpler Times Lager 12PK"""
    return " ".join(w if "." in w or any(c.isdigit() for c in w) else w.capitalize() for w in name.split())


def history(world, run, policy, i, di, note):
    """What the engine can see of one item's last four weeks: sales, deliveries, and its own sell-out calls."""
    day, it = world.days[di], ITEMS[i]
    spans = [(a, b) for a, b in policy.t.flags[i] if b <= day.close_dt]
    if note["sold_out"]:
        spans.append((note["last_sale"], day.close_dt))
    units, out, came = [], [], []
    for d in range(di - HISTORY_DAYS + 1, di + 1):
        dd = world.days[d]
        units.append(int(run.units[i][d]))
        hours = sum(max(0.0, (min(b, dd.close_dt) - max(a, dd.open_dt)).total_seconds() / 3600) for a, b in spans)
        out.append(-1 if dd.closed else round(hours, 1))
        came.append(sum(u for m, u, _ in run.receipts[i] if m.date() == dd.date and m <= day.close_dt) // it.pu)
    y = di - 364                                          # the same Friday a year earlier
    return {"from": world.days[di - HISTORY_DAYS + 1].date.isoformat(), "units": units, "out_hours": out, "delivered": came,
            "last_year": [round(sum(run.units[i][y - 6:y + 1]) / it.pu, 1), round(sum(run.units[i][y + 1:y + 8]) / it.pu, 1)]}


def calendar(world, di, last):
    """The week before the order and the days it has to cover. Past highs are real; later ones are the forecast."""
    rows = []
    for d in range(di - 6, last + 1):
        dd = world.days[d]
        high = dd.temp if d <= di else dd.temp - dd.anom + world.forecast_anom(di, d)
        rows.append({"date": dd.date.isoformat(), "day": DAYNAME[dd.wd], "holiday": dd.holiday, "event": dd.local_event,
                     "closed": dd.closed, "high_f": round(high), "forecast": d > di})
    return rows


def week(world, run, policy, di):
    """Lay out the engine's order for one Friday of the simulated year."""
    notes = [policy.notes[(di, i)] for i in range(len(ITEMS))]
    day = world.days[di]
    rows = []
    for i, (it, n) in enumerate(zip(ITEMS, notes)):
        wed = sum(o["cases"] for o in run.orders if o["i"] == i and o["written"] == day.date - timedelta(days=3))
        arrive, nxt = DAYNAME[n["arrive"].weekday()], DAYNAME[n["next_arrive"].weekday()]
        why, flag = [], ""
        if n["sold_out"]:
            every = (OPEN_HOURS[day.wd][1] - OPEN_HOURS[day.wd][0]) / max(n["lines_today"], 0.1)
            gap = f"{every:.0f} hours" if every >= 1.5 else f"{every * 60:.0f} minutes"
            quiet = (day.close_dt - n["last_sale"]).total_seconds() / 3600
            if n["last_sale"].date() == day.date and quiet < 1.5 * every:
                why.append(f"The engine's count hit zero with the last sale, {clock(n['last_sale'], day.date)}, so the shelf is probably empty.")
            else:
                why.append(f"No sales since {clock(n['last_sale'], day.date)}. On a Friday it usually sells about every {gap}, so the shelf is probably empty.")
            flag = "Probably sold out"
        if n["in_back"]:
            why.append(f"A delivery was marked {clock(n['since'][0][0], day.date)}, but nothing has sold since. It's probably still in the back. Stocking it fixes this; ordering more doesn't.")
            flag = "Check the back"
        why.append(f"About {cases(n['est'], it.pu)} cases on hand by the engine's count.")
        for when, units in sorted(n["coming"].items()):
            why.append(f"{plural(units // it.pu, 'case')} already on the way, due {DAYNAME[when.weekday()]}.")
        why.append(f"Expected sales before {nxt}'s truck: {cases(sum(n['mu']), it.pu)} cases.")
        if n["holiday_x"] >= 1.12:
            why.append(f"{n['holiday']} is close: the forecast is {n['holiday_x']:.1f} times a normal stretch for this item.")
            flag = flag or (f"{n['holiday']} week" if n["holiday_x"] >= 1.25 else "")
        if abs(n["weather_x"] - 1) >= 0.06:
            why.append(f"The weather forecast moves it {'up' if n['weather_x'] > 1 else 'down'} about {abs(n['weather_x'] - 1) * 100:.0f}%.")
        r0 = int(100 * n["risks"][0] + 0.5)
        if n["q"]:
            why.append(f"This order lands {arrive}. With nothing ordered, the chance of running out before {nxt} is {pct(n['risks'][0])}. With {plural(n['q'], 'case')} it is {pct(n['risks'][n['q']])}.")
        else:
            why.append(f"This order lands {arrive}. With nothing ordered, the chance of running out before {nxt} is {pct(n['risks'][0])}, inside the {round(100 * policy.risk)}% target.")
        rows.append({"cat": it.cat, "sku": it.sku, "name": it.name, "nice": nice(it.name), "price": f"{it.price:.3f}", "pu": it.pu, "max": 99,
                     "wed": wed, "thu": 0, "fri": 0, "aoq": n["q"], "onHand": round(n["est"] / it.pu, 1),
                     "risk": r0, "risks": [round(100 * float(x), 1) for x in n["risks"]],
                     "expected": round(sum(n["mu"]) / it.pu, 2), "flag": flag, "why": why,
                     "days": [{"day": DAYNAME[world.days[t].wd], "cases": round(m / it.pu, 2)} for t, m in zip(n["targets"], n["mu"])],
                     "coming": [{"day": DAYNAME[when.weekday()], "cases": units // it.pu} for when, units in sorted(n["coming"].items())],
                     "lands": arrive, "covers_until": nxt, "history": history(world, run, policy, i, di, n)})
    return {"date": day.date.isoformat(), "rows": rows, "calendar": calendar(world, di, max(notes[0]["targets"]))}


def weeks(world, run, policy):
    """The Fridays in SCENARIOS, each with a line saying what is going on that week."""
    by_date = {d.date.isoformat(): d.idx for d in world.days}
    out = []
    for key, label, when in SCENARIOS:
        wk = week(world, run, policy, by_date[when])
        names = lambda flag: " and ".join(r["nice"] for r in wk["rows"] if r["flag"] == flag)
        holiday = next((c for c in wk["calendar"] if c["forecast"] and c["holiday"]), None)
        blurb = {"sellout": f"{names('Probably sold out')} went quiet and is probably sold out.",
                 "holiday": holiday and f"{holiday['holiday']} is {holiday['day']}. This order lands {wk['rows'][0]['lands']}, after it.",
                 "back": f"A delivery of {names('Check the back')} was marked in, but none has sold since.",
                 "ordinary": "Nothing unusual. Most weeks look like this."}[key]
        out.append({"id": key, "label": label, "blurb": blurb or "",
                    "schedule": [[DAYNAME[a], DAYNAME[b]] for a, b in SCHEDULE], **wk})
    return out


def sellout_example(world, base, tracker):
    """One real sell-out from the simulated store, with what the tracker made of it."""
    for i in (0, 3, 8, 1):
        for a, b in base.empties[i]:
            hours = (b - a).total_seconds() / 3600
            if a.year != 2025 or not 30 <= hours <= 75:
                continue
            hit = [f for f in tracker.flags[i] if abs((f[0] - a).total_seconds()) < 1800 and abs((f[1] - b).total_seconds()) < 4 * 3600]
            if not hit:
                continue
            start, end = a.date() - timedelta(days=1), b.date() + timedelta(days=1)
            days, d = [], start
            while d <= end:
                dd = world.cal[d]
                days.append({"date": d.isoformat(), "name": DAYNAME[dd.wd], "open": OPEN_HOURS[dd.wd][0], "close": OPEN_HOURS[dd.wd][1]})
                d += timedelta(days=1)
            return {"item": ITEMS[i].name, "days": days,
                    "sales": [ts.isoformat() for ts, _ in base.sales[i] if start <= ts.date() <= end],
                    "deliveries": [m.isoformat() for m, u, _ in base.receipts[i] if u and start <= m.date() <= end],
                    "true": [a.isoformat(), b.isoformat()], "flagged": [hit[0][0].isoformat(), hit[0][1].isoformat()]}
    return None


def evaluate(seed, keep=False):
    w = World(seed)
    base = Run(w)
    w.simulate(base, WriterPolicy(w), 0, w.test_idx)
    tr = Tracker(w)
    tr.fit_profile(base, w.test_idx)
    for d in range(w.test_idx):
        tr.process_day(base, w.days[d])
    t0 = clocktime.perf_counter()
    model, spread, n_rows = train(w, tr, w.test_idx)
    train_seconds = clocktime.perf_counter() - t0
    out = {"detect_history": detection_score(w, base, tr, 60, w.test_idx), "curves": {k: [] for k in GRID},
           "train_rows": n_rows, "history_lines": sum(len(s) for s in base.sales), "drift": tr.drift, "train_seconds": train_seconds}

    def replay(policy):
        run = base.clone()
        w.simulate(run, policy, w.test_idx, w.sim_days)
        return run

    store = None
    for s in GRID["writer"]:
        run = replay(WriterPolicy(w, s))
        out["curves"]["writer"].append(score(w, run))
        if s == 1.25:
            store = run
    for s in GRID["average"]:
        out["curves"]["average"].append(score(w, replay(AverageRulePolicy(w, s))))
    for s in GRID["detect"]:
        out["curves"]["detect"].append(score(w, replay(EnginePolicy(w, tr.clone(), model, spread, forecast="avg", rule="simple", extra_days=s))))
    for a in GRID["engine"]:
        fridays = [d.idx for d in w.days[w.test_idx:w.sim_days] if d.wd == 4] if (keep and a == DEFAULT_RISK) else ()
        pol = EnginePolicy(w, tr.clone(), model, spread, risk=a, explain=fridays)
        watch = Watch(w, pol)
        run = replay(watch)
        out["curves"]["engine"].append(score(w, run))
        if a != DEFAULT_RISK:
            continue
        # forecast accuracy against the true average demand, which only the simulator knows
        err = {"engine": [0.0, 0.0], "plain": [0.0, 0.0]}
        tot = [0.0, 0.0]
        for (i, ti), f in pol.forecasts.items():
            if ti >= w.sim_days:
                continue
            lam, hol = w.lam[i][ti], w.lift(w.days[ti], ITEMS[i]) > 1.15
            for k in ([0, 1] if hol else [0]):
                tot[k] += lam
                err["engine"][k] += abs(f - lam)
                err["plain"][k] += abs(pol.plain[(i, ti)] - lam)
        out["forecast"] = {k: [100 * v[0] / tot[0], 100 * v[1] / tot[1]] for k, v in err.items()}
        rows = np.array(watch.rows)                      # day, item, (true, engine, plain)
        pu = np.array([it.pu for it in ITEMS])
        out["stock_err"] = {"engine": float(np.mean(np.abs(rows[:, :, 1] - rows[:, :, 0]) / pu)),
                            "plain": float(np.mean(np.abs(rows[:, :, 2] - rows[:, :, 0]) / pu)),
                            "plain_end": float(np.mean((rows[-30:, :, 2] - rows[-30:, :, 0]) / pu))}
        out["detect_test"] = detection_score(w, run, pol.t, w.test_idx, w.sim_days)
        out["order_ms"] = 1000 * watch.seconds / max(watch.calls, 1)
        if keep:
            out["keep"] = {"world": w, "base": base, "store": store, "tracker": tr, "engine_run": run, "policy": pol,
                           "stock_rows": rows}
    return out


def interp(points, x):
    pts = sorted((p["days_of_stock"], p["lost_pct"]) for p in points)
    return float(np.interp(x, [p[0] for p in pts], [p[1] for p in pts]))


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def weeks_only():
    """Rebuild just the tablet's weeks in results.js. About 30 seconds, where the full run takes three minutes."""
    k = evaluate(SEEDS[0], keep=True)["keep"]
    path = SITE / "results.js"
    text = path.read_text(encoding="utf-8")
    out = json.loads(text[text.index("{"):].rstrip().rstrip(";"))
    out["weeks"] = json.loads(json.dumps(weeks(k["world"], k["engine_run"], k["policy"]), default=str))
    out["tablet"] = out["weeks"][0]
    path.write_text("window.RESULTS = " + json.dumps(out, default=str) + ";\n", encoding="utf-8")
    for wk in out["weeks"]:
        print(wk["date"], wk["label"], "|", wk["blurb"], [(r["aoq"], r["flag"]) for r in wk["rows"]])


def main():
    if "--weeks" in sys.argv:
        return weeks_only()
    results = []
    for s in SEEDS:
        results.append(evaluate(s, keep=(s == SEEDS[0])))
        print(f"store {s} done", file=sys.stderr)
    k = results[0]["keep"]
    w, base, store, tr, pol = k["world"], k["base"], k["store"], k["tracker"], k["policy"]

    mean = lambda xs: float(np.mean(xs))
    curves = {name: [{"setting": GRID[name][j],
                      "lost_pct": mean([r["curves"][name][j]["lost_pct"] for r in results]),
                      "days_of_stock": mean([r["curves"][name][j]["days_of_stock"] for r in results])}
                     for j in range(len(GRID[name]))] for name in GRID}
    ref = next(p for p in curves["writer"] if p["setting"] == 1.25)
    same_stock = {name: interp(curves[name], ref["days_of_stock"]) for name in GRID}
    per_store = {name: [interp(r["curves"][name], next(p for p, s in zip(r["curves"]["writer"], GRID["writer"]) if s == 1.25)["days_of_stock"])
                        for r in results] for name in GRID}

    # ---- the made-up store's data, as files ----
    data = SITE / "data"
    data.mkdir(parents=True, exist_ok=True)
    days = w.days[:w.sim_days]
    write_csv(data / "items.csv", ["item_id", "name", "category", "shelf_price_each", "units_per_case", "usual_purchase_units"],
              [(it.sku, it.name, it.cat, it.price, it.pu, it.pack) for it in ITEMS])
    write_csv(data / "delivery_schedule.csv", ["order_written", "order_arrives"], [(WEEKDAYS[a], WEEKDAYS[b]) for a, b in SCHEDULE])
    write_csv(data / "calendar.csv", ["date", "weekday", "closed", "holiday", "local_event", "high_temp_f"],
              [(d.date, WEEKDAYS[d.wd], int(d.closed), d.holiday, d.local_event, d.temp) for d in days])
    sales = sorted((ts, ITEMS[i].sku, q) for i in range(len(ITEMS)) for ts, q in store.sales[i])
    write_csv(data / "sales.csv", ["timestamp", "item_id", "units"], [(ts.strftime("%Y-%m-%d %H:%M:%S"), sku, q) for ts, sku, q in sales])
    write_csv(data / "orders.csv", ["order_id", "item_id", "written_date", "arrival_date", "cases_ordered", "cases_received", "marked_received_at"],
              [(o["n"] + 1, ITEMS[o["i"]].sku, o["written"], o["arrive"], o["cases"], "" if o["received"] is None else o["received"],
                o["marked"].strftime("%Y-%m-%d %H:%M:%S") if o["marked"] else "") for o in store.orders])
    write_csv(data / "answer_key_daily.csv", ["date", "item_id", "true_demand_units", "units_sold", "units_lost", "true_on_hand_at_close"],
              [(d.date, ITEMS[i].sku, store.t_demand[i][d.idx], store.t_sold[i][d.idx], store.t_lost[i][d.idx], store.t_onhand[i][d.idx])
               for d in days for i in range(len(ITEMS))])

    # ---- charts ----
    weeks = [days[j].date.isoformat() for j in range(0, w.sim_days - 6, 7)]
    weekly = [[int(sum(store.units[i][j:j + 7])) for j in range(0, w.sim_days - 6, 7)] for i in range(len(ITEMS))]
    hol = [(d.date.isoformat(), d.holiday) for d in days if d.holiday in ("Independence Day", "Memorial Day", "Thanksgiving", "Christmas", "Super Bowl", "Labor Day")]
    july = [d for d in days if d.date.year == 2026 and ((d.date.month == 6 and d.date.day >= 15) or (d.date.month == 7 and d.date.day <= 12))]
    holiday_chart = {"dates": [d.date.isoformat() for d in july],
                     "truth": [sum(w.lam[i][d.idx] / ITEMS[i].pu for i in range(len(ITEMS))) for d in july],
                     "engine": [sum(pol.forecasts.get((i, d.idx), np.nan) / ITEMS[i].pu for i in range(len(ITEMS))) for d in july],
                     "plain": [sum(pol.plain.get((i, d.idx), np.nan) / ITEMS[i].pu for i in range(len(ITEMS))) for d in july]}
    rows = k["stock_rows"]
    item = 0
    stock_chart = {"item": ITEMS[item].name, "dates": [d.date.isoformat() for d in days[w.test_idx:]],
                   "truth": [float(x) / ITEMS[item].pu for x in rows[:, item, 0]],
                   "engine": [float(x) / ITEMS[item].pu for x in rows[:, item, 1]],
                   "plain": [float(x) / ITEMS[item].pu for x in rows[:, item, 2]]}

    out = {
        "meta": {"stores": len(SEEDS), "items": len(ITEMS), "train": "2024-2025", "test": "2026",
                 "history_lines": results[0]["history_lines"], "train_rows": results[0]["train_rows"],
                 "sales_rows": len(sales), "order_rows": len(store.orders), "default_risk": DEFAULT_RISK,
                 "learned_drift_pct": 100 * mean([r["drift"] for r in results]),
                 "train_seconds": mean([r["train_seconds"] for r in results]),
                 "order_ms": mean([r["order_ms"] for r in results[1:]])},
        "curves": curves,
        "same_stock": {"days_of_stock": ref["days_of_stock"], "lost_pct": same_stock,
                       "range": {n: [min(v), max(v)] for n, v in per_store.items()},
                       "engine_wins": sum(e < wr for e, wr in zip(per_store["engine"], per_store["writer"]))},
        "forecast": {kk: [mean([r["forecast"][kk][j] for r in results]) for j in (0, 1)] for kk in ("engine", "plain")},
        "stock_err": {kk: mean([r["stock_err"][kk] for r in results]) for kk in ("engine", "plain", "plain_end")},
        "detection": {kk: mean([r["detect_history"][kk] for r in results]) for kk in ("caught", "right")},
        "detection_test": {kk: mean([r["detect_test"][kk] for r in results]) for kk in ("caught", "right")},
        "weekly": {"weeks": weeks, "items": [it.name for it in ITEMS], "units": weekly, "holidays": hol},
        "sample_sales": [(ts.strftime("%Y-%m-%d %H:%M:%S"), sku, q) for ts, sku, q in sales[5000:5008]],
        "sample_orders": [(ITEMS[o["i"]].sku, str(o["written"]), str(o["arrive"]), o["cases"], o["received"],
                           o["marked"].strftime("%Y-%m-%d %H:%M")) for o in store.orders[400:406]],
        "sellout": sellout_example(w, base, tr),
        "holiday_chart": holiday_chart,
        "stock_chart": stock_chart,
        "weeks": weeks(w, k["engine_run"], pol),
    }
    out["tablet"] = out["weeks"][0]
    (SITE / "results.js").write_text("window.RESULTS = " + json.dumps(out, default=str) + ";\n", encoding="utf-8")

    print("At the writer's stock level (%.1f days of stock), share of demand lost:" % ref["days_of_stock"])
    for name, label in (("average", "plain average rule"), ("writer", "simulated writer"), ("detect", "sell-out tracking only"), ("engine", "full engine")):
        lo, hi = out["same_stock"]["range"][name]
        print(f"  {label:24s} {same_stock[name]:5.1f}%   (stores ranged {lo:.1f} to {hi:.1f})")
    print("engine beat the writer in", out["same_stock"]["engine_wins"], "of", len(SEEDS), "stores")
    print("forecast error vs true demand, all days / holiday build-up:", {kk: [round(x, 1) for x in v] for kk, v in out["forecast"].items()})
    print("stock estimate error in cases:", {kk: round(v, 2) for kk, v in out["stock_err"].items()})
    print("sell-outs in history: caught %.0f%%, flags that were right %.0f%%" % (out["detection"]["caught"], out["detection"]["right"]))
    print("tablet day:", out["tablet"]["date"], [(r["aoq"], r["flag"]) for r in out["tablet"]["rows"]])
    print("sell-out example:", out["sellout"] and (out["sellout"]["item"], out["sellout"]["true"], out["sellout"]["flagged"]))


if __name__ == "__main__":
    main()
