"""The ordering engine. It only uses what a store already records:
sales with timestamps, deliveries as marked by the crew, and orders placed.

Four parts:
  1. Tracker    spots sell-outs from silence and keeps a running stock estimate
  2. train()    fits a forecasting model on the store's own sales history
  3. forecast   expected sales for each day until the next truck
  4. order rule smallest order that keeps the risk of running out under a target
"""
import math
from datetime import timedelta

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from world import EVENT_NAMES, ITEMS, MAX_CASES, OPEN_HOURS, window_days

# Silence after a delivery was marked: this many missed sales means it is probably still in the back.
SILENCE_AFTER_DELIVERY = 4.0

FEATURES = (["item", "weekday", "month", "season_sin", "season_cos", "days_ahead", "level", "last_week_vs_month",
             "weekday_vs_month", "temp_swing", "game_day", "day_before_game", "featured"]
            + ["days_to_" + e for e in EVENT_NAMES])


class Tracker:
    """Follows each item through the day using only sales, deliveries marked and the calendar.

    It keeps a running stock count (deliveries minus sales). Counts drift, because theft, breakage
    and mis-scans never show up in sales. So each time an item goes quiet and then a delivery
    arrives, the tracker asks how likely it is that the shelf was empty, from two things:
    how surprising the silence was, and how close to zero the count already was. When the answer
    is "probably empty", it resets the count to zero at that moment, records the time as an empty
    shelf, and learns from the leftover how fast this store's counts drift.
    """

    def __init__(self, world):
        self.w = world
        n, D = len(ITEMS), len(world.days)
        self.units = np.zeros((n, D))
        self.lines = np.zeros((n, D))
        self.lost = np.zeros((n, D))      # share of each day's selling time judged to be an empty shelf
        self.rate = np.zeros((n, D))      # sales lines expected that day
        self.open = np.array([0.0 if d.closed else 1.0 for d in world.days])
        self.wd = np.array([d.wd for d in world.days])
        self.cnt = [float(round(it.base * it.pu * 5)) for it in ITEMS]   # opening stock is known once
        self.sold = [0.0] * n             # units sold since the count was last reset
        self.drift_e, self.drift_u = 0.0, 0.0
        self.last_sale = [None] * n
        self.after = [(0.0, 0.0, 0.0)] * n    # (estimate, raw count, units since reset) just after the last sale
        self.since = [[] for _ in range(n)]   # deliveries marked since the last sale
        self.cur, self.rcur = [0] * n, [0] * n
        self.seen = set()
        self.resets = 0
        self.flags = [[] for _ in range(n)]   # (from, to) spans judged to be an empty shelf
        self.cdf = {wd: np.linspace(0, 1, OPEN_HOURS[wd][1] - OPEN_HOURS[wd][0] + 1) for wd in range(7)}

    def clone(self):
        t = Tracker.__new__(Tracker)
        t.__dict__.update(self.__dict__)
        for name in ("units", "lines", "lost", "rate"):
            setattr(t, name, getattr(self, name).copy())
        for name in ("cnt", "sold", "last_sale", "after", "cur", "rcur"):
            setattr(t, name, list(getattr(self, name)))
        t.since, t.seen = [list(x) for x in self.since], set(self.seen)
        t.flags = [list(x) for x in self.flags]
        return t

    @property
    def drift(self):
        """Share of units that leave without a sale, learned from resets (starts from a small guess)."""
        return min(0.05, max(0.0, (self.drift_e + 0.005 * 2000) / (self.drift_u + 2000)))

    def est(self, i):
        return self.cnt[i] - self.drift * self.sold[i]

    # ---- time of day ----
    def fit_profile(self, run, upto_idx):
        """Learn when in the day sales happen, from the sales themselves."""
        end = self.w.days[upto_idx].date
        hist = {wd: np.ones(OPEN_HOURS[wd][1] - OPEN_HOURS[wd][0]) for wd in range(7)}
        for rows in run.sales:
            for ts, _ in rows:
                if ts.date() < end:
                    wd = ts.weekday()
                    hist[wd][min(ts.hour - OPEN_HOURS[wd][0], len(hist[wd]) - 1)] += 1
        self.cdf = {wd: np.concatenate([[0], np.cumsum(h) / h.sum()]) for wd, h in hist.items()}

    def _cdf(self, day, t):
        lo, hi = OPEN_HOURS[day.wd]
        x = min(max((t - day.open_dt).total_seconds() / 3600, 0.0), hi - lo)
        k = min(int(x), hi - lo - 1)
        c = self.cdf[day.wd]
        return c[k] + (c[k + 1] - c[k]) * (x - k)

    def _spread(self, i, t0, t1):
        """Expected sales lines between two moments, and how much of each day that covers."""
        total, parts, d = 0.0, [], t0.date()
        while d <= t1.date():
            day = self.w.cal[d]
            if not day.closed:
                m = self._cdf(day, t1) - self._cdf(day, t0)
                if m > 0:
                    parts.append((day.idx, m))
                    total += self.rate[i, day.idx] * m
            d += timedelta(days=1)
        return total, parts

    # ---- day by day ----
    def _expected_lines(self, i, di):
        vals = []
        for k in range(1, 9):
            j = di - 7 * k
            if j >= 0 and self.open[j] and self.lost[i, j] <= 0.7:
                vals.append(self.lines[i, j] / (1 - self.lost[i, j]))
        if len(vals) >= 2:
            return max(0.2, float(np.mean(vals)))
        j0 = max(0, di - 28)
        e = (1 - np.minimum(1, self.lost[i, j0:di])) * self.open[j0:di]
        return max(0.2, self.lines[i, j0:di].sum() / e.sum()) if e.sum() >= 3 else 2.0

    def _gap(self, i, t_end):
        """Judge the silence since the last sale."""
        t0 = self.last_sale[i]
        if t0 is None:
            return None
        est0, raw0, sold0 = self.after[i]
        recs = self.since[i]
        t_a = recs[0][0] if recs else t_end
        lam_a, days_a = self._spread(i, t0, t_a)
        # How likely the shelf was already empty, judged from the count alone...
        slack = ITEMS[i].pack + (0.5 * self.drift + 0.004) * sold0
        prior = min(0.9, max(0.002, 0.5 * (1 - math.erf(est0 / slack / math.sqrt(2)))))
        # ...then updated by how unlikely this much silence is for an item that's in stock.
        odds = prior / (1 - prior) * (1 + lam_a / 4) ** 4
        g = {"est0": est0, "raw0": raw0, "sold0": sold0, "lam_a": lam_a, "p_empty": odds / (1 + odds),
             "out_a": odds >= 1, "days_a": days_a, "lam_b": 0.0, "out_b": False, "days_b": []}
        if recs:
            g["lam_b"], g["days_b"] = self._spread(i, t_a, t_end)
            g["out_b"] = g["lam_b"] >= SILENCE_AFTER_DELIVERY
        return g

    def process_day(self, run, day):
        di = day.idx
        for i in range(len(ITEMS)):
            self.rate[i, di] = 0.0 if day.closed else self._expected_lines(i, di)
            evs = []
            recs, j = run.receipts[i], self.rcur[i]
            while j < len(recs) and run.orders[recs[j][2]]["arrive"] <= day.date:
                marked, units, n = recs[j]
                if n not in self.seen and marked <= day.close_dt:
                    self.seen.add(n)
                    if units:
                        evs.append((marked, 0, units))
                j += 1
            while self.rcur[i] < len(recs) and recs[self.rcur[i]][2] in self.seen:
                self.rcur[i] += 1
            rows, k = run.sales[i], self.cur[i]
            while k < len(rows) and rows[k][0] <= day.close_dt:
                evs.append((rows[k][0], 1, rows[k][1]))
                k += 1
            self.cur[i] = k
            evs.sort()
            for t, kind, q in evs:
                if kind == 0:
                    self.since[i].append((t, q))
                    self.cnt[i] += q
                    continue
                g = self._gap(i, t)
                # A silence only counts as a sell-out once a delivery has ended it. If the item
                # sells again with no delivery in between, the shelf wasn't empty and the count stands.
                if g and self.since[i]:
                    if g["out_a"]:
                        for d, m in g["days_a"]:
                            self.lost[i, d] = min(1.0, self.lost[i, d] + m)
                        self.drift_e += g["raw0"]       # what the count still showed when the shelf was empty
                        self.drift_u += g["sold0"]
                        self.cnt[i] -= g["raw0"]
                        self.sold[i] = 0.0
                        self.resets += 1
                        self.flags[i].append((self.last_sale[i], self.since[i][0][0]))
                    if g["out_b"]:
                        for d, m in g["days_b"]:
                            self.lost[i, d] = min(1.0, self.lost[i, d] + m)
                self.cnt[i] -= q
                self.sold[i] += q
                if self.est(i) < 0:                     # sold more than the count allowed: the count was low
                    self.cnt[i] = self.drift * self.sold[i]
                self.after[i] = (self.est(i), self.cnt[i], self.sold[i])
                self.last_sale[i], self.since[i] = t, []
                self.units[i, di] += q
                self.lines[i, di] += 1

    def now(self, i, t):
        """The engine's view of an item right now, without committing anything."""
        g = self._gap(i, t)
        v = {"est": self.est(i), "sold_out": False, "in_back": False, "extra": {}, "last_sale": self.last_sale[i], "gap": g}
        if g:
            if g["out_a"]:
                v["est"] -= max(0.0, g["est0"])
                v["sold_out"] = not self.since[i]
                v["extra"].update(g["days_a"])
            if g["out_b"]:
                v["in_back"] = True
                for d, m in g["days_b"]:
                    v["extra"][d] = v["extra"].get(d, 0) + m
        return v

    def level(self, i, asof, n=28, wd=None, extra=None, need=5):
        """Average units a day, counting only the time the shelf had stock."""
        idx = np.arange(max(0, asof - n + 1), asof + 1)
        if wd is not None:
            idx = idx[self.wd[idx] == wd]
        e = (1 - np.minimum(1, self.lost[i, idx])) * self.open[idx]
        if extra:
            for d, m in extra.items():
                e[idx == d] = np.maximum(0, e[idx == d] - m)
        ok = e >= 0.3
        if e[ok].sum() < need:
            return float("nan")
        return float(self.units[i, idx][ok].sum() / e[ok].sum())


def features(world, i, target, days_ahead, lvl, lvl7, wd_lvl, anom):
    doy = target.date.timetuple().tm_yday
    return ([i, target.wd, target.date.month, math.sin(2 * math.pi * doy / 365), math.cos(2 * math.pi * doy / 365),
             days_ahead, math.log(max(lvl, 0.1)), lvl7 / lvl, wd_lvl / lvl, anom,
             int(target.game > 1.2), int(1.05 < target.game < 1.2), int((ITEMS[i].sku, target.date) in world.featured)]
            + [target.days_to.get(e, 15) for e in EVENT_NAMES])


def levels(tracker, i, asof, wd, extra=None):
    lvl = tracker.level(i, asof, extra=extra)
    if not lvl > 0:
        return None
    lvl7 = tracker.level(i, asof, 7, extra=extra, need=3)
    wd_lvl = tracker.level(i, asof, 56, wd=wd, extra=extra, need=2)
    return lvl, (lvl7 if lvl7 > 0 else lvl), (wd_lvl if wd_lvl > 0 else lvl)


def train(world, tracker, end_idx):
    """Fit the forecaster on history. Days the shelf was empty count for less, not as 'no demand'."""
    X, y, wt, who = [], [], [], []
    for i in range(len(ITEMS)):
        for d in range(42, end_idx):
            day = world.days[d]
            e = (1 - min(1.0, tracker.lost[i, d])) * tracker.open[d]
            if e < 0.3:
                continue
            for h in (1, 2, 4, 6):
                lv = levels(tracker, i, d - h, day.wd)
                if lv is None:
                    continue
                X.append(features(world, i, day, h, *lv, day.anom))
                y.append(tracker.units[i, d] / (e * lv[0]))
                wt.append(e * lv[0])
                who.append(i)
    X, y, wt, who = np.array(X), np.array(y), np.array(wt), np.array(who)
    model = HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=300, max_leaf_nodes=10,
                                          min_samples_leaf=60, l2_regularization=1.0, categorical_features=[0, 1],
                                          early_stopping=False, random_state=0)
    model.fit(X, y, sample_weight=wt)
    mu, units = model.predict(X) * wt, y * wt
    spread = [max(1.0, float(np.mean(((units - mu) ** 2 / np.maximum(mu, 0.5))[who == i]))) for i in range(len(ITEMS))]
    return model, spread, len(X)


class EnginePolicy:
    def __init__(self, world, tracker, model, spread, risk=0.10, forecast="model", rule="risk", extra_days=1.0, explain=()):
        self.w, self.t, self.model, self.spread = world, tracker, model, spread
        self.risk, self.forecast, self.rule, self.extra = risk, forecast, rule, extra_days
        self.forecasts, self.plain, self.explain, self.notes = {}, {}, set(explain), {}

    def end_of_day(self, run, day):
        self.t.process_day(run, day)

    def _predict(self, targets, asof, views, tweak=None):
        """Expected units for every item on every target day, in one call to the model."""
        n = len(ITEMS)
        rows, lvls = [], []
        for i in range(n):
            for t in targets:
                lv = levels(self.t, i, asof, t.wd, views[i]["extra"]) or (ITEMS[i].base * ITEMS[i].pu,) * 3
                f = features(self.w, i, t, t.idx - asof, *lv, self.w.forecast_anom(asof, t.idx))
                if tweak == "holiday":
                    f[13:] = [15] * len(EVENT_NAMES)
                elif tweak == "weather":
                    f[9] = 0.0
                rows.append(f)
                lvls.append(lv)
        lv = np.array(lvls)
        mu = lv[:, 2] if self.forecast == "avg" else self.model.predict(np.array(rows)) * lv[:, 0]
        return mu.reshape(n, len(targets)), lv[:, 0].reshape(n, len(targets))

    def order(self, run, day, arrive, next_arrive):
        targets = window_days(self.w, day, next_arrive)
        now, asof = day.close_dt, day.idx
        views = [self.t.now(i, now) for i in range(len(ITEMS))]
        rng = np.random.default_rng(self.w.seed * 100003 + asof)
        mus, lvl = self._predict(targets, asof, views)
        if asof in self.explain:
            no_holiday, _ = self._predict(targets, asof, views, "holiday")
            no_weather, _ = self._predict(targets, asof, views, "weather")
        out = []
        for i, it in enumerate(ITEMS):
            mu = mus[i]
            for t, m in zip(targets, mu):
                self.forecasts[(i, t.idx)] = float(m)
                back = [run.units[i][asof - b] for b in range(28) if asof - b >= 0
                        and self.w.days[asof - b].wd == t.wd and not self.w.days[asof - b].closed]
                self.plain[(i, t.idx)] = sum(back) / len(back) if back else 0.0
            est = max(0.0, views[i]["est"])
            coming = {}
            for o in run.open_orders(i, now):
                when = max(o["arrive"], day.date + timedelta(days=1))
                coming[when] = coming.get(when, 0) + o["cases"] * it.pu
            if self.rule == "simple":
                need = mu.sum() + self.extra * mu.mean() - est - sum(coming.values())
                q = math.ceil(need / it.pu) if need > 0 else 0
                risks = None
            else:
                phi = self.spread[i]
                draws = rng.gamma(np.maximum(mu, 1e-6) / phi, phi, size=(400, len(targets)))
                risks = []
                for q in range(MAX_CASES + 1):
                    inv, ran_out = np.full(400, est), np.zeros(400, bool)
                    for k, t in enumerate(targets):
                        inv = inv + coming.get(t.date, 0) + (q * it.pu if t.date == arrive else 0)
                        if t.date >= arrive:
                            ran_out |= draws[:, k] > inv
                        inv = np.maximum(0, inv - draws[:, k])
                    risks.append(float(ran_out.mean()))
                    if risks[-1] <= self.risk and asof not in self.explain:
                        break
                q = next((k for k, r in enumerate(risks) if r <= self.risk), len(risks) - 1)
            out.append(q)
            if asof in self.explain:
                self.notes[(asof, i)] = {
                    "q": q, "est": est, "risks": risks, "mu": [float(m) for m in mu], "level": float(lvl[i][0]),
                    "targets": [t.idx for t in targets], "arrive": arrive, "next_arrive": next_arrive,
                    "coming": dict(coming), "sold_out": views[i]["sold_out"], "in_back": views[i]["in_back"],
                    "last_sale": views[i]["last_sale"], "since": list(self.t.since[i]),
                    "lines_today": float(self.t.rate[i, asof]),
                    "holiday_x": float(mu.sum() / max(no_holiday[i].sum(), 1e-6)),
                    "weather_x": float(mu.sum() / max(no_weather[i].sum(), 1e-6)),
                    "holiday": min(((t.days_to.get(e, 15), e) for t in targets for e in EVENT_NAMES))[1],
                }
        return out


def detection_score(world, run, tracker, d0, d1):
    """How much of the real empty-shelf time the tracker caught, and how much of what it flagged was real."""
    true = np.zeros_like(tracker.lost)
    for i in range(len(ITEMS)):
        spans = list(run.empties[i])
        if run.empty_since[i] is not None:
            spans.append((run.empty_since[i], world.days[d1 - 1].close_dt))
        for a, b in spans:
            for d, m in tracker._spread(i, a, b)[1]:
                true[i, d] = min(1.0, true[i, d] + m)
    t, f = true[:, d0:d1], tracker.lost[:, d0:d1]
    both = np.minimum(t, f).sum()
    return {"caught": float(100 * both / t.sum()), "right": float(100 * both / f.sum()),
            "true_days": float(t.sum()), "flagged_days": float(f.sum())}
