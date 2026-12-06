"""A made-up store that sells nine beers. Every number in here is invented.

The world decides what customers want and what happens to stock. An ordering
policy decides what to order. The same customers show up whichever policy is
ordering, so policies can be compared fairly.

A policy may read the observable parts of a Run (sales, units, lines, receipts,
orders) and anything public on the World (calendar, items, schedule, forecast).
Only the simulated human writer looks at the real shelf.
"""
import math
import random
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

START = date(2024, 1, 1)
END = date(2026, 12, 31)
TEST_START = date(2026, 1, 1)

OPEN_HOURS = {0: (9, 21), 1: (9, 21), 2: (9, 21), 3: (9, 21), 4: (9, 21), 5: (9, 21), 6: (11, 18)}
DOW_RAW = [0.78, 0.80, 0.88, 1.02, 1.50, 1.60, 0.72]
DOW = [x * 7 / sum(DOW_RAW) for x in DOW_RAW]
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# (weekday the order is written, weekday it arrives)
SCHEDULE = [(4, 1), (6, 2), (0, 3), (1, 4)]   # Fri>Tue, Sun>Wed, Mon>Thu, Tue>Fri
MAX_CASES = 6

# How messy the store is.
P_MISSCAN = 0.02        # sale rung up as a sibling item
P_SHRINK_DAY = 0.05     # theft or breakage on an item on a given day (about 1% of volume)
P_BULK_DAY = 0.001      # one customer buys a pile
P_MARK_LATE = 0.10      # delivery marked hours late or next day
P_STUCK_IN_BACK = 0.07  # delivery not worked to the shelf at open
P_SHORT_ZERO = 0.04     # distributor sends nothing
P_SHORT_HALF = 0.03     # distributor sends half


@dataclass(frozen=True)
class Item:
    sku: str        # made-up item number
    name: str       # real, public product name
    cat: str
    family: str
    price: float    # public shelf price per can or bottle
    pu: int         # units in a case
    pack: int       # units a customer usually buys at once
    base: float     # made-up average cases sold a day
    growth: float
    amp: float
    peak: int


ITEMS = [
    Item("10001", "SIMPLER TIMES LAGER 12PK", "BEER > LAGER", "Lager", 0.749, 48, 12, 0.85, -0.02, 0.25, 201),
    Item("10002", "BOATSWAIN AMERICAN I.P.A.", "BEER > IPA", "IPA", 1.082, 48, 6, 0.35, 0.00, 0.15, 201),
    Item("10003", "BOATSWAIN DOUBLE I.P.A.", "BEER > IPA", "IPA", 1.082, 48, 6, 0.25, 0.02, 0.15, 201),
    Item("10004", "BOATSWAIN HAZY I.P.A.", "BEER > IPA", "IPA", 1.082, 48, 6, 0.50, 0.06, 0.18, 201),
    Item("10005", "STOCKYARD OATMEAL STOUT CAN", "BEER > STOUT", "Stout", 1.332, 24, 6, 0.40, 0.00, 0.35, 15),
    Item("10006", "JOSEPHSBRAU BAVARIAN HEFEWEIZEN CAN", "BEER > HEFEWEIZEN / WHEAT", "Wheat", 1.332, 24, 6, 0.40, 0.00, 0.40, 195),
    Item("10007", "HENRY HOTSPUR'S HARD PRESSED CIDER CAN", "BEER > CIDER", "Cider", 1.582, 24, 6, 0.45, 0.03, 0.30, 285),
    Item("10008", "LA GOUDALE BLONDE ALE", "BEER > IMPORT", "Import", 2.248, 24, 1, 0.18, 0.00, 0.10, 350),
    Item("10009", "PETER'S BRAND BEER 16.9 OZ CANS", "BEER > IMPORT", "Import", 1.665, 24, 4, 0.55, 0.02, 0.20, 201),
]

EVENT_NAMES = ["New Year's Eve", "Super Bowl", "St. Patrick's Day", "Cinco de Mayo", "Memorial Day",
               "Independence Day", "Labor Day", "Halloween", "Thanksgiving", "Christmas"]
CLOSED_HOLIDAYS = {"Thanksgiving", "Christmas"}


def nth_weekday(year, month, weekday, n):
    d = date(year, month, 1)
    d += timedelta(days=(weekday - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def last_weekday(year, month, weekday):
    d = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def events_for(year):
    """(name, date, days of build-up, lift for all beer, lift by family)"""
    return [
        ("New Year's Eve", date(year, 12, 31), 3, 1.5, {}),
        ("Super Bowl", nth_weekday(year, 2, 6, 2), 2, 1.7, {}),
        ("St. Patrick's Day", date(year, 3, 17), 3, 1.1, {"Stout": 1.6}),
        ("Cinco de Mayo", date(year, 5, 5), 3, 1.15, {"Lager": 1.5}),
        ("Memorial Day", last_weekday(year, 5, 0), 3, 1.6, {}),
        ("Independence Day", date(year, 7, 4), 4, 1.9, {}),
        ("Labor Day", nth_weekday(year, 9, 0, 1), 3, 1.5, {}),
        ("Halloween", date(year, 10, 31), 2, 1.25, {"Cider": 1.5}),
        ("Thanksgiving", nth_weekday(year, 11, 3, 4), 4, 1.5, {"Cider": 1.8}),
        ("Christmas", date(year, 12, 25), 7, 1.35, {"Stout": 1.7, "Import": 1.6}),
    ]


@dataclass
class Day:
    idx: int
    date: date
    wd: int
    closed: bool = False
    holiday: str = ""
    local_event: str = ""
    game: float = 1.0
    temp: float = 0.0
    anom: float = 0.0
    lifts: list = field(default_factory=list)
    days_to: dict = field(default_factory=dict)   # public: days until each event, capped at 15

    @property
    def open_dt(self):
        return datetime.combine(self.date, time(OPEN_HOURS[self.wd][0]))

    @property
    def close_dt(self):
        return datetime.combine(self.date, time(OPEN_HOURS[self.wd][1]))


def poisson(rng, lam):
    if lam <= 0:
        return 0
    if lam > 30:
        return max(0, int(round(rng.gauss(lam, math.sqrt(lam)))))
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def hour_weights(wd):
    lo, hi = OPEN_HOURS[wd]
    peak, spread = {4: (17.5, 3.0), 5: (15.0, 3.2), 6: (14.5, 2.5)}.get(wd, (17.5, 2.2))
    hours = list(range(lo, hi))
    return hours, [0.5 + 1.6 * math.exp(-((h + 0.5 - peak) ** 2) / (2 * spread ** 2)) for h in hours]


class Run:
    """One pass through time: what the store saw, and what really happened."""

    def __init__(self, world):
        n, D = len(ITEMS), len(world.days)
        # observable
        self.sales = [[] for _ in range(n)]       # (timestamp, units) rung up under this item
        self.units = [[0] * D for _ in range(n)]
        self.lines = [[0] * D for _ in range(n)]
        self.receipts = [[] for _ in range(n)]    # (marked_at, units, order number)
        self.orders = []
        # hidden
        self.shelf = [int(round(it.base * it.pu * 5)) for it in ITEMS]
        self.lots = [[] for _ in range(n)]        # [ready_at, units] waiting in the back
        self.pipeline = [[] for _ in range(n)]
        self.arrivals = {}
        self.empty_since = [None] * n
        self.outage_until = [None] * n
        self.t_demand = [[0] * D for _ in range(n)]
        self.t_sold = [[0] * D for _ in range(n)]
        self.t_lost = [[0] * D for _ in range(n)]
        self.t_onhand = [[0] * D for _ in range(n)]
        self.t_empty_close = [[0] * D for _ in range(n)]
        self.empties = [[] for _ in range(n)]     # (from, to) when the shelf was really empty

    def clone(self):
        r = Run.__new__(Run)
        r.orders = [dict(o) for o in self.orders]
        r.pipeline = [[r.orders[o["n"]] for o in p] for p in self.pipeline]
        r.arrivals = {d: [r.orders[o["n"]] for o in lst] for d, lst in self.arrivals.items()}
        for name in ("sales", "units", "lines", "receipts", "t_demand", "t_sold", "t_lost", "t_onhand",
                     "t_empty_close", "empties"):
            setattr(r, name, [list(x) for x in getattr(self, name)])
        r.lots = [[list(lot) for lot in lots] for lots in self.lots]
        r.shelf, r.empty_since, r.outage_until = list(self.shelf), list(self.empty_since), list(self.outage_until)
        return r

    def on_hand(self, i):
        return self.shelf[i] + sum(u for _, u in self.lots[i])

    def open_orders(self, i, now):
        """Orders the store has placed that haven't been marked as arrived yet."""
        out = []
        for o in reversed(self.orders[-80:]):
            if o["i"] == i and (o["marked"] is None or o["marked"] > now):
                out.append(o)
        return out


class World:
    def __init__(self, seed):
        self.seed = seed
        rng = random.Random(seed)
        self.items = ITEMS
        self._build_calendar(rng)
        self.sim_days = (END - START).days + 1
        self.test_idx = (TEST_START - START).days
        self.featured, self.feature_rows = set(), []
        for it in ITEMS:
            d = START
            while d <= END:
                if rng.random() < 0.05:
                    self.feature_rows.append((it.sku, d, d + timedelta(days=13)))
                    self.featured.update((it.sku, d + timedelta(days=k)) for k in range(14))
                d += timedelta(days=14)
        self.siblings = [[j for j, o in enumerate(ITEMS) if j != i and o.family == it.family and o.pack == it.pack]
                         for i, it in enumerate(ITEMS)]
        self.qdist = []
        for it in ITEMS:
            if it.pack == 1:
                vals, wts = [1, 2, 3, 4], [60, 28, 8, 4]
            else:
                singles = list(range(1, min(3, it.pack - 1) + 1))
                vals, wts = [it.pack, 2 * it.pack] + singles, [78, 10] + [12 / len(singles)] * len(singles)
            self.qdist.append((vals, wts, sum(v * w for v, w in zip(vals, wts)) / sum(wts)))
        # What customers want, fixed up front so every policy faces the same customers.
        self.lam = [[0.0] * self.sim_days for _ in ITEMS]
        self.events = [[()] * self.sim_days for _ in ITEMS]
        for day in self.days[:self.sim_days]:
            hours, weights = hour_weights(day.wd)
            for i, it in enumerate(ITEMS):
                lam = self.demand_mean(it, day)
                self.lam[i][day.idx] = lam
                if lam <= 0:
                    continue
                vals, wts, mean_q = self.qdist[i]
                buys = []
                for _ in range(poisson(rng, lam * rng.gammavariate(8, 1 / 8) / mean_q)):
                    ts = datetime.combine(day.date, time(rng.choices(hours, weights)[0])) + timedelta(seconds=rng.randrange(3600))
                    buys.append((ts, rng.choices(vals, wts)[0]))
                if rng.random() < P_BULK_DAY:
                    ts = datetime.combine(day.date, time(rng.choice(hours))) + timedelta(seconds=rng.randrange(3600))
                    buys.append((ts, it.pack * rng.randint(4, 10)))
                self.events[i][day.idx] = tuple(sorted(buys))

    # ---------- public information ----------
    def _build_calendar(self, rng):
        cal, d, i, anom = {}, START, 0, 0.0
        while d <= END + timedelta(days=30):
            doy = d.timetuple().tm_yday
            normal = 53.5 + 29.5 * math.cos(2 * math.pi * (doy - 201) / 365)
            anom = 0.7 * anom + rng.gauss(0, 6.5)
            cal[d] = Day(i, d, d.weekday(), temp=round(normal + anom, 1), anom=anom)
            d += timedelta(days=1)
            i += 1
        events = [e for y in range(START.year - 1, END.year + 2) for e in events_for(y)]
        for name, ed, _, _, _ in events:
            if ed in cal:
                cal[ed].holiday = name
                cal[ed].closed = name in CLOSED_HOLIDAYS
        for name, ed, window, beer, fam in events:
            peak = ed - timedelta(days=1) if name in CLOSED_HOLIDAYS else ed
            for back in range(16):
                dd = peak - timedelta(days=back)
                if dd in cal:
                    cal[dd].days_to[name] = min(cal[dd].days_to.get(name, 15), back)
                    if back <= window:
                        cal[dd].lifts.append((1 - back / (window + 1), beer, fam))
        for year in range(START.year, END.year + 1):
            sundays = [date(year, 9, 1) + timedelta(days=n) for n in range(120)]
            sundays = [s for s in sundays if s.weekday() == 6 and s in cal and not cal[s].closed]
            for g in rng.sample(sundays, 8):
                cal[g].local_event = "Home football game"
                cal[g].game = 1.30
                eve = g - timedelta(days=1)
                cal[eve].game = max(cal[eve].game, 1.12)
        self.cal = cal
        self.days = [cal[d] for d in sorted(cal)]

    def forecast_anom(self, asof_idx, target_idx):
        """Weather forecast: the real temperature swing plus error that grows with distance."""
        h = max(0, target_idx - asof_idx)
        noise = random.Random(f"{self.seed}|wx|{asof_idx}|{target_idx}").gauss(0, 2 + 1.5 * h) if h else 0.0
        return self.days[target_idx].anom + noise

    def shift_open(self, d):
        while d in self.cal and self.cal[d].closed:
            d += timedelta(days=1)
        return d

    # ---------- hidden truth ----------
    def lift(self, day, it):
        m = 1.0
        for frac, beer, fam in day.lifts:
            m = max(m, 1 + (fam.get(it.family, beer) - 1) * frac)
        return m

    def demand_mean(self, it, day):
        if day.closed:
            return 0.0
        d = day.date
        lam = it.base * it.pu * (1 + it.growth) ** ((d - START).days / 365) * DOW[day.wd]
        lam *= 1 + it.amp * math.cos(2 * math.pi * (d.timetuple().tm_yday - it.peak) / 365)
        lam *= self.lift(day, it) * math.exp(0.007 * day.anom) * day.game
        if d.month == 1:
            lam *= 0.85
        if (it.sku, d) in self.featured:
            lam *= 1.6
        return lam

    def u(self, kind, d, i, k=0):
        return random.Random(f"{self.seed}|{kind}|{d}|{i}|{k}").random()

    def rng(self, kind, d, i):
        return random.Random(f"{self.seed}|{kind}|{d}|{i}")

    # ---------- the simulation ----------
    def simulate(self, run, policy, d0, d1):
        for di in range(d0, d1):
            day = self.days[di]
            d = day.date
            if day.wd == 0:
                for i in range(len(ITEMS)):
                    if (not run.outage_until[i] or run.outage_until[i] < d) and self.u("outage", di, i) < 0.004:
                        run.outage_until[i] = d + timedelta(days=7 + int(self.u("outlen", di, i) * 15))
            self._arrive(run, day)
            self._trade(run, day)
            policy.end_of_day(run, day)
            if day.closed:
                continue
            tomorrow = self.cal[d + timedelta(days=1)]
            for write_wd, arrive_wd in SCHEDULE:
                if day.wd == write_wd:
                    nominal = d
                elif tomorrow.closed and tomorrow.wd == write_wd:
                    nominal = tomorrow.date
                else:
                    continue
                arrive = self.shift_open(nominal + timedelta(days=(arrive_wd - write_wd) % 7 or 7))
                gap, nxt = min(((w - write_wd) % 7 or 7, (w, a)) for w, a in SCHEDULE)
                next_arrive = self.shift_open(nominal + timedelta(days=gap + ((nxt[1] - nxt[0]) % 7 or 7)))
                next_arrive = max(next_arrive, arrive + timedelta(days=1))
                cases = policy.order(run, day, arrive, next_arrive)
                for i, c in enumerate(cases):
                    self._place(run, i, int(c), day, arrive)

    def _place(self, run, i, cases, day, arrive):
        cases = min(cases, MAX_CASES)
        if cases <= 0:
            return
        r = self.u("fill", day.idx, i)
        if run.outage_until[i] and day.date <= run.outage_until[i]:
            fill = 0
        elif r < P_SHORT_ZERO:
            fill = 0
        elif r < P_SHORT_ZERO + P_SHORT_HALF:
            fill = cases // 2
        else:
            fill = cases
        o = {"n": len(run.orders), "i": i, "written": day.date, "arrive": arrive, "cases": cases, "fill": fill,
             "received": None, "marked": None}
        run.orders.append(o)
        run.pipeline[i].append(o)
        run.arrivals.setdefault(arrive, []).append(o)

    def _arrive(self, run, day):
        d = day.date
        for o in run.arrivals.pop(d, []):
            i = o["i"]
            it = ITEMS[i]
            run.pipeline[i].remove(o)
            r = self.u("mark", day.idx, i, o["n"])
            if r < 1 - P_MARK_LATE:
                o["marked"] = datetime.combine(d, time(7)) + timedelta(minutes=int(self.u("markmin", day.idx, i, o["n"]) * 105))
            elif r < 1 - P_MARK_LATE / 5:
                o["marked"] = datetime.combine(d, time(12)) + timedelta(minutes=int(self.u("markmin", day.idx, i, o["n"]) * 240))
            else:
                o["marked"] = datetime.combine(self.shift_open(d + timedelta(days=1)), time(8))
            o["received"] = o["fill"]
            units = o["fill"] * it.pu
            run.receipts[i].append((o["marked"], units, o["n"]))
            if units:
                r = self.u("stuck", day.idx, i, o["n"])
                if r < 1 - P_STUCK_IN_BACK:
                    ready = day.open_dt
                elif r < 1 - P_STUCK_IN_BACK / 7:
                    ready = min(day.open_dt + timedelta(hours=2 + 6 * self.u("stuckhrs", day.idx, i, o["n"])),
                                day.close_dt - timedelta(hours=1))
                else:
                    ready = self.cal[self.shift_open(d + timedelta(days=1))].open_dt
                run.lots[i].append([ready, units])

    def _release(self, run, i, upto):
        for lot in [lot for lot in run.lots[i] if lot[0] <= upto]:
            run.lots[i].remove(lot)
            if run.shelf[i] == 0 and run.empty_since[i] is not None:
                run.empties[i].append((run.empty_since[i], lot[0]))
                run.empty_since[i] = None
            run.shelf[i] += lot[1]

    def _trade(self, run, day):
        di = day.idx
        day_sales = [[] for _ in ITEMS]
        for i, it in enumerate(ITEMS):
            want = sold = 0
            for k, (ts, qty) in enumerate(self.events[i][di]):
                self._release(run, i, ts)
                want += qty
                take = min(qty, run.shelf[i])
                if take:
                    run.shelf[i] -= take
                    sold += take
                    j = i
                    if self.siblings[i] and self.u("misscan", di, i, k) < P_MISSCAN:
                        sib = self.siblings[i]
                        j = sib[int(self.u("sib", di, i, k) * len(sib))]
                    day_sales[j].append((ts, take))
                    if run.shelf[i] == 0:
                        run.empty_since[i] = ts
            if not day.closed:
                self._release(run, i, day.close_dt)
                if run.shelf[i] and self.u("shrink", di, i) < P_SHRINK_DAY:
                    run.shelf[i] -= min(run.shelf[i], 1 + int(self.u("shrinkqty", di, i) * it.pack))
                    if run.shelf[i] == 0:
                        run.empty_since[i] = day.close_dt
            run.t_demand[i][di], run.t_sold[i][di], run.t_lost[i][di] = want, sold, want - sold
            run.t_onhand[i][di] = run.on_hand(i)
            run.t_empty_close[i][di] = int(run.shelf[i] == 0 and not day.closed)
        for j, rows in enumerate(day_sales):
            rows.sort()
            run.sales[j].extend(rows)
            run.units[j][di] += sum(q for _, q in rows)
            run.lines[j][di] += len(rows)


# ---------- ordering policies that don't use the engine ----------
def window_days(world, day, next_arrive):
    """The open days this order has to help cover: tomorrow up to the day before the next truck."""
    out, d = [], day.date + timedelta(days=1)
    while d < next_arrive and d in world.cal:
        if not world.cal[d].closed:
            out.append(world.cal[d])
        d += timedelta(days=1)
    return out


class WriterPolicy:
    """A simulated crew member: glances at the shelf, remembers recent weeks, underrates holidays."""

    def __init__(self, world, safety=1.25):
        self.w, self.safety = world, safety

    def end_of_day(self, run, day):
        pass

    def rate(self, run, i, target, today_idx):
        seen = []
        for back in range(28):
            j = today_idx - back
            if j < 0:
                break
            dd = self.w.days[j]
            if dd.wd == target.wd and not dd.closed:
                seen.append(run.units[i][j] * (1.25 if run.t_empty_close[i][j] else 1))
        it = ITEMS[i]
        rate = sum(seen) / len(seen) if len(seen) >= 2 else it.base * it.pu * DOW[target.wd]
        rate *= 1 + 0.6 * (self.w.lift(target, it) - 1)
        if (it.sku, target.date) in self.w.featured:
            rate *= 1.3
        return rate

    def order(self, run, day, arrive, next_arrive):
        out = []
        for i, it in enumerate(ITEMS):
            r = self.w.rng("writer", day.idx, i)
            expect = sum(self.rate(run, i, t, day.idx) for t in window_days(self.w, day, next_arrive))
            glance = round(run.on_hand(i) * r.lognormvariate(0, 0.20))
            coming = sum(o["cases"] * it.pu for o in run.pipeline[i] if r.random() > 0.04)
            recent_empty = sum(run.t_empty_close[i][max(0, day.idx - 13):day.idx + 1])
            cushion = self.safety * min(1.8, 1 + 0.10 * recent_empty)
            need = expect * cushion * r.lognormvariate(0, 0.10) - glance - coming
            out.append(0 if (r.random() < 0.015 or need <= 0) else math.ceil(need / it.pu))
        return out


class AverageRulePolicy:
    """A plain rule: average recent sales by weekday, count stock as deliveries minus sales."""

    def __init__(self, world, extra_days=1.0):
        self.w, self.extra, self.count = world, extra_days, None
        self.forecasts = {}

    def end_of_day(self, run, day):
        if self.count is None:      # starts from a perfect stock count
            self.count = [run.on_hand(i) for i in range(len(ITEMS))]
            self.seen = set(o["n"] for o in run.orders if o["marked"] is not None and o["marked"] <= day.close_dt)
            return
        for i in range(len(ITEMS)):
            for marked, units, n in run.receipts[i][-12:]:
                if n not in self.seen and marked <= day.close_dt:
                    self.seen.add(n)
                    self.count[i] += units
            self.count[i] = max(0, self.count[i] - run.units[i][day.idx])

    def rate(self, run, i, target, today_idx):
        seen = [run.units[i][today_idx - back] for back in range(28)
                if today_idx - back >= 0 and self.w.days[today_idx - back].wd == target.wd
                and not self.w.days[today_idx - back].closed]
        return sum(seen) / len(seen) if seen else 0.0

    def order(self, run, day, arrive, next_arrive):
        out, targets = [], window_days(self.w, day, next_arrive)
        for i, it in enumerate(ITEMS):
            f = [self.rate(run, i, t, day.idx) for t in targets]
            for t, v in zip(targets, f):
                self.forecasts[(i, t.idx)] = v
            coming = sum(o["cases"] * it.pu for o in run.open_orders(i, day.close_dt))
            need = sum(f) + self.extra * (sum(f) / max(1, len(f))) - self.count[i] - coming
            out.append(math.ceil(need / it.pu) if need > 0 else 0)
        return out


def score(world, run, d0=None, d1=None):
    d0 = world.test_idx if d0 is None else d0
    d1 = world.sim_days if d1 is None else d1
    demand = sum(sum(x[d0:d1]) for x in run.t_demand)
    lost = sum(sum(x[d0:d1]) for x in run.t_lost)
    onhand = sum(sum(x[d0:d1]) for x in run.t_onhand) / (d1 - d0)
    cases = sum(o["cases"] for o in run.orders if world.days[d0].date <= o["written"] <= world.days[d1 - 1].date)
    return {"lost_pct": 100 * lost / demand, "days_of_stock": onhand / (demand / (d1 - d0)), "cases": cases,
            "demand": demand, "lost": lost}
