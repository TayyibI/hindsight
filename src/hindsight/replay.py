"""Replay a validated rule over a year of 06:00 runs, and grade what it said.

Vocabulary used throughout:

* a **line** is one stay date listed in one morning's output;
* an **episode** is the same stay date listed again within a week of its previous
  line (``EPISODE_GAP``). A date that flickers in and out of the list on comp-set
  noise is one call, not five; the decision is taken at the first line, so
  outcomes are graded per episode.

Grades:

* rate moves (simulated hotel): the exact expected revenue change from making the
  move at the episode's first morning and holding it to arrival, against not making
  it ("truth"), from paired counterfactual draws. Graded right (>= EUR 150), wrong
  (<= -EUR 50), sold out (no rooms left when flagged), or marginal;
* alerts (both hotels): whether the date then finished as the alert implied, read
  from the final data after the fact, which is legitimate for grading.

Truth is never available on real data, so Hindsight also reports what it *would*
say there, from history alone. Two estimators are compared against the truth:

* ``proxy_naive_eur``: rooms booked after the flag x the smaller of the move and
  the gap to the competitors' last rate x 0.5 (revenue arithmetic, no displacement);
* ``proxy_eur``: the same, but only on dates that went on to sell out (>= 95%);
  elsewhere a higher rate mostly trades rooms for rate, so it is valued at zero.
  This is Hindsight's reported estimate.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .fence import Cube, _active
from .rules import Condition, Operand, Rule
from .sim import LMAX, counterfactual_uplift
from .timeutil import date_to_day, run_ts

RIGHT, WRONG = 150.0, -50.0
KAPPA = 0.5
ALERT_COST = 25.0
EPISODE_GAP = 7  # EUR of attention per episode, used only to rank guards


@dataclass
class Hotel:
    name: str
    cube: Cube
    window: tuple[int, int]  # first and last run day
    final_occ_pct: np.ndarray  # per stay, rooms actually occupied / rooms
    sim: dict | None = None  # world + hist for counterfactuals (simulated hotel only)
    stayed_before: np.ndarray | None = None  # [stay, lead] finally-stayed bookings already on the books
    stayed_total: np.ndarray | None = None
    truth_cache: dict = field(default_factory=dict)

    def j(self, stay_day):
        return int(stay_day - self.cube.stays[0])


def make_synthetic_hotel(S: dict, mode: str = "fenced") -> Hotel:
    w, t = S["world"], S["tables"]
    res = t["reservations"]
    stayed = res[res.status.isin(["checked_out", "no_show"])]
    occ = res[res.status == "checked_out"].groupby("stay_day").size().reindex(w.stays, fill_value=0).to_numpy()
    n = len(w.stays)
    R = run_ts((w.stays[:, None] - np.arange(LMAX + 1)[None, :]).ravel()).reshape(n, LMAX + 1)
    before = np.zeros((n, LMAX + 1)); total = np.zeros(n)
    for d, g in stayed.groupby("stay_day"):
        k = int(d - w.stays[0])
        ts = np.sort(g.booked_ts.to_numpy(np.int64))
        before[k] = np.searchsorted(ts, R[k], "left"); total[k] = len(ts)
    return Hotel("Simulated 110-room city hotel", S["cubes"][mode], (date_to_day("2026-01-01"), date_to_day("2026-12-31")),
                 occ / 110 * 100, sim={"world": w, "hist": S["hist"]}, stayed_before=before, stayed_total=total)


def make_real_hotel(Rd: dict, mode: str = "fenced") -> Hotel:
    bk = Rd["bookings"]; stays = Rd["stays"]
    ok = bk[(bk.status == "Check-Out") & (bk.nights > 0)]
    nights = np.concatenate([np.arange(a, a + n) for a, n in zip(ok.arrival_day, ok.nights)])
    occ = pd.Series(nights).value_counts().reindex(stays, fill_value=0).to_numpy()
    return Hotel("Real city hotel, Lisbon (Antonio et al. 2019)", Rd["cubes"][mode],
                 (date_to_day("2016-08-01"), date_to_day("2017-07-31")), occ / Rd["cubes"][mode].cap * 100)


# ---- evaluation ---------------------------------------------------------------

def _operand(o: Operand, m: dict) -> np.ndarray | float:
    return o.const if o.metric is None else o.scale * m[o.metric] + o.const


def _compare(a, op, b):
    with np.errstate(invalid="ignore"):
        return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b, "==": a == b, "!=": a != b}[op]


def mask(rule: Rule, cube: Cube, window: tuple[int, int]) -> np.ndarray:
    m = cube.m
    L = np.arange(LMAX + 1)
    run = cube.stays[:, None] - L[None, :]
    ok = (run >= window[0]) & (run <= window[1]) & (L[None, :] >= rule.min_lead) & (L[None, :] <= rule.max_lead)
    if rule.stay_dows:
        ok &= np.isin(m["stay_dow"], rule.stay_dows)
    for c in rule.conditions:
        a, b = m[c.metric], _operand(c.right, m)
        ok &= np.nan_to_num(_compare(a, c.op, b), nan=False).astype(bool) & ~np.isnan(a) & ~np.isnan(np.asarray(b) + 0 * a)
    return ok


def delta_of(rule: Rule, cube: Cube, j, L) -> np.ndarray:
    a = rule.action
    if a.kind not in ("raise_rate", "lower_rate"):
        return np.zeros(len(j))
    own = cube.m["own_rate"][j, L]
    if a.amount_type == "abs":
        d = np.full(len(j), a.amount)
    elif a.amount_type == "pct":
        d = own * a.amount / 100
    else:
        tgt = _operand(a.target, cube.m)
        tgt = tgt[j, L] if isinstance(tgt, np.ndarray) else np.full(len(j), tgt)
        d = np.maximum(own - tgt, 0) if a.kind == "lower_rate" else np.maximum(tgt - own, 0)
    d = np.round(d)
    return d if a.kind == "raise_rate" else -d


def lines(rule: Rule, hotel: Hotel, window=None) -> pd.DataFrame:
    cube = hotel.cube
    ok = mask(rule, cube, window or hotel.window)
    j, L = np.nonzero(ok)
    df = pd.DataFrame({"j": j, "lead": L, "stay_day": cube.stays[j], "run_day": cube.stays[j] - L})
    if not len(df):
        return df.assign(episode=[], first=[], delta=[])
    df = df.sort_values(["stay_day", "run_day"]).reset_index(drop=True)
    new = (df.stay_day != df.stay_day.shift()) | (df.run_day - df.run_day.shift() > EPISODE_GAP)
    df["episode"] = new.cumsum() - 1
    df["first"] = new.to_numpy()
    df["delta"] = delta_of(rule, cube, df.j.to_numpy(), df.lead.to_numpy())
    for mname in sorted(rule.metrics_used() | {"open_rooms", "otb_rooms"}):
        if mname in cube.m:
            df[mname] = cube.m[mname][df.j, df.lead]
    return df


def truth(hotel: Hotel, j: int, L: int, delta: float) -> tuple[float, float]:
    key = (int(j), int(L), float(delta))
    if key not in hotel.truth_cache:
        if delta == 0 or L < 1:
            hotel.truth_cache[key] = (0.0, 0.0)
        else:
            w = hotel.sim["world"]
            mu, se = counterfactual_uplift(w, hotel.sim["hist"], int(j), int(L), [delta])
            hotel.truth_cache[key] = (float(mu[0]), float(se[0]))
    return hotel.truth_cache[key]


def grade(rule: Rule, hotel: Hotel, df: pd.DataFrame, with_truth: bool = True) -> pd.DataFrame:
    """One row per episode, graded."""
    if not len(df):
        return pd.DataFrame()
    ep = df[df["first"]].copy()
    ep["lines"] = df.groupby("episode").size().to_numpy()
    j, L = ep.j.to_numpy(), ep.lead.to_numpy()
    ep["final_occ_pct"] = hotel.final_occ_pct[j]
    stly_j = j - 364
    ep["stly_final_occ_pct"] = np.where(stly_j >= 0, hotel.final_occ_pct[np.maximum(stly_j, 0)], np.nan)
    k = rule.action.kind
    if k == "alert_opportunity":
        ep["hit"] = ep.final_occ_pct >= 95
    elif k == "alert_risk":
        ep["hit"] = ep.final_occ_pct < ep.stly_final_occ_pct - 5
    else:
        cube = hotel.cube
        if hotel.stayed_before is not None:
            after = hotel.stayed_total[j] - hotel.stayed_before[j, L]
            gap = cube.m["comp_median"][j, 0] - cube.m["own_rate"][j, L]
            d = ep.delta.to_numpy()
            ep["rooms_after"] = after
            naive = np.where(d > 0, KAPPA * after * np.clip(np.minimum(d, gap), 0, None), -KAPPA * after * np.abs(d))
            scarce = hotel.final_occ_pct[j] >= 95
            ep["proxy_naive_eur"] = naive
            ep["proxy_eur"] = np.where(scarce, naive, 0.0)
        if with_truth and hotel.sim is not None:
            tr = [truth(hotel, a, b, c) for a, b, c in zip(j, L, ep.delta)]
            ep["truth_eur"] = [t[0] for t in tr]
            ep["truth_se"] = [t[1] for t in tr]
            sold = ep.open_rooms.to_numpy() <= 0
            ep["grade"] = np.select([sold & (ep.truth_eur.abs() < RIGHT), ep.truth_eur >= RIGHT, ep.truth_eur <= WRONG],
                                    ["sold out", "right", "wrong"], "marginal")
    return ep.reset_index(drop=True)


def summarise(rule: Rule, df: pd.DataFrame, ep: pd.DataFrame, hotel: Hotel, window=None) -> dict:
    w = window or hotel.window
    n_runs = w[1] - w[0] + 1
    s = {"lines": int(len(df)), "episodes": int(len(ep)), "stay_dates": int(df.stay_day.nunique()) if len(df) else 0,
         "mornings_with_output": int(df.run_day.nunique()) if len(df) else 0, "mornings": n_runs,
         "lines_per_morning": round(len(df) / n_runs, 2)}
    if not len(ep):
        return s
    if "hit" in ep:
        s["precision"] = round(float(ep.hit.mean()), 3)
        s["hits"] = int(ep.hit.sum())
    if "grade" in ep:
        g = ep.grade.value_counts()
        for k in ("right", "wrong", "sold out", "marginal"):
            s[k] = int(g.get(k, 0))
        s["precision"] = round(s["right"] / len(ep), 3)
        s["truth_eur"] = round(float(ep.truth_eur.sum()))
    if "proxy_eur" in ep:
        s["proxy_eur"] = round(float(ep.proxy_eur.sum()))
        s["proxy_naive_eur"] = round(float(ep.proxy_naive_eur.sum()))
    return s


def precision_ci(ep: pd.DataFrame, B: int = 2000, seed: int = 0) -> list[float] | None:
    """95% interval for precision, resampling stay dates (calls on one date are not independent)."""
    if not len(ep):
        return None
    ok = ep.hit.to_numpy() if "hit" in ep else (ep.grade == "right").to_numpy()
    days, inv = np.unique(ep.stay_day.to_numpy(), return_inverse=True)
    hits = np.bincount(inv, weights=ok.astype(float)); n = np.bincount(inv)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(days), (B, len(days)))
    p = hits[idx].sum(1) / n[idx].sum(1)
    return [round(float(x), 3) for x in np.quantile(p, [0.025, 0.975])]


def replay(rule: Rule, hotel: Hotel, with_truth=True, window=None):
    df = lines(rule, hotel, window)
    ep = grade(rule, hotel, df, with_truth)
    return df, ep, summarise(rule, df, ep, hotel, window)


# ---- guard search -------------------------------------------------------------

def candidate_guards(rule: Rule, cube: Cube) -> list[Condition]:
    used = rule.metrics_used()
    c = []
    if "open_rooms" not in used:
        c += [Condition(metric="open_rooms", op=">=", right=Operand(const=v)) for v in (1, 3, 5, 10)]
    min_lead = max([rule.min_lead] + [c.right.const for c in rule.conditions
                                      if c.metric == "lead_days" and c.op == ">=" and c.right.metric is None])
    c += [Condition(metric="lead_days", op=">=", right=Operand(const=v)) for v in (2, 3, 7) if v > min_lead]
    if "pickup_7d" not in used:
        c += [Condition(metric="pickup_7d", op=">=", right=Operand(const=v)) for v in (0, 2, 5)]
    if "otb_pct" not in used:
        c += [Condition(metric="otb_pct", op=">=", right=Operand(const=v)) for v in (50, 60, 70)]
    if rule.action.kind == "alert_risk":
        c = [g for g in c if g.metric in ("lead_days",)]
        c += [Condition(metric="pickup_7d", op="<=", right=Operand(const=v)) for v in (0, 2)]
        c += [Condition(metric="pace_vs_stly_pts", op="<=", right=Operand(const=v)) for v in (-5, -10)] if "pace_vs_stly_pts" not in used else []
    return [g for g in c if g.metric in cube.available]


def _value(rule, hotel, window) -> float:
    df = lines(rule, hotel, window)
    ep = grade(rule, hotel, df, with_truth=False)
    if not len(ep):
        return 0.0
    if "hit" in ep:
        return float(ep.hit.sum() - (~ep.hit).sum())
    return float(ep.proxy_eur.sum() - ALERT_COST * len(ep))


def tighten(rule: Rule, hotel: Hotel, train: tuple[int, int], max_guards: int = 2) -> tuple[Rule, list[str]]:
    """Greedy guard search on the training months, using only what a real deployment
    would have (the proxy or after-the-fact outcomes), never the simulator's truth."""
    best, best_v, added = rule, _value(rule, hotel, train), []
    for _ in range(max_guards):
        cand = []
        for g in candidate_guards(best, hotel.cube):
            r = best.model_copy(deep=True)
            r.conditions.append(g)
            cand.append((_value(r, hotel, train), r, g))
        if not cand:
            break
        v, r, g = max(cand, key=lambda x: x[0])
        if v <= best_v * 1.02 + 1e-9:
            break
        best, best_v = r, v
        added.append(g.text())
    return best, added
