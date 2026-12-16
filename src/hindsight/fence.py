"""The knowledge-time fence, and the feature cube agent rules are evaluated on.

``reconstruct_*`` turns system tables into *intervals*: each booking night is on the
books from the instant it was keyed in until the instant its cancellation (or
no-show) was keyed in, carrying the segment and rate that were on record at the
time. A run at instant ``R`` sees exactly the intervals with ``start < R <= end``.

Two modes are built from the same tables:

* ``fenced`` reads the change log and timestamps, and falls back to latest-state
  fields only where the log does not reach (pre-migration rows, flagged);
* ``naive`` is what most backtests do: take today's tables and filter by booking
  date. Bookings that later cancel vanish, final segments and rates apply from the
  start, the rate table holds only the current BAR, and shops are joined by date.

The cube stores every metric as an array indexed ``[stay, lead]``; the run that
sees cell ``(j, L)`` is the 06:00 run on day ``stays[j] - L``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .sim import LMAX
from .timeutil import NS_PER_HOUR, local_ts, run_ts

INF = np.iinfo(np.int64).max


@dataclass
class Inputs:
    stays: np.ndarray
    cap: float
    intervals: pd.DataFrame  # stay_day, start, end, segment, rate, kind ('booking'|'hold')
    cancels: pd.DataFrame  # stay_day, ts (instant a cancellation is treated as known)
    ooo: pd.DataFrame | None = None  # stay_day, rooms, known_ts
    rates: pd.DataFrame | None = None  # stay_day, set_ts, rate (fenced) or stay_day, rate (naive)
    shops: dict | None = None
    mode: str = "fenced"
    notes: dict = field(default_factory=dict)


# ---- reconstruction ----------------------------------------------------------

def reconstruct_synthetic(t: dict, mode: str) -> Inputs:
    res = t["reservations"]
    if mode == "naive":
        ok = res[~res.status.isin(["cancelled", "no_show"])]
        iv = pd.DataFrame({"stay_day": ok.stay_day, "start": ok.booked_ts, "end": INF,
                           "segment": ok.segment, "rate": ok.rate, "kind": "booking"})
        c = res[res.status == "cancelled"]
        cancels = pd.DataFrame({"stay_day": c.stay_day, "ts": local_ts(c.cancel_date_field.to_numpy(), 23.99)})
        holds = t["blocks"][t["blocks"].status != "released"]
        rates = t["bar"]
    else:
        log = t["change_log"]
        st = log[log.field == "status"].set_index("res_id")
        seg = log[log.field == "segment"].set_index("res_id")
        rat = log[log.field == "rate"].set_index("res_id")
        created = set(log.loc[log.field == "create", "res_id"])
        rows, unverifiable = [], 0
        for r in res.itertuples(index=False):
            in_log = r.res_id in created
            end = INF
            if r.status in ("cancelled", "no_show"):
                if r.res_id in st.index:
                    end = int(st.at[r.res_id, "known_ts"])
                elif r.status == "cancelled":  # pre-migration: trust the date field, end of that day
                    end = int(local_ts(r.cancel_date_field, 23.99)[0])
                else:  # no-shows are only known once the night audit has run
                    end = int(local_ts(r.stay_day + 1, 3.0)[0])
            s0, r0 = r.segment, r.rate
            cuts = []
            if r.res_id in seg.index:
                s0 = seg.at[r.res_id, "old"]; cuts.append((int(seg.at[r.res_id, "known_ts"]), "segment", r.segment))
            if r.res_id in rat.index:
                r0 = float(rat.at[r.res_id, "old"]); cuts.append((int(rat.at[r.res_id, "known_ts"]), "rate", r.rate))
            if not in_log:
                unverifiable += 1
            start, cur_s, cur_r = int(r.booked_ts), s0, r0
            for ts, f, v in sorted(cuts):
                if ts >= end:
                    break
                rows.append((r.stay_day, start, ts, cur_s, cur_r))
                start = ts
                if f == "segment":
                    cur_s = v
                else:
                    cur_r = float(v)
            rows.append((r.stay_day, start, end, cur_s, cur_r))
        iv = pd.DataFrame(rows, columns=["stay_day", "start", "end", "segment", "rate"])
        iv["kind"] = "booking"
        c = res[res.status == "cancelled"].merge(st[["known_ts"]], left_on="res_id", right_index=True, how="left")
        fb = local_ts(c.cancel_date_field.to_numpy(), 23.99)
        cancels = pd.DataFrame({"stay_day": c.stay_day, "ts": np.where(c.known_ts.notna(), c.known_ts.fillna(0).astype("int64"), fb)})
        holds = t["blocks"]
        rates = t["rate_log"]
    if len(holds):
        hv = pd.DataFrame({"stay_day": holds.stay_day, "start": holds.created_ts,
                           "end": holds.released_ts if mode == "fenced" else INF,
                           "segment": "Group", "rate": 0.0, "kind": "hold", "rooms": holds.rooms.astype(float)})
        iv = pd.concat([iv, hv], ignore_index=True)
    ooo = t["ooo"].copy()
    if mode == "naive":  # the final out-of-order list, applied regardless of when it was keyed
        ooo["known_ts"] = 0
    inp = Inputs(stays=None, cap=110, intervals=iv, cancels=cancels, ooo=ooo, rates=rates,
                 shops={k: t[k] for k in ("shop_days", "shop_ts", "shops")}, mode=mode)
    if mode == "fenced":
        inp.notes["rows_before_change_log"] = unverifiable
    return inp


def reconstruct_real(bk: pd.DataFrame, mode: str) -> Inputs:
    """``bk``: one row per booking with booked_day, arrival_day, nights, final status and
    the day of the last status change. Expanded to one interval per stay night."""
    bk = bk[bk.nights > 0]
    rep = bk.loc[bk.index.repeat(bk.nights)].copy()
    rep["stay_day"] = rep.arrival_day + rep.groupby(level=0).cumcount()
    start = local_ts(rep.booked_day.to_numpy(), 23.99)  # a date is all we know: assume end of day
    if mode == "naive":
        keep = rep.status.to_numpy() == "Check-Out"
        iv = pd.DataFrame({"stay_day": rep.stay_day[keep], "start": start[keep], "end": INF})
    else:
        gone = rep.status.to_numpy() != "Check-Out"
        end = np.where(gone, local_ts(rep.status_day.to_numpy(), 23.99), INF)
        iv = pd.DataFrame({"stay_day": rep.stay_day, "start": start, "end": end})
    iv["segment"] = None  # only the final segment is published, so segment metrics are not replayable
    iv["rate"] = 0.0
    iv["kind"] = "booking"
    c = rep[rep.status == "Canceled"]
    cancels = pd.DataFrame({"stay_day": c.stay_day, "ts": local_ts(c.status_day.to_numpy(), 23.99)})
    return Inputs(stays=None, cap=226, intervals=iv.reset_index(drop=True), cancels=cancels, mode=mode)


# ---- the cube -----------------------------------------------------------------

def _active(start: np.ndarray, end: np.ndarray, R: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """For each instant in R: sum of weights over intervals with start < R and end >= R."""
    o1, o2 = np.argsort(start), np.argsort(end)
    s, e = start[o1], end[o2]
    if w is None:
        return np.searchsorted(s, R, "left") - np.searchsorted(e, R, "left")
    c1 = np.concatenate([[0.0], np.cumsum(w[o1])]); c2 = np.concatenate([[0.0], np.cumsum(w[o2])])
    return c1[np.searchsorted(s, R, "left")] - c2[np.searchsorted(e, R, "left")]


@dataclass
class Cube:
    stays: np.ndarray
    cap: float
    m: dict
    mode: str
    available: set
    shop_batch: np.ndarray | None = None  # [stay, lead] index of the shop batch used

    def run_day(self, j, L):
        return self.stays[j] - L


def compute_cube(inp: Inputs, stays: np.ndarray, cap: float) -> Cube:
    n = len(stays)
    L = np.arange(LMAX + 1)
    R = run_ts((stays[:, None] - L[None, :]).ravel()).reshape(n, LMAX + 1)
    j_of = {d: k for k, d in enumerate(stays)}
    otb = np.zeros((n, LMAX + 1)); bk = np.zeros((n, LMAX + 1)); hold = np.zeros((n, LMAX + 1))
    ota = np.zeros((n, LMAX + 1)); rsum = np.zeros((n, LMAX + 1)); cx = np.zeros((n, LMAX + 1))
    ooo = np.zeros((n, LMAX + 1))
    iv = inp.intervals
    for d, g in iv.groupby("stay_day"):
        j = j_of.get(d)
        if j is None:
            continue
        st, en = g.start.to_numpy(np.int64), g.end.to_numpy(np.int64)
        isb = (g.kind == "booking").to_numpy()
        rooms = g["rooms"].fillna(1.0).to_numpy(float) if "rooms" in g else np.ones(len(g))
        bk[j] = _active(st[isb], en[isb], R[j])
        hold[j] = _active(st[~isb], en[~isb], R[j], rooms[~isb]) if (~isb).any() else 0
        otb[j] = bk[j] + hold[j]
        if g.segment.notna().any():
            isota = isb & (g.segment == "OTA").to_numpy()
            ota[j] = _active(st[isota], en[isota], R[j])
            rsum[j] = _active(st[isb], en[isb], R[j], g.rate.to_numpy(float)[isb])
    for d, g in inp.cancels.groupby("stay_day"):
        j = j_of.get(d)
        if j is not None:
            cx[j] = np.searchsorted(np.sort(g.ts.to_numpy(np.int64)), R[j], "left")
    if inp.ooo is not None and len(inp.ooo):
        for d, g in inp.ooo.groupby("stay_day"):
            j = j_of.get(d)
            if j is not None:
                kt = g.known_ts.to_numpy(np.int64); rm = g.rooms.to_numpy(float)
                ooo[j] = (rm[None, :] * (kt[None, :] < R[j][:, None])).sum(1)

    def lag(a, k):  # value at the same stay, k days earlier (lead L+k)
        out = np.full_like(a, np.nan, dtype=float)
        out[:, : LMAX + 1 - k] = a[:, k:]
        return out

    def stly(a):  # same lead, stay 364 days earlier (same weekday)
        out = np.full_like(a, np.nan, dtype=float)
        out[364:] = a[:-364]
        return out

    m = {}
    m["otb_rooms"] = otb
    m["otb_pct"] = otb / cap * 100
    m["pickup_7d"] = otb - lag(otb, 7)
    m["pickup_1d"] = otb - lag(otb, 1)
    m["stly_otb_rooms"] = stly(otb)
    m["stly_otb_pct"] = stly(otb) / cap * 100
    m["pace_vs_stly_rooms"] = otb - stly(otb)
    m["pace_vs_stly_pts"] = m["otb_pct"] - m["stly_otb_pct"]
    m["cxl_7d"] = cx - lag(cx, 7)
    m["ooo_rooms"] = ooo
    m["open_rooms"] = cap - ooo - otb
    m["group_block_rooms"] = hold
    m["lead_days"] = np.tile(L.astype(float), (n, 1))
    dow = pd.DatetimeIndex(pd.Timestamp("2024-01-01") + pd.to_timedelta(stays, "D")).dayofweek.to_numpy()
    m["stay_dow"] = np.tile(dow[:, None].astype(float), (1, LMAX + 1))
    m["is_weekend"] = ((m["stay_dow"] == 4) | (m["stay_dow"] == 5)).astype(float)
    avail = {k for k in m}
    with np.errstate(invalid="ignore", divide="ignore"):
        if iv.segment.notna().any() and (iv.rate != 0).any():
            m["ota_share_pct"] = np.where(bk > 0, ota / bk * 100, np.nan)
            m["adr_otb"] = np.where(bk > 0, rsum / bk, np.nan)
            avail |= {"ota_share_pct", "adr_otb"}
    shop_batch = None
    if inp.rates is not None:
        own = np.full((n, LMAX + 1), np.nan)
        if inp.mode == "fenced":
            for d, g in inp.rates.groupby("stay_day"):
                j = j_of.get(d)
                if j is None:
                    continue
                g = g.sort_values("set_ts")
                k = np.searchsorted(g.set_ts.to_numpy(np.int64), R[j], "left") - 1
                v = g.rate.to_numpy(float)
                own[j] = np.where(k >= 0, v[np.maximum(k, 0)], np.nan)
        else:
            fin = inp.rates.set_index("stay_day").rate
            for d, j in j_of.items():
                if d in fin.index:
                    own[j, :] = fin.at[d]
        m["own_rate"] = own
        avail.add("own_rate")
    if inp.shops is not None:
        sd, sts, sh = inp.shops["shop_days"], inp.shops["shop_ts"], inp.shops["shops"]
        runs = (stays[:, None] - L[None, :])
        if inp.mode == "fenced":
            b = np.searchsorted(sts, R.ravel(), "left").reshape(R.shape) - 1
            age = np.where(b >= 0, (R - sts[np.maximum(b, 0)]) / NS_PER_HOUR, np.nan)
        else:  # join on the batch's calendar date: any batch dated on or before the run date
            bdate = np.floor((pd.DatetimeIndex(pd.to_datetime(sts, utc=True)).tz_convert("Europe/Dublin").tz_localize(None)
                              - pd.Timestamp("2024-01-01")).days.to_numpy())
            b = np.searchsorted(bdate, runs.ravel(), "right").reshape(R.shape) - 1
            assumed = local_ts(bdate.astype(int), 23.0)
            age = np.where(b >= 0, np.maximum(0, (R - assumed[np.maximum(b, 0)]) / NS_PER_HOUR), np.nan)
        jj = np.tile(np.arange(n)[:, None], (1, LMAX + 1))
        rates = sh[np.maximum(b, 0), jj]  # (stay, lead, competitor); shops share the cube's stay axis
        rates[b < 0] = np.nan
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                m["comp_median"] = np.nanmedian(rates, axis=2)
                m["comp_min"] = np.nanmin(rates, axis=2)
                m["comp_mean"] = np.nanmean(rates, axis=2)
                m["comp_max"] = np.nanmax(rates, axis=2)
        m["comp_shop_age_h"] = age
        m["rate_gap_vs_comp_median"] = m["own_rate"] - m["comp_median"]
        avail |= {"comp_median", "comp_min", "comp_mean", "comp_max", "comp_shop_age_h", "rate_gap_vs_comp_median"}
        shop_batch = b
    return Cube(stays=stays, cap=cap, m=m, mode=inp.mode, available=avail, shop_batch=shop_batch)
