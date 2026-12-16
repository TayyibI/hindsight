"""A synthetic 110-room city hotel where the counterfactual is known.

Real booking data can show what an agent rule *would have said*; it cannot show what
acting on it would have earned, because nobody priced those nights twice. This
simulator can. Each stay night is an independent booking process:

* gross booking requests arrive daily, ``Poisson(lam * w[L] * exp(-eps * (rate / m - 1)))``,
  where ``L`` is days before arrival, ``m`` the night's true market value and
  ``rate`` the hotel's price that day; requests beyond free capacity are lost;
* each booking draws a segment, and a segment-specific chance of cancelling on a
  uniformly random later day (which frees the room);
* the hotel's RMS reprices every night at 02:00 from its own belief about demand
  plus how far pace is ahead of its forecast. It learns of city events 5-9 days
  after competitors do, and never learns of some midweek corporate surges.

The same engine (``run_stay``) produces the history and the counterfactuals, with
common random numbers across arms, so "what if we had raised the rate by EUR 20 from
this morning on" has an exact expectation (estimated from 200 paired draws).

Stays are single nights. That is a deliberate simplification: it keeps every stay
date independent, which is what makes exact counterfactuals cheap.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .timeutil import date_to_day, day_to_date, local_ts

CAP = 110
LMAX = 120
EPS = 1.0  # price sensitivity: with exp demand, revenue peaks at rate = m when rooms are not scarce
SEGMENTS = np.array(["Direct", "OTA", "Corporate"])
CANCEL_P = np.array([0.12, 0.30, 0.18])
SEG_MIX_WEEKDAY = np.array([0.25, 0.45, 0.30])
SEG_MIX_WEEKEND = np.array([0.35, 0.55, 0.10])
COMP_NAMES = ["Harbour House", "The Liffey Rooms", "Merrion Quarter", "Northside Lodge", "Granary Hotel"]
COMP_BIAS = np.array([-0.05, 0.0, 0.03, 0.06, 0.10])
RMS_A, RMS_LO, RMS_HI = 0.9, 0.85, 1.45
MAXN = 48

DOW_M = np.array([1.0, 1.05, 1.05, 1.02, 1.20, 1.30, 0.85])  # Mon..Sun market value
DOW_L = np.array([0.90, 1.0, 1.0, 0.95, 1.10, 1.20, 0.70])  # Mon..Sun demand
SEASON_M = np.array([0.80, 0.85, 0.92, 1.0, 1.05, 1.12, 1.15, 1.15, 1.08, 1.0, 0.90, 0.95])
BASE_M, LAM0 = 150.0, 115.0

FIRST_STAY, LAST_STAY = "2025-01-01", "2027-03-31"
REPLAY_START, REPLAY_END = "2026-01-01", "2026-12-31"


def pois_inv(u: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Smallest k with Poisson(mu) CDF(k) >= u, capped at MAXN (same as scipy's ppf)."""
    mu = np.broadcast_to(mu, u.shape)
    p = np.exp(-mu); c = p.copy(); n = np.zeros(u.shape)
    for k in range(1, MAXN + 1):
        below = u > c
        if not below.any():
            break
        n += below
        p = p * mu / k; c = c + p
    return n


def _curve(scale: float) -> np.ndarray:
    w = np.zeros(LMAX + 1)
    L = np.arange(1, LMAX + 1)
    w[1:] = np.exp(-L / scale)
    return w / w.sum()


@dataclass
class World:
    seed: int = 7
    stays: np.ndarray = field(init=False)  # day indexes
    m_true: np.ndarray = field(init=False)
    lam: np.ndarray = field(init=False)
    curve: np.ndarray = field(init=False)  # (n_stays, LMAX+1) booking-lead curve
    m_rms: np.ndarray = field(init=False)  # (n_stays, LMAX+1) RMS's value belief by lead
    f_rms: np.ndarray = field(init=False)  # RMS forecast of final net occupancy by lead
    comp_center: np.ndarray = field(init=False)  # what competitors price off, by lead
    cap: np.ndarray = field(init=False)  # sellable rooms by lead (after out-of-order)
    hold: np.ndarray = field(init=False)  # rooms held by blocks / junk bookings, start of day
    scenarios: list = field(init=False)

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        s0, s1 = date_to_day(FIRST_STAY), date_to_day(LAST_STAY)
        self.stays = np.arange(s0, s1 + 1)
        n = len(self.stays)
        dates = day_to_date(self.stays)
        dow, mon = dates.dayofweek.to_numpy(), dates.month.to_numpy() - 1
        self.dow = dow
        base_m = BASE_M * DOW_M[dow] * SEASON_M[mon]
        noise = np.exp(rng.normal(0, 0.10, n))
        lam_base = LAM0 * DOW_L[dow] * SEASON_M[mon] ** 1.5
        self.m_true = base_m.copy()
        self.lam = lam_base * noise
        lam_rms = lam_base.copy()
        L = np.arange(LMAX + 1)
        self.curve = np.tile(_curve(25.0), (n, 1))
        self.m_rms = np.tile((base_m * 0.97)[:, None], (1, LMAX + 1))
        lam_rms_L = np.tile(lam_rms[:, None], (1, LMAX + 1))
        self.comp_center = np.tile(base_m[:, None], (1, LMAX + 1))
        self.cap = np.full((n, LMAX + 1), CAP, dtype=float)
        self.hold = np.zeros((n, LMAX + 1))
        self.scenarios = []
        idx = {d: i for i, d in enumerate(self.stays)}
        used: set[int] = set()

        def pick(k, lo, hi, dows=None, gap=4):
            out = []
            cand = [d for d in range(date_to_day(lo), date_to_day(hi) + 1)
                    if dows is None or day_to_date(d).dayofweek in dows]
            while len(out) < k:
                d = int(rng.choice(cand))
                if all(abs(d - u) > gap for u in used):
                    used.add(d)
                    out.append(d)
            return sorted(out)

        def add(kind, day, **info):
            self.scenarios.append({"kind": kind, "stay_day": int(day), "stay_date": str(day_to_date(day).date()), **info})

        # 1. City events: demand x1.9, value x1.45; comps know 12-30 days out, RMS 5-9 days later.
        for d in pick(4, "2025-02-01", "2025-11-30") + pick(6, "2026-02-01", "2026-11-30"):
            i = idx[d]
            kc = int(rng.integers(12, 31)); kr = kc - int(rng.integers(5, 10))
            self.lam[i] *= 1.9; self.m_true[i] *= 1.45
            self.comp_center[i, :kc + 1] *= 1.45
            self.m_rms[i, :kr + 1] *= 1.45; lam_rms_L[i, :kr + 1] *= 1.9
            add("event", d, comps_react_days_out=kc, rms_reacts_days_out=kr)
        # 2. Midweek corporate surges the RMS never hears about.
        for d in pick(10, "2026-01-15", "2026-12-15", dows={1, 2, 3}):
            i = idx[d]
            self.lam[i] *= 1.45; self.m_true[i] *= 1.10; self.comp_center[i, :22] *= 1.10
            add("midweek_surge", d)
        # 3. Early sell-outs: front-loaded demand; flags after sell-out cannot be acted on.
        for d in pick(6, "2026-02-01", "2026-12-15"):
            i = idx[d]
            self.lam[i] *= 1.6; self.m_true[i] *= 1.2; self.curve[i] = _curve(60.0); self.comp_center[i, :46] *= 1.2
            add("early_sellout", d)
        # 4. Weak nights: the hotel's own demand collapses; comps price as normal, so the
        #    hotel looks "cheap versus comp" but raising the rate loses money.
        for d in pick(10, "2026-01-15", "2026-12-15"):
            i = idx[d]
            self.lam[i] *= 0.55; lam_rms_L[i, :31] *= 0.6; self.m_rms[i, :31] *= 0.92
            add("weak_demand", d)
        # 5. Group blocks: 40 rooms held from 60 days out, released 21 days out.
        for d in pick(3, "2026-03-01", "2026-11-30"):
            i = idx[d]
            self.hold[i, 21:60] += 40
            add("group_block_released", d, rooms=40, created_days_out=60, released_days_out=21)
        # 6. 25 OTA bookings made 30 days out, all cancelled 10 days later.
        self.junk = []
        for d in pick(2, "2026-03-01", "2026-11-30"):
            i = idx[d]
            self.hold[i, 20:30] += 25
            self.junk.append((d, 25, 30, 20))
            add("ota_junk_bookings", d, bookings=25, booked_days_out=30, cancelled_days_out=20)
        # 7. Out-of-order rooms, recorded 14 days before the first affected night.
        self.ooo = []
        for d in pick(6, "2026-01-15", "2026-12-01", gap=0):
            k, rooms = int(rng.integers(2, 6)), int(rng.integers(3, 9))
            for dd in range(d, d + k):
                if dd in idx:
                    self.cap[idx[dd], :(dd - (d - 14)) + 1] -= rooms
                    self.ooo.append((dd, rooms, d - 14))
            add("out_of_order", d, nights=k, rooms=rooms, recorded_days_before=14)
        self.f_rms = np.minimum(0.98, lam_rms_L * (1 - CANCEL_P.mean()) / CAP)
        self.cum_gt = np.array([[c[L + 1:].sum() for L in range(LMAX + 1)] for c in [_curve(25.0)]])[0]
        self.seg_cdf = np.where((dow >= 4) & (dow <= 5), 1, 0)  # 1 = weekend mix
        self.idx = idx

    # --- the engine ---------------------------------------------------------
    def rms_rate(self, i, L, occ):
        exp_occ = self.f_rms[i, L] * self.cum_gt[L]
        mult = np.clip(1 + RMS_A * (occ - exp_occ), RMS_LO, RMS_HI)
        return np.round(self.m_rms[i, L] * mult)

    def run_stay(self, i, L0, net, pending, U, delta=0.0, record=False):
        """Simulate booking days with leads L0..1 for stay ``i``.

        net: (D,) bookings on the books at the start of day L0 (holds excluded).
        pending: (D, LMAX+1) cancellations already scheduled, indexed by lead.
        U: dict of uniforms, each (D, L0, ...) indexed by step k = L0 - L.
        Returns revenue from bookings made in the window that never cancel, the
        final net, and optionally per-booking records and start-of-day snapshots.
        """
        D = net.shape[0]
        net = net.astype(float).copy(); pending = pending.copy()
        rev = np.zeros(D)
        mix = SEG_MIX_WEEKEND if self.seg_cdf[i] else SEG_MIX_WEEKDAY
        cdf = np.cumsum(mix)
        recs, snaps, rates = [], {}, {}
        for k, L in enumerate(range(L0, 0, -1)):
            snaps[L] = net + self.hold[i, L]
            rate = self.rms_rate(i, L, (net + self.hold[i, L]) / CAP) + delta
            rates[L] = rate
            net -= pending[:, L]
            free = np.maximum(self.cap[i, L] - net - self.hold[i, L], 0)
            mu = self.lam[i] * self.curve[i, L] * np.exp(-EPS * (rate / self.m_true[i] - 1))
            n = pois_inv(U["n"][:, k], mu)
            acc = np.minimum(n, free).astype(int)
            mask = np.arange(MAXN)[None, :] < acc[:, None]
            seg = np.searchsorted(cdf, U["seg"][:, k, :])
            seg = np.minimum(seg, 2)
            cxl = (U["cxl"][:, k, :] < CANCEL_P[seg]) & mask & (L >= 3)
            cday_lead = np.where(cxl, 1 + np.floor(U["cday"][:, k, :] * (L - 1)).astype(int), 0)
            if cxl.any():
                d_idx, s_idx = np.nonzero(cxl)
                np.add.at(pending, (d_idx, cday_lead[d_idx, s_idx]), 1)
            keep = mask & ~cxl
            rev += rate * keep.sum(1)
            net += acc
            if record:
                for s in np.nonzero(mask[0])[0]:
                    recs.append((L, int(seg[0, s]), float(rate[0]), int(cday_lead[0, s]) if cxl[0, s] else -1))
        snaps[0] = net + self.hold[i, 0]
        return rev, net, recs, snaps, rates

    def uniforms(self, rng, D, steps):
        return {"n": rng.random((D, steps)), "seg": rng.random((D, steps, MAXN)),
                "cxl": rng.random((D, steps, MAXN)), "cday": rng.random((D, steps, MAXN))}


def simulate_history(world: World) -> dict:
    """One realised history: per-booking records and the true nightly snapshots."""
    rng = np.random.default_rng(world.seed + 1)
    rows, snap = [], np.full((len(world.stays), LMAX + 1), np.nan)
    rate_hist = np.full((len(world.stays), LMAX + 1), np.nan)
    for i, s in enumerate(world.stays):
        U = world.uniforms(rng, 1, LMAX)
        _, _, recs, snaps, rates = world.run_stay(i, LMAX, np.zeros(1), np.zeros((1, LMAX + 1)), U, record=True)
        for L, v in snaps.items():
            snap[i, L] = v[0]
        for L, v in rates.items():
            rate_hist[i, L] = v[0]
        for (L, seg, rate, cl) in recs:
            rows.append((s, L, seg, rate, cl))
    b = pd.DataFrame(rows, columns=["stay_day", "booked_lead", "seg", "rate", "cancel_lead"])
    b["segment"] = SEGMENTS[b.seg]
    return {"bookings": b.drop(columns="seg"), "snap": snap, "rate_hist": rate_hist}


def counterfactual_uplift(world: World, hist: dict, i: int, L0: int, deltas, D: int = 200, seed: int = 0):
    """Expected extra revenue for stay ``i`` from overriding the RMS by each delta from
    the 06:00 run at lead ``L0`` onward, versus not overriding. Paired draws."""
    if L0 < 1:
        return np.zeros(len(deltas)), np.zeros(len(deltas))
    s = world.stays[i]
    b = hist["by_stay"][s]
    before = b[b.booked_lead > L0]
    net0 = len(before) - int(((before.cancel_lead >= 0) & (before.cancel_lead > L0)).sum())
    pend = np.zeros((1, LMAX + 1))
    live = before[(before.cancel_lead >= 1) & (before.cancel_lead <= L0)]
    np.add.at(pend[0], live.cancel_lead.to_numpy(), 1)
    rng = np.random.default_rng(hash((seed, int(s), int(L0))) % (2**32))
    U = world.uniforms(rng, D, L0)
    net = np.full(D, float(net0)); pend = np.repeat(pend, D, 0)
    base, *_ = world.run_stay(i, L0, net, pend, U, 0.0)
    out_m, out_se = [], []
    for dlt in deltas:
        r, *_ = world.run_stay(i, L0, net, pend, U, float(dlt))
        diff = r - base
        out_m.append(diff.mean()); out_se.append(diff.std(ddof=1) / np.sqrt(D))
    return np.array(out_m), np.array(out_se)
