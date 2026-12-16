"""Turn a simulated history into the tables a hotel's systems actually hold.

The point of this module is to make the synthetic hotel *as awkward as a real one*:

* ``reservations`` is the PMS's latest-state table. Cancelled, re-segmented and
  re-rated bookings show only their final values, as a live PMS export does.
* ``change_log`` records each change with the instant it was keyed in, but it only
  starts on 2025-06-01 (a system migration). Before that, history must be
  reconstructed from the latest-state fields.
* ``rate_log`` holds every overnight RMS rate change; ``bar`` holds only the
  current rate per date, the table a naive query would read.
* ``shops`` holds nightly rate-shopper batches: some nights are missing, some
  arrive late (after the 06:00 run), and one competitor posts placeholder rates
  during a renovation.
* ``blocks`` and ``ooo`` hold group allocations and out-of-order rooms.

Planted traps (all recorded in ``planted``) are the ways a backtest leaks the future:
no-shows flagged after arrival, segments changed after checkout, rates amended at
checkout, and cancellations keyed with an effective date earlier than when they were
entered.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .sim import COMP_BIAS, COMP_NAMES, LMAX, SEGMENTS, World
from .timeutil import date_to_day, local_ts

LOG_START = "2025-06-01"
RENOVATION = ("2026-04-01", "2026-06-30")  # shop dates when comp 5 posts placeholders
PLACEHOLDER_RATE = 599.0


def build_tables(world: World, hist: dict, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    b = hist["bookings"].copy().reset_index(drop=True)
    b["res_id"] = np.arange(1, len(b) + 1)
    b["booked_day"] = b.stay_day - b.booked_lead
    b["booked_ts"] = local_ts(b.booked_day.to_numpy(), rng.uniform(8, 22, len(b)))
    cxl = b.cancel_lead >= 0
    b["cancel_day"] = np.where(cxl, b.stay_day - b.cancel_lead, -1)
    b["cancel_ts"] = np.where(cxl, local_ts(np.where(cxl, b.cancel_day, 0), rng.uniform(8, 22, len(b))), 0)
    # Junk OTA bookings (25 at a time) that all cancel ten days later.
    junk = []
    for (d, n, bl, cl) in world.junk:
        i = world.idx[d]
        rate = float(hist["rate_hist"][i, bl])
        for _ in range(n):
            junk.append({"stay_day": d, "booked_lead": bl, "rate": rate, "cancel_lead": cl, "segment": "OTA"})
    if junk:
        j = pd.DataFrame(junk)
        j["res_id"] = np.arange(len(b) + 1, len(b) + 1 + len(j))
        j["booked_day"] = j.stay_day - j.booked_lead
        j["booked_ts"] = local_ts(j.booked_day.to_numpy(), rng.uniform(9, 10, len(j)))
        j["cancel_day"] = j.stay_day - j.cancel_lead
        j["cancel_ts"] = local_ts(j.cancel_day.to_numpy(), rng.uniform(15, 16, len(j)))
        b = pd.concat([b, j], ignore_index=True)
    cxl = b.cancel_day >= 0
    b["status"] = np.where(cxl, "cancelled", "checked_out")
    b["segment_initial"], b["rate_initial"] = b.segment, b.rate
    stayed = np.nonzero(~cxl.to_numpy())[0]
    cx = np.nonzero(cxl.to_numpy())[0]
    planted = {}
    # No-shows flagged by the night audit after the arrival date.
    ns = rng.choice(stayed, int(0.04 * len(stayed)), replace=False)
    b.loc[ns, "status"] = "no_show"
    b["noshow_ts"] = 0
    b.loc[ns, "noshow_ts"] = local_ts(b.loc[ns, "stay_day"].to_numpy() + 1, 3.0)
    planted["no_show_after_arrival"] = len(ns)
    # Segments corrected after checkout.
    rs = rng.choice(stayed, int(0.05 * len(stayed)), replace=False)
    b["segment_change_ts"] = 0
    for k in rs:
        b.at[k, "segment"] = rng.choice([s for s in SEGMENTS if s != b.at[k, "segment"]])
    b.loc[rs, "segment_change_ts"] = local_ts(b.loc[rs, "stay_day"].to_numpy() + 2, 10.0)
    planted["segment_changed_after_stay"] = len(rs)
    # Rates amended at checkout.
    ra = rng.choice(stayed, int(0.03 * len(stayed)), replace=False)
    b["rate_change_ts"] = 0
    b.loc[ra, "rate"] = np.round(b.loc[ra, "rate"] * 0.9)
    b.loc[ra, "rate_change_ts"] = local_ts(b.loc[ra, "stay_day"].to_numpy() + 1, 11.0)
    planted["rate_amended_at_checkout"] = len(ra)
    # Cancellations keyed with an effective date two days before they were entered.
    b["cancel_date_field"] = b.cancel_day
    bd = rng.choice(cx, int(0.02 * len(cx)), replace=False)
    b.loc[bd, "cancel_date_field"] = np.maximum(b.loc[bd, "cancel_day"] - 2, b.loc[bd, "booked_day"])
    planted["backdated_cancellations"] = len(bd)

    reservations = b[["res_id", "stay_day", "booked_ts", "status", "cancel_date_field", "segment", "rate"]].copy()
    reservations["nights"] = 1
    # Ground truth of *when* each change was keyed in. Columns starting with "_" are
    # never read by the fence; only the time-travel test uses them, to rebuild the
    # database exactly as it stood at an earlier instant.
    reservations["_status_ts"] = np.where(b.status == "cancelled", b.cancel_ts, np.where(b.status == "no_show", b.noshow_ts, 0))
    reservations["_segment_ts"], reservations["_segment_old"] = b.segment_change_ts, b.segment_initial
    reservations["_rate_ts"], reservations["_rate_old"] = b.rate_change_ts, b.rate_initial

    # Change log, from the migration date only.
    log_start = local_ts(date_to_day(LOG_START), 0.0)[0]
    ev = [pd.DataFrame({"res_id": b.res_id, "field": "create", "old": "", "new": b.segment_initial + "|" + b.rate_initial.astype(str), "known_ts": b.booked_ts})]
    c = b[b.cancel_day >= 0]
    ev.append(pd.DataFrame({"res_id": c.res_id, "field": "status", "old": "confirmed", "new": "cancelled", "known_ts": c.cancel_ts}))
    n = b[b.status == "no_show"]
    ev.append(pd.DataFrame({"res_id": n.res_id, "field": "status", "old": "confirmed", "new": "no_show", "known_ts": n.noshow_ts}))
    s = b[b.segment_change_ts > 0]
    ev.append(pd.DataFrame({"res_id": s.res_id, "field": "segment", "old": s.segment_initial, "new": s.segment, "known_ts": s.segment_change_ts}))
    r = b[b.rate_change_ts > 0]
    ev.append(pd.DataFrame({"res_id": r.res_id, "field": "rate", "old": r.rate_initial.astype(str), "new": r.rate.astype(str), "known_ts": r.rate_change_ts}))
    change_log = pd.concat(ev, ignore_index=True)
    planted["change_log_rows_lost_before_migration"] = int((change_log.known_ts < log_start).sum())
    change_log = change_log[change_log.known_ts >= log_start].sort_values("known_ts").reset_index(drop=True)

    # RMS rate log: overnight changes only.
    rows = []
    rh = hist["rate_hist"]
    for i, sd in enumerate(world.stays):
        prev = None
        for L in range(LMAX, 0, -1):
            v = rh[i, L]
            if v != prev:
                rows.append((sd, local_ts(sd - L, 2.0)[0], v))
                prev = v
    rate_log = pd.DataFrame(rows, columns=["stay_day", "set_ts", "rate"])
    bar = rate_log.sort_values("set_ts").groupby("stay_day").tail(1)[["stay_day", "rate"]].reset_index(drop=True)

    # Rate shops: one batch per night at 23:00, for stays 1..120 nights ahead.
    first, last = world.stays[0] - LMAX - 1, world.stays[-1] - 1
    batch_days = np.arange(first, last + 1)
    replay = (batch_days >= date_to_day("2026-01-01")) & (batch_days <= date_to_day("2026-12-31"))
    missing = set(rng.choice(batch_days[replay], 9, replace=False).tolist())
    late = set(rng.choice([d for d in batch_days[replay] if d not in missing], 4, replace=False).tolist())
    late |= {date_to_day("2026-03-28"), date_to_day("2026-10-24")}  # nights the clocks change
    planted["missing_shop_nights"] = sorted(int(x) for x in missing)
    planted["late_shop_nights"] = sorted(int(x) for x in late)
    ren0, ren1 = date_to_day(RENOVATION[0]), date_to_day(RENOVATION[1])
    keep = np.array([d not in missing for d in batch_days])
    bdays = batch_days[keep]
    bts = np.where([d in late for d in bdays], local_ts(bdays + 1, 6 + 20 / 60), local_ts(bdays, 23.0))
    n_st = len(world.stays)
    shops = np.full((len(bdays), n_st, len(COMP_NAMES)), np.nan)
    for k, d in enumerate(bdays):
        j0 = max(0, d + 1 - world.stays[0]); j1 = min(n_st, d + LMAX + 1 - world.stays[0])
        if j1 <= j0:
            continue
        js = np.arange(j0, j1)
        L = np.clip(world.stays[js] - (d + 1), 0, LMAX)
        center = world.comp_center[js, L]
        noise = np.exp(rng.normal(0, 0.04, (len(js), len(COMP_NAMES))))
        shops[k, js] = np.round(center[:, None] * (1 + COMP_BIAS)[None, :] * noise)
        if ren0 <= d <= ren1:
            shops[k, js, 4] = PLACEHOLDER_RATE
    blocks = pd.DataFrame([{"stay_day": sc["stay_day"], "rooms": sc["rooms"],
                            "created_ts": local_ts(sc["stay_day"] - 60, 11.0)[0],
                            "released_ts": local_ts(sc["stay_day"] - 21, 16.0)[0], "status": "released"}
                           for sc in world.scenarios if sc["kind"] == "group_block_released"])
    ooo = pd.DataFrame([{"stay_day": d, "rooms": r, "known_ts": local_ts(k, 9.0)[0]} for (d, r, k) in world.ooo])
    return {"reservations": reservations, "change_log": change_log, "rate_log": rate_log, "bar": bar,
            "shop_days": bdays, "shop_ts": bts, "shops": shops, "blocks": blocks, "ooo": ooo,
            "planted": planted, "log_start_ts": int(log_start), "comp_names": COMP_NAMES,
            "comp_bias": COMP_BIAS.tolist()}
