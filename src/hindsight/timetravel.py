"""The test that matters: can anything recorded after 06:00 change what a 06:00 run saw?

``as_of(tables, R)`` rebuilds the hotel's database exactly as it stood at instant
``R``: bookings keyed later are deleted, later cancellations, no-shows, segment
fixes and rate amendments are reverted, later rate shops, RMS changes, blocks and
out-of-order records are removed, and released blocks are un-released.

Then every cube cell whose run happened before ``R`` is computed twice, once from
today's database and once from the database as it stood at ``R``. A replay without
lookahead gives identical values; any difference is information from the future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .fence import INF, compute_cube, reconstruct_synthetic
from .sim import CAP, LMAX
from .timeutil import run_ts


def as_of(t: dict, R: int) -> dict:
    out = dict(t)
    r = t["reservations"]
    r = r[r.booked_ts < R].copy()
    later = (r._status_ts >= R) & r.status.isin(["cancelled", "no_show"])
    r.loc[later, "status"] = "confirmed"
    r.loc[later, "cancel_date_field"] = -1
    r.loc[later, "_status_ts"] = 0
    s = (r._segment_ts >= R)
    r.loc[s, "segment"] = r.loc[s, "_segment_old"]; r.loc[s, "_segment_ts"] = 0
    q = (r._rate_ts >= R)
    r.loc[q, "rate"] = r.loc[q, "_rate_old"]; r.loc[q, "_rate_ts"] = 0
    out["reservations"] = r
    out["change_log"] = t["change_log"][(t["change_log"].known_ts < R) & t["change_log"].res_id.isin(r.res_id)]
    rl = t["rate_log"][t["rate_log"].set_ts < R]
    out["rate_log"] = rl
    out["bar"] = rl.sort_values("set_ts").groupby("stay_day").tail(1)[["stay_day", "rate"]].reset_index(drop=True)
    keep = t["shop_ts"] < R
    out["shop_days"], out["shop_ts"], out["shops"] = t["shop_days"][keep], t["shop_ts"][keep], t["shops"][keep]
    b = t["blocks"]
    b = b[b.created_ts < R].copy()
    un = b.released_ts >= R
    b.loc[un, "status"] = "definite"; b.loc[un, "released_ts"] = INF
    out["blocks"] = b
    out["ooo"] = t["ooo"][t["ooo"].known_ts < R]
    return out


def compare(S: dict, R: int, mode: str) -> dict:
    """Cells (run before R) where the cube built from today's data differs from the
    cube built from the data as it stood at R."""
    w = S["world"]
    now = S["cubes"][mode]
    past = compute_cube(reconstruct_synthetic(as_of(S["tables"], R), mode), w.stays, CAP)
    n = len(w.stays)
    L = np.arange(LMAX + 1)
    seen = run_ts((w.stays[:, None] - L[None, :]).ravel()).reshape(n, LMAX + 1) < R
    out = {}
    for k in now.m:
        a, b = now.m[k][seen], past.m[k][seen]
        both_nan = np.isnan(a) & np.isnan(b)
        diff = ~both_nan & ~np.isclose(a, b, equal_nan=False)
        out[k] = (int(diff.sum()), int(seen.sum()))
    return out


# ---- the same test on the real Lisbon bookings ----------------------------------

def as_of_real(bk: pd.DataFrame, R: int) -> pd.DataFrame:
    """The real bookings table as it stood at instant R. A booking keyed after R is
    removed; a cancellation or no-show recorded after R is undone, because at R that
    booking was still on the books. ("Check-Out" here means "not cancelled".)"""
    from .timeutil import local_ts
    b = bk[local_ts(bk.booked_day.to_numpy(), 23.99) < R].copy()
    later = (b.status != "Check-Out").to_numpy() & (local_ts(b.status_day.to_numpy(), 23.99) >= R)
    b.loc[later, "status"] = "Check-Out"
    return b


def compare_real(Rd: dict, R: int, mode: str) -> dict:
    from .fence import reconstruct_real
    stays, now = Rd["stays"], Rd["cubes"][mode]
    past = compute_cube(reconstruct_real(as_of_real(Rd["bookings"], R), mode), stays, now.cap)
    L = np.arange(LMAX + 1)
    seen = run_ts((stays[:, None] - L[None, :]).ravel()).reshape(len(stays), LMAX + 1) < R
    out = {}
    for k in now.m:
        a, b = now.m[k][seen], past.m[k][seen]
        diff = ~(np.isnan(a) & np.isnan(b)) & ~np.isclose(a, b, equal_nan=False)
        out[k] = (int(diff.sum()), int(seen.sum()))
    return out
