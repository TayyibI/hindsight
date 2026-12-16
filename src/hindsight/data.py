"""Build (or load from cache) the two hotels Hindsight is evaluated on."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .fence import compute_cube, reconstruct_real, reconstruct_synthetic
from .sim import CAP, World, simulate_history
from .systems import build_tables
from .timeutil import date_to_day

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache"
RAW = ROOT / "data" / "raw" / "hotels.csv"
RAW_URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv"
REAL_CAP = 226  # largest number of rooms ever sold on one night; the true room count is not published
REAL_FIRST_STAY, REAL_LAST_STAY = "2015-08-01", "2017-08-31"


def synthetic(seed: int = 7, rebuild: bool = False) -> dict:
    f = CACHE / f"synthetic_{seed}.pkl"
    if f.exists() and not rebuild:
        return pickle.loads(f.read_bytes())
    w = World(seed=seed)
    h = simulate_history(w)
    h["by_stay"] = {s: g for s, g in h["bookings"].groupby("stay_day")}
    t = build_tables(w, h)
    cubes = {}
    for mode in ("fenced", "naive"):
        inp = reconstruct_synthetic(t, mode)
        cubes[mode] = compute_cube(inp, w.stays, CAP)
        if mode == "fenced":
            t["planted"]["rows_before_change_log"] = inp.notes["rows_before_change_log"]
    out = {"world": w, "hist": h, "tables": t, "cubes": cubes}
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out))
    return out


def load_real_bookings(hotel: str = "City Hotel") -> pd.DataFrame:
    if not RAW.exists():
        import urllib.request
        RAW.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(RAW_URL, RAW)
    d = pd.read_csv(RAW)
    d = d[d.hotel == hotel].copy()
    arrival = pd.to_datetime(d.arrival_date_year.astype(str) + "-" + d.arrival_date_month + "-" + d.arrival_date_day_of_month.astype(str))
    d["arrival_day"] = date_to_day(arrival)
    d["booked_day"] = d.arrival_day - d.lead_time
    d["status_day"] = date_to_day(pd.to_datetime(d.reservation_status_date))
    d["nights"] = d.stays_in_weekend_nights + d.stays_in_week_nights
    d["status"] = d.reservation_status
    d["segment"] = d.market_segment
    return d[["booked_day", "arrival_day", "nights", "status", "status_day", "segment", "is_canceled", "lead_time"]].reset_index(drop=True)


def real(rebuild: bool = False) -> dict:
    f = CACHE / "real_city.pkl"
    if f.exists() and not rebuild:
        return pickle.loads(f.read_bytes())
    bk = load_real_bookings()
    stays = np.arange(date_to_day(REAL_FIRST_STAY) - 364, date_to_day(REAL_LAST_STAY) + 1)
    stays = stays[stays >= date_to_day("2015-07-01")]
    cubes = {m: compute_cube(reconstruct_real(bk, m), stays, REAL_CAP) for m in ("fenced", "naive")}
    out = {"bookings": bk, "cubes": cubes, "stays": stays}
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out))
    return out
