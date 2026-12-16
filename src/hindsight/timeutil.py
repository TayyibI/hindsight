"""Day indexes and knowledge timestamps.

Every fact in Hindsight carries a ``known_ts``: the UTC instant the hotel's
systems recorded it. An agent rule that runs at 06:00 local time on day ``t`` may only
read facts with ``known_ts < run_ts(t)``. Timestamps are int64 nanoseconds since
the Unix epoch, in UTC, so comparisons are exact and DST-proof: local wall-clock
times are converted once, here, with the Europe/Dublin zone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TZ = "Europe/Dublin"
EPOCH_DAY = pd.Timestamp("2024-01-01")  # day index 0
NS_PER_HOUR = 3_600_000_000_000
RUN_HOUR = 6  # agent rules run at 06:00 local


def day_to_date(day) -> pd.DatetimeIndex | pd.Timestamp:
    return EPOCH_DAY + pd.to_timedelta(day, unit="D")


def date_to_day(date) -> np.ndarray | int:
    d = pd.to_datetime(date)
    out = (d - EPOCH_DAY).days if isinstance(d, pd.Timestamp) else np.asarray(pd.to_timedelta(d - EPOCH_DAY).days if isinstance(d, pd.DatetimeIndex) else (d - EPOCH_DAY).dt.days)
    return out


def local_ts(day, hours) -> np.ndarray:
    """UTC ns for local wall-clock ``hours`` (float, may exceed 24) on day index ``day``.

    Nonexistent/ambiguous local times around DST shifts are resolved forward/earliest,
    which is what a PMS clock does in practice.
    """
    day = np.atleast_1d(np.asarray(day))
    hours = np.broadcast_to(np.asarray(hours, dtype=float), day.shape)
    naive = EPOCH_DAY + pd.to_timedelta(day, unit="D") + pd.to_timedelta(hours, unit="h")
    loc = pd.DatetimeIndex(naive).tz_localize(TZ, nonexistent="shift_forward", ambiguous=False)
    return loc.tz_convert("UTC").as_unit("ns").asi8.copy()


def run_ts(day) -> np.ndarray:
    """The instant a 06:00-local agent rule run starts on day index ``day``."""
    return local_ts(day, RUN_HOUR)


def fmt_ts(ns: int) -> str:
    return pd.Timestamp(int(ns), tz="UTC").tz_convert(TZ).strftime("%a %d %b %Y %H:%M %Z")
