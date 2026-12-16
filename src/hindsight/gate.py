"""Measure what an approval gate would check for one agent rule on the real bookings, and save it.

    python -m hindsight.gate            # writes reports/gate_real.json

Everything here is measured on this machine from a real run: quality (honest vs naive hit rate),
model calls and tokens (read from the compiler's logged usage), and wall-clock time per replay.
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import time

import numpy as np

from . import data, service
from .replay import precision_ci, replay
from .rules import Rule, validate
from .timeutil import date_to_day

RULE = "Flag dates 7 to 45 days out that are already over 85% on the books."
EXAMPLE = ("2016-11-05", "2016-09-28")  # (stay date, morning it was looked at)
REPEATS = 20


def _hidden_share(H, lead: int, first_stay: str = "2016-08-01") -> float:
    """Share of rooms on the books `lead` days out that today's data no longer shows."""
    f, n = H["fenced"].cube, H["naive"].cube
    ok = f.stays >= date_to_day(first_stay)
    a, b = f.m["otb_rooms"][ok, lead].sum(), n.m["otb_rooms"][ok, lead].sum()
    return float((a - b) / a)


def main():
    H = service.hotels()["real"]
    bk = data.real()["bookings"]
    c = service.compiler().compile(RULE)
    rule = validate(Rule.model_validate(c["rule"]), H["fenced"].cube.available).rule

    out = {"rule": RULE, "hotel": H["fenced"].name, "bookings": int(len(bk)),
           "cancelled_or_no_show_share": round(float(bk.is_canceled.mean()), 3)}
    for mode in ("fenced", "naive"):
        _, ep, s = replay(rule, H[mode], False)
        s["precision_ci95"] = precision_ci(ep)
        out[mode] = {k: s[k] for k in ("mornings", "episodes", "hits", "precision", "precision_ci95")}

    # Latency: wall-clock for one full-year replay of the rule (fenced), data already in memory.
    times = []
    for _ in range(REPEATS):
        t = time.perf_counter()
        replay(rule, H["fenced"], False)
        times.append(time.perf_counter() - t)
    out["latency_per_replay_ms"] = {"median": round(1000 * statistics.median(times), 1),
                                    "max": round(1000 * max(times), 1), "repeats": REPEATS,
                                    "machine": f"{platform.machine()}, {os.cpu_count()} CPU cores"}

    # Cost: the replay makes no model calls; the one-off compile is a single logged call.
    out["model_calls_per_replay"] = 0
    out["compile"] = {"model": c.get("model"), "calls": 1, "tokens": c.get("usage")}

    out["hidden_rooms_share"] = {"lead_30": round(_hidden_share(H, 30), 3),
                                 "lead_60": round(_hidden_share(H, 60), 3), "stays_from": "2016-08-01"}

    # One morning, opened up.
    stay, run = (date_to_day(x) for x in EXAMPLE)
    L = stay - run
    f, n = H["fenced"].cube, H["naive"].cube
    j = int(np.where(f.stays == stay)[0][0])
    born = bk[(bk.arrival_day <= stay) & (bk.arrival_day + bk.nights > stay) & (bk.booked_day < run)]
    on_books = born[~((born.status != "Check-Out") & (born.status_day < run))]
    out["example"] = {
        "stay_date": EXAMPLE[0], "seen_on": EXAMPLE[1], "lead_days": int(L),
        "occ_seen_then_pct": round(100 * f.m["otb_rooms"][j, L] / f.cap, 1),
        "occ_naive_pct": round(100 * n.m["otb_rooms"][j, L] / n.cap, 1),
        "occ_final_pct": round(float(H["fenced"].final_occ_pct[j]), 1),  # what the grader scores against
        "rooms_on_books": int(len(on_books)),
        "later_cancelled": int((on_books.status == "Canceled").sum()),
        "later_no_show": int((on_books.status == "No-Show").sum()),
    }
    p = data.ROOT / "reports" / "gate_real.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
