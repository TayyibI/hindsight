"""Everything the demo shows for one agent rule, as plain JSON."""
from __future__ import annotations

import time
from functools import lru_cache

import numpy as np
import pandas as pd

from . import data
from .compiler import Compiler, parse_rule
from .replay import mask, make_real_hotel, make_synthetic_hotel, precision_ci, replay, tighten
from .rules import Rule, validate
from .timeutil import date_to_day, day_to_date


@lru_cache(maxsize=1)
def hotels():
    S, Rd = data.synthetic(), data.real()
    return {
        "sim": {"fenced": make_synthetic_hotel(S, "fenced"), "naive": make_synthetic_hotel(S, "naive"), "S": S},
        "real": {"fenced": make_real_hotel(Rd, "fenced"), "naive": make_real_hotel(Rd, "naive")},
    }


@lru_cache(maxsize=1)
def compiler():
    return Compiler(cache_dir=data.ROOT / "reports" / "cache" / "compiler")


@lru_cache(maxsize=1)
def fenced_sql():
    from .sql import Fenced
    S = hotels()["sim"]["S"]
    return Fenced(S["tables"], int(S["world"].stays[0]))


def _d(day) -> str:
    return str(day_to_date(int(day)).date())


def compile_flow(sentence: str, hotel: str = "sim") -> dict:
    out = compiler().compile(sentence)
    res = {"sentence": sentence, "status": out.get("status"), "ambiguities": out.get("ambiguities", []),
           "reason": out.get("reason", ""), "model": out.get("model"), "usage": out.get("usage")}
    try:
        rule = parse_rule(out)
    except Exception as e:
        res.update(status="error", reason=f"The compiled rule did not parse: {e}")
        return res
    if rule is None:
        return res
    v = validate(rule, hotels()[hotel]["fenced"].cube.available,
                 "the real Lisbon hotel" if hotel == "real" else "the simulated hotel")
    res.update(rule=rule.model_dump(), rule_text=rule.text(), valid=v.ok, errors=v.errors, warnings=v.warnings,
               injected=v.injected, final_rule=v.rule.model_dump() if v.rule else None,
               final_text=v.rule.text() if v.rule else None)
    return res


def _episodes(ep: pd.DataFrame) -> list[dict]:
    keep = [c for c in ("j", "lead", "stay_day", "run_day", "delta", "lines", "grade", "hit", "truth_eur", "truth_se",
                        "proxy_eur", "proxy_naive_eur", "open_rooms", "otb_rooms", "own_rate", "comp_median",
                        "final_occ_pct", "stly_final_occ_pct") if c in ep]
    out = ep[keep].copy()
    out["stay_date"] = [_d(x) for x in out.stay_day]
    out["run_date"] = [_d(x) for x in out.run_day]
    return out.replace({np.nan: None}).to_dict("records")


def replay_flow(rule_dict: dict, hotel: str = "sim") -> dict:
    H = hotels()[hotel]
    rule = Rule.model_validate(rule_dict)
    v = validate(rule, H["fenced"].cube.available)
    if not v.ok:
        return {"ok": False, "errors": v.errors}
    r = v.rule
    with_truth = hotel == "sim"
    df, ep, s = replay(r, H["fenced"], with_truth)
    # Latency: time 20 full-year replays now, on this machine, and report the median.
    times = []
    for _ in range(20):
        t = time.perf_counter()
        replay(r, H["fenced"], False)
        times.append(1000 * (time.perf_counter() - t))
    replay_ms = float(np.median(times))
    dfn, epn, sn = replay(r, H["naive"], with_truth)
    s["precision_ci95"], sn["precision_ci95"] = precision_ci(ep), precision_ci(epn)
    per_day = df.groupby("run_day").size() if len(df) else pd.Series(dtype=int)
    w0, w1 = H["fenced"].window
    timeline = [{"run_date": _d(d), "lines": int(per_day.get(d, 0))} for d in range(w0, w1 + 1)]
    out = {"ok": True, "hotel": H["fenced"].name, "rule_text": r.text(), "fenced": s, "naive": sn,
           "episodes": _episodes(ep) if len(ep) else [], "timeline": timeline,
           "window": [_d(w0), _d(w1)], "replay_ms": round(replay_ms, 1), "replay_ms_runs": 20, "model_calls_per_replay": 0}
    if len(ep) and "proxy_eur" in ep:
        a, b = float(ep.proxy_eur.sum()), float(ep.proxy_naive_eur.sum())
        out["estimate_range"] = [round(min(a, b)), round(max(a, b))]
    # Tighten on the first eight months; judge on the last four.
    train = (w0, w0 + (w1 - w0) * 2 // 3)
    test = (train[1] + 1, w1)
    tight, added = tighten(r, H["fenced"], train)
    _, ep_o, s_o = replay(r, H["fenced"], with_truth, window=test)
    _, ep_t, s_t = replay(tight, H["fenced"], with_truth, window=test)
    out["tighten"] = {"guards": added, "train": [_d(train[0]), _d(train[1])], "test": [_d(test[0]), _d(test[1])],
                      "original": s_o, "tightened": s_t, "rule_text": tight.text()}
    return out


def drill(stay_day: int, run_day: int) -> dict:
    H = hotels()["sim"]["fenced"]
    e = fenced_sql().explain(stay_day, run_day)
    j, L = H.j(stay_day), int(stay_day - run_day)
    S = hotels()["sim"]["S"]
    snap = S["hist"]["snap"][j]
    rate_hist = S["hist"]["rate_hist"][j]
    later = [{"days_out": int(x), "otb_rooms": float(snap[x]), "own_rate": float(rate_hist[x]) if not np.isnan(rate_hist[x]) else None}
             for x in range(L, -1, -1)]
    naive = hotels()["sim"]["naive"].cube.m
    return {"stay_date": _d(stay_day), "run_date": _d(run_day), "days_out": L, "cutoff": e["cutoff"],
            "values": e["values"], "naive_values": {k: float(naive[k][j, L]) for k in ("otb_rooms", "own_rate", "comp_median") if k in naive},
            "queries": [{"name": q["name"], "sql": q["sql"], "result": q["result"].astype(str).to_dict("records")} for q in e["queries"]],
            "what_happened_next": later, "scenarios": [s for s in S["world"].scenarios if s["stay_day"] == stay_day]}


def drill_real(rule_dict: dict, stay_day: int, run_day: int) -> dict:
    """One 06:00 run on the real bookings: what the rule could see, what it decided, and what happened."""
    H = hotels()["real"]
    rule = validate(Rule.model_validate(rule_dict), H["fenced"].cube.available).rule
    f, n = H["fenced"], H["naive"]
    j = int(np.where(f.cube.stays == stay_day)[0][0])
    L = int(stay_day - run_day)
    bk = data.real()["bookings"]
    staying = bk[(bk.arrival_day <= stay_day) & (bk.arrival_day + bk.nights > stay_day)]
    known = staying[staying.booked_day < run_day]                     # booked by the end of an earlier day
    gone_before = (known.status != "Check-Out") & (known.status_day < run_day)
    on_books = known[~gone_before]
    otb = float(f.cube.m["otb_rooms"][j, L]); otb_n = float(n.cube.m["otb_rooms"][j, L])
    cond = [c.text() for c in rule.conditions]
    return {
        "run_date": _d(run_day), "stay_date": _d(stay_day), "lead": L, "cap": int(f.cube.cap),
        "seen": {"rooms": int(otb), "pct": round(100 * otb / f.cube.cap, 1),
                 "bookings": int(len(on_books)), "newest_booking": _d(int(on_books.booked_day.max())) if len(on_books) else None,
                 "booked_later_ignored": int((staying.booked_day >= run_day).sum())},
        "conditions": cond, "decision": "alert" if mask(rule, f.cube, f.window)[j, L] else "no alert",
        "naive": {"rooms": int(otb_n), "pct": round(100 * otb_n / n.cube.cap, 1),
                  "later_cancelled": int((on_books.status == "Canceled").sum()),
                  "later_no_show": int((on_books.status == "No-Show").sum()),
                  "decision": "alert" if mask(rule, n.cube, n.window)[j, L] else "no alert"},
        "final_pct": round(float(f.final_occ_pct[j]), 1),
    }
