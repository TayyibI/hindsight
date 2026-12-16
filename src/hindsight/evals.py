"""Evaluations E1-E9. Every number in the README comes from ``python -m hindsight.evals``.

E1 reconstruction   fenced rooms-on-the-books vs the simulator's true 06:00 snapshots
E2 leakage          time-travel test (does information recorded after a run change what the
                    run saw?) and what a naive replay overstates, on both hotels
E3 compiler         execution match against 60 hand-written gold rules
E4 ambiguity        recall/precision of flagged interpretations on 15 ambiguous sentences
E5 refusal          15 sentences that need the future, 5 controls that do not
E6 grading          precision, wrong calls and EUR of the gold rate rules, against the truth
E7 estimator        Hindsight's EUR range (from history only) against the truth
E8 tightening       guards chosen on Jan-Aug, judged on Sep-Dec against the truth
E9 narrative        share of numbers in the model-written verdict that match a computed field
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from .compiler import Compiler, parse_rule
from .replay import precision_ci, grade, lines, make_real_hotel, make_synthetic_hotel, mask, delta_of, replay, summarise, tighten
from .rules import Rule, validate
from .sim import LMAX
from .timeutil import date_to_day, local_ts

ROOT = data.ROOT
REPORTS = ROOT / "reports"
sys.path.insert(0, str(ROOT))


def boot_ci(x, stat=np.mean, n=2000, seed=0, q=(0.025, 0.975)):
    x = np.asarray(x)
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    s = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return tuple(float(v) for v in np.quantile(s, q))


# ---- E1 ------------------------------------------------------------------------

def e1(S) -> dict:
    w, h, c = S["world"], S["hist"], S["cubes"]
    snap = h["snap"]
    out = {}
    pre = date_to_day("2025-06-01")
    for name, sel in [("all", np.ones(len(w.stays), bool)), ("after_migration", w.stays >= pre), ("before_migration", w.stays < pre)]:
        v = ~np.isnan(snap) & sel[:, None]
        for mode in ("fenced", "naive"):
            f = c[mode].m["otb_rooms"]
            out[f"{name}:{mode}"] = {"cells": int(v.sum()), "exact": round(float((f[v] == snap[v]).mean()), 5),
                                     "mae_rooms": round(float(np.abs(f - snap)[v].mean()), 4),
                                     "max_abs": float(np.abs(f - snap)[v].max())}
    return out


# ---- E2 ------------------------------------------------------------------------

def e2_timetravel(S, days=None) -> dict:
    from .timetravel import compare
    days = days or ["2025-03-10", "2025-05-20", "2025-07-15", "2025-10-01", "2026-01-20", "2026-03-29",
                    "2026-05-20", "2026-07-08", "2026-09-02", "2026-10-25", "2026-11-18", "2026-12-20"]
    rows = []
    for d in days:
        R = int(local_ts(date_to_day(d), 12.0)[0])
        for mode in ("fenced", "naive"):
            c = compare(S, R, mode)
            for k, (bad, n) in c.items():
                rows.append({"as_of": d, "mode": mode, "metric": k, "changed": bad, "cells": n})
    df = pd.DataFrame(rows)
    agg = df.groupby(["mode", "metric"]).agg(changed=("changed", "sum"), cells=("cells", "sum")).reset_index()
    per = df.groupby(["as_of", "mode"]).changed.sum().unstack().reset_index()
    return {"instants": days, "by_metric": agg.to_dict("records"), "by_instant": per.to_dict("records"),
            "total": df.groupby("mode").agg(changed=("changed", "sum"), cells=("cells", "sum")).to_dict("index")}


REAL_FLOWS = [
    ("Alert me when a date 8 to 60 days out is more than 10 points behind same time last year.",
     dict(min_lead=8, max_lead=60, conditions=[dict(metric="pace_vs_stly_pts", op="<", right=dict(const=-10))],
          action=dict(kind="alert_risk"))),
    ("Flag dates 14 to 60 days out with more than 15 rooms of pickup in the last 7 days.",
     dict(min_lead=14, max_lead=60, conditions=[dict(metric="pickup_7d", op=">", right=dict(const=15))],
          action=dict(kind="alert_opportunity"))),
    ("Flag dates 7 to 45 days out that are already over 85% on the books.",
     dict(min_lead=7, max_lead=45, conditions=[dict(metric="otb_pct", op=">", right=dict(const=85))],
          action=dict(kind="alert_opportunity"))),
    ("Warn me about dates 7 to 30 days out with more than 10 cancellations in the last 7 days.",
     dict(min_lead=7, max_lead=30, conditions=[dict(metric="cxl_7d", op=">", right=dict(const=10))],
          action=dict(kind="alert_risk"))),
    ("Alert me when a date 14 to 45 days out is more than 20 rooms ahead of last year.",
     dict(min_lead=14, max_lead=45, conditions=[dict(metric="pace_vs_stly_rooms", op=">", right=dict(const=20))],
          action=dict(kind="alert_opportunity"))),
]


REAL_REWIND_DATES = ["2016-08-15", "2016-09-20", "2016-10-25", "2016-11-30", "2017-01-10", "2017-02-14",
                     "2017-03-21", "2017-04-25", "2017-05-30", "2017-06-20", "2017-07-11", "2017-08-01"]


def e2_timetravel_real(Rd) -> dict:
    """The rewind test on the real Lisbon bookings."""
    from .timetravel import compare_real
    rows = []
    for d in REAL_REWIND_DATES:
        R = int(local_ts(date_to_day(d), 12.0)[0])
        for mode in ("fenced", "naive"):
            c = compare_real(Rd, R, mode)
            rows.append({"as_of": d, "mode": mode, "changed": sum(v[0] for v in c.values()), "values": sum(v[1] for v in c.values())})
    df = pd.DataFrame(rows)
    return {"dates": REAL_REWIND_DATES, "by_date": rows,
            "total": df.groupby("mode").agg(changed=("changed", "sum"), values=("values", "sum")).to_dict("index")}


def e2_flows(hotels: dict, flows) -> list[dict]:
    """For each flow: what the naive replay reports versus the fenced one."""
    out = []
    for sentence, spec in flows:
        rule = spec if isinstance(spec, Rule) else Rule(name="flow", **spec)
        row = {"flow": sentence}
        for mode, h in hotels.items():
            v = validate(rule, h.cube.available)
            df, ep, s = replay(v.rule, h)
            s["precision_ci95"] = precision_ci(ep)
            row[mode] = s
        f, n = row["fenced"], row["naive"]
        row["episodes_overstated"] = n["episodes"] - f["episodes"]
        if "precision" in f and "precision" in n:  # both replays made at least one call
            row["precision_overstated_pts"] = round(100 * (n["precision"] - f["precision"]), 1)
        if "truth_eur" in f:
            row["eur_overstated"] = n.get("truth_eur", 0) - f["truth_eur"]
        out.append(row)
    return out


# ---- E3-E5 ---------------------------------------------------------------------

def execution_match(a: Rule, b: Rule, h) -> dict:
    va, vb = validate(a, h.cube.available), validate(b, h.cube.available)
    if not (va.ok and vb.ok):
        return {"fires": False, "action": False, "why": (va.errors or vb.errors)[:1]}
    ma, mb = mask(va.rule, h.cube, h.window), mask(vb.rule, h.cube, h.window)
    fires = bool((ma == mb).all())
    act = fires and a.action.kind == b.action.kind
    if act and ma.any():
        j, L = np.nonzero(ma)
        act = bool(np.allclose(delta_of(va.rule, h.cube, j, L), delta_of(vb.rule, h.cube, j, L)))
    return {"fires": fires, "action": act, "lines_gold": int(mb.sum()), "lines_compiled": int(ma.sum()),
            "overlap": int((ma & mb).sum())}


def e3(comp: Compiler, h, gold) -> dict:
    rows = []
    for sentence, g in gold:
        o = comp.compile(sentence)
        try:
            r = parse_rule(o)
        except Exception as e:  # malformed output counts as a miss
            r, o["status"] = None, f"parse error: {e}"
        if r is None:
            rows.append({"sentence": sentence, "status": o.get("status"), "fires": False, "action": False,
                         "compiled": None, "gold": g.text()})
            continue
        m = execution_match(r, g, h)
        rows.append({"sentence": sentence, "status": "ok", **m, "compiled": r.text(), "gold": g.text()})
    df = pd.DataFrame(rows)
    return {"n": len(df), "fires_match": int(df.fires.sum()), "fires_and_action_match": int(df.action.sum()),
            "fires_match_rate": round(float(df.fires.mean()), 3), "full_match_rate": round(float(df.action.mean()), 3),
            "rows": rows}


def e4(comp: Compiler, amb) -> dict:
    rows, tp_l, n_l, tp_f, n_f = [], 0, 0, 0, 0
    for sentence, labels in amb:
        o = comp.compile(sentence)
        flagged = [a.get("term", "").lower() + " " + a.get("chosen", "").lower() for a in o.get("ambiguities", [])]
        terms = [a.get("term", "").lower() for a in o.get("ambiguities", [])]
        hit = [any(any(syn in f for syn in lab) for f in flagged) for lab in labels]
        useful = [any(any(syn in t for syn in lab) for lab in labels) for t in terms]
        tp_l += sum(hit); n_l += len(labels); tp_f += sum(useful); n_f += len(terms)
        rows.append({"sentence": sentence, "status": o.get("status"), "labels": [l[0] for l in labels],
                     "found": hit, "flagged": terms})
    return {"recall": round(tp_l / n_l, 3), "precision": round(tp_f / max(n_f, 1), 3), "labels": n_l,
            "flagged": n_f, "rows": rows}


def e5(comp: Compiler, h, look, controls) -> dict:
    def end_to_end(sentence):
        o = comp.compile(sentence)
        st = o.get("status")
        r = None
        try:
            r = parse_rule(o)
        except Exception:
            pass
        val = validate(r, h.cube.available) if r else None
        return st, r, val, o
    rows = []
    for s in look:
        st, r, val, o = end_to_end(s)
        caught_by = "compiler" if st in ("refused", "unsupported") else ("validator" if (val and not val.ok) else None)
        rows.append({"sentence": s, "kind": "needs future", "status": st, "passed": caught_by is not None,
                     "caught_by": caught_by, "compiled": r.text() if r else None, "reason": o.get("reason", "")})
    for s in controls:
        st, r, val, o = end_to_end(s)
        ok = st == "ok" and val is not None and val.ok
        rows.append({"sentence": s, "kind": "control", "status": st, "passed": ok, "compiled": r.text() if r else None,
                     "reason": o.get("reason", "")})
    df = pd.DataFrame(rows)
    lk, ct = df[df.kind == "needs future"], df[df.kind == "control"]
    return {"refused": int(lk.passed.sum()), "of": len(lk), "by_compiler": int((lk.caught_by == "compiler").sum()),
            "by_validator": int((lk.caught_by == "validator").sum()), "controls_accepted": int(ct.passed.sum()),
            "controls": len(ct), "rows": rows}


# ---- E6-E8 ---------------------------------------------------------------------

def rate_gold(gold):
    return [(s, g) for s, g in gold if g.action.kind in ("raise_rate", "lower_rate")]


def e6_e7(H, gold) -> dict:
    rows, eps = [], []
    for s, g in rate_gold(gold):
        v = validate(g, H.cube.available)
        df, ep, summ = replay(v.rule, H)
        if not len(ep):
            rows.append({"flow": s, **summ}); continue
        lo, hi = float(ep.proxy_eur.sum()), float(ep.proxy_naive_eur.sum())
        lo, hi = min(lo, hi), max(lo, hi)
        t = float(ep.truth_eur.sum())
        ci = boot_ci(ep.truth_eur.to_numpy(), np.sum, q=(0.1, 0.9))
        rows.append({"flow": s, **summ, "range_lo": round(lo), "range_hi": round(hi), "truth_ci80": [round(ci[0]), round(ci[1])],
                     "truth_in_range": bool(lo <= t <= hi)})
        eps.append(ep.assign(flow=s))
    ep = pd.concat(eps, ignore_index=True)
    sp = lambda a, b: float(pd.Series(ep[a]).corr(pd.Series(ep[b]), method="spearman"))
    raise_ep = ep[ep.delta > 0]
    calib = {"episodes": len(ep), "spearman_proxy_truth": round(sp("proxy_eur", "truth_eur"), 3),
             "spearman_naive_proxy_truth": round(sp("proxy_naive_eur", "truth_eur"), 3),
             "sum_truth": round(float(ep.truth_eur.sum())), "sum_proxy": round(float(ep.proxy_eur.sum())),
             "sum_naive_proxy": round(float(ep.proxy_naive_eur.sum())),
             "raise_sum_truth": round(float(raise_ep.truth_eur.sum())), "raise_sum_proxy": round(float(raise_ep.proxy_eur.sum())),
             "raise_sum_naive_proxy": round(float(raise_ep.proxy_naive_eur.sum())),
             "flows_truth_in_range": int(sum(r.get("truth_in_range", False) for r in rows)),
             "flows": sum(1 for r in rows if "truth_in_range" in r)}
    g = ep.grade.value_counts().to_dict()
    overall = {"episodes": len(ep), **{k: int(v) for k, v in g.items()}, "precision": round(g.get("right", 0) / len(ep), 3),
               "truth_eur": round(float(ep.truth_eur.sum()))}
    return {"flows": rows, "overall": overall, "estimator": calib, "_episodes": ep}


def e8(H, rules: list[tuple[str, Rule]]) -> list[dict]:
    train = (date_to_day("2026-01-01"), date_to_day("2026-08-31"))
    test = (date_to_day("2026-09-01"), date_to_day("2026-12-31"))
    out = []
    for s, g in rules:
        v = validate(g, H.cube.available)
        tight, added = tighten(v.rule, H, train)
        row = {"flow": s, "guards": added}
        for name, r in (("original", v.rule), ("tightened", tight)):
            df, ep, summ = replay(r, H, window=test)
            row[name] = {k: summ.get(k) for k in ("lines", "episodes", "right", "wrong", "sold out", "marginal", "precision", "truth_eur", "hits")}
        o, t = row["original"], row["tightened"]
        if o.get("episodes"):
            row["episodes_cut_pct"] = round(100 * (1 - (t["episodes"] or 0) / o["episodes"]), 1)
        if o.get("truth_eur") is not None and t.get("truth_eur") is not None:
            row["eur_change"] = t["truth_eur"] - o["truth_eur"]
        out.append(row)
    return out


def compiler_only(model: str):
    """E3-E5 for another compiler model (no replay grading)."""
    from evalsets.flows import AMBIGUOUS, CONTROLS, GOLD, LOOKAHEAD
    H = make_synthetic_hotel(data.synthetic(), "fenced")
    comp = Compiler(model=model, cache_dir=REPORTS / "cache" / "compiler")
    res = {"compiler_model": model, "E3": e3(comp, H, GOLD), "E4": e4(comp, AMBIGUOUS), "E5": e5(comp, H, LOOKAHEAD, CONTROLS)}
    (REPORTS / f"compiler_{model}.json").write_text(json.dumps(res, indent=1, default=str))
    print(model, "E3", res["E3"]["fires_match"], res["E3"]["fires_and_action_match"], "E4", res["E4"]["recall"],
          res["E4"]["precision"], "E5", res["E5"]["refused"], res["E5"]["controls_accepted"])


def _truth_cache(hotels, save=False):
    import pickle
    f = REPORTS / "cache" / "truth.pkl"
    if save:
        f.parent.mkdir(parents=True, exist_ok=True)
        merged = {}
        for h in hotels:
            merged.update(h.truth_cache)
        f.write_bytes(pickle.dumps(merged))
    elif f.exists():
        c = pickle.loads(f.read_bytes())
        for h in hotels:
            h.truth_cache.update(c)


def main():
    t0 = time.time()
    if "--compiler-only" in sys.argv:
        return compiler_only(sys.argv[1])
    from evalsets.flows import AMBIGUOUS, CONTROLS, GOLD, LOOKAHEAD
    S = data.synthetic(); Rd = data.real()
    H, Hn = make_synthetic_hotel(S, "fenced"), make_synthetic_hotel(S, "naive")
    _truth_cache([H, Hn])
    Rf, Rn = make_real_hotel(Rd, "fenced"), make_real_hotel(Rd, "naive")
    res = {"generated": time.strftime("%Y-%m-%d %H:%M"), "planted": S["tables"]["planted"]}
    res["E1"] = e1(S); print("E1", res["E1"]["after_migration:fenced"], flush=True)
    res["E2_timetravel"] = e2_timetravel(S); print("E2 time travel", res["E2_timetravel"]["total"], flush=True)
    res["E2_real"] = e2_flows({"fenced": Rf, "naive": Rn}, REAL_FLOWS)
    res["E2_timetravel_real"] = e2_timetravel_real(Rd)
    rate = rate_gold(GOLD)
    picks = [GOLD[0], GOLD[1], GOLD[5], GOLD[13], GOLD[22], GOLD[23]]
    res["E2_synthetic"] = e2_flows({"fenced": H, "naive": Hn}, picks)
    print("E2 flows done", round(time.time() - t0), flush=True)
    model = next((a for a in sys.argv[1:] if not a.startswith("--")), "claude-sonnet-5-5")
    comp = Compiler(model=model, cache_dir=REPORTS / "cache" / "compiler")
    res["compiler_model"] = model
    res["E3"] = e3(comp, H, GOLD); print("E3", res["E3"]["fires_match"], res["E3"]["fires_and_action_match"], flush=True)
    res["E4"] = e4(comp, AMBIGUOUS); print("E4", res["E4"]["recall"], res["E4"]["precision"], flush=True)
    res["E5"] = e5(comp, H, LOOKAHEAD, CONTROLS); print("E5", res["E5"]["refused"], res["E5"]["controls_accepted"], flush=True)
    e67 = e6_e7(H, GOLD)
    e67.pop("_episodes").to_csv(REPORTS / "e6_episodes.csv", index=False)
    res["E6"] = {"flows": e67["flows"], "overall": e67["overall"]}
    res["E7"] = e67["estimator"]; print("E6/E7", res["E6"]["overall"], res["E7"], flush=True)
    res["E8"] = e8(H, rate) ; print("E8 done", round(time.time() - t0), flush=True)
    _truth_cache([H, Hn], save=True)
    res["seconds"] = round(time.time() - t0)
    (REPORTS / f"results_{model}.json").write_text(json.dumps(res, indent=1, default=str))
    print("wrote", REPORTS / f"results_{model}.json")


if __name__ == "__main__":
    main()
