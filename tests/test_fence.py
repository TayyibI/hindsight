import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from hindsight import data
from hindsight.fence import _active
from hindsight.rules import Action, Condition, Operand, Rule, validate
from hindsight.timetravel import compare
from hindsight.timeutil import date_to_day, local_ts, run_ts


@given(st.lists(st.tuples(st.integers(0, 1000), st.integers(1, 500), st.booleans(), st.integers(1, 5)), max_size=60),
       st.lists(st.integers(0, 1600), min_size=1, max_size=30))
@settings(max_examples=300, deadline=None)
def test_active_matches_brute_force(rows, instants):
    INF = np.iinfo(np.int64).max
    start = np.array([r[0] for r in rows], np.int64)
    end = np.array([r[0] + r[1] if r[2] else INF for r in rows], np.int64)
    w = np.array([float(r[3]) for r in rows])
    R = np.array(instants, np.int64)
    brute = np.array([sum(1 for s, e in zip(start, end) if s < x <= e) for x in R])
    brute_w = np.array([sum(ww for s, e, ww in zip(start, end, w) if s < x <= e) for x in R])
    assert (_active(start, end, R) == brute).all()
    assert np.allclose(_active(start, end, R, w) if len(rows) else 0, brute_w)


def test_run_is_0600_local_across_dst():
    for d in ("2026-03-28", "2026-03-29", "2026-03-30", "2026-10-24", "2026-10-25", "2026-10-26"):
        ts = run_ts(date_to_day(d))[0]
        import pandas as pd
        assert pd.Timestamp(int(ts), tz="UTC").tz_convert("Europe/Dublin").hour == 6


@pytest.fixture(scope="module")
def S():
    return data.synthetic()


def test_late_shops_are_not_used_by_the_run_they_missed(S):
    t, cube = S["tables"], S["cubes"]["fenced"]
    for night in t["planted"]["late_shop_nights"]:
        run = night + 1  # the batch for this night arrived at 06:20, after the run
        k = int(np.nonzero(t["shop_days"] == night)[0][0])
        assert t["shop_ts"][k] > run_ts(run)[0]
        j = int(np.searchsorted(cube.stays, run + 5)); L = int(cube.stays[j] - run)
        assert cube.shop_batch[j, L] == k - 1
        assert cube.m["comp_shop_age_h"][j, L] > 24


def test_fence_reproduces_true_snapshots_after_migration(S):
    w, snap, f = S["world"], S["hist"]["snap"], S["cubes"]["fenced"].m["otb_rooms"]
    # every booking for these nights was made after the change log began
    sel = (w.stays >= date_to_day("2025-10-01"))[:, None] & ~np.isnan(snap)
    assert (f[sel] == snap[sel]).all()


@pytest.mark.parametrize("day", ["2026-02-11", "2026-10-25"])
def test_nothing_recorded_later_changes_a_fenced_run(S, day):
    c = compare(S, int(local_ts(date_to_day(day), 12.0)[0]), "fenced")
    assert all(bad == 0 for bad, _ in c.values()), {k: v for k, v in c.items() if v[0]}


def test_naive_mode_does_leak(S):
    c = compare(S, int(local_ts(date_to_day("2026-06-01"), 12.0)[0]), "naive")
    assert c["otb_rooms"][0] > 0 and c["own_rate"][0] > 0


def test_validator_refuses_future_and_injects_freshness(S):
    avail = S["cubes"]["fenced"].available
    bad = Rule(name="x", conditions=[Condition(metric="final_occupancy_pct", op=">", right=Operand(const=95))],
               action=Action(kind="alert_opportunity"))
    v = validate(bad, avail)
    assert not v.ok and "future" in v.errors[0]
    ok = Rule(name="y", conditions=[Condition(metric="own_rate", op="<", right=Operand(metric="comp_median"))],
              action=Action(kind="raise_rate", amount_type="abs", amount=10))
    v = validate(ok, avail)
    assert v.ok and any(c.metric == "comp_shop_age_h" for c in v.rule.conditions)


def test_real_hotel_refuses_rates():
    R = data.real()
    rule = Rule(name="z", conditions=[Condition(metric="own_rate", op="<", right=Operand(const=100))],
                action=Action(kind="raise_rate", amount_type="abs", amount=10))
    v = validate(rule, R["cubes"]["fenced"].available, "the real hotel")
    assert not v.ok


def test_real_bookings_rewind_cleanly():
    """On the real Lisbon data, nothing recorded later changes what a fenced run saw."""
    from hindsight.timetravel import compare_real
    Rd = data.real()
    R = int(local_ts(date_to_day("2017-02-14"), 12.0)[0])
    fenced = compare_real(Rd, R, "fenced")
    naive = compare_real(Rd, R, "naive")
    assert all(bad == 0 for bad, _ in fenced.values())
    assert naive["otb_rooms"][0] > 0
