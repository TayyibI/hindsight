"""The DuckDB drill-down queries and the vectorised cube are two implementations of
the same fence; they must agree cell by cell."""
import numpy as np
import pytest

from hindsight import data
from hindsight.sql import Fenced


@pytest.fixture(scope="module")
def S():
    return data.synthetic()


def test_sql_matches_cube(S):
    w, cube = S["world"], S["cubes"]["fenced"]
    f = Fenced(S["tables"], int(w.stays[0]))
    rng = np.random.default_rng(3)
    lo = int(np.searchsorted(w.stays, 640))
    for _ in range(150):
        j = int(rng.integers(lo, len(w.stays) - 1)); L = int(rng.integers(0, 90))
        v = f.explain(int(w.stays[j]), int(w.stays[j] - L))["values"]
        for k in ("otb_rooms", "cxl_7d", "group_block_rooms", "own_rate", "comp_median", "comp_min"):
            a, b = v[k], cube.m[k][j, L]
            assert (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b), (k, j, L, a, b)
