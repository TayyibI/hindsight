"""The fenced queries, written out in SQL and run in DuckDB.

This is a second, independent implementation of the fence for the drill-down: when
someone clicks a flagged date, they see the exact queries that produced each number
for that 06:00 run, with the knowledge cutoff as a parameter, and the values they
return. ``tests/test_sql.py`` checks they agree with the vectorised cube.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from .timeutil import fmt_ts, local_ts

Q_ROOMS = """-- Rooms on the books for stay {stay} as the {run} run saw them
WITH status_change AS (          -- when each cancellation / no-show was keyed in
  SELECT res_id, min(known_ts) AS ts FROM change_log WHERE field = 'status' GROUP BY res_id
)
SELECT
  count(*) FILTER (WHERE r.booked_ts < $cutoff
                     AND coalesce(s.ts, r.fallback_gone_ts, 9223372036854775807) >= $cutoff) AS rooms_booked,
  count(*) FILTER (WHERE r.booked_ts < $cutoff AND r.booked_ts >= $cutoff_7d_ago
                     AND coalesce(s.ts, r.fallback_gone_ts, 9223372036854775807) >= $cutoff) AS booked_last_7d,
  count(*) FILTER (WHERE coalesce(s.ts, r.fallback_gone_ts) >= $cutoff_7d_ago
                     AND coalesce(s.ts, r.fallback_gone_ts) < $cutoff AND r.status = 'cancelled') AS cancelled_last_7d,
  count(*) FILTER (WHERE r.booked_ts >= $cutoff) AS ignored_booked_later,
  count(*) FILTER (WHERE r.booked_ts < $cutoff AND coalesce(s.ts, r.fallback_gone_ts) >= $cutoff) AS cancelled_later_still_counted
FROM reservations r LEFT JOIN status_change s USING (res_id)
WHERE r.stay_day = $stay_day"""

Q_BLOCKS = """-- Group blocks holding rooms at the cutoff
SELECT coalesce(sum(rooms), 0) AS block_rooms FROM blocks
WHERE stay_day = $stay_day AND created_ts < $cutoff AND released_ts >= $cutoff"""

Q_RATE = """-- Our rate: the RMS's last change before the cutoff (not today's BAR)
SELECT rate, set_ts FROM rate_log
WHERE stay_day = $stay_day AND set_ts < $cutoff ORDER BY set_ts DESC LIMIT 1"""

Q_SHOP = """-- Competitors: the last rate-shop batch that had *arrived* before the cutoff
WITH batch AS (SELECT max(batch_ts) AS ts FROM shop_batches WHERE batch_ts < $cutoff)
SELECT s.competitor, s.rate, s.batch_ts FROM shops s, batch
WHERE s.batch_ts = batch.ts AND s.stay_day = $stay_day ORDER BY s.rate"""


class Fenced:
    def __init__(self, tables: dict, first_stay: int):
        con = duckdb.connect()
        r = tables["reservations"].copy()
        r["fallback_gone_ts"] = np.where(r.status == "cancelled", local_ts(np.maximum(r.cancel_date_field, 0).to_numpy(), 23.99),
                                         np.where(r.status == "no_show", local_ts(r.stay_day.to_numpy() + 1, 3.0), 0))
        r.loc[~r.status.isin(["cancelled", "no_show"]), "fallback_gone_ts"] = None
        r = r[[c for c in r.columns if not c.startswith("_")]]  # never expose the simulator's ground truth
        con.register("reservations", r)
        con.register("change_log", tables["change_log"])
        con.register("rate_log", tables["rate_log"])
        b = tables["blocks"]
        con.register("blocks", b if len(b) else pd.DataFrame({"stay_day": [], "rooms": [], "created_ts": [], "released_ts": []}))
        sh, days, ts = tables["shops"], tables["shop_days"], tables["shop_ts"]
        k, j, c = np.nonzero(~np.isnan(sh))
        names = np.array(tables["comp_names"])
        long = pd.DataFrame({"batch_ts": ts[k], "stay_day": first_stay + j, "competitor": names[c], "rate": sh[k, j, c]})
        con.register("shops", long)
        con.register("shop_batches", pd.DataFrame({"batch_ts": ts}))
        self.con = con

    def explain(self, stay_day: int, run_day: int) -> dict:
        cut = int(local_ts(run_day, 6.0)[0]); cut7 = int(local_ts(run_day - 7, 6.0)[0])
        p = {"cutoff": cut, "cutoff_7d_ago": cut7, "stay_day": int(stay_day)}
        out = []
        for name, q, keys in (("rooms", Q_ROOMS, ("cutoff", "cutoff_7d_ago", "stay_day")),
                              ("blocks", Q_BLOCKS, ("cutoff", "stay_day")),
                              ("rate", Q_RATE, ("cutoff", "stay_day")), ("shop", Q_SHOP, ("cutoff", "stay_day"))):
            df = self.con.execute(q, {k: p[k] for k in keys}).df()
            out.append({"name": name, "sql": q.replace("{stay}", str(pd.Timestamp("2024-01-01") + pd.Timedelta(days=stay_day))[:10])
                        .replace("{run}", fmt_ts(cut)), "result": df})
        rooms = out[0]["result"].iloc[0]; blocks = float(out[1]["result"].iloc[0, 0])
        shop = out[3]["result"]
        vals = {"otb_rooms": float(rooms.rooms_booked) + blocks, "cxl_7d": float(rooms.cancelled_last_7d),
                "group_block_rooms": blocks,
                "own_rate": float(out[2]["result"].rate.iloc[0]) if len(out[2]["result"]) else np.nan,
                "comp_median": float(shop.rate.median()) if len(shop) else np.nan,
                "comp_min": float(shop.rate.min()) if len(shop) else np.nan,
                "shop_arrived": fmt_ts(int(shop.batch_ts.iloc[0])) if len(shop) else None,
                "ignored_booked_later": int(rooms.ignored_booked_later),
                "cancelled_later_still_counted": int(rooms.cancelled_later_still_counted)}
        return {"cutoff": fmt_ts(cut), "cutoff_ns": cut, "queries": out, "values": vals}
