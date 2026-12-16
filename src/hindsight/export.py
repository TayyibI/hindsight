"""Record a few agent rules end to end into a self-contained demo page, and run E9.

    python -m hindsight.export            # writes web/demo.html and reports/e9_narrative.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

from . import service
from .data import ROOT
from .narrate import narrate

# Every recorded rule runs on the real Lisbon bookings, so every number on the page is real.
DEMO_FLOWS = [
    ("real", "Flag dates 7 to 45 days out that are already over 85% on the books."),
    ("real", "For dates 60 to 120 days out, flag anything already above 30% on the books."),
    ("real", "Alert me if any date 15 to 45 days out is 8 points or more behind STLY."),
    ("real", "Flag dates that end up selling out where we're below the comp median."),
]


def _plain(s: dict) -> dict:
    out = {"mornings": s.get("mornings"), "dates_listed_in_total": s.get("lines"), "calls": s.get("episodes")}
    if s.get("precision") is not None:
        out["percent_of_calls_right"] = round(100 * s["precision"])
    for k, n in (("right", "right_calls_gaining_150_eur_or_more"), ("wrong", "wrong_calls_losing_50_eur_or_more"),
                 ("sold out", "calls_on_dates_already_sold_out"), ("hits", "calls_borne_out")):
        if s.get(k) is not None:
            out[n] = s[k]
    if s.get("truth_eur") is not None:
        out["expected_revenue_change_eur_if_every_call_was_acted_on"] = s["truth_eur"]
    return out


def facts_for(r: dict, c: dict) -> dict:
    f = {"flow": c["sentence"], "hotel": r["hotel"], "runs_at": "06:00", "honest_replay_at_0600": _plain(r["fenced"]),
         "what_a_naive_backtest_would_have_claimed": _plain(r["naive"])}
    fh, nh = r["fenced"], r["naive"]

    def direction(k):
        if fh.get(k) is None or nh.get(k) is None:
            return None
        return "same" if nh[k] == fh[k] else ("higher" if nh[k] > fh[k] else "lower")
    f["naive_backtest_compared_with_honest"] = {"percent_right_is": direction("precision"),
                                                "expected_revenue_is": direction("truth_eur")}
    if r.get("estimate_range"):
        f["estimate_from_history_alone_eur_range"] = r["estimate_range"]
    t = r["tighten"]
    f["tightened_version"] = {"guards_added": t["guards"], "judged_on_unseen_dates": f"{t['test'][0]} to {t['test'][1]}",
                              "as_written": _plain(t["original"]), "tightened": _plain(t["tightened"])}
    return f


def main():
    flows = []
    for hotel, s in DEMO_FLOWS:
        c = service.compile_flow(s, hotel)
        rec = {"sentence": s, "hotel": hotel, "compiled": c, "replay": None, "drills": {}}
        if c.get("status") == "ok" and c.get("valid"):
            r = service.replay_flow(c["rule"], hotel)
            if "--narrate" in sys.argv:  # the page doesn't show it; needs an API key
                r["verdict"] = narrate(facts_for(r, c))["text"]
            rec["replay"] = r
            if hotel == "sim":
                eps = r["episodes"]
                picks = []
                for g in ("right", "wrong", "sold out", "marginal"):
                    picks += [e for e in eps if e.get("grade") == g][:3]
                for e in picks:
                    d = service.drill(e["stay_day"], e["run_day"])
                    rec["drills"][e["stay_date"] + "|" + e["run_date"]] = d
        flows.append(rec)
        print("recorded", s[:50], flush=True)
    page = (ROOT / "web" / "index.html").read_text()
    blob = json.dumps({"flows": flows}, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else (int(o) if isinstance(o, np.integer) else float(o) if isinstance(o, np.floating) else str(o)))
    blob = blob.replace("</", "<\\/")
    (ROOT / "web" / "demo.html").write_text(page.replace("<script>\nconst STATIC", f"<script>window.HINDSIGHT_DATA = {blob};</script>\n<script>\nconst STATIC", 1))
    print("wrote web/demo.html", len(blob) // 1024, "KB")
    if "--e9" in sys.argv:
        e9()


def e9():
    """Narrate every gold rate rule's replay; count numbers that are not computed fields."""
    sys.path.insert(0, str(ROOT))
    from evalsets.flows import GOLD
    from .rules import validate
    rows = []
    for s, g in GOLD:
        if g.action.kind not in ("raise_rate", "lower_rate"):
            continue
        c = {"sentence": s}
        r = service.replay_flow(g.model_dump(), "sim")
        res = narrate(facts_for(r, c))
        rows.append({"flow": s, "first_clean": not res["attempts"][0]["ungrounded"], "fallback": res["fallback"],
                     "attempts": len(res["attempts"]), "ungrounded_first": res["attempts"][0]["ungrounded"], "text": res["text"],
                     "drafts": res["attempts"], "facts": facts_for(r, c)})
        print(len(rows), rows[-1]["first_clean"], flush=True)
    out = {"n": len(rows), "first_draft_clean": sum(r["first_clean"] for r in rows),
           "fallbacks": sum(r["fallback"] for r in rows), "rows": rows}
    (ROOT / "reports" / "e9_narrative.json").write_text(json.dumps(out, indent=1))
    print("E9", out["first_draft_clean"], "/", out["n"], "clean first time;", out["fallbacks"], "fallbacks")


if __name__ == "__main__":
    main()
