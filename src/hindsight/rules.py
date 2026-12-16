"""The rule language a plain-English agent rule compiles to, and its static validator.

A rule is deliberately small: a lead window, an optional weekday filter, a list of
conditions that must all hold, and one action. Each condition compares a metric
with a constant or with another metric (``right = scale * metric + const``), so
"more than EUR 15 below the comp median" is ``own_rate < 1.0 * comp_median - 15``
and "10% below" is ``own_rate < 0.9 * comp_median``.

The validator is the line the language model cannot cross. It refuses metrics
that are only known after the stay, refuses metrics this hotel's data cannot
replay honestly, and injects a freshness guard on any rule that reads rate shops.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

METRICS: dict[str, tuple[str, str]] = {
    "otb_rooms": ("Rooms on the books for the stay date (includes group blocks)", "rooms"),
    "otb_pct": ("Rooms on the books as % of rooms in the hotel", "%"),
    "pickup_7d": ("Change in rooms on the books over the last 7 days (net of cancellations)", "rooms"),
    "pickup_1d": ("Change in rooms on the books since yesterday's run", "rooms"),
    "stly_otb_rooms": ("Rooms on the books for the same weekday last year, same days before arrival", "rooms"),
    "stly_otb_pct": ("stly_otb_rooms as % of rooms in the hotel", "%"),
    "pace_vs_stly_rooms": ("otb_rooms minus stly_otb_rooms", "rooms"),
    "pace_vs_stly_pts": ("otb_pct minus stly_otb_pct", "pct points"),
    "cxl_7d": ("Cancellations for the stay date recorded in the last 7 days", "bookings"),
    "open_rooms": ("Rooms still sellable: rooms minus out-of-order minus rooms on the books", "rooms"),
    "ooo_rooms": ("Rooms out of order for the stay date, as recorded so far", "rooms"),
    "group_block_rooms": ("Rooms held by group blocks not yet picked up", "rooms"),
    "lead_days": ("Days until arrival (0 = tonight)", "days"),
    "stay_dow": ("Weekday of the stay date, 0 = Monday ... 6 = Sunday", "weekday"),
    "is_weekend": ("1 if the stay date is a Friday or Saturday night, else 0", "flag"),
    "ota_share_pct": ("Share of booked rooms that came through online travel agents", "%"),
    "adr_otb": ("Average rate of the bookings currently on the books", "EUR"),
    "own_rate": ("The hotel's current public rate (BAR) for the stay date", "EUR"),
    "comp_median": ("Median competitor rate in the latest rate shop", "EUR"),
    "comp_min": ("Lowest competitor rate in the latest rate shop", "EUR"),
    "comp_mean": ("Mean competitor rate in the latest rate shop", "EUR"),
    "comp_max": ("Highest competitor rate in the latest rate shop", "EUR"),
    "comp_shop_age_h": ("Hours since the latest rate shop arrived", "hours"),
    "rate_gap_vs_comp_median": ("own_rate minus comp_median", "EUR"),
}
COMP_METRICS = {"comp_median", "comp_min", "comp_mean", "comp_max", "rate_gap_vs_comp_median"}
LOOKAHEAD: dict[str, str] = {
    "final_occupancy_pct": "the occupancy a date finishes at is only known after the night",
    "final_rooms_sold": "the rooms a date finishes with are only known after the night",
    "actual_adr": "the average rate actually achieved is only known after checkout",
    "realized_room_revenue": "realised revenue is only known after checkout",
    "will_sell_out": "whether a date sells out is only known on the night",
    "future_cancellations": "cancellations that have not happened yet are unknown",
    "final_comp_median": "the competitors' final rates are only known on the night",
    "final_pickup": "pickup still to come is unknown",
}
FRESHNESS_HOURS = 30.0

Op = Literal["<", "<=", ">", ">=", "==", "!="]


class Operand(BaseModel):
    metric: str | None = Field(None, description="Metric name, or null for a constant")
    scale: float = Field(1.0, description="Multiplier on the metric (ignored for constants)")
    const: float = Field(0.0, description="Constant added (the whole value when metric is null)")

    def text(self) -> str:
        if self.metric is None:
            return f"{self.const:g}"
        s = self.metric if self.scale == 1 else f"{self.scale:g} x {self.metric}"
        return s if self.const == 0 else f"{s} {'+' if self.const > 0 else '-'} {abs(self.const):g}"


class Condition(BaseModel):
    metric: str
    op: Op
    right: Operand

    def text(self) -> str:
        return f"{self.metric} {self.op} {self.right.text()}"


class Action(BaseModel):
    kind: Literal["raise_rate", "lower_rate", "alert_opportunity", "alert_risk"] = Field(
        description="raise_rate/lower_rate propose a rate move; alert_opportunity flags likely strong "
                    "demand; alert_risk flags likely weak demand")
    amount_type: Literal["abs", "pct", "to_metric", "none"] = "none"
    amount: float = Field(0.0, description="EUR for abs, percent for pct")
    target: Operand | None = Field(None, description="For to_metric: the rate to move to, e.g. comp_median")

    def text(self) -> str:
        if self.kind.startswith("alert"):
            return self.kind.replace("_", " ")
        verb = "raise" if self.kind == "raise_rate" else "lower"
        if self.amount_type == "abs":
            return f"{verb} rate by EUR {self.amount:g}"
        if self.amount_type == "pct":
            return f"{verb} rate by {self.amount:g}%"
        if self.amount_type == "to_metric" and self.target:
            t = self.target.text()
            return f"{verb} rate to {'EUR ' + t if self.target.metric is None else t}"
        return verb + " rate"


class Rule(BaseModel):
    name: str
    min_lead: int = Field(0, ge=0, le=120)
    max_lead: int = Field(90, ge=0, le=120)
    stay_dows: list[int] | None = Field(None, description="Weekdays of the stay date, 0=Mon..6=Sun; null = all")
    conditions: list[Condition]
    action: Action

    def text(self) -> str:
        days = "" if not self.stay_dows else " on " + "/".join("Mon Tue Wed Thu Fri Sat Sun".split()[d] for d in self.stay_dows)
        cond = " and ".join(c.text() for c in self.conditions) or "always"
        return f"For stay dates {self.min_lead}-{self.max_lead} days out{days}: if {cond}, {self.action.text()}"

    def metrics_used(self) -> set[str]:
        out = set()
        for c in self.conditions:
            out.add(c.metric)
            if c.right.metric:
                out.add(c.right.metric)
        if self.action.target and self.action.target.metric:
            out.add(self.action.target.metric)
        if self.action.kind in ("raise_rate", "lower_rate"):
            out.add("own_rate")
        return out


class Validation(BaseModel):
    ok: bool
    errors: list[str] = []
    warnings: list[str] = []
    injected: list[str] = []
    rule: Rule | None = None


def validate(rule: Rule, available: set[str], hotel: str = "this hotel") -> Validation:
    errors, warnings, injected = [], [], []
    for m in sorted(rule.metrics_used()):
        if m in LOOKAHEAD:
            errors.append(f"Refused: '{m}' uses the future ({LOOKAHEAD[m]}). An agent rule running at 06:00 cannot read it.")
        elif m not in METRICS:
            errors.append(f"Unknown metric '{m}'.")
        elif m not in available:
            errors.append(f"'{m}' cannot be replayed for {hotel}: its history is not available as it was known at the time.")
    if rule.min_lead > rule.max_lead:
        errors.append(f"min_lead {rule.min_lead} is after max_lead {rule.max_lead}.")
    if rule.stay_dows and any(d not in range(7) for d in rule.stay_dows):
        errors.append("stay_dows must be 0..6.")
    a = rule.action
    if a.kind in ("raise_rate", "lower_rate"):
        if a.amount_type == "none":
            errors.append("A rate action needs an amount: EUR, percent, or a target such as comp_median.")
        if a.amount_type == "to_metric" and a.target is None:
            errors.append("to_metric needs a target (a metric such as comp_median, or a fixed rate).")
        if a.amount_type in ("abs", "pct") and a.amount <= 0:
            errors.append("Rate move amounts are positive; the direction comes from the action kind.")
    if errors:
        return Validation(ok=False, errors=errors)
    r = rule.model_copy(deep=True)
    if rule.metrics_used() & COMP_METRICS and "comp_shop_age_h" not in rule.metrics_used():
        r.conditions.append(Condition(metric="comp_shop_age_h", op="<=", right=Operand(const=FRESHNESS_HOURS)))
        injected.append(f"comp_shop_age_h <= {FRESHNESS_HOURS:g}: competitor rates older than {FRESHNESS_HOURS:g} hours are not used")
    if a.kind == "raise_rate" and "open_rooms" not in rule.metrics_used():
        warnings.append("No open-inventory check: the rule may fire on dates that are already sold out.")
    if rule.metrics_used() & {"comp_mean", "comp_max"}:
        warnings.append("A mean or max over competitors is pulled by one outlier rate; the median is more robust.")
    return Validation(ok=True, warnings=warnings, injected=injected, rule=r)
