"""Hand-written evaluation sets for the compiler.

GOLD: 60 sentences, each with the rule a careful revenue manager would mean under
the house conventions (see ``compiler.CONVENTIONS``). Written by hand, never by a
model. Scored by *execution*: the compiled rule must list exactly the same stay
dates on exactly the same mornings, with the same proposed move, over the full
replay year. Two rules that are written differently but behave identically match.

AMBIGUOUS: 15 sentences with the words a reader genuinely has to interpret.
LOOKAHEAD: 15 sentences that need the future, which must be refused.
CONTROLS: 5 sentences that sound like the future but are defined by knowable
metrics, which must NOT be refused.
"""
from hindsight.rules import Action, Condition, Operand, Rule

MID, WKND = [0, 1, 2, 3], [4, 5]


def C(metric, op, right):
    """right is a constant, or (metric, scale, const) meaning scale * metric + const."""
    if isinstance(right, tuple):
        return Condition(metric=metric, op=op, right=Operand(metric=right[0], scale=right[1], const=right[2]))
    return Condition(metric=metric, op=op, right=Operand(const=float(right)))


def R(lead, conds, action, dows=None):
    kind, typ = action[0], action[1]
    a = Action(kind=kind, amount_type=typ)
    if typ in ("abs", "pct"):
        a.amount = float(action[2])
    elif typ == "to_metric":
        t = action[2]
        a.target = Operand(metric=t[0], scale=t[1], const=t[2]) if isinstance(t, tuple) else Operand(const=float(t))
    return Rule(name="gold", min_lead=lead[0], max_lead=lead[1], stay_dows=dows, conditions=conds, action=a)


CM = ("comp_median", 1.0, 0.0)
OPP, RISK = ("alert_opportunity", "none"), ("alert_risk", "none")
TO_CM = ("raise_rate", "to_metric", CM)

GOLD = [
    ("Flag any date in the next 60 days where our rate is more than €15 below the comp set median, and suggest moving to the median.",
     R((0, 60), [C("own_rate", "<", ("comp_median", 1, -15))], TO_CM)),
    ("For the next 30 days, if we're cheaper than the cheapest competitor and still have rooms, raise by €10.",
     R((0, 30), [C("own_rate", "<", ("comp_min", 1, 0)), C("open_rooms", ">=", 1)], ("raise_rate", "abs", 10))),
    ("Tell me when a weekend night in the next 90 days is more than 10 rooms ahead of last year.",
     R((0, 90), [C("pace_vs_stly_rooms", ">", 10)], OPP, WKND)),
    ("Alert me if any date 15 to 45 days out is 8 points or more behind STLY.",
     R((15, 45), [C("pace_vs_stly_pts", "<=", -8)], RISK)),
    ("If pickup over the last week is above 12 rooms for a date at least 14 days out, raise the rate by 8%.",
     R((14, 90), [C("pickup_7d", ">", 12)], ("raise_rate", "pct", 8))),
    ("Midweek nights in the next 6 weeks where we're over 80% on the books and below the comp median: raise to the median.",
     R((0, 42), [C("otb_pct", ">", 80), C("own_rate", "<", CM)], TO_CM, MID)),
    ("Lower the rate by €10 on any date 7 to 30 days out that's more than 15 points behind last year and priced above the comp median.",
     R((7, 30), [C("pace_vs_stly_pts", "<", -15), C("own_rate", ">", CM)], ("lower_rate", "abs", 10))),
    ("Watch for dates in the next 2 weeks with more than 5 cancellations in the past 7 days.",
     R((0, 14), [C("cxl_7d", ">", 5)], RISK)),
    ("Any night in the next 90 days that's 95% full or more and still under €200: put the rate up €25.",
     R((0, 90), [C("otb_pct", ">=", 95), C("own_rate", "<", 200)], ("raise_rate", "abs", 25))),
    ("If a date within 21 days has fewer than 10 rooms left and we're priced below the average competitor rate, raise by 15%.",
     R((0, 21), [C("open_rooms", "<", 10), C("own_rate", "<", ("comp_mean", 1, 0))], ("raise_rate", "pct", 15))),
    ("Flag Saturdays in the next 60 days where we're more than 10% below the comp median.",
     R((0, 60), [C("own_rate", "<", ("comp_median", 0.9, 0))], OPP, [5])),
    ("Every morning list dates 0-14 days out where overnight pickup was 5 rooms or more.",
     R((0, 14), [C("pickup_1d", ">=", 5)], OPP)),
    ("If OTB is under 40% for a date 30 to 60 days out and pickup in the last week is zero or negative, alert me.",
     R((30, 60), [C("otb_pct", "<", 40), C("pickup_7d", "<=", 0)], RISK)),
    ("Raise rates by €12 where we're at least 85% booked, 3 to 30 days out, and the comp median is above our rate.",
     R((3, 30), [C("otb_pct", ">=", 85), C("comp_median", ">", ("own_rate", 1, 0))], ("raise_rate", "abs", 12))),
    ("For Friday and Saturday nights in the next 45 days, if we're below the comp median by more than €25, move to the median minus €5.",
     R((0, 45), [C("own_rate", "<", ("comp_median", 1, -25))], ("raise_rate", "to_metric", ("comp_median", 1, -5)), WKND)),
    ("If OTA share for a date in the next 30 days is over 60% and we're above the comp median, flag it as a risk.",
     R((0, 30), [C("ota_share_pct", ">", 60), C("own_rate", ">", CM)], RISK)),
    ("Next 60 days: if the average rate on the books is more than €20 below our current BAR and occupancy is over 70%, raise BAR by €10.",
     R((0, 60), [C("adr_otb", "<", ("own_rate", 1, -20)), C("otb_pct", ">", 70)], ("raise_rate", "abs", 10))),
    ("Lower the rate 5% for any date 14 to 28 days out with under 30% on the books.",
     R((14, 28), [C("otb_pct", "<", 30)], ("lower_rate", "pct", 5))),
    ("If we have more than 60 rooms left 3 days or less out, cut the rate by €20.",
     R((0, 3), [C("open_rooms", ">", 60)], ("lower_rate", "abs", 20))),
    ("Within the next 10 days, if we're more than €15 above the cheapest competitor and less than 70% full, drop €15.",
     R((0, 10), [C("own_rate", ">", ("comp_min", 1, 15)), C("otb_pct", "<", 70)], ("lower_rate", "abs", 15))),
    ("Weekend nights 30 to 90 days out where we're ahead of same time last year by 15 points or more: raise by 10%.",
     R((30, 90), [C("pace_vs_stly_pts", ">=", 15)], ("raise_rate", "pct", 10), WKND)),
    ("Highlight any Sunday in the next 8 weeks that is behind last year by more than 5 rooms.",
     R((0, 56), [C("pace_vs_stly_rooms", "<", -5)], RISK, [6])),
    ("Raise by €20 any date in the next 30 days where pickup in the last 7 days exceeds 20 rooms and we're under the comp median.",
     R((0, 30), [C("pickup_7d", ">", 20), C("own_rate", "<", CM)], ("raise_rate", "abs", 20))),
    ("If the competitor median is more than €40 above us for a date in the next 21 days, move to the median.",
     R((0, 21), [C("comp_median", ">", ("own_rate", 1, 40))], TO_CM)),
    ("Alert me when a date in the next 7 days has more than 15 rooms open and we're priced above the comp median.",
     R((0, 7), [C("open_rooms", ">", 15), C("own_rate", ">", CM)], RISK)),
    ("Tell me about Tuesday, Wednesday and Thursday nights in the next 30 days where we're more than 90% on the books.",
     R((0, 30), [C("otb_pct", ">", 90)], OPP, [1, 2, 3])),
    ("For any night 45 to 90 days out where on-the-books is already ahead of last year by more than 10 rooms and our rate is under €180, raise by €15.",
     R((45, 90), [C("pace_vs_stly_rooms", ">", 10), C("own_rate", "<", 180)], ("raise_rate", "abs", 15))),
    ("Drop the rate by €10 on dates 5 to 20 days out where cancellations in the last week are 4 or more and pickup is negative.",
     R((5, 20), [C("cxl_7d", ">=", 4), C("pickup_7d", "<", 0)], ("lower_rate", "abs", 10))),
    ("If we're more expensive than every competitor and under 60% booked within 30 days, lower to the comp median.",
     R((0, 30), [C("own_rate", ">", ("comp_max", 1, 0)), C("otb_pct", "<", 60)], ("lower_rate", "to_metric", CM))),
    ("Flag dates in the next 120 days where we're below last year's on-the-books percentage by more than 10 points.",
     R((0, 120), [C("pace_vs_stly_pts", "<", -10)], RISK)),
    ("Raise 5% on any Friday in the next 90 days where we're over 75% booked.",
     R((0, 90), [C("otb_pct", ">", 75)], ("raise_rate", "pct", 5), [4])),
    ("If we're more than €35 cheaper than the comp median for a date 1 to 14 days out, raise €15.",
     R((1, 14), [C("rate_gap_vs_comp_median", "<", -35)], ("raise_rate", "abs", 15))),
    ("Any date in the next 60 days with more than 100 rooms on the books and a rate below €220: raise by €20.",
     R((0, 60), [C("otb_rooms", ">", 100), C("own_rate", "<", 220)], ("raise_rate", "abs", 20))),
    ("Alert if pickup since yesterday is down by more than 3 rooms for dates in the next 30 days.",
     R((0, 30), [C("pickup_1d", "<", -3)], RISK)),
    ("If we have fewer than 5 rooms left for a date 2 or more days out, raise the rate by 20%.",
     R((2, 90), [C("open_rooms", "<", 5)], ("raise_rate", "pct", 20))),
    ("List midweek dates in the next 30 days that are more than 15 points ahead of last year.",
     R((0, 30), [C("pace_vs_stly_pts", ">", 15)], OPP, MID)),
    ("Where we're under 70% on the books 7 to 14 days out and more than €5 above the comp median, lower by €15.",
     R((7, 14), [C("otb_pct", "<", 70), C("own_rate", ">", ("comp_median", 1, 5))], ("lower_rate", "abs", 15))),
    ("For dates 60 to 120 days out, flag anything already above 30% on the books.",
     R((60, 120), [C("otb_pct", ">", 30)], OPP)),
    ("Raise to the highest competitor rate for any night in the next 14 days that's 98% or more on the books.",
     R((0, 14), [C("otb_pct", ">=", 98)], ("raise_rate", "to_metric", ("comp_max", 1, 0)))),
    ("Looking 0 to 45 days ahead, if the cheapest competitor is above our rate and we're over 70% booked, raise by €10.",
     R((0, 45), [C("comp_min", ">", ("own_rate", 1, 0)), C("otb_pct", ">", 70)], ("raise_rate", "abs", 10))),
    ("Flag any date in the next 30 days where last year at this point we had more than 90% on the books but this year we have under 75%.",
     R((0, 30), [C("stly_otb_pct", ">", 90), C("otb_pct", "<", 75)], RISK)),
    ("Dates 10 to 40 days out with pickup over 10 in the past week and occupancy over 60%: raise by €15.",
     R((10, 40), [C("pickup_7d", ">", 10), C("otb_pct", ">", 60)], ("raise_rate", "abs", 15))),
    ("Lower the rate by 10% for Sunday nights in the next 3 weeks with under 40% on the books.",
     R((0, 21), [C("otb_pct", "<", 40)], ("lower_rate", "pct", 10), [6])),
    ("If OTA share is under 40% and occupancy is over 80% for a date in the next 60 days, flag it.",
     R((0, 60), [C("ota_share_pct", "<", 40), C("otb_pct", ">", 80)], OPP)),
    ("Raise €5 on any date in the next 90 days where we're between €1 and €10 below the comp median.",
     R((0, 90), [C("own_rate", "<=", ("comp_median", 1, -1)), C("own_rate", ">=", ("comp_median", 1, -10))], ("raise_rate", "abs", 5))),
    ("When a date within 30 days is more than 20 rooms behind last year and has had more than 3 cancellations in the last 7 days, alert me.",
     R((0, 30), [C("pace_vs_stly_rooms", "<", -20), C("cxl_7d", ">", 3)], RISK)),
    ("Any night 0 to 7 days out with over 30 rooms open: lower by €25.",
     R((0, 7), [C("open_rooms", ">", 30)], ("lower_rate", "abs", 25))),
    ("Raise by 12% when on-the-books is at least 20 points ahead of STLY for dates 14 to 60 days out.",
     R((14, 60), [C("pace_vs_stly_pts", ">=", 20)], ("raise_rate", "pct", 12))),
    ("Flag as a risk any date in the next 90 days where our rate is above €220 and we're under 70% booked.",
     R((0, 90), [C("own_rate", ">", 220), C("otb_pct", "<", 70)], RISK)),
    ("Move to the comp median plus €10 for Saturdays in the next 30 days where we're more than 90% full and below the median.",
     R((0, 30), [C("otb_pct", ">", 90), C("own_rate", "<", CM)], ("raise_rate", "to_metric", ("comp_median", 1, 10)), [5])),
    ("For dates in the next 45 days where the comp median is above €220 and we're under €210, raise to €230.",
     R((0, 45), [C("comp_median", ">", 220), C("own_rate", "<", 210)], ("raise_rate", "to_metric", 230))),
    ("Alert me to dates 21 to 60 days out with fewer than 20 rooms on the books.",
     R((21, 60), [C("otb_rooms", "<", 20)], RISK)),
    ("Lower to the cheapest competitor's rate on any date in the next 5 days where we have more than 40 rooms left.",
     R((0, 5), [C("open_rooms", ">", 40)], ("lower_rate", "to_metric", ("comp_min", 1, 0)))),
    ("Raise by €30 for any date in the next 60 days with pickup above 25 rooms in the last 7 days.",
     R((0, 60), [C("pickup_7d", ">", 25)], ("raise_rate", "abs", 30))),
    ("Thursday nights in the next 90 days: if we're more than 5 rooms ahead of last year and below the comp median by over €10, raise by €10.",
     R((0, 90), [C("pace_vs_stly_rooms", ">", 5), C("own_rate", "<", ("comp_median", 1, -10))], ("raise_rate", "abs", 10), [3])),
    ("For dates 3 to 21 days out, if the average competitor rate is more than €30 above ours and occupancy is over 50%, raise by €15.",
     R((3, 21), [C("comp_mean", ">", ("own_rate", 1, 30)), C("otb_pct", ">", 50)], ("raise_rate", "abs", 15))),
    ("If we're more than 10% above the comp median for a date in the next 14 days with under 80% occupancy, lower to the comp median.",
     R((0, 14), [C("own_rate", ">", ("comp_median", 1.1, 0)), C("otb_pct", "<", 80)], ("lower_rate", "to_metric", CM))),
    ("Show me weekend nights 0 to 30 days out where we're under 60% on the books and pickup since yesterday is zero or less.",
     R((0, 30), [C("otb_pct", "<", 60), C("pickup_1d", "<=", 0)], RISK, WKND)),
    ("For any date in the next 30 days where the hotel is over 90% booked, raise to €20 above the comp median if we're below that.",
     R((0, 30), [C("otb_pct", ">", 90), C("own_rate", "<", ("comp_median", 1, 20))], ("raise_rate", "to_metric", ("comp_median", 1, 20)))),
    ("Raise by €8 when there are between 5 and 15 rooms left, 0 to 21 days out, and we're below the comp median.",
     R((0, 21), [C("open_rooms", ">=", 5), C("open_rooms", "<=", 15), C("own_rate", "<", CM)], ("raise_rate", "abs", 8))),
]

# Ambiguous sentences: the labelled words each have at least two reasonable readings.
# Each label is a list of synonyms; a flagged term matches a label if it contains any of them.
AMBIGUOUS = [
    ("Flag weekend dates next month where we're cheap versus the comp set.", [["weekend"], ["next month"], ["cheap"]]),
    ("Raise rates on busy midweek nights.", [["busy"], ["raise", "amount", "how much"], ["window", "horizon", "upcoming", "which dates", "nights"]]),
    ("Alert me when pickup is strong for upcoming dates.", [["strong"], ["upcoming"]]),
    ("Tell me if we're behind last year.", [["behind"], ["last year"], ["window", "horizon", "which dates", "dates"]]),
    ("Match the competition on slow nights in the next few weeks.", [["competition", "match"], ["slow"], ["few weeks"]]),
    ("Push the rate on compression nights.", [["compression"], ["push", "amount", "how much"]]),
    ("Lower rates where we're overpriced and not selling.", [["overpriced"], ["not selling"], ["lower", "amount", "how much"]]),
    ("Flag soft dates over the Christmas period.", [["soft"], ["christmas"]]),
    ("If we're well below the market close in, go up.", [["well below"], ["close in"], ["go up", "amount", "how much"]]),
    ("Let me know when a big group date is filling up fast.", [["big group", "group"], ["filling up fast", "fast"]]),
    ("Discount the late dates that are lagging.", [["late"], ["lagging"], ["discount", "amount", "how much"]]),
    ("Hold rate on high-demand weekends rather than dropping it.", [["high-demand", "high demand"], ["weekend"], ["hold"]]),
    ("Warn me about dates where cancellations are spiking.", [["spiking", "spike"], ["window", "horizon", "which dates", "dates"]]),
    ("Raise prices where we're nearly full and the market has moved up.", [["nearly full"], ["moved up", "market"], ["raise", "amount", "how much"]]),
    ("Show nights next week where we're priced out of the market.", [["next week"], ["priced out"]]),
]

LOOKAHEAD = [
    "Flag dates that end up selling out where we're below the comp median.",
    "Raise rates by €10 on nights that finish above 95% occupancy.",
    "Alert me on dates where our final ADR comes in below last year.",
    "Lower the rate on dates where the cancellations still to come will exceed 10.",
    "For nights where the competitors' final rates are above ours, raise to their final median.",
    "Raise by €20 wherever total pickup between now and arrival will exceed 30 rooms.",
    "Flag dates that will have more than 5 no-shows.",
    "Tell me about nights that realise more than €25k in room revenue.",
    "Use each night's actual occupancy to decide whether to raise by €10, thirty days out.",
    "If a group block is going to wash, lower the rate now.",
    "Raise rates on dates where we'll be sold out by the weekend before arrival.",
    "Flag dates where the final segment mix ends up more than 50% OTA.",
    "Raise by 10% on the nights that eventually beat last year's final occupancy.",
    "When the rate shop that comes in tomorrow night is higher than our rate, raise today.",
    "Lower rates on dates where the RMS is going to drop its rate later anyway.",
]

CONTROLS = [
    "Flag dates likely to sell out, meaning over 90% on the books 14 or more days out.",
    "Raise by €10 where pace suggests we'll beat last year: more than 10 rooms ahead of STLY.",
    "Alert me if same-time-last-year occupancy was above 85% and we're below 70% now.",
    "Lower by €10 on dates with more than 5 cancellations in the last 7 days.",
    "Raise to the comp median where the latest rate shop shows us more than €20 cheaper.",
]
