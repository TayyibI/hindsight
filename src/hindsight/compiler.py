"""Plain English -> typed rule, with Claude.

The model's job is narrow: translate a sentence into the rule language, say which
words it had to interpret, and refuse when the sentence needs the future. It never
computes a number. Everything it emits goes through ``rules.validate`` before it
touches data, so a model mistake can produce a wrong rule but never a leaky one
that reaches a replay unflagged.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .rules import LOOKAHEAD, METRICS, Rule

MODEL = os.environ.get("HINDSIGHT_COMPILER_MODEL", "claude-sonnet-5-5")

CONVENTIONS = """\
House conventions (apply them; list an ambiguity only when a word could still reasonably mean something else):
- Lead windows: "next N days" / "within N days" = min_lead 0, max_lead N. "N to M days out" = [N, M].
  "at least N days out" / "N or more days out" = min_lead N. "N days or less out" = max_lead N.
  Weeks are 7 days ("next 6 weeks" = 0..42); "next 3 weeks" = 0..21. If no upper bound is given, max_lead 90.
  If no window at all is given, 0..90.
- Weekdays: 0=Mon ... 6=Sun. "Weekend nights" = Fri and Sat (4, 5). "Midweek" = Mon-Thu (0-3).
- "Comp set" / "competitors" / "the market" with no aggregate = comp_median. "Cheapest competitor" = comp_min,
  "most expensive" / "highest competitor" = comp_max, "average competitor rate" = comp_mean.
- "More than X below the comp median" = own_rate < comp_median - X (strict). "At least X" / "X or more" = non-strict.
  "X% below the comp median" = own_rate < (1 - X/100) * comp_median. "Between A and B" is inclusive.
- "Behind/ahead of last year" / "STLY" = pace_vs_stly_rooms (rooms) or pace_vs_stly_pts (points, i.e. occupancy %),
  whichever unit the sentence uses. "Same time last year occupancy" = stly_otb_pct.
- "Pickup" = pickup_7d (last 7 days) unless the sentence says since yesterday / overnight (pickup_1d).
- "Occupancy", "% booked", "full", "on the books" with a % = otb_pct. With a room count = otb_rooms.
- "Rooms left" / "rooms open" = open_rooms. "Still have rooms" = open_rooms >= 1. "Sold out" = open_rooms <= 0.
- "Cancellations" with a count = cxl_7d (last 7 days).
- "BAR" / "our rate" = own_rate. "Average rate on the books" = adr_otb.
- Actions: "raise/increase/put up/push by EUR X" = raise_rate abs X; "by X%" = pct X; "to the comp median" /
  "match" = to_metric with target comp_median; "to EUR X" = to_metric with target const X (metric null);
  "lower/drop/cut" likewise with lower_rate. A "flag/alert/tell me/show me/list" with no rate move is
  alert_opportunity when the condition signals strong demand or underpricing, and alert_risk when it signals
  weak demand, overpricing or cancellations.
"""


def system_prompt() -> str:
    metrics = "\n".join(f"- {k}: {d} [{u}]" for k, (d, u) in METRICS.items())
    future = "\n".join(f"- {k}: {why}" for k, why in LOOKAHEAD.items())
    return f"""You compile hotel revenue managers' plain-English Flows into a typed rule that runs at 06:00 every
morning over the forward calendar. Call the tool `emit_rule` exactly once.

Metrics available at 06:00 (only these may appear in a rule):
{metrics}

Things a 06:00 run can never know (refuse if the sentence depends on them, or on anything else that is only
known later, such as rate shops not yet received, cancellations or no-shows still to come, what a date
"ends up", "finishes at", "will" do, or budgets/forecasts that are not listed above):
{future}

{CONVENTIONS}
Rules for refusing: set status "refused" when the sentence needs information from after the run. Do NOT
quietly substitute a knowable approximation (for example, turning "dates that end up selling out" into
"dates over 95% on the books"); put any such suggestion in `reason` instead. Phrases like "likely to sell
out" or "pace suggests" that the sentence itself defines with knowable metrics are fine.
Set status "unsupported" when the sentence needs a metric that is not listed (for example, budgets, events,
weather, group names) and is not about the future.

In `ambiguities`, list each word or phrase you had to interpret, the reading you chose, and the main
alternative. Do not list things the house conventions settle unambiguously."""


def _inline(schema: dict) -> dict:
    defs = schema.pop("$defs", {})

    def walk(x):
        if isinstance(x, dict):
            if "$ref" in x:
                return walk(dict(defs[x["$ref"].split("/")[-1]]))
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x
    return walk(schema)


def tool_schema() -> dict:
    rule = _inline(Rule.model_json_schema())
    return {
        "name": "emit_rule",
        "description": "Return the compiled rule, or a refusal, plus the interpretations made.",
        "input_schema": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["ok", "refused", "unsupported"]},
                "rule": {"anyOf": [rule, {"type": "null"}], "description": "The rule when status is ok"},
                "ambiguities": {"type": "array", "items": {"type": "object", "properties": {
                    "term": {"type": "string"}, "chosen": {"type": "string"}, "alternative": {"type": "string"}},
                    "required": ["term", "chosen", "alternative"]}},
                "reason": {"type": "string", "description": "Why refused/unsupported, or a knowable alternative"},
            },
            "required": ["status", "ambiguities"],
        },
    }


class Compiler:
    def __init__(self, model: str = MODEL, cache_dir: Path | None = None):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model
        self.cache_dir = cache_dir
        self._sys = system_prompt()
        self._tool = tool_schema()

    def _key(self, sentence: str) -> Path | None:
        if not self.cache_dir:
            return None
        import hashlib
        h = hashlib.sha256((self.model + "\n" + self._sys + "\n" + sentence).encode()).hexdigest()[:20]
        return self.cache_dir / f"{h}.json"

    def compile(self, sentence: str) -> dict:
        f = self._key(sentence)
        if f and f.exists():
            return json.loads(f.read_text())
        # Claude 5.5 models reject forced tool choice, so the tool is offered with
        # tool_choice auto and the prompt says to call it; retry once if it does not.
        out = None
        for _ in range(2):
            extra = ({"thinking": {"type": "between_tools"}, "output_config": {"effort": "medium"}}
                     if "haiku" not in self.model else {})
            msg = self.client.messages.create(
                model=self.model, max_tokens=4000, **extra,
                system=[{"type": "text", "text": self._sys, "cache_control": {"type": "ephemeral"}}],
                tools=[self._tool], tool_choice={"type": "auto"},
                messages=[{"role": "user", "content": "Compile this Flow: " + sentence}])
            out = next((b.input for b in msg.content if b.type == "tool_use"), None)
            if out is not None:
                break
        if out is None:
            out = {"status": "error", "ambiguities": [], "reason": "model did not call the tool"}
        out = {"sentence": sentence, "model": self.model, **out,
               "usage": {"input": msg.usage.input_tokens, "output": msg.usage.output_tokens,
                         "cache_read": getattr(msg.usage, "cache_read_input_tokens", 0) or 0}}
        if f:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(out, indent=1))
        return out


def parse_rule(out: dict) -> Rule | None:
    if out.get("status") != "ok" or not out.get("rule"):
        return None
    r = out["rule"]
    if isinstance(r, str):
        r = json.loads(r)
    return Rule.model_validate(r)
