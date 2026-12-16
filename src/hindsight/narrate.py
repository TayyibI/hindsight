"""A short plain-English verdict on a replay, with every number checked.

The model gets only computed fields. Its paragraph is then scanned for numbers;
each must equal one of those fields (allowing rounding and the usual formats). A
paragraph with an ungrounded number is rejected and regenerated, up to twice;
after that Hindsight falls back to a template. ``E9`` reports how often the first
draft was clean and how often a fallback was needed.
"""
from __future__ import annotations

import json
import re

MODEL = "claude-haiku-5-5"
NUM = re.compile(r"(?<![A-Za-z])[-−]?\d[\d,]*(?:\.\d+)?")


def allowed_numbers(facts: dict) -> set[float]:
    vals = set()

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            v = float(x)
            for c in (v, abs(v), round(v), round(v, 1), round(abs(v)), round(v * 100, 1), round(v * 100), round(abs(v) / 1000, 1), round(abs(v) / 1000)):
                vals.add(float(c))
        elif isinstance(x, dict):
            for k, y in x.items():  # field names carry thresholds too ("..._150_eur_or_more")
                walk(str(k).replace("_", " "))
                walk(y)
        elif isinstance(x, (list, tuple)):
            for y in x:
                walk(y)
        elif isinstance(x, str):
            for m in NUM.findall(x):
                walk(float(m.replace(",", "").replace("−", "-")))
    walk(facts)
    return vals


TIME = re.compile(r"\b\d{1,2}:\d{2}\b")


def ungrounded(text: str, facts: dict) -> list[str]:
    ok = allowed_numbers(facts)
    blob = json.dumps(facts)
    bad = [t for t in TIME.findall(text) if t not in blob]  # clock times must appear verbatim
    text = TIME.sub(" ", text)
    for m in NUM.finditer(text):
        s = m.group().replace(",", "").replace("−", "-")
        try:
            v = float(s)
        except ValueError:
            continue
        if not any(abs(v - a) < 1e-6 or abs(abs(v) - a) < 1e-6 for a in ok):
            bad.append(m.group())
    return bad


PROMPT = """You write a 3-4 sentence verdict for a hotel revenue manager on how a Flow would have performed
over the past year, from the JSON facts below. A "call" is a date the Flow listed, counted once even if it was
listed on several mornings in a row. Plain English, no headings, no bullet points.
Use only numbers that appear in the facts. Write money as €33,026 or −€125, percentages as 12%, and
dates as they appear in the facts. Do not compute new numbers: no sums,
differences, ratios or percentages that are not already given. Say what the Flow got right, what it
got wrong, and what the tightened version changes, if facts about it are given. When you compare the naive
backtest with the honest replay, use the directions given in "naive_backtest_compared_with_honest"; do not
call the naive figure an overstatement unless it is "higher".

Facts:
{facts}"""


def template(facts: dict) -> str:
    s = facts.get("honest_replay_at_0600", {})
    parts = [f"Over {s.get('mornings')} mornings this agent rule made {s.get('calls')} calls."]
    if "percent_of_calls_right" in s:
        parts.append(f"{s['percent_of_calls_right']}% of them were right.")
    return " ".join(parts)


def narrate(facts: dict, client=None, model: str = MODEL, tries: int = 3) -> dict:
    import anthropic
    client = client or anthropic.Anthropic()
    attempts = []
    for _ in range(tries):
        msg = client.messages.create(model=model, max_tokens=4000,
                                     messages=[{"role": "user", "content": PROMPT.format(facts=json.dumps(facts, indent=1))}])
        text = "".join(b.text for b in msg.content if b.type == "text").strip()
        bad = ungrounded(text, facts) if text else ["(empty reply)"]
        attempts.append({"text": text, "ungrounded": bad})
        if not bad:
            return {"text": text, "attempts": attempts, "fallback": False}
    return {"text": template(facts), "attempts": attempts, "fallback": True}
