# Hindsight walkthrough: script and sources

Master cut: 87 s, 16:9, 1080p, 30 fps. There's no voice track: the narration below is shown on screen as captions (burned into the 4:5 cut, and in `hindsight.srt`).
The dataset credit stays on screen through the whole master cut: *Data: public hotel booking demand dataset (Antonio, Almeida & Nunes, 2019, CC BY 4.0)*.

Every path below is relative to the repo root. The app scenes are screenshots of the running app (`uvicorn hindsight.app:app`), taken by `video/capture.py`. The API responses shown on screen were saved during that capture to `reports/recording/`.

## 0:00–0:06 · The gap (slide)

> A rule that looked 84% right was really 68% right.

| On screen | Source |
|---|---|
| 84% → 68% | `reports/gate_real.json` → `naive.precision` 0.841, `fenced.precision` 0.681 |
| 365 mornings | `reports/gate_real.json` → `fenced.mornings` |
| 79,330 real bookings | `reports/gate_real.json` → `bookings` |

## 0:06–0:20 · Why (animated diagram)

> A normal backtest reads today's database. But today's database already knows how things ended.
> Bookings cancelled later have vanished from it, so each past morning is judged with facts nobody had yet.

| On screen | Source |
|---|---|
| 15% of rooms booked 30 days out, cancelled later or no-show | `reports/gate_real.json` → `hidden_rooms_share.lead_30` 0.154 |
| 21% at 60 days out | `reports/gate_real.json` → `hidden_rooms_share.lead_60` 0.205 |
| 42% of all bookings cancelled or no-shows | `reports/gate_real.json` → `cancelled_or_no_show_share` 0.417 |

## 0:20–0:50 · The product working (screen recording)

**0:20–0:27.** Typing the rule, clicking Replay, "How the AI read it" fills in.
> Write an agent rule in plain English. One model call turns it into a typed rule.

**0:27–0:33.** The year's alerts appear on the chart.
> Replay it at 06:00 on every morning of last year, seeing only what was recorded before 06:00.

**0:33–0:44.** Click the dot for Sat 5 Nov 2016 and open that morning.
> Open any morning: what the agent could see, what it decided, and on what evidence.
> A naive backtest sees a different morning, with the later cancellations already removed.

**0:44–0:50.** Side-by-side result cards.
> Same rule, two answers. Only one of them could have happened.

| On screen | Source |
|---|---|
| Typed rule `For stay dates 7-45 days out: if otb_pct > 85, alert opportunity` | `reports/recording/compile.json` → `final_text` |
| 175 came true / 82 didn't | `reports/recording/replay.json` → `fenced.hits`, `fenced.episodes` − `fenced.hits` |
| Wed 28 Sept 2016, 06:00 · Sat 5 Nov 2016 · 38 days out | `reports/recording/drill_real.json` → `run_date`, `stay_date`, `lead` |
| 85.8%, 194 of 226 rooms, 194 bookings, newest recorded Tue 27 Sept 2016 | `reports/recording/drill_real.json` → `seen.pct`, `seen.rooms`, `cap`, `seen.bookings`, `seen.newest_booking` |
| 100 bookings made after 06:00 not visible | `reports/recording/drill_real.json` → `seen.booked_later_ignored` |
| Decision: Alert · `otb_pct > 85` | `reports/recording/drill_real.json` → `decision`, `conditions` |
| Finished 81.9%, alert was wrong | `reports/recording/drill_real.json` → `final_pct` |
| Naive: 52.7%, 119 rooms, 73 cancelled later, 2 no-shows, doesn't alert | `reports/recording/drill_real.json` → `naive.*` |
| 68% (62–74%), 257 calls, 175 came true | `reports/recording/replay.json` → `fenced.precision`, `fenced.precision_ci95`, `fenced.episodes`, `fenced.hits` |
| 84% (79–89%), 189 calls, 159 came true | `reports/recording/replay.json` → `naive.*` |
| Footer: 79,330 real bookings | `reports/gate_real.json` → `bookings` |

## 0:50–1:08 · Why the result can be trusted (real test run + eval lines)

> Before trusting a result, test that the replay can't see the future.
> Rewind the data to any past date: the honest replay doesn't change at all. The naive one does.

| On screen | Source |
|---|---|
| Terminal: 11 tests PASSED, "11 passed in 12.89s" (the real run, sped up) | `reports/recording/pytest_v.json` |
| Rewind test: 12 past dates, 0 of 14,322,810 values change; naive 414,760 | `reports/timetravel_real.json` → `total.fenced.changed`, `total.fenced.values`, `total.naive.changed`; the 12 dates are in `dates` |
| Fence tests: 11 of 11 pass | `reports/pytest.txt` |
| Lookahead refusal: 15 of 15 refused, 5 of 5 normal rules accepted | `reports/results_claude-sonnet-5-5.json` → `E5.refused`, `E5.of`, `E5.controls_accepted`, `E5.controls` |
| English → rule: 59 of 60 | `reports/results_claude-sonnet-5-5.json` → `E3.fires_match`, `E3.n` |
| Ambiguity: 37 of 39 flagged, 88% precision | `reports/results_claude-sonnet-5-5.json` → `E4.recall` 0.949 × `E4.labels` 39, `E4.precision` 0.881 |

## 1:08–1:24 · The approval gate (screen recording)

> This is the gate an agent rule should pass before it's approved for reuse.
> Its honest quality score, what each replay costs, and how long it takes.

| On screen | Source |
|---|---|
| Quality 68% of 257 alerts (62–74%); naive claimed 84% | `reports/recording/replay.json` → `fenced`, `naive` |
| Cost per replay: 0 model calls | `reports/recording/replay.json` → `model_calls_per_replay` |
| Compiling once: 1 call, 109 input + 280 output tokens | `reports/recording/compile.json` → `usage` (the compiler's logged usage, `reports/cache/compiler/c125b3c66aa3fe453b5d.json`) |
| Latency per replay: 4.7 ms, median of 20 runs, 365 mornings | `reports/recording/replay.json` → `replay_ms`, `replay_ms_runs`, `fenced.mornings` |
| (4:5 cut only, briefly) Tightened, tested on Apr–Jul 2017: 134 → 183 calls, 96 → 137 came true, 72% → 75% | `reports/recording/replay.json` → `tighten` |

The latency is measured live, on every request in the app and on every run of `python -m hindsight.gate` (`reports/gate_real.json`). Both are medians of 20 runs on the same 2-core machine. Across runs it moved between 4.7 and 4.9 ms; the recording shows 4.7 ms.

## 1:24–1:27 · Close

"Hindsight · Replay an agent rule on last year. Honestly. · github.com/TayyibI/hindsight"

---

## What changed from the brief

- "365 nights" became **365 mornings**: each morning's run checks every night 7–45 days ahead.
- **Later rate changes** are left out. The dataset has no room rates, so there's no real number for that leak.
- **Cost** is shown as model calls and tokens, not money. Converting to money would need a price list.
