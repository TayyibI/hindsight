# Hindsight

Replay an AI agent's rule on last year, using only what was known each morning, and see how often it would really have been right.

[![Naive backtest: 84%. Honest: 68%. Watch the 87-second walkthrough](docs/thumbnail.png)](https://github.com/TayyibI/hindsight/blob/main/docs/hindsight.mp4)

▶ [Watch the walkthrough](https://github.com/TayyibI/hindsight/blob/main/docs/hindsight.mp4) (87 s) · [4:5 version with captions](https://github.com/TayyibI/hindsight/blob/main/docs/hindsight_4x5.mp4) · [captions (.srt)](docs/hindsight.srt) · [script with sources](docs/script.md)

## Results

All on 79,330 real bookings from a city hotel in Lisbon, 2015–17, for the agent rule *"Flag dates 7 to 45 days out that are already over 85% on the books"*, replayed at 06:00 on 365 mornings.

| Check | Result | Source |
|---|---|---|
| Hit rate, naive backtest (reads today's database) | **84%** of 189 alerts came true (95% range 79–89%) | `reports/gate_real.json` |
| Hit rate, as it would really have run | **68%** of 257 alerts came true (95% range 62–74%) | `reports/gate_real.json` |
| Rooms a naive backtest can't see | **15%** of rooms booked 30 days out were later cancelled or no-shows; **21%** at 60 days | `reports/gate_real.json` |
| Leakage: rebuild the data as of 12 past dates and re-run | honest replay: **0** of 14,322,810 values change; naive: **414,760** | `reports/timetravel_real.json` |
| Leakage tests | **11 / 11** pass | `reports/pytest.txt` |
| Plain English → typed rule, 60 test sentences | **59 / 60** correct | `reports/results_claude-sonnet-5-5.json` (E3) |
| Rules that need the future ("dates that end up selling out") | **15 / 15** refused, 5 / 5 normal rules accepted | same file (E5) |
| Cost per replay | **0** model calls; compiling the rule once is 1 call (109 input + 280 output tokens) | `reports/gate_real.json` |
| Latency per replay | **4.7 ms** for a full year (median of 20 runs, 2 CPU cores, data loaded; re-measured on every run, so it moves by a few tenths) | `reports/gate_real.json` |

Not every rule is fooled. Rules that compare with the same time last year come out about the same either way, because cancellations vanish from both years. Rules with a fixed occupancy threshold look better than they are.

## Run it

```bash
./run.sh
```

That installs the package, downloads the public dataset, runs the tests, re-measures the numbers above into `reports/gate_real.json`, and opens the app at http://127.0.0.1:8000. Cached rules run offline; set `ANTHROPIC_API_KEY` to compile new sentences. `python -m hindsight.evals` re-runs every evaluation.

## How it works

```
agent rule ─► model ─► typed rule ─► checker ─► replay every 06:00 ─► grade each alert
```

The model (Claude, through the Anthropic API) only turns the sentence into a small typed rule and says which words it had to interpret. Everything after that is plain Python. Every fact carries the time it was recorded, and a 06:00 run reads only facts recorded before 06:00. The checker refuses any rule that needs data a 06:00 run couldn't have.

In the app, open any morning to see what the rule could see, what it decided and on what evidence, next to what a naive backtest would have seen. The "Before it goes live" panel shows the three things an approval gate needs: the honest quality score, model calls per replay, and latency per replay.

The data is the public *Hotel booking demand* dataset ([Antonio, Almeida & Nunes, 2019](https://doi.org/10.1016/j.dib.2018.11.126), CC BY 4.0). It records when each booking was made and when it was cancelled, so you can rebuild what was on the books on any past morning. It has no room rates, so Hindsight only takes rules about bookings, pickup and pace on it.

## Limits

- The dataset only gives dates, not times, so each booking and cancellation counts as happening at the end of its day.
- The hotel's room count isn't published. Occupancy uses 226 rooms, the most it ever sold in one night.
- The test suite also has a synthetic hotel with planted problems (late data, backdated cancellations) to check that the replay catches each one. None of the results above come from it.
- The compiler's prompt still says "Flow", its original name for an agent rule. Changing it would invalidate the recorded compiles behind the 59 / 60 result.

The video is built from `video/video.html` with `python video/capture.py` (screenshots of the running app) and `python video/render.py`.
