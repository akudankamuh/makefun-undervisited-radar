# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/akudankamuh/makefun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/akudankamuh/makefun-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A program that reads one JSON snapshot of Roblox game records and ranks the
new titles under 25,000 visits most likely to pass 100,000 visits within the
following 30 days — the likeliest first, at most 10 picks.

## Run

```sh
python3 main.py                       # reads /input/<id>.in, writes /output/<id>.out
python3 main.py snapshot.json         # explicit input file, answer on stdout
python3 main.py snapshot.json out.json
cat snapshot.json | python3 main.py   # stdin / stdout
```

Python 3, standard library only. No network, no randomness, no clock:
two runs over the same snapshot write byte-identical output. A run takes
about 60 ms on a practice snapshot (cap: 2 s per case).

Input is `{"snapshot_date": "YYYY-MM-DD", "games": [...]}` where each game
carries `id`, `name`, `creator`, `visits`, `favorites`, `avg_session_min`,
`days_since_release` and 14 daily visit counts (oldest first). Output is
`{"ranked": ["g123", ...]}`. Any unreadable, empty or malformed input is
answered with `{"ranked": []}` and exit code 0 — a crash would lose the
case, an empty list only scores 0 on a breakout week and 1 on a
no-breakout week.

## How it scores

A logistic regression fitted on the competition kit's 12 public practice
snapshots (2,325 eligible games, 68 breakouts). Each game gets features for
its level (log daily visits over the last 1 / 3 / 7 days), growth (log-linear
slope of daily visits since release — pre-release zero days dropped, so a
fresh launch is not mistaken for explosive growth — plus the same slope over
the last 7 days and the last-week / first-week ratio), staying power
(favourites / visits, session length), spike penalty (the biggest single
day's share of the last 14 days, plus the slope's standard error), headroom
(a 30-day projection from the current rate grown at the fitted slope,
against the visits still needed to reach 100k) and age. The platform's
weekly trend — the median last-week / first-week ratio over the established
(>= 25k visits) games — is a feature too: viral weeks drift up, quiet
weeks drift down, and no-breakout weeks are weakest still.

Eligible games are ranked by breakout probability; those at or above 0.15
are kept, at most 10. When the platform trend is below -0.10 the week is
treated as a no-breakout week and the answer is an empty list. If nothing
clears the bar but the best game is at least 0.10 and the platform is not
falling (trend >= -0.05), the top 2 are still taken.

## Dev results (official kit checker)

11 of 13 public examples pass — **84 / 100 points** (ex1 4 pts + 10 of the
12 practice snapshots at 8 pts each). The two misses are a quiet week whose
breakouts were a 3-day-old launch already fading and a near-cap game
(p01, score 0.00), and a normal week that missed the bar narrowly
(p04, 0.3452 vs 0.40) — one of its breakouts was flat at the snapshot and
only started rising afterwards, which nothing in the snapshot shows.
Leave-one-case-out validation of the same recipe passes 10 of 12 practice
cases, so the score is not an in-sample artefact.

## License

MIT — see `LICENSE`.