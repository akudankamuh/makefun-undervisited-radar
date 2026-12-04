#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits
in the 30 days after a snapshot.

Method: a logistic regression fitted (gradient descent, L2-regularised) on the
12 public practice snapshots shipped with the competition kit (2,325 eligible
games, 68 breakouts). Leave-one-case-out validation of this exact recipe
passes 10 of the 12 practice cases at the 0.4 bar; the three weeks where
nothing broke out are all answered with an empty list.

Features per game (see `features()`):
  level     log daily visits over the last 1 / 3 / 7 days
  growth    log-linear slope of daily visits since release (pre-release zero
            days dropped, so a fresh launch is not mistaken for explosive
            growth), the same slope over the last 7 days only, and the
            log ratio of the last week to the first week
  staying   power: favourites / visits and average session length
  spike     penalty: the biggest single day's share of the last 14 days
            (a one-day spike that fades), plus the slope's standard error
            (noisy slopes are trusted less)
  headroom  30-day projection from the last-7-day rate grown at the fitted
            slope, as a log ratio against the visits still needed to reach
            100k; also the plain 30x rate against the same gap
  age       log days since release (young games are riskier)
  platform  the week's trend, measured as the median last-week / first-week
            daily-visits ratio over the established (>= 25k visits) games

Decision rule: rank eligible games (< 25,000 visits) by breakout probability
and keep those at or above 0.15, at most 10. When the platform trend is
below -0.10 the week is treated as a no-breakout week and the answer is an
empty list. If nothing clears the bar but the best game is at least 0.10 and
the platform is not falling (trend >= -0.05), the top 2 are still taken.

I/O: `main.py [input.json [output.json]]`. With no arguments the program
reads the single `*.in` file under /input and writes /output/<id>.out
(mode 0644); if /input is absent it reads stdin and writes stdout.
Any unreadable input, empty input or malformed JSON yields {"ranked": []}
with exit code 0 -- a crash would lose the case, an empty list only scores 0
on a breakout week and 1 on a no-breakout week.

Standard library only. Deterministic: no randomness, no time, no network.
"""

import json
import math
import os
import sys

# --- fitted weights -------------------------------------------------------
# Logistic regression on the 12 practice snapshots (see module docstring).
# FEATURES[i] is standardised with (x - MU[i]) / SD[i], then z = INTERCEPT +
# sum(W[i] * x[i]) and p = 1 / (1 + exp(-z)).
FEATURES = (
    "log_last7", "log_last3", "log_last1", "slope", "slope_se", "slope7",
    "wk_ratio", "fav", "sess", "spike", "spike_recent", "headroom",
    "proj_ratio", "log_age", "log_visits", "trend", "last3_vs_7",
)
W = (
    0.176845, 0.260175, 0.887004, 0.425956, 0.094818, -0.624429,
    -0.234748, 0.432580, 0.270505, -0.378277, 0.297245, -0.688298,
    0.817587, -0.332328, 0.142639, 0.760865, 0.341790,
)
MU = (
    4.624823, 4.712229, 4.727516, 0.015252, 0.052789, 0.014552,
    0.261048, 0.052467, 13.898710, 0.205903, 0.422366, 0.076430,
    0.231531, 3.572775, 8.060291, 0.005957, 0.087406,
)
SD = (
    1.502240, 1.546112, 1.571009, 0.086941, 0.114598, 0.143073,
    0.708051, 0.029847, 7.748136, 0.183199, 0.493936, 0.102326,
    0.457753, 1.581743, 1.314990, 0.138135, 0.399649,
)
INTERCEPT = -5.082324

THRESHOLD = 0.15        # minimum breakout probability to be listed
FALLBACK_PROB = 0.10    # best game still worth a top-2 shot
FALLBACK_TREND = -0.05  # ... only when the platform is not falling
EMPTY_TREND = -0.10     # platform trend below this -> no-breakout week
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
TARGET_VISITS = 100000


def _num(value, default=0.0):
    """Coerce a JSON value to float, tolerating missing / odd types."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if out != out or out in (float("inf"), float("-inf")):
        return default
    return out


def _loglin(values, ages):
    """Log-linear slope (per day) and its standard error over (age, visits).

    Days before release (age < 1) and zero-visit days are dropped, so a game
    released a few days ago does not look explosively growing just because
    its pre-release days were zero.
    """
    pts = [(a, math.log(v)) for a, v in zip(ages, values) if a >= 1 and v > 0]
    if len(pts) < 3:
        return 0.0, 0.5
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    if sxx <= 0:
        return 0.0, 0.5
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    slope = sxy / sxx
    resid = [p[1] - (my + slope * (p[0] - mx)) for p in pts]
    var = sum(r * r for r in resid) / max(1, n - 2)
    return slope, math.sqrt(var / sxx)


def _project30(rate, slope):
    """Expected visits over the next 30 days if `rate` grows at `slope`/day."""
    s = max(-0.05, min(0.15, slope))
    if abs(s) < 1e-9:
        return rate * 30.0
    return rate * (math.exp(30.0 * s) - 1.0) / s


def platform_trend(games):
    """Median last-week / first-week daily-visits ratio over established games.

    Established games (>= 25k visits) are not candidates, so they measure the
    platform's own drift without leaking anything about the picks. A viral
    week drifts up (~+0.20), a normal week is flat (~0.00), a quiet week
    drifts down (~-0.05) and a week where nothing broke out is weaker still
    (~-0.14) in the practice snapshots.
    """
    ratios = []
    for game in games:
        daily = game.get("daily_visits") or []
        if len(daily) < 14 or _num(game.get("visits")) < ELIGIBLE_VISITS:
            continue
        first = sum(_num(v) for v in daily[:7]) / 7.0
        last = sum(_num(v) for v in daily[7:]) / 7.0
        if first > 0:
            ratios.append(last / first)
    if not ratios:
        return 0.0
    ratios.sort()
    return ratios[len(ratios) // 2] - 1.0


def features(game, trend):
    """Feature dict for one game record."""
    daily = [_num(v) for v in (game.get("daily_visits") or [])]
    if not daily:
        daily = [0.0]
    visits = _num(game.get("visits"))
    age = max(1, int(_num(game.get("days_since_release"), 1)))
    n = len(daily)
    ages = [age - n + 1 + i for i in range(n)]
    last1 = daily[-1]
    last3 = sum(daily[-3:]) / min(3, n)
    last7 = sum(daily[-7:]) / min(7, n)
    first7 = sum(daily[:7]) / min(7, n)
    slope, slope_se = _loglin(daily, ages)
    slope7, _ = _loglin(daily[-7:], ages[-7:])
    total14 = sum(daily)
    peak = max(daily)
    remain = max(0.0, TARGET_VISITS - visits)
    wk_ratio = (last7 / first7) if first7 > 0 else (1.0 if last7 > 0 else 0.0)
    return {
        "log_last7": math.log1p(max(0.0, last7)),
        "log_last3": math.log1p(max(0.0, last3)),
        "log_last1": math.log1p(max(0.0, last1)),
        "slope": slope,
        "slope_se": slope_se,
        "slope7": slope7,
        "wk_ratio": math.log(max(0.05, wk_ratio)),
        "fav": _num(game.get("favorites")) / visits if visits > 0 else 0.0,
        "sess": _num(game.get("avg_session_min")),
        "spike": peak / total14 if total14 > 0 else 0.0,
        "spike_recent": 1.0 if peak > 0 and max(daily[-3:]) == peak else 0.0,
        "headroom": math.log1p(min(last7 * 30.0 / remain, 20.0))
        if remain > 0 else 3.0,
        "proj_ratio": math.log1p(min(
            max(0.0, _project30(last7, slope)) / remain, 50.0))
        if remain > 0 else 3.9,
        "log_age": math.log(age),
        "log_visits": math.log1p(max(0.0, visits)),
        "trend": trend,
        "last3_vs_7": math.log1p(max(0.0, last3)) - math.log1p(max(0.0, last7)),
    }


def breakout_prob(feat):
    """Logistic probability from a feature dict."""
    z = INTERCEPT
    for name, w, mu, sd in zip(FEATURES, W, MU, SD):
        z += w * (feat[name] - mu) / sd
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list) or not games:
        return []
    trend = platform_trend(games)
    if trend < EMPTY_TREND:
        return []  # a week where nothing breaks out: empty list scores 1
    scored = []
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        if _num(game.get("visits")) >= ELIGIBLE_VISITS:
            continue
        scored.append((breakout_prob(features(game, trend)), gid))
    scored.sort(key=lambda item: (-item[0], item[1]))
    picks = [gid for prob, gid in scored if prob >= THRESHOLD][:MAX_PICKS]
    if not picks and scored and scored[0][0] >= FALLBACK_PROB \
            and trend >= FALLBACK_TREND:
        picks = [gid for _, gid in scored[:2]]
    return picks


def locate_input():
    """Decide the input path and the output path (either may be None).

    Precedence: explicit argv paths, then the single *.in file under /input
    (output /output/<id>.out), then stdin (output stdout). Locating the
    paths never parses anything, so a malformed input still gets its answer
    file written.
    """
    if len(sys.argv) > 1:
        return sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
    input_dir = "/input"
    try:
        names = sorted(name for name in os.listdir(input_dir)
                       if name.endswith(".in"))
    except OSError:
        names = []
    if names:
        name = names[0]
        return (os.path.join(input_dir, name),
                os.path.join("/output", name[:-3] + ".out"))
    return None, None


def main():
    in_path, out_path = locate_input()
    ranked = []
    try:
        if in_path is not None:
            with open(in_path, "r", encoding="utf-8") as handle:
                snapshot = json.load(handle)
        else:
            snapshot = json.load(sys.stdin)
        ranked = rank_snapshot(snapshot)
    except Exception:
        # Never crash on a case: an empty list is a valid answer.
        ranked = []
    payload = json.dumps({"ranked": ranked}, separators=(",", ":")).encode()
    if out_path:
        directory = os.path.dirname(out_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(out_path, "wb") as handle:
            handle.write(payload)
        os.chmod(out_path, 0o644)
    else:
        sys.stdout.buffer.write(payload + b"\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
