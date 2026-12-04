"""Rank eligible games likeliest to pass 100k visits in 30 days.

A logistic model fitted on the 12 public practice snapshots. Level and
growth come from a Theil-Sen log trend (robust to one-day spikes), plus
favorites share and session length (staying power), age, spike shape,
a decaying-growth 30-day projection, and platform drift estimated from
established games. Drift also picks the list length: a strongly falling
platform is a no-breakout week (empty list), then quiet/normal/viral
weeks get 3/5/10 picks.
"""
import json
import math
import os
import statistics as st


def clamp(x, a, b):
    return max(a, min(b, x))


def ts_slope(pts):
    """Median pairwise slope of (day, log visits) points."""
    if len(pts) < 2:
        return 0.0
    return st.median(
        (pts[b][1] - pts[a][1]) / (pts[b][0] - pts[a][0])
        for a in range(len(pts))
        for b in range(a + 1, len(pts))
    )


def drift_of(games):
    slopes = []
    for g in games:
        d = g["daily_visits"]
        if g["visits"] >= 25000 and st.mean(d[:7]) > 20:
            pts = [(i, math.log(max(v, 1))) for i, v in enumerate(d) if v > 0]
            slopes.append(ts_slope(pts))
    return st.median(slopes) if slopes else 0.0


def score(g, drift):
    d = g["daily_visits"]
    n = len(d)
    pts = [(i, math.log(max(v, 1))) for i, v in enumerate(d) if v > 0]
    slope = clamp(ts_slope(pts), -0.35, 0.35)
    pts7 = [p for p in pts if p[0] >= n - 7]
    slope7 = clamp(ts_slope(pts7), -0.35, 0.35) if len(pts7) >= 2 else slope
    lvl = math.exp(st.median([y - slope * (i - (n - 1)) for i, y in pts])) if pts else 0.0
    med = st.median([v for v in d if v > 0]) if any(d) else 0
    pts_ns = [p for p in pts if d[p[0]] <= 4 * max(med, 1)]
    slope_ns = clamp(ts_slope(pts_ns), -0.35, 0.35) if len(pts_ns) >= 2 else slope
    loglvl = math.log1p(lvl)
    fav = g["favorites"] / max(g["visits"], 1)
    logsess = math.log1p(g["avg_session_min"])
    age = g["days_since_release"]
    spike = math.log1p(max(d[-3:]) / max(lvl, 1))
    need = math.log(max(100000 - g["visits"], 1) / 30 / max(lvl, 1))
    peak_i = max(range(n), key=lambda i: d[i])
    proj = g["visits"] + sum(
        lvl * math.exp(clamp(slope, -0.2, 0.25) * (0.97 ** t) * t)
        for t in range(1, 31)
    )
    return (
        -11.415199
        + 0.240077 * loglvl
        + 0.032877 * loglvl ** 2
        + 1.653164 * slope_ns
        + 1.071748 * slope7
        + 10.208017 * fav
        + 0.529530 * logsess
        - 0.019525 * math.log1p(age)
        - 0.430670 * spike
        + 34.134342 * drift
        - 0.217798 * need
        - 0.038593 * (n - 1 - peak_i)
        + 1.096778 * (d[-1] / max(d[peak_i], 1))
        + 0.278841 * math.log1p(proj)
        + 0.672015 * slope * logsess
        - 0.345331 * (age > 90)
        + 0.712797 * (14 <= age <= 60)
    )


def picks(games):
    drift = drift_of(games)
    if drift < -0.017:
        return []
    k = 3 if drift < -0.001 else 5 if drift <= 0.014 else 10
    elig = [g for g in games if g["visits"] < 25000]
    elig.sort(key=lambda g: (-score(g, drift), g["id"]))
    return [g["id"] for g in elig[:k]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), encoding="utf-8") as f:
            games = json.load(f)["games"]
        answer = {"ranked": picks(games)}
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as f:
            json.dump(answer, f)


if __name__ == "__main__":
    main()
