"""Undervisited Radar: rank the games under 25,000 visits most likely to
pass 100,000 visits within 30 days after the snapshot.

Model: logistic regression over per-game trajectory/engagement features
plus snapshot-level "week strength" features, fitted on the 12 public
practice snapshots. The output list length (including the empty list) is
chosen per snapshot by a seeded Monte Carlo estimate of the expected
contest points under the model's own breakout probabilities.
"""
import json
import math
import os
import random
import sys

# Fitted logistic model (standardized features): weights, feature means,
# feature scales, and the bias. Filled in from the practice fit.
WEIGHTS = [-0.220488, 0.555703, 0.424015, -0.217335, 0.410928, 0.332484, 0.413439, 0.256041, -0.676423, 0.332944, 0.314736, -0.328861, 0.392614, 0.351556, -0.845462, 0.261987, 0.477617, -0.025445, 0.221985, -0.113405]
MEANS = [8.060291, 4.727516, 4.712229, 4.624823, 0.016702, 0.017720, 0.052467, 13.898710, 3.572775, 0.852258, 0.904511, 3.362928, 9.651971, 4.968955, 0.011368, 0.003410, 0.130986, 0.073852, 0.005928, 0.006515]
SCALES = [1.314990, 1.571009, 1.546112, 1.502240, 0.099172, 0.145578, 0.029847, 7.748136, 1.581743, 0.287697, 0.865252, 1.620323, 2.051592, 1.414510, 0.152622, 0.018701, 0.050444, 0.195658, 0.019941, 0.022478]
BIAS = -5.624453

W = [1.0 / math.log2(i + 1) for i in range(1, 12)]  # DCG rank weights
CUMW = [0.0]
for _w in W:
    CUMW.append(CUMW[-1] + _w)

MC_SIMS = 3000
MC_SEED = 20261204


def slope_log(daily, part=None):
    """Least-squares slope of log(daily) over the days with visits > 0."""
    if part == "first":
        d = daily[:7]
    elif part == "last":
        d = daily[-7:]
    else:
        d = daily
    pts = [(i, math.log(v)) for i, v in enumerate(d) if v > 0]
    if len(pts) < 2:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def week_stats(games):
    """Snapshot-level signals: how strongly the whole platform is moving."""
    est = [g for g in games if g.get("visits", 0) >= 25000]
    elig = [g for g in games if g.get("visits", 0) < 25000]
    if est:
        num = sum(sum(g.get("daily_visits", [])[-3:]) for g in est)
        den = sum(sum(g.get("daily_visits", [])[:3]) for g in est)
        drift = num / den if den > 0 else 1.0
    else:
        drift = 1.0
    slopes = sorted(slope_log(g.get("daily_visits", [])) for g in elig)
    if slopes:
        m = len(slopes)
        med = slopes[m // 2] if m % 2 else 0.5 * (slopes[m // 2 - 1] + slopes[m // 2])
        pos = 0.9 * (m - 1)
        lo = int(pos)
        frac = pos - lo
        p90 = slopes[lo] * (1 - frac) + slopes[min(lo + 1, m - 1)] * frac
    else:
        med, p90 = 0.0, 0.0
    return math.log(drift) if drift > 0 else 0.0, med, p90


def game_features(g, wk):
    logdrift, medslope, p90slope = wk
    d = g.get("daily_visits", []) or [0]
    v = g.get("visits", 0)
    m3 = sum(d[-3:]) / 3.0
    m7 = sum(d[-7:]) / 7.0
    s = clip(slope_log(d), -0.35, 0.7)
    s7 = clip(slope_log(d, "last"), -0.35, 0.7)
    sfirst = clip(slope_log(d, "first"), -0.35, 0.7)
    favr = g.get("favorites", 0) / max(v, 1)
    sc = clip(s, -0.02, 0.30)
    gsum = sum(math.exp(sc * t) for t in range(1, 31))
    proj = v + m3 * gsum
    return [
        math.log1p(v),
        math.log1p(d[-1]),
        math.log1p(m3),
        math.log1p(m7),
        s,
        s7,
        favr,
        g.get("avg_session_min", 0.0),
        math.log(max(g.get("days_since_release", 1), 1)),
        sum(1 for x in d if x > 0) / 14.0,
        math.log1p(d[-1] / (sum(d[-7:-1]) / 6.0 + 1)),
        math.log((100000 - v) / (30 * m3 + 1)),
        math.log1p(proj),
        math.log1p(g.get("favorites", 0)),
        s7 - sfirst,
        medslope,
        p90slope,
        logdrift,
        s * medslope * 10,
        s * logdrift,
    ]


def breakout_probs(games):
    """Return (eligible games, their breakout probabilities)."""
    wk = week_stats(games)
    elig = [g for g in games if g.get("visits", 0) < 25000]
    probs = []
    for g in elig:
        x = game_features(g, wk)
        z = BIAS
        for xi, wi, mu, sd in zip(x, WEIGHTS, MEANS, SCALES):
            z += wi * (xi - mu) / sd
        p = 1.0 / (1.0 + math.exp(-z)) if -60 < z < 60 else (0.0 if z <= -60 else 1.0)
        probs.append(min(p, 0.98))
    return elig, probs


def choose_picks(elig, probs):
    """Pick the list (possibly empty) maximizing Monte Carlo expected points."""
    order = sorted(range(len(elig)), key=lambda i: (-probs[i], elig[i].get("id", "")))
    ranked_p = [probs[i] for i in order]
    rng = random.Random(MC_SEED)
    n = len(probs)
    kmax = min(10, n)
    # Expected points per candidate length k = 0..kmax.
    exp_pts = [0.0] * (kmax + 1)
    for _ in range(MC_SIMS):
        hits = [rng.random() < p for p in probs]
        total_t = sum(hits)
        if total_t == 0:
            exp_pts[0] += 5.0
            continue
        numer = 0.0
        for k in range(1, kmax + 1):
            if hits[order[k - 1]]:
                numer += W[k - 1]
            denom = CUMW[max(k, min(total_t, 10))]
            score = numer / denom
            pts = 0.0
            if score >= 0.2:
                pts += 2.0
            if score >= 0.4:
                pts += 2.0
            if score >= 0.6:
                pts += 2.0
            exp_pts[k] += pts
    best_k = max(range(kmax + 1), key=lambda k: exp_pts[k])
    return [elig[i].get("id", "") for i in order[:best_k]]


def solve_snapshot(snap):
    games = snap.get("games", [])
    elig, probs = breakout_probs(games)
    if not elig:
        return []
    return choose_picks(elig, probs)


def main():
    in_dir = "/input"
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        with open(os.path.join(in_dir, fn), "r", encoding="utf-8") as f:
            snap = json.load(f)
        picks = solve_snapshot(snap)
        out_path = os.path.join(out_dir, fn[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
