"""Undervisited Radar: rank Roblox games most likely to pass 100k visits.

Reads one snapshot (MAKEFUN_INPUT_DIR/*.in, default /input, stdin fallback),
writes a ranked shortlist of at most 10 eligible game ids to
MAKEFUN_OUTPUT_DIR/<id>.out (default /output, stdout fallback).

Model: three gradient-boosted-tree models fitted offline and shipped in
model.json next to this file:
  A: binary P(breakout) on 29 base features,
  B: regression on log1p(30-day total visits) on 41 features,
  C: regression on log1p(30-day visit increment) on 41 features.
Each regression is mapped to a breakout probability by a normal CDF centred
at log(100_000); final score = 0.1*A + 0.45*B + 0.45*C. A weekly drift gate
(total visits last 3 days / first 3 days < 1.09) outputs an empty list.
Pure standard library, deterministic.
"""

import json
import math
import os
import sys

DRIFT_GATE = 1.09
THRESHOLD = 0.12
WEIGHTS = (0.1, 0.45, 0.45)
CDF_CENTER = math.log(100000.0)
CDF_SIGMA = 0.5


def _log1p(x):
    return math.log1p(x if x > 0 else 0.0)


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _slope(ys):
    """Ordinary-least-squares slope of ys against 0..n-1."""
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = _mean(ys)
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        dx = i - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den else 0.0


def _std(xs):
    if not xs:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def features(game):
    """41 features from one game record. Order is part of the model."""
    d = [max(0, int(v)) for v in game.get("daily_visits", [])]
    n = len(d)
    if n == 0:
        d = [0]
        n = 1
    visits = max(0, int(game.get("visits", 0)))
    favs = max(0, int(game.get("favorites", 0)))
    session = float(game.get("avg_session_min", 0.0) or 0.0)
    age = max(1, int(game.get("days_since_release", 1)))

    logd = [_log1p(v) for v in d]
    last1 = d[-1]
    last3 = d[-3:]
    last7 = d[-7:]
    first3 = d[:3]
    first7 = d[:7]
    m_last1 = float(last1)
    m_last3 = _mean(last3)
    m_last7 = _mean(last7)
    m_first3 = _mean(first3)
    m_first7 = _mean(first7)
    m_all = _mean(d)
    total = sum(d)

    s_all = _slope(logd)
    s_last7 = _slope(logd[-7:])
    s_last4 = _slope(logd[-4:])
    s_first7 = _slope(logd[:7])
    accel = s_last7 - s_first7

    def lratio(a, b):
        return math.log((a + 1.0) / (b + 1.0))

    mx = max(d)
    peak_i = d.index(mx)
    days_since_peak = (n - 1) - peak_i
    spiked = 1.0 if (mx > 5.0 * m_last3 and days_since_peak >= 4) else 0.0
    new_launch = 1.0 if age <= 3 else 0.0
    is_flat = 1.0 if (not new_launch and not spiked
                     and -0.03 <= s_all <= 0.03) else 0.0

    first_nz = next((i for i, v in enumerate(d) if v > 0), n)
    days_since_first = (n - 1) - first_nz if first_nz < n else n

    base = [
        _log1p(m_last1),                 # 0 log last-1-day mean
        _log1p(m_last3),                 # 1 log last-3-day mean
        _log1p(m_last7),                 # 2 log last-7-day mean
        s_all,                           # 3 slope, full window
        s_last7,                         # 4 slope, last 7 days
        s_last4,                         # 5 slope, last 4 days
        s_first7,                        # 6 slope, first 7 days
        accel,                           # 7 acceleration
        lratio(m_last3, m_first3),       # 8 level ratio last3/first3
        lratio(m_last7, m_first7),       # 9 level ratio last7/first7
        lratio(m_last3, _mean(d[7:10]) if n >= 10 else m_first3),  # 10
        favs / visits if visits else 0.0,  # 11 favorites share
        session,                         # 12 avg session length
        _log1p(age),                     # 13 log age
        sum(1 for v in d if v > 0) / n,  # 14 nonzero fraction
        mx / m_last3 if m_last3 > 0 else 0.0,  # 15 spike magnitude
        float(days_since_peak),          # 16 days since peak
        sum(last3) / total if total > 0 else 0.0,  # 17 recent-3 share
        _std(d) / m_all if m_all > 0 else 0.0,     # 18 coeff. of variation
        new_launch,                      # 19 new-launch flag
        float(days_since_first),         # 20 days since first nonzero
        _log1p(visits),                  # 21 log total visits
        _log1p(m_all),                   # 22 log mean daily
        _log1p(mx),                      # 23 log max daily
        _log1p(m_last3) * s_all,         # 24 level x slope interaction
        _log1p(m_last3) * s_last7,       # 25 level x slope interaction
        _log1p(m_last3) * s_last4,       # 26 level x slope interaction
        is_flat,                         # 27 is_flat flag
        _log1p(last1) - _log1p(m_last3),  # 28 last day vs last-3 mean
    ]

    # --- trajectory-shape features (regressions only) ---
    first_nz_val = d[first_nz] if first_nz < n else 0
    early_growth = _slope(logd[:5])
    nz_ind = [1.0 if v > 0 else 0.0 for v in d]
    nz_slope = _slope(nz_ind)
    longest_run = 0
    run = 0
    up_days = 0
    for i in range(n - 1):
        if d[i + 1] > d[i]:
            up_days += 1
            run += 1
            longest_run = max(longest_run, run)
        else:
            run = 0
    diffs = [logd[i + 1] - logd[i] for i in range(n - 1)]
    logdiff_vol = _std(diffs)
    contrast = (m_last3 - m_first3) / (m_all + 1.0)
    plateau = 0
    for i in range(n - 1):
        if abs(d[i + 1] - d[i]) <= 0.05 * max(d[i], 1):
            plateau += 1
    plateau_frac = plateau / (n - 1) if n > 1 else 0.0
    max_jump = max(diffs) if diffs else 0.0
    max_drop = min(diffs) if diffs else 0.0
    nz_last7 = [v for v in d[-7:] if v > 0]
    nz_first7 = [v for v in d[:7] if v > 0]
    half_nz_ratio = lratio(_mean(nz_last7), _mean(nz_first7))
    zero_last7 = sum(1 for v in d[-7:] if v == 0)

    shape = [
        _log1p(first_nz_val),   # 29 first nonzero day's value
        early_growth,           # 30 early launch growth
        nz_slope,               # 31 nonzero-pattern slope
        float(longest_run),     # 32 longest up-day run
        float(up_days),         # 33 up-day count
        logdiff_vol,            # 34 log-diff volatility
        contrast,               # 35 early/late contrast
        plateau_frac,           # 36 plateau fraction
        max_jump,               # 37 max single-day log jump
        max_drop,               # 38 max single-day log drop
        half_nz_ratio,          # 39 nonzero level, late vs early half
        float(zero_last7),      # 40 zero days in last 7
    ]
    return base + shape


def _tree_predict(tree, x):
    while True:
        if "v" in tree:
            return tree["v"]
        tree = tree["l"] if x[tree["f"]] <= tree["t"] else tree["r"]


def _model_predict(model, x):
    total = model["base"]
    for tree in model["trees"]:
        total += model["lr"] * _tree_predict(tree, x)
    return total


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def load_model():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "model.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def rank(snapshot, model):
    games = snapshot.get("games", [])
    eligible = [g for g in games if int(g.get("visits", 0)) < 25000]

    # Weekly drift gate: total visits last 3 days vs first 3 days.
    first3 = 0
    last3 = 0
    for g in games:
        d = g.get("daily_visits", [])
        if len(d) >= 3:
            first3 += sum(d[:3])
            last3 += sum(d[-3:])
    drift = (last3 / first3) if first3 > 0 else 0.0
    if drift < model.get("drift_gate", DRIFT_GATE):
        return []

    w = model.get("weights", list(WEIGHTS))
    sigma = model.get("cdf_sigma", CDF_SIGMA)
    center = model.get("cdf_center", CDF_CENTER)
    threshold = model.get("threshold", THRESHOLD)
    scored = []
    for g in eligible:
        x = features(g)
        pa = _sigmoid(_model_predict(model["models"][0], x[:29]))
        pb = _norm_cdf((_model_predict(model["models"][1], x) - center) / sigma)
        pc = _norm_cdf((_model_predict(model["models"][2], x) - center) / sigma)
        score = w[0] * pa + w[1] * pb + w[2] * pc
        scored.append((score, str(g["id"])))
    scored.sort(key=lambda t: (-t[0], t[1]))
    k = sum(1 for s, _ in scored if s >= threshold)
    k = max(2, min(10, k))
    return [gid for _, gid in scored[:k]]


def main(argv):
    model = load_model()
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if in_dir and os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        if not names:
            return 0
        name = names[0]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            snapshot = json.load(f)
        ranked = rank(snapshot, model)
        out_path = os.path.join(out_dir or "/output",
                                name[:-3] + ".out")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": ranked}) + "\n")
        return 0
    # Fallback: snapshot on stdin, answer on stdout.
    snapshot = json.load(sys.stdin)
    ranked = rank(snapshot, model)
    sys.stdout.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
