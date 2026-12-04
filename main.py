"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Design (fitted offline on the 12 public practice snapshots):
  - Three gradient-boosted-tree models, 120 depth-3 trees each, lr 0.08,
    min leaf 5, leaf L2 lambda 8.0, Hessian gain:
      * binary model on 29 trajectory features -> P(breakout)
      * regression on log1p(30-day outcome) on 41 features
      * regression on log1p(30-day increment) on 41 features
  - Each regression prediction is mapped to a breakout probability with a
    normal CDF around log(100000) with sigma 0.6.
  - Final score = 0.2 * P_bin + 0.4 * CDF_reg + 0.4 * CDF_inc.
  - Week gate: if the platform's total daily visits in the last 3 days
    divided by the first 3 days is below 1.09, the week is quiet and the
    answer is the empty list. Otherwise take the games scoring at least
    0.18, clipped to between 2 and 10 picks, highest score first.
Pure standard library, deterministic, no network.
"""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

LOG100K = math.log(100000.0)
SIGMA = 0.6
W_BIN = 0.2
W_REG = 0.4
W_INC = 0.4
DRIFT_GATE = 1.09
THRESHOLD = 0.18


def _log1p(x):
    return math.log1p(x if x > 0.0 else 0.0)


def _slope(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def _mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def features(game):
    """41 features per game, in fixed order: 29 base + 12 shape features."""
    d = [float(v) for v in game["daily_visits"]]
    n = len(d)
    lg = [_log1p(v) for v in d]
    idx = list(range(n))
    tot = sum(d)
    last1 = d[-1]
    last3 = d[-3:]
    last7 = d[-7:]
    first3 = d[:3]
    first7 = d[:7]
    m1 = last1
    m3 = _mean(last3)
    m7 = _mean(last7)
    f3 = _mean(first3)
    f7 = _mean(first7)
    s_all = _slope(idx, lg)
    s_l7 = _slope(list(range(7)), lg[-7:])
    s_l4 = _slope(list(range(4)), lg[-4:])
    s_f7 = _slope(list(range(7)), lg[:7])
    s_l3 = _slope(list(range(3)), lg[-3:])
    accel = s_l7 - s_f7
    nz = [i for i, v in enumerate(d) if v > 0]
    first_nz = nz[0] if nz else n
    days_since_first_nz = (n - 1) - first_nz
    peak_i = max(range(n), key=lambda i: d[i])
    days_since_peak = (n - 1) - peak_i
    mx = max(d)
    is_new = 1.0 if first_nz >= n - 3 else 0.0
    is_spike = 1.0 if (mx > 5.0 * max(m3, 1.0) and days_since_peak >= 4) else 0.0
    is_flat = 1.0 if (not is_new and not is_spike and -0.03 <= s_all <= 0.03) else 0.0
    mean = tot / n if n else 0.0
    var = sum((v - mean) ** 2 for v in d) / n if n else 0.0
    cv = math.sqrt(var) / mean if mean > 0 else 0.0
    nz_frac = len(nz) / n if n else 0.0
    visits = float(game["visits"])
    fav_share = float(game["favorites"]) / visits if visits > 0 else 0.0
    lvl = _log1p(m7)
    base = [
        _log1p(m1),
        _log1p(m3),
        _log1p(m7),
        s_all,
        s_l7,
        s_l4,
        s_f7,
        accel,
        _log1p(m3) - _log1p(f3),
        _log1p(m7) - _log1p(f7),
        _log1p(m1) - _log1p(f7),
        fav_share,
        float(game["avg_session_min"]),
        math.log(max(float(game["days_since_release"]), 1.0)),
        nz_frac,
        mx / max(m3, 1.0),
        float(days_since_peak),
        sum(last3) / tot if tot > 0 else 0.0,
        cv,
        is_new,
        float(days_since_first_nz),
        lvl * s_all,
        lvl * s_l7,
        lvl * s_l4,
        is_flat,
        _log1p(visits),
        _log1p(sum(last3)),
        s_l3,
        mx / tot if tot > 0 else 0.0,
    ]
    # --- 12 extra shape features ---
    first_val = d[first_nz] if nz else 0.0
    up7 = 0
    run = 0
    best_run = 0
    for i in range(7, n):
        if d[i] > d[i - 1]:
            up7 += 1
            run += 1
            if run > best_run:
                best_run = run
        else:
            run = 0
    diffs = [lg[i] - lg[i - 1] for i in range(1, n)]
    md = _mean(diffs)
    vol = math.sqrt(sum((x - md) ** 2 for x in diffs) / len(diffs)) if diffs else 0.0
    cv7 = 0.0
    if m7 > 0:
        cv7 = math.sqrt(sum((v - m7) ** 2 for v in last7) / len(last7)) / m7
    early_late = _log1p(f7) - _log1p(m7)
    plateau = 0.0
    if m7 > 0:
        plateau = sum(1 for v in last7 if v >= 0.9 * m7) / 7.0
    slope_nz = 0.0
    if len(nz) >= 2:
        xs = [float(i) for i in nz]
        ys = [lg[i] for i in nz]
        slope_nz = _slope(xs, ys)
    extra = [
        _log1p(first_val),
        (_log1p(last1) - _log1p(first_val)) if first_val > 0 else 0.0,
        slope_nz,
        float(up7),
        float(best_run),
        vol,
        cv7,
        early_late,
        is_new * _log1p(first_val),
        is_new * _log1p(last1),
        plateau,
        math.log(max(visits, 1.0)) - math.log(max(float(game["days_since_release"]), 1.0)),
    ]
    return base + extra


def _tree_value(node, x):
    while "v" not in node:
        if x[node["f"]] <= node["t"]:
            node = node["l"]
        else:
            node = node["r"]
    return node["v"]


def _raw_scores(model, rows):
    init = model["init"]
    lr = model["lr"]
    out = []
    for x in rows:
        s = init
        for tree in model["trees"]:
            s += lr * _tree_value(tree, x)
        out.append(s)
    return out


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _cdf_breakout(pred_outcome):
    z = (LOG100K - math.log(max(pred_outcome, 1.0))) / SIGMA
    return 0.5 * (1.0 - math.erf(z / math.sqrt(2.0)))


def week_drift(games):
    first = 0.0
    last = 0.0
    for g in games:
        d = g["daily_visits"]
        first += sum(d[:3])
        last += sum(d[-3:])
    return last / first if first > 0 else 1.0


def rank_snapshot(snapshot, model):
    games = snapshot["games"]
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    if week_drift(games) < DRIFT_GATE:
        return []
    rows = [features(g) for g in elig]
    rows29 = [r[:29] for r in rows]
    p_bin = [_sigmoid(s) for s in _raw_scores(model["binary"], rows29)]
    pred_out = [math.expm1(s) for s in _raw_scores(model["reg_out"], rows)]
    pred_inc = [math.expm1(s) for s in _raw_scores(model["reg_inc"], rows)]
    scores = []
    for i, g in enumerate(elig):
        p_reg = _cdf_breakout(pred_out[i])
        p_inc = _cdf_breakout(float(g["visits"]) + pred_inc[i])
        scores.append(W_BIN * p_bin[i] + W_REG * p_reg + W_INC * p_inc)
    order = sorted(range(len(elig)), key=lambda i: (-scores[i], i))
    k = sum(1 for s in scores if s >= THRESHOLD)
    k = max(2, min(10, k))
    return [elig[i]["id"] for i in order[:k]]


def load_model():
    with open(os.path.join(HERE, "model.json")) as f:
        return json.load(f)


def main():
    model = load_model()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    names = sorted(fn for fn in os.listdir(INPUT_DIR) if fn.endswith(".in"))
    for fn in names:
        case_id = fn[:-3]
        with open(os.path.join(INPUT_DIR, fn)) as f:
            snapshot = json.load(f)
        ranked = rank_snapshot(snapshot, model)
        with open(os.path.join(OUTPUT_DIR, case_id + ".out"), "w") as f:
            json.dump({"ranked": ranked}, f)
            f.write("\n")


if __name__ == "__main__":
    main()
