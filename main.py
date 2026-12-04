"""Undervisited Radar: rank Roblox games most likely to pass 100k visits.

Reads every .in snapshot in $MAKEFUN_INPUT_DIR (default /input) and writes
the ranked shortlist as <id>.out to $MAKEFUN_OUTPUT_DIR (default /output).
With no input directory, reads one snapshot from stdin and writes the
answer to stdout. Pure standard library, deterministic.
"""

import json
import math
import os
import sys

LOG100K = math.log(100000.0)


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _slope(ys):
    """Least-squares slope of ys against t = 0..n-1."""
    n = len(ys)
    if n < 2:
        return 0.0
    st = n * (n - 1) / 2.0
    st2 = (n - 1) * n * (2 * n - 1) / 6.0
    sy = sum(ys)
    sty = 0.0
    for t, y in enumerate(ys):
        sty += t * y
    den = n * st2 - st * st
    if den == 0.0:
        return 0.0
    return (n * sty - st * sy) / den


def _std(xs, m):
    if not xs:
        return 0.0
    return math.sqrt(sum((x - m) * (x - m) for x in xs) / len(xs))


def features(g):
    """41 features from one game's 14-day visit history."""
    d = list(g["daily_visits"])
    if len(d) < 14:
        d = [0] * (14 - len(d)) + d
    d = d[-14:]
    visits = g["visits"]
    fav = g["favorites"]
    sess = float(g["avg_session_min"])
    age = g["days_since_release"]
    lg = [math.log1p(x) for x in d]
    m1 = d[-1]
    m3 = _mean(d[-3:])
    m7 = _mean(d[-7:])
    m14 = _mean(d)
    tot = sum(d)
    L1 = math.log1p(m1)
    L3 = math.log1p(m3)
    L7 = math.log1p(m7)
    s_all = _slope(lg)
    s_l7 = _slope(lg[-7:])
    s_l4 = _slope(lg[-4:])
    s_f7 = _slope(lg[:7])
    s_l3 = _slope(lg[-3:])
    accel = s_l7 - s_f7
    first3 = _mean(d[:3])
    first7 = _mean(d[:7])
    r1 = math.log1p(m3) - math.log1p(first3)
    r2 = L7 - math.log1p(first7)
    r3 = L1 - math.log1p(first7)
    fav_share = fav / visits if visits > 0 else 0.0
    log_age = math.log1p(age)
    nz = sum(1 for x in d if x > 0) / 14.0
    mx = max(d)
    peak = d.index(mx)
    dsp = float(13 - peak)
    spike_mag = mx / m3 if m3 > 0 else float(mx)
    recent_share = sum(d[-3:]) / tot if tot > 0 else 0.0
    cv = _std(d, m14) / m14 if m14 > 0 else 0.0
    fnz = None
    for i, x in enumerate(d):
        if x > 0:
            fnz = i
            break
    new_launch = 1.0 if (fnz is not None and fnz >= 11) else 0.0
    dsfnz = float(13 - fnz) if fnz is not None else 14.0
    inter1 = L7 * s_all
    inter2 = L7 * s_l7
    inter3 = L3 * s_l7
    spiked = (mx > 5.0 * m3) and (dsp >= 4.0)
    is_flat = 1.0 if (new_launch == 0.0 and not spiked
                     and -0.03 <= s_all <= 0.03) else 0.0
    log_v = math.log1p(visits)
    today_vs_week = L1 - L7
    log_m14 = math.log1p(m14)
    base = [L1, L3, L7, s_all, s_l7, s_l4, s_f7, accel, r1, r2, r3,
            fav_share, sess, log_age, nz, spike_mag, dsp, recent_share,
            cv, new_launch, dsfnz, inter1, inter2, inter3, is_flat,
            log_v, s_l3, today_vs_week, log_m14]
    # --- trajectory-shape features (indices 29..40) ---
    first_day = math.log1p(d[0])
    early_growth = math.log1p(d[2]) - math.log1p(d[0])
    nz_pat = float(sum(1 for x in d[-7:] if x > 0)
                   - sum(1 for x in d[:7] if x > 0))
    run = 0
    best_run = 0
    up_count = 0
    for i in range(13):
        if d[i + 1] > d[i]:
            run += 1
            up_count += 1
            if run > best_run:
                best_run = run
        else:
            run = 0
    ldiff = [lg[i + 1] - lg[i] for i in range(13)]
    ld_mean = _mean(ldiff)
    ld_vol = _std(ldiff, ld_mean)
    late_early = (m3 - first3) / (m14 + 1.0)
    plateau = sum(1 for x in ldiff if abs(x) < 0.05) / 13.0
    max_jump = max(ldiff)
    max_drop = min(ldiff)
    last3_prev3 = math.log1p(m3) - math.log1p(_mean(d[8:11]))
    zero_last7 = float(sum(1 for x in d[-7:] if x == 0))
    shape = [first_day, early_growth, nz_pat, float(best_run),
             float(up_count), ld_vol, late_early, plateau, max_jump,
             max_drop, last3_prev3, zero_last7]
    return base + shape


def _tree_predict(node, x):
    while True:
        if len(node) == 1:
            return node[0]
        if x[node[0]] <= node[1]:
            node = node[2]
        else:
            node = node[3]


def _gbm_predict(model, x):
    s = model["base"]
    lr = model["lr"]
    for tree in model["trees"]:
        s += lr * _tree_predict(tree, x)
    return s


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def score_game(x, bundle):
    """Blended breakout score for one game's feature vector."""
    p_a = _sigmoid(_gbm_predict(bundle["models"]["A"], x[:29]))
    p_b = _phi((_gbm_predict(bundle["models"]["B"], x)
                - bundle["center"]) / bundle["sigma"])
    p_c = _phi((_gbm_predict(bundle["models"]["C"], x)
                - bundle["center"]) / bundle["sigma"])
    w = bundle["weights"]
    return w[0] * p_a + w[1] * p_b + w[2] * p_c


def rank_snapshot(snapshot, bundle):
    games = snapshot["games"]
    last3 = 0
    first3 = 0
    for g in games:
        dv = g["daily_visits"]
        last3 += sum(dv[-3:])
        first3 += sum(dv[:3])
    drift = last3 / first3 if first3 > 0 else 0.0
    if drift < bundle["drift_min"]:
        return []
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        x = features(g)
        scored.append((g["id"], score_game(x, bundle)))
    scored.sort(key=lambda t: (-t[1], t[0]))
    k = sum(1 for _, s in scored if s >= bundle["threshold"])
    if k < 2:
        k = 2
    if k > 10:
        k = 10
    return [gid for gid, _ in scored[:k]]


def _load_bundle():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "model.json"), "r") as fh:
        return json.load(fh)


def main():
    bundle = _load_bundle()
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = []
    if os.path.isdir(in_dir):
        try:
            names = sorted(n for n in os.listdir(in_dir)
                           if n.endswith(".in"))
        except OSError:
            names = []
    if names:
        for name in names:
            with open(os.path.join(in_dir, name), "r") as fh:
                snapshot = json.load(fh)
            ranked = rank_snapshot(snapshot, bundle)
            with open(os.path.join(out_dir, name[:-3] + ".out"),
                      "w") as fh:
                json.dump({"ranked": ranked}, fh)
                fh.write("\n")
        return 0
    data = sys.stdin.read()
    if not data.strip():
        return 0
    snapshot = json.loads(data)
    ranked = rank_snapshot(snapshot, bundle)
    sys.stdout.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
