"""Undervisited Radar: rank the Roblox games under 25,000 visits most likely
to pass 100,000 visits within 30 days.

A gradient-boosted-trees ranker (fitted weights in model.json) scores every
eligible game from its 14-day visit history; a week-level drift rule answers
an empty list when the whole platform is too weak for any breakout.

I/O: the grader points MAKEFUN_INPUT_DIR at a directory holding one
"<case>.in" snapshot and MAKEFUN_OUTPUT_DIR at where "<case>.out" goes.
With neither set, the program reads a snapshot from stdin and writes the
answer to stdout.
"""

import json
import math
import os
import sys

# Policy constants (also stored in model.json; the file wins when present).
DRIFT_THRESHOLD = 1.09
P_THRESHOLD = 0.15
K_MIN = 2
K_MAX = 10
MAX_VISITS = 25000


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _log_slope(values):
    """Least-squares slope of log1p(daily visits) against day index."""
    n = len(values)
    if n < 2:
        return 0.0
    ys = [math.log1p(v if v > 0 else 0.0) for v in values]
    mid = (n - 1) / 2.0
    mean_y = sum(ys) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        d = i - mid
        num += d * (y - mean_y)
        den += d * d
    return num / den if den else 0.0


def features(game):
    """29 features from one game's snapshot record.

    daily_visits is oldest first, most recent last (14 entries on hidden
    snapshots; the worked example ships 7).
    """
    daily = [max(0, int(v)) for v in game.get("daily_visits", [])]
    n = len(daily)
    if n == 0:
        daily = [0]
        n = 1
    last1 = daily[-1]
    last3 = _mean(daily[-3:])
    last7 = _mean(daily[-7:])
    first3 = _mean(daily[:3])
    first7 = _mean(daily[:7])
    total = sum(daily)
    peak_value = max(daily)
    peak_day = daily.index(peak_value)
    visits = game.get("visits", total)
    favorites = game.get("favorites", 0)
    session = float(game.get("avg_session_min", 0.0))
    age = game.get("days_since_release", 0)

    slope_all = _log_slope(daily)
    slope_last7 = _log_slope(daily[-7:])
    slope_last4 = _log_slope(daily[-4:])
    slope_first7 = _log_slope(daily[:7])
    acceleration = slope_last7 - slope_first7

    nonzero_days = [i for i, v in enumerate(daily) if v > 0]
    first_nonzero = nonzero_days[0] if nonzero_days else n
    # A new launch: its first day with any visits is within the last 3 days.
    new_launch = 1.0 if (nonzero_days and first_nonzero >= n - 3) else 0.0
    # A spike: one day's visits dwarf the recent level, and the peak is
    # at least 4 days old, so the spike has already faded.
    spiked = 1.0 if (peak_value > 5.0 * last3 and (n - 1 - peak_day) >= 4) else 0.0
    # Flat: not a launch, not a spike, and its whole-window log slope is
    # essentially zero. Flat games almost never break out.
    is_flat = 1.0 if (new_launch == 0.0 and spiked == 0.0
                      and -0.03 <= slope_all <= 0.03) else 0.0

    mean_daily = total / n
    variance = sum((v - mean_daily) ** 2 for v in daily) / n
    cv = (math.sqrt(variance) / mean_daily) if mean_daily > 0 else 0.0

    log_last1 = math.log1p(last1)
    log_last3 = math.log1p(last3)
    log_last7 = math.log1p(last7)

    return [
        log_last1,
        log_last3,
        log_last7,
        math.log1p(first3),
        math.log1p(first7),
        math.log1p(visits),
        math.log1p(peak_value),
        slope_all,
        slope_last7,
        slope_last4,
        slope_first7,
        acceleration,
        math.log((last3 + 1.0) / (first3 + 1.0)),
        math.log((last7 + 1.0) / (first7 + 1.0)),
        math.log((last3 + 1.0) / (last7 + 1.0)),
        (favorites / visits) if visits > 0 else 0.0,
        session,
        math.log1p(age),
        len(nonzero_days) / n,
        math.log((peak_value + 1.0) / (last3 + 1.0)),
        float(n - 1 - peak_day),
        (sum(daily[-3:]) / total) if total > 0 else 0.0,
        cv,
        new_launch,
        float(n - first_nonzero),
        log_last3 * slope_all,
        log_last3 * slope_last7,
        log_last7 * slope_all,
        is_flat,
    ]


def _tree_value(tree, x):
    while isinstance(tree, list):
        feature, threshold, left, right = tree
        tree = left if x[feature] <= threshold else right
    return tree


def predict_proba(model, x):
    raw = model["init"]
    step = model["lr"]
    total = 0.0
    for tree in model["trees"]:
        total += _tree_value(tree, x)
    raw += step * total
    if raw >= 0.0:
        return 1.0 / (1.0 + math.exp(-raw))
    e = math.exp(raw)
    return e / (1.0 + e)


def week_drift(games):
    """Total daily visits in the last 3 days over the first 3 days."""
    last3 = 0
    first3 = 0
    for game in games:
        daily = game.get("daily_visits", [])
        last3 += sum(daily[-3:])
        first3 += sum(daily[:3])
    if first3 > 0:
        return last3 / first3
    return float("inf") if last3 > 0 else 1.0


def solve(snapshot, model):
    games = snapshot.get("games", [])
    policy = model.get("policy", {})
    drift_threshold = policy.get("drift_threshold", DRIFT_THRESHOLD)
    if week_drift(games) < drift_threshold:
        return []
    scored = []
    for game in games:
        if game.get("visits", 0) >= MAX_VISITS:
            continue
        p = predict_proba(model, features(game))
        scored.append((-p, game["id"], p))
    # Highest probability first; ties broken by id so runs are identical.
    scored.sort(key=lambda item: (item[0], item[1]))
    p_threshold = policy.get("p_threshold", P_THRESHOLD)
    k_min = policy.get("k_min", K_MIN)
    k_max = policy.get("k_max", K_MAX)
    k = sum(1 for _, _, p in scored if p >= p_threshold)
    k = max(k_min, min(k_max, k))
    return [game_id for _, game_id, _ in scored[:k]]


def _load_model():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "model.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _find_dirs():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR")
    if not in_dir:
        if os.path.isdir("/input"):
            in_dir = "/input"
        elif os.path.isdir("input"):
            in_dir = "input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if not out_dir:
        if os.path.isdir("/output"):
            out_dir = "/output"
        elif os.path.isdir("output"):
            out_dir = "output"
    return in_dir, out_dir


def main():
    in_dir, out_dir = _find_dirs()
    if in_dir:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if not names:
            return
        name = names[0]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            snapshot = json.load(f)
        ranked = solve(snapshot, _load_model())
        out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
        text = json.dumps({"ranked": ranked})
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
                f.write(text)
        else:
            sys.stdout.write(text)
        return
    data = sys.stdin.read()
    if not data.strip():
        sys.stdout.write(json.dumps({"ranked": []}))
        return
    snapshot = json.loads(data)
    sys.stdout.write(json.dumps({"ranked": solve(snapshot, _load_model())}))


if __name__ == "__main__":
    main()
