#!/usr/bin/env python3
"""Undervisited Radar — Make.fun bounty entry.

Reads one JSON snapshot of Roblox game records and writes a ranked shortlist
of the games under 25,000 total visits most likely to pass 100,000 visits
within the 30 days after the snapshot.

Approach: gradient-boosted trees (120 depth-3 trees) trained on the 12
public practice snapshots the kit ships. Each eligible game is scored from
29 features of its 14-day visit history — recent level, log-linear growth
slopes and acceleration, level ratios, favorites share, session length,
age, spike-ness, a new-launch flag, and a flat-trajectory flag (flat games
almost never break out, so the trees can split on that archetype exactly). A platform-drift check answers an
empty list on quiet weeks where nothing breaks out.

I/O contract (competition rules): for each test the entry reads the snapshot
from /input/<id>.in and writes its answer to /output/<id>.out. The input
and output directories come from MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
(defaults /input and /output). With exactly two positional arguments
(input file, output file) it processes that one file instead — for local
testing only.

Pure stdlib, deterministic (no randomness, no wall clock, no network), fast
(a few hundred games x 120 tiny trees is far under the 2 s cap per test).
The fitted model lives in model.json next to this file; if it is absent the
program falls back to a simple level+growth heuristic so local checks still
run.
"""

import json
import math
import os
import statistics
import sys

FEATURE_NAMES = [
    "log_last1", "log_last3", "log_last7",
    "slope_all", "slope_late", "slope_last4", "slope_early", "accel",
    "log_ratio37", "log_ratio77", "log_ratio7f",
    "favr", "sess", "log_age", "nz_frac",
    "log_V", "log_R", "log_cover",
    "last_over_last3", "spike", "max_age", "last_over_max",
    "recent_share", "cv",
    "is_new", "log_last3_x_new", "log_last1_x_slope", "log_last3_x_slope",
    "is_flat",
]

DEFAULT_POLICY = {"empty_drift": 1.09, "p_threshold": 0.15, "min_picks": 2, "max_picks": 10}


def _log_slope(d, a, b):
    """Least-squares slope of log(v+1) over days a..b inclusive."""
    n = b - a + 1
    if n < 2:
        return 0.0
    ys = [math.log(v + 1) for v in d[a:b + 1]]
    mx = (a + b) / 2.0
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in range(a, b + 1)) or 1.0
    return sum((x - mx) * (y - my) for x, y in zip(range(a, b + 1), ys)) / den


def features(g):
    """29 features for one game. Windows shrink gracefully for shorter
    series (the tiny 7-day example); for 14-day snapshots this is the
    exact feature set the model was trained on."""
    d = list(g["daily_visits"])
    n = len(d)
    V = g["visits"]
    last1 = d[-1]
    last3 = sum(d[-3:]) / 3.0
    w7 = min(7, n)
    last7 = sum(d[-w7:]) / float(w7)
    first7 = sum(d[:w7]) / float(w7)
    nz = sum(1 for v in d if v > 0)
    favr = min(g["favorites"] / max(V, 1), 0.2)
    sess = g["avg_session_min"]
    age = max(g["days_since_release"], 1)
    R = max((100000 - V) / 30.0, 1.0)
    mxd = max(d)
    argmx = d.index(mxd)
    s_all = _log_slope(d, 0, n - 1)
    s_late = _log_slope(d, n - w7, n - 1)
    s_last4 = _log_slope(d, max(0, n - 4), n - 1)
    s_early = _log_slope(d, 0, min(6, n - 1))
    is_new = 1.0 if nz <= 3 else 0.0
    # Archetype flags (same definitions as the analysis archetype()).
    is_spike = 1.0 if (mxd > 5.0 * (last3 + 1.0) and argmx < n - 3) else 0.0
    is_flat = 1.0 if (nz > 3 and is_spike == 0.0 and -0.03 <= s_all <= 0.03) else 0.0
    ll1 = math.log1p(last1)
    ll3 = math.log1p(last3)
    return [
        ll1, ll3, math.log1p(last7),
        s_all, s_late, s_last4, s_early, s_late - s_early,
        math.log((last3 + 1) / (first7 + 1)),
        math.log((last3 + 1) / (last7 + 1)),
        math.log((last7 + 1) / (first7 + 1)),
        favr, sess / 20.0, math.log(age), nz / float(n),
        math.log1p(V), math.log(R), math.log((last3 + 1) / R),
        d[-1] / (last3 + 1.0),
        mxd / (last3 + 1.0),
        (n - 1 - argmx) / 13.0,
        d[-1] / (mxd + 1.0),
        sum(d[-3:]) / (sum(d) + 1.0),
        statistics.pstdev(d) / (statistics.mean(d) + 1.0),
        is_new,
        ll3 * is_new,
        ll1 * max(0.0, s_late),
        ll3 * max(0.0, s_late),
        is_flat,
    ]


def week_drift(games):
    """Platform drift: mean total daily visits over the last 3 days divided
    by the mean over the first 3 days. Growing weeks drift up (1.14-2.09 in
    practice); no-breakout weeks stay near 1.0 (0.98-1.05)."""
    if not games:
        return 1.0
    n = len(games[0]["daily_visits"])
    tot = [sum(g["daily_visits"][i] for g in games) for i in range(n)]
    first = sum(tot[:3]) / 3.0
    last = sum(tot[-3:]) / 3.0
    return last / (first + 1.0)


def _tree_value(tree, x):
    node = tree
    while "feat" in node:
        node = node["left"] if x[node["feat"]] <= node["thr"] else node["right"]
    return node["pred"]


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class Model:
    def __init__(self, data):
        self.base = data["base"]
        self.lr = data["lr"]
        self.trees = data["trees"]
        self.policy = data.get("policy", DEFAULT_POLICY)

    def probability(self, x):
        total = self.base
        for tree in self.trees:
            total += self.lr * _tree_value(tree, x)
        return _sigmoid(total)


def load_model():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "model.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return Model(json.load(f))
    except (OSError, ValueError, KeyError):
        return None


def rank_snapshot(snapshot, model):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot.get("games") or []
    policy = (model.policy if model is not None else DEFAULT_POLICY)
    drift = week_drift(games)
    if drift < policy["empty_drift"]:
        return []
    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []
    if model is not None:
        scored = []
        for g in eligible:
            p = model.probability(features(g))
            scored.append((p, g["id"]))
        scored.sort(key=lambda t: -t[0])
        k = sum(1 for p, _ in scored if p >= policy["p_threshold"])
        k = max(policy["min_picks"], min(policy["max_picks"], k))
        return [gid for _, gid in scored[:k]]
    # Fallback heuristic (no model file): level + recent growth.
    def heur(g):
        d = g["daily_visits"]
        last3 = sum(d[-3:]) / 3.0
        s_late = _log_slope(d, max(0, len(d) - 7), len(d) - 1)
        return math.log1p(last3) + 2.0 * max(0.0, s_late)
    eligible.sort(key=heur, reverse=True)
    k = policy["max_picks"]
    return [g["id"] for g in eligible[:k]]


def process_file(in_path, out_path, model):
    with open(in_path, "r", encoding="utf-8") as f:
        snapshot = json.load(f)
    ranked = rank_snapshot(snapshot, model)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    model = load_model()
    if len(argv) == 3:
        process_file(argv[1], argv[2], model)
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        try:
            process_file(in_path, out_path, model)
        except (OSError, ValueError, KeyError):
            # A malformed input must not kill the other cases; write an
            # empty answer so the case at least fails cleanly.
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"ranked": []}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
