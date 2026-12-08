"""Aggregate two follow-up results that the reports quote.

extended_summary.json  mean and standard deviation over seeds of every attacker in
                       review_extended_attack.py (from results/review/*/extended/*.json).
unattackable.json      percentage of malicious test flows whose logit no modelled action
                       within the large budget lowers: min(PGD, grid) >= unmodified logit - 1e-6.
                       All features, mean over 10 seeds, per attack category and overall.
                       Needs the per-flow arrays written by run_study.sh.
"""
import json
from collections import defaultdict

import numpy as np

from common import OUT, load_split

R = OUT / "review"


def extended():
    """Mean and standard deviation over seeds for each extended attacker."""
    out = {}
    for feat in ("full", "nottl"):
        runs = defaultdict(list)
        for f in sorted((R / feat / "extended").glob("*_s*.json")):
            d = json.loads(f.read_text())
            runs[d["method"]].append(d)
        out[feat] = {m: {k: [float(np.mean([d[k] for d in ds])), float(np.std([d[k] for d in ds], ddof=1))]
                         for k in ds[0] if k not in ("method", "seed", "feat", "tau")}
                     for m, ds in sorted(runs.items())}
    return out


def unattackable():
    """Share of malicious flows whose score no allowed action lowers."""
    d = OUT / "study" / "full"
    y = np.load(d / "common.npz")["y_test"]
    df = load_split("test")
    assert np.array_equal(df["label"].to_numpy(), y)
    cat = df["attack_cat"].str.strip().to_numpy()[y == 1]
    out = {}
    for m in ("clean", "act:large"):
        shares = defaultdict(list)
        for s in range(10):
            a = np.load(d / f"{m.replace(':', '_')}_s{s}.npz")
            stuck = np.minimum(a["pgd_large"], a["grid_large"]) >= a["test"][y == 1] - 1e-6
            for c in sorted(set(cat)):
                shares[c].append(100 * stuck[cat == c].mean())
            shares["ALL"].append(100 * stuck.mean())
        out[m] = {c: round(float(np.mean(v)), 1) for c, v in shares.items()}
    return out


if __name__ == "__main__":
    (R / "extended_summary.json").write_text(json.dumps(extended(), indent=1))
    res = unattackable()
    (R / "unattackable.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
