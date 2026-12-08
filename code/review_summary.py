"""Summary tables for the follow-up experiments, using the report's own metrics and decision rule."""
import json
import re
import sys
from collections import defaultdict

import numpy as np

from analyze import BUDGETS, ST, load, metrics, paired, verdict
from common import OUT

R = OUT / "review"


def load_review(feat):
    """Load the saved runs of the follow-up baselines."""
    d = R / feat
    common = np.load(ST / feat / "common.npz")
    runs = defaultdict(dict)
    for f in sorted(d.glob("*_s*.npz")):
        m = re.match(r"(.+)_s(\d+)$", f.stem)
        runs[m.group(1).replace("_", ":")][int(m.group(2))] = dict(np.load(f))
    return common, runs


def build(feat):
    """Metrics for the study methods and follow-up baselines together."""
    common, study = load(feat)[0], load(feat)[2]
    _, review = load_review(feat)
    rng = np.random.RandomState(12345)
    n_ben = int((common["y_test"] == 0).sum())
    split = np.zeros(n_ben, bool)
    split[rng.choice(n_ben, n_ben // 2, replace=False)] = True
    return {m: {s: metrics(r, common, split) for s, r in seeds.items()} for m, seeds in {**study, **review}.items()}


def row(M, m, view="test"):
    """One table row: mean and standard deviation of each metric."""
    s = sorted(M[m])
    f = lambda k: (np.mean([M[m][x][view][k] for x in s]), np.std([M[m][x][view][k] for x in s], ddof=1))
    return len(s), f("clean"), f("small"), f("medium"), f("large"), f("large_novel")


def main():
    out = {}
    for feat in ("full", "nottl"):
        M = build(feat)
        print(f"\n===== {feat}: TPR at 1% FPR on benign test flows")
        order = ["clean", "rf", "immut-mlp", "immut-rf", "strict-mlp", "strict-rf", "strictnoct-mlp", "strictnoct-rf",
                 "act:small", "act:medium", "act:large", "rand:small", "rand:medium", "rand:large", "corner:large",
                 "fscon:large", "rfaug:large"]
        for m in order:
            if m not in M:
                continue
            n, c, s, md, l, nv = row(M, m)
            print(f"{m:18s} n={n:2d} clean {c[0]:5.1f}±{c[1]:.1f}  S {s[0]:5.1f}  M {md[0]:5.1f}  L {l[0]:5.1f}±{l[1]:.1f}  novelL {nv[0]:5.1f}")
        out[feat] = {}
        print("\nVerdicts (Action-AT minus X) at matched budgets; rule: 95% CI improvement + non-inferiority within 1 pt")
        for view in ("test", "val"):
            for B in BUDGETS:
                for base in ("immut-mlp", "strict-mlp", f"rand:{B}", "corner:large"):
                    if base not in M or (base == "corner:large" and B != "large"):
                        continue
                    c, r = paired(M, f"act:{B}", base, "clean", view), paired(M, f"act:{B}", base, B, view)
                    if c is None or r is None:
                        continue
                    v = verdict(c, r)
                    out[feat][f"{view}/{B}/{base}"] = {"clean": c["mean"], "clean_ci": c["ci95"], "robust": r["mean"], "robust_ci": r["ci95"], "verdict": v, "n": c["n"]}
                    print(f"[{view:4s}] act:{B:6s} vs {base:12s} n={c['n']:2d} clean {c['mean']:+5.1f} [{c['ci95'][0]:+.1f},{c['ci95'][1]:+.1f}]  robust {r['mean']:+5.1f} [{r['ci95'][0]:+.1f},{r['ci95'][1]:+.1f}]  {v}")
        # FPR-achieved and 0.1 / 5% FPR views of the removal baselines
        for tn in ("test_fpr0.1", "test_fpr5", "dep"):
            print(f"-- view {tn}")
            for m in ("act:large", "fscon:large", "immut-mlp", "strict-mlp"):
                if m in M:
                    n, c, s, md, l, nv = row(M, m, tn)
                    print(f"{m:14s} clean {c[0]:5.1f} L {l[0]:5.1f}")
    (R / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
