"""Analysis of the full study from saved per-flow results (study.py).

Thresholds (all at 1% FPR):
  test  set on all benign test flows (retrospective comparison at one empirical FPR)
  val   set on the validation split (deployment view, training distribution)
  dep   set on a random half of the benign test flows; FPR and TPR are then
        measured on the other half of the benign flows and on all attacks
        (deployment view, test distribution, independent calibration)

Statistics (decision rule fixed before the study was run): paired by seed; margin delta = 1
percentage point.
  A dominates B   95% CI of A-B above 0 on one axis and above -delta on the other
                  (improvement plus non-inferiority)
  equivalent      90% CI of A-B within (-delta, +delta) on both axes (TOST, alpha = .05)
  trade-off       both A and B satisfy the dominance condition
Holm correction is applied to the primary family: Action-AT vs constrained
FS-AT at matched budgets, both feature sets, both axes.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from common import OUT

DELTA = 1.0
BUDGETS = ["small", "medium", "large"]
ST = OUT / "study"


def load(feat):
    """Load the saved per-flow scores of every run for one feature set."""
    d = ST / feat
    common = np.load(d / "common.npz")
    info = json.loads((d / "info.json").read_text())
    runs = defaultdict(dict)
    for f in sorted(d.glob("*_s*.npz")):
        m = re.match(r"(.+)_s(\d+)$", f.stem)
        method, seed = m.group(1).replace("_", ":"), int(m.group(2))
        runs[method][seed] = dict(np.load(f))
        runs[method][seed]["meta"] = json.loads(f.with_suffix(".json").read_text())
    return common, info, runs


def thresholds(run, y_test, y_val, split):
    """Alarm thresholds for each protocol: test benign flows, validation, calibration half, 0.1% and 5% FPR."""
    ben = run["test"][y_test == 0]
    return {"test": float(np.quantile(ben, 0.99)),
            "val": float(np.quantile(run["val"][y_val == 0], 0.99)),
            "dep": float(np.quantile(ben[split], 0.99)),
            "test_fpr0.1": float(np.quantile(ben, 0.999)),   # operating-point sensitivity
            "test_fpr5": float(np.quantile(ben, 0.95))}


def metrics(run, common, split):
    """All per-run metrics in percent."""
    y, yv, novel = common["y_test"], common["y_val"], common["novel"]
    att, ben = y == 1, y == 0
    nov_att = novel[att]
    taus = thresholds(run, y, yv, split)
    ben_scores = run["test"][ben]
    out = {}
    for tn, tau in taus.items():
        r = {}
        r["fpr"] = 100 * float((ben_scores >= tau).mean()) if tn != "dep" else 100 * float((ben_scores[~split] >= tau).mean())
        clean_det = run["test"][att] >= tau
        r["clean"] = 100 * float(clean_det.mean())
        r["clean_novel"] = 100 * float(clean_det[nov_att].mean())
        for b in BUDGETS:
            worst = run[f"grid_{b}"]
            if f"pgd_{b}" in run:
                worst = np.minimum(worst, run[f"pgd_{b}"])
            det = worst >= tau      # attacks start from the clean flow, so det implies clean_det
            r[b] = 100 * float(det.mean())
            r[b + "_novel"] = 100 * float(det[nov_att].mean())
            if f"pgd_{b}" in run:
                r[b + "_gridonly"] = 100 * float(((run[f"pgd_{b}"] >= tau) & (run[f"grid_{b}"] < tau)).mean())
        for fs in ("fsu", "fsc"):
            if fs in run:
                ev = run[fs] < tau
                r[fs] = 100 * float((~ev).mean())
                r[fs + "_viol"] = 100 * float(run[fs + "_violates"][ev].mean()) if ev.any() else float("nan")
        out[tn] = r
    out["auroc"] = auroc(run["test"], y)
    return out


def auroc(s, y):
    """Area under the ROC curve, in percent."""
    from sklearn.metrics import roc_auc_score
    return 100 * float(roc_auc_score(y, s))


def all_metrics(feat):
    """Metrics for every method and seed of one feature set."""
    common, info, runs = load(feat)
    rng = np.random.RandomState(12345)
    n_ben = int((common["y_test"] == 0).sum())
    split = np.zeros(n_ben, bool)
    split[rng.choice(n_ben, n_ben // 2, replace=False)] = True   # calibration half
    M = {m: {s: metrics(r, common, split) for s, r in seeds.items()} for m, seeds in runs.items()}
    return M, info, runs


def summary(M, view="test"):
    """Mean and standard deviation over seeds for each method and metric."""
    out = {}
    for m, seeds in M.items():
        keys = seeds[next(iter(seeds))][view].keys()
        out[m] = {"n": len(seeds)}
        for k in keys:
            v = np.array([seeds[s][view][k] for s in seeds])
            out[m][k] = (float(np.nanmean(v)), float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0)
        a = np.array([seeds[s]["auroc"] for s in seeds])
        out[m]["auroc"] = (float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0)
    return out


def paired(M, a, b, key, view="test"):
    """Seed-paired difference between methods a and b, with t-intervals and p-values."""
    seeds = sorted(set(M.get(a, {})) & set(M.get(b, {})))
    d = np.array([M[a][s][view][key] - M[b][s][view][key] for s in seeds])
    n = len(d)
    if n < 2:
        return None
    se = d.std(ddof=1) / np.sqrt(n)
    t95, t90 = stats.t.ppf(0.975, n - 1), stats.t.ppf(0.95, n - 1)
    p_gt0 = float(stats.t.sf(d.mean() / se, n - 1)) if se > 0 else (0.0 if d.mean() > 0 else 1.0)
    p_lt0 = float(stats.t.cdf(d.mean() / se, n - 1)) if se > 0 else (0.0 if d.mean() < 0 else 1.0)
    return {"n": n, "mean": float(d.mean()), "ci95": (float(d.mean() - t95 * se), float(d.mean() + t95 * se)),
            "ci90": (float(d.mean() - t90 * se), float(d.mean() + t90 * se)), "p_better": p_gt0, "p_worse": p_lt0}


def verdict(c, r, delta=None):
    """c, r: paired results on the clean and robust axes for A - B."""
    DELTA_ = DELTA if delta is None else delta
    better = lambda x: x["ci95"][0] > 0
    worse = lambda x: x["ci95"][1] < 0
    noninf = lambda x: x["ci95"][0] > -DELTA_
    noninf_rev = lambda x: x["ci95"][1] < DELTA_      # B non-inferior to A
    equiv = lambda x: -DELTA_ < x["ci90"][0] and x["ci90"][1] < DELTA_
    a_dom = (better(c) and noninf(r)) or (better(r) and noninf(c))
    b_dom = (worse(c) and noninf_rev(r)) or (worse(r) and noninf_rev(c))
    if a_dom and b_dom:         # each wins one axis and is within the margin on the other
        return "trade-off"
    if a_dom:
        return "A dominates"
    if b_dom:
        return "B dominates"
    if equiv(c) and equiv(r):
        return "equivalent"
    return "inconclusive"


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def comparisons(M, view="test", delta=None):
    """Budget-matched comparisons of Action-AT against every baseline, at each evaluation budget."""
    rows = []
    for B in BUDGETS:
        A = f"act:{B}"
        if A not in M:
            continue
        for base in [f"fscon:{B}", f"pgd:{B}", f"pgdq:{B}", "clean"]:
            if base not in M:
                continue
            for E in BUDGETS:
                c, r = paired(M, A, base, "clean", view), paired(M, A, base, E, view)
                if c is None or r is None:
                    continue
                rows.append({"train_budget": B, "baseline": base, "eval_budget": E, "clean": c, "robust": r,
                             "verdict": verdict(c, r, delta), "matched": B == E})
    return rows


if __name__ == "__main__":
    for feat in ("full", "nottl"):
        if not (ST / feat / "info.json").exists():
            continue
        M, info, runs = all_metrics(feat)
        S = summary(M)
        print(f"== {feat}: {sum(len(v) for v in M.values())} runs, methods: {sorted(M)}")
        for m in sorted(S):
            s = S[m]
            print(f"{m:18s} n={s['n']:2d} clean {s['clean'][0]:5.1f}±{s['clean'][1]:.1f}  " +
                  "  ".join(f"{b[0]} {s[b][0]:5.1f}±{s[b][1]:.1f}" for b in BUDGETS))
