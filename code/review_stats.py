"""Aggregate the follow-up experiments and bootstrap the primary comparisons.

The report's intervals treat 10 training seeds as the only source of variation,
on one fixed test set. The hierarchical bootstrap here also resamples test flows
(paired across methods), so its interval covers test-sampling variation as well.
"""
import json
import sys

import numpy as np

from common import OUT

BUDGETS = ["small", "medium", "large"]
REPS = 2000


def load(feat, method):
    """Per-flow scores of one method for all seeds."""
    name = method.replace(":", "_")
    out = {}
    for s in range(10):
        for root in (OUT / "review" / feat, OUT / "study" / feat):
            f = root / f"{name}_s{s}.npz"
            if f.exists():
                a = np.load(f)
                keys = ["test"] + [k for b in BUDGETS for k in (f"grid_{b}", f"pgd_{b}") if k in a.files]
                d = {k: a[k] for k in keys}
                d["worst"] = {b: (np.minimum(d[f"grid_{b}"], d[f"pgd_{b}"]) if f"pgd_{b}" in d else d[f"grid_{b}"]) for b in BUDGETS}
                out[s] = d
                break
    return out


def tprs(run, att_i, ben_i, y, budget):
    """Clean and attacked TPR on resampled test flows, at 1% FPR."""
    ben = run["test"][y == 0][ben_i]
    tau = np.partition(ben, int(0.99 * len(ben)))[int(0.99 * len(ben))]
    return 100 * (run["test"][y == 1][att_i] >= tau).mean(), 100 * (run["worst"][budget][att_i] >= tau).mean()


def boot(feat, a, b, budget, seed=0):
    """Hierarchical bootstrap (seeds and test flows) of the difference between a and b."""
    y = np.load(OUT / "study" / feat / "common.npz")["y_test"]
    na, nb = int((y == 1).sum()), int((y == 0).sum())
    A, B = load(feat, a), load(feat, b)
    S = sorted(set(A) & set(B))
    rng = np.random.RandomState(seed)
    diffs = []
    for _ in range(REPS):
        ss = rng.choice(S, len(S))
        ai, bi = rng.randint(na, size=na), rng.randint(nb, size=nb)
        d = [np.subtract(tprs(A[s], ai, bi, y, budget), tprs(B[s], ai, bi, y, budget)) for s in ss]
        diffs.append(np.mean(d, 0))
    d = np.array(diffs)
    base = np.mean([np.subtract(tprs(A[s], np.arange(na), np.arange(nb), y, budget),
                                tprs(B[s], np.arange(na), np.arange(nb), y, budget)) for s in S], 0)
    lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
    return {"a": a, "b": b, "budget": budget, "n_seeds": len(S), "clean": [base[0], lo[0], hi[0]], "robust": [base[1], lo[1], hi[1]]}


def main():
    res = {}
    for feat in ("full", "nottl"):
        res[feat] = []
        for b in BUDGETS:
            pairs = [(f"act:{b}", f"fscon:{b}"), (f"act:{b}", "immut-mlp"), (f"act:{b}", f"rand:{b}")]
            for x, z in pairs:
                res[feat].append(boot(feat, x, z, b))
                r = res[feat][-1]
                print(feat, x, "vs", z, "clean %+.2f [%+.2f,%+.2f] robust %+.2f [%+.2f,%+.2f]" % (*r["clean"], *r["robust"]), f"n={r['n_seeds']}", flush=True)
    (OUT / "review" / "bootstrap.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
