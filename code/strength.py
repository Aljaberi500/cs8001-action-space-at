"""Is the standard evaluation attack strong enough? Compare it with a much stronger one.

On a fixed random subset of malicious test flows, for seeds 0-2 and the main
large-budget models, run
  strong PGD   200 steps x 10 restarts, two step sizes (0.1 and 0.02)
  fine grid    11 x 9 x 9 = 891 points (vs 150 in the standard evaluation)
and report robust TPR under the standard attack (from the saved results) and
under standard + strong, at the 1%-FPR threshold set on benign test flows.
"""
import json
import os
import sys

import numpy as np
import torch

from actionmap import BUDGETS
from analyze import ST
from attacks import action_grid, action_pgd
from run import MLP, logits, prepare

LARGE = BUDGETS[2]
METHODS = ["act:large", "fscon:large", "pgd:large", "pgdq:large", "clean"]


def main(feat, n_sub=5000, seeds=(0, 1, 2)):
    torch.set_num_threads(int(os.environ.get("THREADS", 8)))
    enc, fit, val, te, novel, info = prepare(feat == "nottl")
    d = ST / feat
    raw, oh, y = te
    a = (y == 1).numpy()
    ra, oa = raw[y == 1], oh[y == 1]
    sub = np.random.RandomState(7).choice(len(ra), n_sub, replace=False)
    rs, os_ = ra[sub], oa[sub]
    res = {}
    for m in METHODS:
        rows = []
        for seed in seeds:
            stem = d / f"{m.replace(':', '_')}_s{seed}"
            if not stem.with_suffix(".npz").exists():
                continue
            arr = dict(np.load(stem.with_suffix(".npz")))
            tau = float(np.quantile(arr["test"][~a], 0.99))
            std = np.minimum(arr["pgd_large"], arr["grid_large"])[sub]
            net = MLP(raw.shape[1] + oh.shape[1])
            net.load_state_dict(torch.load(stem.with_suffix(".pt")))
            net.eval()
            strong = torch.tensor(std)
            for alpha in (0.1, 0.02):
                s, _ = action_pgd(net, enc, rs, os_, LARGE, steps=200, restarts=10, alpha=alpha, seed=seed + 100)
                strong = torch.minimum(strong, s)
            g, _ = action_grid(lambda r, o: logits(net, enc.z(r), o), enc, rs, os_, LARGE, n_dt=11, n_b=9, n_k=9)
            strong = torch.minimum(strong, g).numpy()
            rows.append((100 * float((std >= tau).mean()), 100 * float((strong >= tau).mean())))
        if rows:
            r = np.array(rows)
            res[m] = {"standard": float(r[:, 0].mean()), "strong": float(r[:, 1].mean()),
                      "max_drop": float((r[:, 0] - r[:, 1]).max()), "n_seeds": len(rows)}
            print(m, res[m], flush=True)
    (d / "strength.json").write_text(json.dumps({"n_flows": n_sub, "results": res}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "full")
