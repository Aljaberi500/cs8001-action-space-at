"""Transfer and union attacks at the large budget.

For every seed, the large-budget PGD actions found against each source model are
replayed against every target model (same seed). Reports
  transfer[src][tgt]  robust TPR of tgt under src's actions
  union[tgt]          robust TPR of tgt when a flow counts as evaded if ANY attack
                      (its own white-box PGD and grid, or any transferred action) evades it
at the 1%-FPR threshold set on benign test flows.
"""
import json
import os
import sys

import numpy as np
import torch

from actionmap import apply_actions
from analyze import ST
from run import MLP, logits, prepare

METHODS = ["act:large", "fscon:large", "pgd:large", "pgdq:large", "act:medium", "fscon:medium", "clean"]


def main(feat):
    torch.set_num_threads(int(os.environ.get("THREADS", 8)))
    enc, fit, val, te, novel, info = prepare(feat == "nottl")
    d = ST / feat
    raw, oh, y = te
    a = (y == 1).numpy()
    ra, oa = raw[y == 1], oh[y == 1]
    seeds = sorted({int(p.stem.split("_s")[-1]) for p in d.glob("act_large_s*.npz")})
    T = {s: {} for s in METHODS}
    U = {m: [] for m in METHODS}
    for seed in seeds:
        arr, models, taus = {}, {}, {}
        for m in METHODS:
            stem = d / f"{m.replace(':', '_')}_s{seed}"
            if not stem.with_suffix(".npz").exists():
                continue
            arr[m] = dict(np.load(stem.with_suffix(".npz")))
            net = MLP(raw.shape[1] + oh.shape[1])
            net.load_state_dict(torch.load(stem.with_suffix(".pt")))
            net.eval()
            models[m] = net
            taus[m] = float(np.quantile(arr[m]["test"][~a], 0.99))
        for tgt, net in models.items():
            worst = np.minimum(arr[tgt]["pgd_large"], arr[tgt]["grid_large"])
            for src in models:
                th = torch.tensor(arr[src]["theta_pgd_large"].astype(np.float32))
                s = logits(net, enc.z(apply_actions(ra, th, enc.idx)), oa).numpy()
                T[src].setdefault(tgt, []).append(100 * float((s >= taus[tgt]).mean()))
                worst = np.minimum(worst, s)
            U[tgt].append(100 * float((worst >= taus[tgt]).mean()))
    out = {"seeds": seeds,
           "transfer": {s: {t: (float(np.mean(v)), float(np.std(v, ddof=1))) for t, v in row.items()} for s, row in T.items() if row},
           "union": {t: (float(np.mean(v)), float(np.std(v, ddof=1))) for t, v in U.items() if v}}
    (d / "transfer.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["union"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "full")
