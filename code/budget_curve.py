"""Success vs. budget: robust TPR over a finer sweep of attacker budgets.

Budgets are multiples of the large budget (2 s, 256 B, 32 packets); 0.05x is
the small budget's packet allowance scale. Nested as in the main evaluation.
Uses saved checkpoints (seeds 0-4) of the main large-budget models.
"""
import json
import os
import sys

import numpy as np
import torch

from actionmap import Budget
from analyze import ST
from attacks import action_grid, action_pgd
from run import MLP, logits, prepare

SCALES = [0.025, 0.05, 0.125, 0.25, 0.5, 1.0, 2.0]
METHODS = ["act:large", "fscon:large", "pgd:large", "pgdq:large", "clean"]


def budget(scale):
    """The large budget (2 s, 256 B, 32 packets) multiplied by scale."""
    return Budget(f"x{scale}", 2.0 * scale, int(round(256 * scale)), int(round(32 * scale)))


def main(feat, seeds=(0, 1, 2, 3, 4)):
    torch.set_num_threads(int(os.environ.get("THREADS", 8)))
    enc, fit, val, te, novel, info = prepare(feat == "nottl")
    d = ST / feat
    raw, oh, y = te
    a = (y == 1).numpy()
    ra, oa = raw[y == 1], oh[y == 1]
    out = {"scales": SCALES, "budgets": [budget(s).as_dict() for s in SCALES], "curves": {}}
    for m in METHODS:
        curves = []
        for seed in seeds:
            stem = d / f"{m.replace(':', '_')}_s{seed}"
            if not stem.with_suffix(".npz").exists():
                continue
            arr = dict(np.load(stem.with_suffix(".npz")))
            tau = float(np.quantile(arr["test"][~a], 0.99))
            net = MLP(raw.shape[1] + oh.shape[1])
            net.load_state_dict(torch.load(stem.with_suffix(".pt")))
            net.eval()
            worst = torch.full((len(ra),), float("inf"))
            curve = [100 * float((arr["test"][a] >= tau).mean())]   # budget 0 = clean
            for sc in SCALES:
                bud = budget(sc)
                p = torch.cat([action_pgd(net, enc, ra[i:i + 8192], oa[i:i + 8192], bud, seed=seed)[0]
                               for i in range(0, len(ra), 8192)])
                g, _ = action_grid(lambda r, o: logits(net, enc.z(r), o), enc, ra, oa, bud)
                worst = torch.minimum(worst, torch.minimum(p, g))
                curve.append(100 * float((worst.numpy() >= tau).mean()))
            curves.append(curve)
        if curves:
            c = np.array(curves)
            out["curves"][m] = {"mean": c.mean(0).tolist(), "std": c.std(0, ddof=1).tolist() if len(c) > 1 else [0] * c.shape[1],
                                "n_seeds": len(c)}
            print(m, np.round(c.mean(0), 1).tolist(), flush=True)
    (d / "budget_curve.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "full")
