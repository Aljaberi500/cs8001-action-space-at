"""Full study: budget-matched training, more seeds, ablations; per-flow results saved.

Every run trains one detector and saves, for every test flow, the clean score
and the best (lowest) logit each attack reaches, so thresholds, subsets and
statistics can be computed afterwards without retraining (analyze.py).

Methods (B = small | medium | large):
  clean            MLP, clean training
  rf               random forest, clean training (attacked by grid search only)
  pgd:B            Madry PGD-AT over all encoded features, eps matched to budget B
  pgdq:B           same with eps / 4
  fscon:B          constrained feature-space AT (8 mutable features), eps matched to B
  act:B            Action-AT, trained against action-space PGD at budget B
  actsub:B:SUB     Action-AT using only the actions in SUB (t = delay, b = padding, k = packets)
  actmix:B         Action-AT replacing only half of the malicious flows in each batch

Usage: python study.py --feat full --seeds 0 1 2 --methods clean rf pgd:large act:large
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier

from actionmap import BUDGETS, Budget, apply_actions
from attacks import action_grid, action_pgd, consistency_violations, feature_pgd
from common import OUT
from run import MLP, logits, prepare

BUD = {b.name: b for b in BUDGETS}
SUB_DIM = {"t": 0, "b": 1, "k": 2}


class MaskedBudget(Budget):
    """A budget that only allows some of the three actions (ablation)."""

    def __init__(self, base, keep):
        super().__init__(f"{base.name}-{keep}", base.dt_max, base.b_max, base.k_max)
        self.mask = torch.tensor([float(c in keep) for c in "tbk"])

    def bounds(self, raw, idx):
        """Budget limits with the unused actions set to zero."""
        return super().bounds(raw, idx) * self.mask.to(raw)


def matched_eps(enc, raw, y):
    """Median L_inf change on the mutable features when budget B is used in full."""
    a = raw[y == 1]
    out = {}
    for name, bud in BUD.items():
        th = bud.bounds(a, enc.idx)
        dz = (enc.z(apply_actions(a, th, enc.idx)) - enc.z(a)).abs()[:, enc.mutable_idx].max(1).values
        out[name] = float(dz.median())
    return out


def parse(method):
    """Split a method name such as actsub:large:t into (kind, budget, action subset)."""
    parts = method.split(":")
    return parts[0], (BUD[parts[1]] if len(parts) > 1 else None), (parts[2] if len(parts) > 2 else None)


def train_mlp(method, seed, enc, fit, eps_by_budget, epochs=15, bs=512, steps=10):
    """Train one detector: plain (clean), PGD-AT (pgd, pgdq), constrained FS-AT (fscon) or Action-AT (act*)."""
    kind, bud, sub = parse(method)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    raw, oh, y = fit
    model = MLP(raw.shape[1] + oh.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    train_bud = MaskedBudget(bud, sub) if kind == "actsub" else bud
    eps = eps_by_budget[bud.name] if bud is not None else None
    for _ in range(epochs):
        perm = torch.randperm(len(y), generator=gen)
        for i in range(0, len(y), bs):
            j = perm[i:i + bs]
            r, o, t = raw[j], oh[j], y[j]
            z = enc.z(r)
            mal = t == 1
            if kind == "actmix":  # perturb a random half of the malicious flows
                mal = mal & (torch.rand(len(t), generator=gen) < 0.5)
            if kind != "clean" and mal.any():
                model.eval()
                if kind in ("pgd", "pgdq"):
                    e = eps if kind == "pgd" else eps / 4
                    _, za = feature_pgd(model, enc, r[mal], o[mal], e, steps=steps)
                elif kind == "fscon":
                    _, za = feature_pgd(model, enc, r[mal], o[mal], eps, steps=steps, mutable_only=True)
                else:  # act, actsub, actmix
                    _, th = action_pgd(model, enc, r[mal], o[mal], train_bud, steps=steps, restarts=1, alpha=0.25)
                    za = enc.z(apply_actions(r[mal], th, enc.idx))
                model.train()
                z = z.clone()
                z[mal] = za.detach()
            opt.zero_grad()
            lossf(model(z, o).squeeze(-1), t).backward()
            opt.step()
    model.eval()
    return model


def evaluate(score_fn, enc, te, model=None, eps_fs=None, chunk=8192, seed=0):
    """Per-flow results on the malicious test flows. Budgets are nested."""
    raw, oh, y = te
    a = y == 1
    ra, oa = raw[a], oh[a]
    n = len(ra)
    out = {}
    best_pgd = torch.full((n,), float("inf"))
    best_grid = torch.full((n,), float("inf"))
    for name, bud in BUD.items():
        if model is not None:
            res = [action_pgd(model, enc, ra[i:i + chunk], oa[i:i + chunk], bud, seed=seed) for i in range(0, n, chunk)]
            pgd = torch.cat([r[0] for r in res])
            th = torch.cat([r[1] for r in res])
            better = pgd < best_pgd
            best_pgd = torch.where(better, pgd, best_pgd)
            out[f"theta_pgd_{name}"] = th.numpy().astype(np.float16)
            out[f"pgd_{name}"] = best_pgd.numpy().copy()
        g, gth = action_grid(score_fn, enc, ra, oa, bud)
        best_grid = torch.minimum(best_grid, g)
        out[f"grid_{name}"] = best_grid.numpy().copy()
        out[f"theta_grid_{name}"] = gth.numpy().astype(np.float16)
    if model is not None:
        for tag, mut in (("fsu", False), ("fsc", True)):
            res = [feature_pgd(model, enc, ra[i:i + chunk], oa[i:i + chunk], eps_fs, mutable_only=mut, seed=seed)
                   for i in range(0, n, chunk)]
            s = torch.cat([r[0] for r in res])
            z = torch.cat([r[1] for r in res])
            out[f"{tag}"] = s.numpy()
            v = consistency_violations_per_flow(enc, enc.unz(z), ra)
            out[f"{tag}_violates"] = v.numpy()
    return out


def consistency_violations_per_flow(enc, raw_adv, raw_orig, rtol=0.02):
    """Per-flow version of attacks.consistency_violations (True = breaks a relation)."""
    i = enc.idx
    g = lambda r, c: r[:, i[c]]
    spk, sby, dur, dpk = (g(raw_adv, c) for c in ("spkts", "sbytes", "dur", "dpkts"))
    hu = lambda by, pk: torch.floor(by / pk.clamp(min=1) + 0.5)
    v = g(raw_adv, "smean") != hu(sby, spk)
    pos = dur > 0
    v |= pos & ~torch.isclose(g(raw_adv, "rate"), (spk + dpk - 1) / dur.clamp(min=1e-9), rtol=rtol, atol=1e-3)
    sl = 8 * sby * (spk - 1) / (spk.clamp(min=1) * dur.clamp(min=1e-9))
    v |= pos & (spk > 1) & ~torch.isclose(g(raw_adv, "sload"), sl, rtol=rtol, atol=1e-3)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", choices=["full", "nottl"], default="full")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--methods", nargs="+", default=[])
    ap.add_argument("--init-only", action="store_true", help="write shared metadata and exit")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    enc, fit, val, te, novel, info = prepare(args.feat == "nottl")
    eps_by_budget = matched_eps(enc, fit[0], fit[2])
    d = OUT / "study" / args.feat
    d.mkdir(parents=True, exist_ok=True)
    common = d / "common.npz"
    if not common.exists():
        np.savez_compressed(common, y_test=te[2].numpy(), y_val=val[2].numpy(), novel=novel.numpy())
        (d / "info.json").write_text(json.dumps({**info, "eps_by_budget": eps_by_budget,
                                                 "budgets": [b.as_dict() for b in BUDGETS]}, indent=1))
    if args.init_only:
        return

    for seed in args.seeds:
        for method in args.methods:
            stem = d / f"{method.replace(':', '_')}_s{seed}"
            if stem.with_suffix(".npz").exists():
                continue
            t0 = time.time()
            if method == "rf":
                X = lambda r, o: torch.cat([enc.z(r), o], 1).numpy()
                rf = RandomForestClassifier(n_estimators=200, n_jobs=args.threads, random_state=seed).fit(X(*fit[:2]), fit[2].numpy())
                score = lambda r, o: torch.tensor(rf.predict_proba(X(r, o))[:, 1], dtype=torch.float32)
                model = None
            else:
                model = train_mlp(method, seed, enc, fit, eps_by_budget, args.epochs)
                score = lambda r, o: logits(model, enc.z(r), o)
                torch.save(model.state_dict(), stem.with_suffix(".pt"))
            t_train = time.time() - t0
            arrays = {"val": score(*val[:2]).numpy(), "test": score(*te[:2]).numpy()}
            t1 = time.time()
            arrays.update(evaluate(score, enc, te, model, eps_by_budget["medium"], seed=seed))
            meta = {"method": method, "seed": seed, "feat": args.feat, "train_s": t_train, "attack_s": time.time() - t1}
            np.savez_compressed(stem.with_suffix(".npz"), **arrays)
            stem.with_suffix(".json").write_text(json.dumps(meta))
            print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
