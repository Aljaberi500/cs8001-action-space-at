"""Data preparation, the MLP, and a small baseline run: action-space adversarial training on UNSW-NB15.

Models (MLP 2x256 unless noted), all thresholded at 1% benign FPR on validation:
  rf            random forest on clean data (attacked with the grid only)
  clean         MLP, clean training
  pgd_at        MLP, Madry PGD-AT in the full encoded feature space (eps matched)
  pgd_at_q      same with eps / 4
  fs_con_at     MLP, PGD-AT restricted to the 8 mutable features with range,
                monotonicity and integer projection (constrained feature space)
  action_at     MLP, PGD-AT over attacker actions through g, medium budget (ours)
  action_at_L   same, trained at the large budget

Usage: python run.py --seeds 0 1 2
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from actionmap import BUDGETS, apply_actions
from attacks import action_grid, action_pgd, consistency_violations, feature_pgd
from common import DROP, OUT, Encoder, load_split

torch.set_num_threads(8)
TRAIN_BUDGET = BUDGETS[1]  # medium


class MLP(nn.Module):
    """The detector: two hidden layers of 256 units and one output logit (higher = attack)."""
    def __init__(self, d, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, z, oh):
        return self.net(torch.cat([z, oh], 1))


TTL = ["sttl", "dttl", "ct_state_ttl"]


def prepare(drop_ttl=False):
    """Load the data, drop duplicate training rows, split off 15% for validation and fit the encoder."""
    tr, te = load_split("train"), load_split("test")
    if drop_ttl:  # ablation: remove the TTL shortcut (see results/audit.json)
        tr, te = tr.drop(columns=TTL), te.drop(columns=TTL)
    feat = [c for c in tr.columns if c not in DROP]
    n_raw = len(tr)
    tr = tr.drop_duplicates(subset=feat + ["label"]).reset_index(drop=True)
    rng = np.random.RandomState(0)
    val = np.zeros(len(tr), bool)
    for lab in (0, 1):
        i = np.flatnonzero(tr.label.values == lab)
        val[rng.choice(i, int(0.15 * len(i)), replace=False)] = True
    fit = tr[~val].reset_index(drop=True)
    enc = Encoder().fit(fit)
    seen = set(map(tuple, tr[feat].astype(str).values))
    novel = np.array([tuple(r) not in seen for r in te[feat].astype(str).values])
    pack = lambda df: (enc.raw(df), enc.onehot(df), torch.tensor(df.label.values, dtype=torch.float32))
    info = {"train_rows_raw": n_raw, "train_rows_dedup": len(tr), "fit_rows": int((~val).sum()),
            "val_rows": int(val.sum()), "test_rows": len(te), "test_novel_rows": int(novel.sum()),
            "fit_attack": int(fit.label.sum()), "fit_normal": int((fit.label == 0).sum())}
    return enc, pack(fit), pack(tr[val].reset_index(drop=True)), pack(te), torch.tensor(novel), info


def matched_eps(enc, raw, oh, y):
    """Median L_inf change (encoded space, mutable features) when the medium
    budget is used in full. Feature-space baselines get this eps."""
    a = raw[y == 1]
    th = TRAIN_BUDGET.bounds(a, enc.idx)
    dz = (enc.z(apply_actions(a, th, enc.idx)) - enc.z(a)).abs()[:, enc.mutable_idx].max(1).values
    return float(dz.median())


def logits(model, z, oh, bs=65536):
    """Detector logits in batches, without gradients."""
    with torch.no_grad():
        return torch.cat([model(z[i:i + bs], oh[i:i + bs]).squeeze(-1) for i in range(0, len(z), bs)])


def train_mlp(kind, seed, enc, fit, eps, epochs, bs=512, steps=10):
    """Train one MLP, replacing malicious flows by their attacked versions unless kind is clean."""
    torch.manual_seed(seed)
    raw, oh, y = fit
    model = MLP(raw.shape[1] + oh.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        perm = torch.randperm(len(y))
        for i in range(0, len(y), bs):
            j = perm[i:i + bs]
            r, o, t = raw[j], oh[j], y[j]
            z = enc.z(r)
            mal = t == 1
            if kind != "clean" and mal.any():
                model.eval()
                if kind in ("pgd_at", "pgd_at_q"):
                    e = eps if kind == "pgd_at" else eps / 4
                    _, za = feature_pgd(model, enc, r[mal], o[mal], e, steps=steps)
                elif kind == "fs_con_at":
                    _, za = feature_pgd(model, enc, r[mal], o[mal], eps, steps=steps, mutable_only=True)
                elif kind in ("action_at", "action_at_L"):
                    bud = TRAIN_BUDGET if kind == "action_at" else BUDGETS[2]
                    _, th = action_pgd(model, enc, r[mal], o[mal], bud, steps=steps, restarts=1, alpha=0.25)
                    za = enc.z(apply_actions(r[mal], th, enc.idx))
                model.train()
                z = z.clone()
                z[mal] = za.detach()
            opt.zero_grad()
            loss = lossf(model(z, o).squeeze(-1), t)
            loss.backward()
            opt.step()
    model.eval()
    return model


def threshold(scores_val, y_val, fpr=0.01):
    """Score threshold that gives the requested false-positive rate."""
    return float(torch.quantile(scores_val[y_val == 0], 1 - fpr))


def clean_metrics(s_te, y_te, tau, novel):
    """TPR, FPR and AUROC on unmodified test flows."""
    att, ben = y_te == 1, y_te == 0
    m = {"tpr": float((s_te[att] >= tau).float().mean()), "fpr": float((s_te[ben] >= tau).float().mean()),
         "auroc": float(roc_auc_score(y_te.numpy(), s_te.numpy()))}
    m["tpr_novel"] = float((s_te[att & novel] >= tau).float().mean())
    m["fpr_novel"] = float((s_te[ben & novel] >= tau).float().mean())
    return m


def attack_eval(model, enc, te, taus, eps, chunk=8192, seed=0):
    """taus: {"val": tau_val, "test": tau_test}. Attacks minimise the logit, so
    the best logit found is independent of the threshold."""
    raw, oh, y = te
    a = y == 1
    ra, oa = raw[a], oh[a]
    n = len(ra)
    res = {}
    score = lambda r, o: logits(model, enc.z(r), o)
    # Budgets are nested (small within medium within large), so an evasion found
    # at a smaller budget also counts at every larger one.
    best_pgd = torch.full((n,), float("inf"))
    best_grid = torch.full((n,), float("inf"))
    for bud in BUDGETS:
        outs = [action_pgd(model, enc, ra[i:i + chunk], oa[i:i + chunk], bud, seed=seed) for i in range(0, n, chunk)]
        pgd = torch.cat([o[0] for o in outs])
        th = torch.cat([o[1] for o in outs])
        grid_s, _ = action_grid(score, enc, ra, oa, bud)
        best_pgd = torch.minimum(best_pgd, pgd)
        best_grid = torch.minimum(best_grid, grid_s)
        res[bud.name] = {}
        for tn, tau in taus.items():
            det_pgd, det_grid = best_pgd >= tau, best_grid >= tau
            ev = ~det_pgd
            res[bud.name][tn] = {"robust_tpr_pgd": float(det_pgd.float().mean()),
                                 "robust_tpr_grid": float(det_grid.float().mean()),
                                 "robust_tpr": float((det_pgd & det_grid).float().mean()),
                                 "grid_only_evasions": float((det_pgd & ~det_grid).float().mean()),
                                 "this_budget_only_robust_tpr": float(((pgd >= tau) & (grid_s >= tau)).float().mean())}
            if tn == "test" and (pgd < tau).any():
                e = pgd < tau
                res[bud.name][tn]["evasion_cost_median"] = {"dt_s": float(th[e, 0].median()), "b_bytes": float(th[e, 1].median()),
                                                            "k_pkts": float(th[e, 2].median())}
    for name, mut in (("fs_unconstrained", False), ("fs_constrained", True)):
        outs = [feature_pgd(model, enc, ra[i:i + chunk], oa[i:i + chunk], eps, mutable_only=mut, seed=seed)
                for i in range(0, n, chunk)]
        s = torch.cat([o[0] for o in outs])
        z = torch.cat([o[1] for o in outs])
        res[name] = {}
        for tn, tau in taus.items():
            ev = s < tau
            res[name][tn] = {"robust_tpr": float((~ev).float().mean())}
            if ev.any():
                res[name][tn]["violations_among_evasions"] = consistency_violations(enc, enc.unz(z[ev]), ra[ev])
    return res


def run_rf(enc, fit, val, te, novel, seed):
    """Train the random forest and attack it with the grid search."""
    X = lambda d: torch.cat([enc.z(d[0]), d[1]], 1).numpy()
    rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed).fit(X(fit), fit[2].numpy())
    p = lambda r, o: torch.tensor(rf.predict_proba(torch.cat([enc.z(r), o], 1).numpy())[:, 1], dtype=torch.float32)
    s_te = p(*te[:2])
    taus = {"val": threshold(p(*val[:2]), val[2]), "test": threshold(s_te, te[2])}
    out = {"taus": taus, "clean": {tn: clean_metrics(s_te, te[2], t, novel) for tn, t in taus.items()}, "attacks": {}}
    a = te[2] == 1
    best = None
    for bud in BUDGETS:  # nested budgets, as for the MLPs
        s, _ = action_grid(p, enc, te[0][a], te[1][a], bud)
        best = s if best is None else torch.minimum(best, s)
        out["attacks"][bud.name] = {tn: {"robust_tpr_grid": float((best >= t).float().mean())} for tn, t in taus.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--kinds", nargs="+", default=["clean", "pgd_at_q", "pgd_at", "fs_con_at", "action_at", "action_at_L"])
    ap.add_argument("--rf", action="store_true")
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--drop-ttl", action="store_true")
    args = ap.parse_args()

    enc, fit, val, te, novel, info = prepare(args.drop_ttl)
    info["drop_ttl"] = args.drop_ttl
    eps = matched_eps(enc, *fit)
    info["eps_matched"] = eps
    info["budgets"] = [b.as_dict() for b in BUDGETS]
    print(json.dumps(info), flush=True)
    results = {"info": info, "runs": []}
    path = OUT / f"{args.tag}.json"

    if args.rf:
        t0 = time.time()
        results["rf"] = run_rf(enc, fit, val, te, novel, 0)
        results["rf"]["seconds"] = time.time() - t0
        print("rf", json.dumps(results["rf"]), flush=True)
        path.write_text(json.dumps(results, indent=1))

    for seed in args.seeds:
        for kind in args.kinds:
            t0 = time.time()
            model = train_mlp(kind, seed, enc, fit, eps, args.epochs)
            t_train = time.time() - t0
            s_te = logits(model, enc.z(te[0]), te[1])
            taus = {"val": threshold(logits(model, enc.z(val[0]), val[1]), val[2]), "test": threshold(s_te, te[2])}
            r = {"kind": kind, "seed": seed, "taus": taus, "train_seconds": t_train,
                 "clean": {tn: clean_metrics(s_te, te[2], t, novel) for tn, t in taus.items()}}
            t1 = time.time()
            r["attacks"] = attack_eval(model, enc, te, taus, eps, seed=seed)
            r["attack_seconds"] = time.time() - t1
            results["runs"].append(r)
            print(json.dumps(r), flush=True)
            path.write_text(json.dumps(results, indent=1))
            torch.save(model.state_dict(), OUT / f"{args.tag}_{kind}_s{seed}.pt")


if __name__ == "__main__":
    main()
