"""Baselines the full study did not include (results go to results/review/<feat>/).

Feature-removal detectors (robust TPR == clean TPR by construction under the
threat model, because the attacker's actions cannot reach their inputs):
  immut-mlp, immut-rf        drop the 8 features the actions change
  strict-mlp, strict-rf      also drop every other feature the sender can influence
  strictnoct-mlp, -rf        strict, and also drop the ct_* context counters

Gradient-free training (does Action-AT need the attack at all?):
  rand:B    half the malicious flows replaced by g(x, theta), theta uniform in budget B
  corner:B  same, theta drawn from the corners of the budget box
  rfaug:B   random forest fitted on clean data + two random action copies per attack

Output format matches study.py, so analyze.metrics can be reused.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier

from actionmap import apply_actions
from common import MUTABLE, OUT
from run import MLP, logits, prepare
from study import BUD, evaluate, matched_eps, train_mlp

SENDER = MUTABLE + ["sjit", "dinpkt", "djit", "tcprtt", "synack", "ackdat", "sttl", "ct_state_ttl",
                    "swin", "stcpb", "sloss"]
CT = ["ct_srv_src", "ct_dst_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm", "ct_src_ltm",
      "ct_srv_dst", "ct_ftp_cmd", "ct_flw_http_mthd"]
DROPSETS = {"immut": MUTABLE, "strict": SENDER, "strictnoct": SENDER + CT}


class MaskedEncoder:
    """Encoder whose output has the listed features zeroed (i.e. removed)."""

    def __init__(self, enc, drop):
        self.enc = enc
        self.mask = torch.ones(len(enc.num))
        self.mask[[enc.idx[c] for c in drop if c in enc.idx]] = 0.0

    def z(self, raw):
        return self.enc.z(raw) * self.mask.to(raw)

    def __getattr__(self, name):
        return getattr(self.enc, name)


def sample_theta(raw, enc, bud, kind, gen, p_clean=0.0):
    """Draw random actions within the budget, uniformly or at its corners."""
    hi = bud.bounds(raw, enc.idx)
    u = torch.rand(hi.shape, generator=gen)
    if kind == "corner":
        u = (u < 0.5).to(hi)
    if p_clean:  # keep some malicious flows unperturbed (see train_aug)
        u = u * (torch.rand(len(u), generator=gen) >= p_clean).to(hi).unsqueeze(1)
    th = u * hi
    th[:, 1:] = th[:, 1:].round()
    return th


def train_aug(kind, bud, seed, enc, fit, epochs=15, bs=512):
    """Train the MLP on randomly disguised malicious flows (no gradient attack)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    raw, oh, y = fit
    model = MLP(raw.shape[1] + oh.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        perm = torch.randperm(len(y), generator=gen)
        for i in range(0, len(y), bs):
            j = perm[i:i + bs]
            r, o, t = raw[j], oh[j], y[j]
            z = enc.z(r)
            mal = t == 1
            if mal.any():
                # Without clean malicious flows "unperturbed" becomes a sign of "benign":
                # perturbing every one gave clean TPR near 12% (results/review/*/purerand).
                th = sample_theta(r[mal], enc, bud, kind, gen, p_clean=0.5)
                z = z.clone()
                z[mal] = enc.z(apply_actions(r[mal], th, enc.idx))
            opt.zero_grad()
            lossf(model(z, o).squeeze(-1), t).backward()
            opt.step()
    model.eval()
    return model


def rf_scorer(rf, enc):
    """Input builder and scoring function for a random forest."""
    X = lambda r, o: torch.cat([enc.z(r), o], 1).numpy()
    return X, lambda r, o: torch.tensor(rf.predict_proba(X(r, o))[:, 1], dtype=torch.float32)


def attacks_cannot_reach(te, arrays):
    """A removed-feature detector's attacked score is its clean score."""
    att = te[2].numpy() == 1
    for b in BUD:
        arrays[f"grid_{b}"] = arrays["test"][att].copy()
        arrays[f"pgd_{b}"] = arrays["test"][att].copy()
    return arrays


def run_one(method, seed, feat, enc, fit, val, te, eps_by_budget, threads, d):
    """Train and attack one baseline, then save its per-flow results."""
    stem = d / f"{method.replace(':', '_')}_s{seed}"
    if stem.with_suffix(".npz").exists():
        return
    t0 = time.time()
    name, _, b = method.partition(":")
    bud = BUD.get(b)
    model = None
    if name.endswith("-mlp") or name.endswith("-rf"):
        base, arch = name.rsplit("-", 1)
        m_enc = MaskedEncoder(enc, DROPSETS[base])
        if arch == "mlp":
            model = train_mlp("clean", seed, m_enc, fit, eps_by_budget, 15)
            torch.save(model.state_dict(), stem.with_suffix(".pt"))
            score = lambda r, o: logits(model, m_enc.z(r), o)
        else:
            X = lambda r, o: torch.cat([m_enc.z(r), o], 1).numpy()
            rf = RandomForestClassifier(n_estimators=200, n_jobs=threads, random_state=seed).fit(X(*fit[:2]), fit[2].numpy())
            score = lambda r, o: torch.tensor(rf.predict_proba(X(r, o))[:, 1], dtype=torch.float32)
        arrays = attacks_cannot_reach(te, {"val": score(*val[:2]).numpy(), "test": score(*te[:2]).numpy()})
        # verify the "cannot reach" claim on real attacked inputs
        a = te[2] == 1
        ra, oa = te[0][a][:2000], te[1][a][:2000]
        hi = BUD["large"].bounds(ra, enc.idx)
        assert torch.equal(score(ra, oa), score(apply_actions(ra, hi, enc.idx), oa)), "feature removal leak"
    elif name in ("rand", "corner"):
        model = train_aug(name, bud, seed, enc, fit)
        torch.save(model.state_dict(), stem.with_suffix(".pt"))
        score = lambda r, o: logits(model, enc.z(r), o)
        arrays = {"val": score(*val[:2]).numpy(), "test": score(*te[:2]).numpy()}
        arrays.update(evaluate(score, enc, te, model, eps_by_budget["medium"], seed=seed))
    elif name == "rfaug":
        gen = torch.Generator().manual_seed(seed)
        raw, oh, y = fit
        ra, oa = raw[y == 1], oh[y == 1]
        Xr, Xo, Y = [raw], [oh], [y]
        for kind in ("rand", "corner"):
            Xr.append(apply_actions(ra, sample_theta(ra, enc, bud, kind, gen), enc.idx, round_ints=False))
            Xo.append(oa)
            Y.append(torch.ones(len(ra)))
        Xf = torch.cat([enc.z(torch.cat(Xr)), torch.cat(Xo)], 1).numpy()
        rf = RandomForestClassifier(n_estimators=200, n_jobs=threads, random_state=seed).fit(Xf, torch.cat(Y).numpy())
        _, score = rf_scorer(rf, enc)
        arrays = {"val": score(*val[:2]).numpy(), "test": score(*te[:2]).numpy()}
        arrays.update(evaluate(score, enc, te, None, None, seed=seed))
    else:
        raise ValueError(method)
    meta = {"method": method, "seed": seed, "feat": feat, "total_s": time.time() - t0}
    np.savez_compressed(stem.with_suffix(".npz"), **arrays)
    stem.with_suffix(".json").write_text(json.dumps(meta))
    print(json.dumps(meta), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", choices=["full", "nottl"], default="full")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    enc, fit, val, te, novel, info = prepare(a.feat == "nottl")
    eps_by_budget = matched_eps(enc, fit[0], fit[2])
    d = OUT / "review" / a.feat
    d.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        for m in a.methods:
            run_one(m, seed, a.feat, enc, fit, val, te, eps_by_budget, a.threads, d)


if __name__ == "__main__":
    main()
