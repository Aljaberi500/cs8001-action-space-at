"""Evaluate saved detectors against attackers the training map never modelled.

All variants use the large budget and are white-box per detector.
  V1  fidelity:  a source delay also stretches the server's packet gaps (dinpkt)
  V2  = V1 + non-uniform delay raises source jitter (sjit)
  V3  = V2 + part of the delay is put on the handshake ACK (ackdat, tcprtt)
  V4  = V3 + the sender sets its IP TTL (sttl, and ct_state_ttl through the
        dataset's own (state, sttl, dttl) -> ct_state_ttl mapping); full features only

V2 contains V1 and so on (the extra knobs can be zero), so results are cumulative.
V1 is not a superset of the original attack: the same delay now also moves dinpkt.

Usage: python review_extended_attack.py full 0 1 2 --methods act:large fscon:large ...
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from actionmap import BUDGETS, apply_actions
from common import OUT, load_split
from review_baselines import DROPSETS, MaskedEncoder
from run import MLP, logits, prepare

LARGE = BUDGETS[2]
TTL_CANDIDATES = [31.0, 60.0, 62.0, 63.0, 64.0, 128.0, 254.0, 255.0]


def apply_ext(raw, th, idx, level):
    """th = (dt, b, k, j, a); j and a are fractions in [0, 1]."""
    dt, k_ = th[:, 0], th[:, 2]
    out = apply_actions(raw, th[:, :3], idx)
    spk2 = raw[:, idx["spkts"]] + k_.round().detach()
    delay = dt * (spk2 >= 2).to(raw.dtype)
    if level >= 3:  # the handshake share of the delay
        tcp = (raw[:, idx["tcprtt"]] > 0).to(raw.dtype)
        extra = th[:, 4] * delay * tcp
        out[:, idx["ackdat"]] = out[:, idx["ackdat"]] + extra
        out[:, idx["tcprtt"]] = out[:, idx["tcprtt"]] + extra
    dpk = raw[:, idx["dpkts"]]
    out[:, idx["dinpkt"]] = out[:, idx["dinpkt"]] + (dpk >= 2).to(raw.dtype) * 1000.0 * delay / (dpk - 1).clamp(min=1)
    if level >= 2:  # all of the delay in one gap gives std about delay / sqrt(gaps)
        jmax = 1000.0 * delay / (spk2 - 1).clamp(min=1).sqrt() * (spk2 >= 3).to(raw.dtype)
        out[:, idx["sjit"]] = out[:, idx["sjit"]] + th[:, 3] * jmax
    return out


def bounds(raw, idx):
    """Large budget plus the two extra attacker knobs, each in [0, 1]."""
    return torch.cat([LARGE.bounds(raw, idx), torch.ones(len(raw), 2).to(raw)], 1)


def attack(model, enc, raw, oh, level, steps, restarts, seed, alpha=0.1):
    """Signed-gradient search over the extended actions; keeps the lowest logit found."""
    hi = bounds(raw, enc.idx)
    gen = torch.Generator().manual_seed(seed)
    f = lambda th: model(enc.z(apply_ext(raw, th, enc.idx, level)), oh).squeeze(-1)
    best = model(enc.z(raw), oh).squeeze(-1).detach()
    for r in range(restarts):
        u = torch.zeros_like(hi) if r == 0 else torch.rand(hi.shape, generator=gen).to(hi)
        for _ in range(steps):
            u.requires_grad_(True)
            g, = torch.autograd.grad(f(u * hi).sum(), u)
            with torch.no_grad():
                u = (u - alpha * g.sign()).clamp(0, 1)
                th = u * hi
                th[:, 1:3] = th[:, 1:3].round()
                best = torch.minimum(best, f(th))
    return best.detach()


def chunked(fn, n, chunk=8192):
    """Run fn over index ranges of at most chunk rows and join the results."""
    return torch.cat([fn(i, min(i + chunk, n)) for i in range(0, n, chunk)])


def state_ttl_table(df):
    """Most common ct_state_ttl value for each (state, sttl, dttl)."""
    t = df.groupby(["state", "sttl", "dttl"]).ct_state_ttl.agg(lambda s: s.mode().iloc[0])
    return t.to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat", choices=["full", "nottl"])
    ap.add_argument("seeds", type=int, nargs="+")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    enc, fit, val, te, novel, info = prepare(a.feat == "nottl")
    raw, oh, y = te
    ra, oa = raw[y == 1], oh[y == 1]
    n = len(ra)
    outdir = OUT / "review" / a.feat / "extended"
    outdir.mkdir(parents=True, exist_ok=True)
    ttl_variants = []
    if a.feat == "full":
        table = state_ttl_table(load_split("train"))
        tdf = load_split("test")
        tdf = tdf[tdf.label == 1].reset_index(drop=True)
        i_s, i_c = enc.idx["sttl"], enc.idx["ct_state_ttl"]
        for v in TTL_CANDIDATES:
            r2 = ra.clone()
            r2[:, i_s] = v
            r2[:, i_c] = torch.tensor([table.get((s, v, d), c) for s, d, c in
                                       zip(tdf.state, tdf.dttl, tdf.ct_state_ttl)], dtype=ra.dtype)
            ttl_variants.append(r2)
    for seed in a.seeds:
        for m in a.methods:
            stem = m.replace(":", "_") + f"_s{seed}"
            out = outdir / (stem + ".json")
            if out.exists():
                continue
            is_new = "-" in m or m.split(":")[0] in ("rand", "corner")
            src = (OUT / "review" / a.feat if is_new else OUT / "study" / a.feat) / stem
            arr = np.load(src.with_suffix(".npz"))
            ta = (te[2] == 1).numpy()
            tau = float(np.quantile(arr["test"][~ta], 0.99))
            m_enc = MaskedEncoder(enc, DROPSETS[m.rsplit("-", 1)[0]]) if "-" in m else enc
            net = MLP(raw.shape[1] + oh.shape[1])
            net.load_state_dict(torch.load(src.with_suffix(".pt")))
            net.eval()
            for p in net.parameters():
                p.requires_grad_(False)
            res = {"tau": tau, "clean": 100 * float((arr["test"][ta] >= tau).mean()),
                   "V0_original": 100 * float((np.minimum(arr["pgd_large"], arr["grid_large"]) >= tau).mean())}
            cum = None
            for level in (1, 2, 3):
                s = chunked(lambda i, j: attack(net, m_enc, ra[i:j], oa[i:j], level, 50, 2, seed), n)
                cum = s if cum is None else torch.minimum(cum, s)
                res[f"V{level}"] = 100 * float((cum >= tau).float().mean())
            if ttl_variants:
                best = cum
                for r2 in ttl_variants:
                    s = chunked(lambda i, j: attack(net, m_enc, r2[i:j], oa[i:j], 3, 30, 1, seed), n)
                    best = torch.minimum(best, s)
                res["V4"] = 100 * float((best >= tau).float().mean())
                # TTL alone, with no timing or size change at all
                alone = torch.stack([logits(net, m_enc.z(r2), oa) for r2 in ttl_variants]).min(0).values
                res["ttl_only"] = 100 * float((alone >= tau).float().mean())
            out.write_text(json.dumps({"method": m, "seed": seed, "feat": a.feat, **res}))
            print(json.dumps({"method": m, "seed": seed, "feat": a.feat, **{k: round(v, 2) for k, v in res.items()}}), flush=True)


if __name__ == "__main__":
    main()
