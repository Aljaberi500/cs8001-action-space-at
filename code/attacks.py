"""Evasion attacks on a detector f(z, onehot) -> logit (attack = positive class).

All attacks minimise the attack logit of malicious flows. Success means the
logit falls below the detector's threshold tau (set at 1% benign FPR).

  action_pgd   PGD over theta = (dt, b, k) through the map g (ours)
  action_grid  gradient-free grid search over theta (attack-strength check,
               and the only attack used on the random forest)
  feature_pgd  L_inf PGD in the encoded feature space; `mutable_only=True`
               restricts it to the 8 features the actions touch and projects
               onto value ranges, monotonicity and integrality (no dependency
               repair), i.e. a constrained feature-space attack.
"""
import itertools
import torch

from actionmap import apply_actions


def _logits(model, enc, raw_adv, oh):
    """Detector logit for raw (unencoded) features."""
    return model(enc.z(raw_adv), oh).squeeze(-1)


def action_pgd(model, enc, raw, oh, budget, steps=50, restarts=3, alpha=0.1, seed=0):
    """Returns (best_logit, best_theta) per sample; theta is integer-valid."""
    idx = enc.idx
    hi = budget.bounds(raw, idx)
    gen = torch.Generator().manual_seed(seed)
    best = _logits(model, enc, raw, oh).detach()
    best_theta = torch.zeros_like(hi)
    for r in range(restarts):
        u = torch.zeros_like(hi) if r == 0 else torch.rand(hi.shape, generator=gen).to(hi)
        for _ in range(steps):
            u.requires_grad_(True)
            theta = u * hi
            lg = _logits(model, enc, apply_actions(raw, theta, idx), oh)
            grad, = torch.autograd.grad(lg.sum(), u)
            with torch.no_grad():
                u = (u - alpha * grad.sign()).clamp(0, 1)
                th = u * hi
                th[:, 1:] = th[:, 1:].round()
                cur = _logits(model, enc, apply_actions(raw, th, idx), oh)
                better = cur < best
                best = torch.where(better, cur, best)
                best_theta[better] = th[better]
        # final floor/ceil search around the relaxed solution
        with torch.no_grad():
            th0 = u * hi
            for fb, fk in itertools.product((torch.floor, torch.ceil), repeat=2):
                th = th0.clone()
                th[:, 1] = fb(th0[:, 1]).clamp(max=hi[:, 1])
                th[:, 2] = fk(th0[:, 2]).clamp(max=hi[:, 2])
                cur = _logits(model, enc, apply_actions(raw, th, idx), oh)
                better = cur < best
                best = torch.where(better, cur, best)
                best_theta[better] = th[better]
    return best, best_theta


def action_grid(score_fn, enc, raw, oh, budget, n_dt=6, n_b=5, n_k=5):
    """score_fn(raw_adv, oh) -> score (lower = more benign). Exhaustive grid."""
    idx = enc.idx
    hi = budget.bounds(raw, idx)
    best = score_fn(raw, oh)
    best_theta = torch.zeros_like(hi)
    fr = lambda n: torch.linspace(0, 1, n)
    for a, c, d in itertools.product(fr(n_dt), fr(n_b), fr(n_k)):
        th = torch.stack([a * hi[:, 0], (c * hi[:, 1]).round(), (d * hi[:, 2]).round()], 1)
        cur = score_fn(apply_actions(raw, th, idx, round_ints=False), oh)
        better = cur < best
        best = torch.where(better, cur, best)
        best_theta[better] = th[better]
    return best, best_theta


def feature_pgd(model, enc, raw, oh, eps, steps=50, restarts=1, alpha=None, mutable_only=False, seed=0):
    """L_inf PGD in encoded space. Returns (best_logit, adversarial z)."""
    z0 = enc.z(raw)
    alpha = alpha or 2.5 * eps / steps
    mask = torch.zeros(z0.shape[1])
    mask[enc.mutable_idx if mutable_only else slice(None)] = 1.0
    mask = mask.to(z0)
    zmin = torch.as_tensor(enc.zmin, dtype=z0.dtype)
    zmax = torch.as_tensor(enc.zmax, dtype=z0.dtype)
    gen = torch.Generator().manual_seed(seed)
    best = model(z0, oh).squeeze(-1).detach()
    best_z = z0.clone()
    for r in range(restarts):
        d = torch.zeros_like(z0) if r == 0 else (torch.rand(z0.shape, generator=gen) * 2 - 1).to(z0) * eps * mask
        for _ in range(steps):
            d.requires_grad_(True)
            lg = model(z0 + d, oh).squeeze(-1)
            grad, = torch.autograd.grad(lg.sum(), d)
            with torch.no_grad():
                d = (d - alpha * grad.sign() * mask).clamp(-eps, eps)
                z = torch.maximum(torch.minimum(z0 + d, zmax), zmin)
                if mutable_only:
                    z = _project_constrained(enc, raw, z)
                d = z - z0
                cur = model(z, oh).squeeze(-1)
                better = cur < best
                best = torch.where(better, cur, best)
                best_z[better] = z[better]
    return best, best_z


def _project_constrained(enc, raw, z):
    """Value range is already enforced; add monotonicity (an attacker can only
    add time, packets and bytes) and integrality of counts. Dependent features
    are NOT recomputed: this is the feature-space constraint set of projection
    defences, without a dependency model."""
    idx = enc.idx
    r = enc.unz(z)
    for c in ("dur", "spkts", "sbytes"):
        r[:, idx[c]] = torch.maximum(r[:, idx[c]], raw[:, idx[c]])
    for c in ("spkts", "sbytes", "smean"):
        r[:, idx[c]] = r[:, idx[c]].round()
    return enc.z(r)


def consistency_violations(enc, raw_adv, raw_orig, rtol=0.02):
    """Fraction of records breaking the audited relations (only checked where
    the original record satisfied them)."""
    i = enc.idx
    g = lambda r, c: r[:, i[c]]
    out = {}
    spk, sby, dur, dpk = (g(raw_adv, c) for c in ("spkts", "sbytes", "dur", "dpkts"))
    hu = lambda by, pk: torch.floor(by / pk.clamp(min=1) + 0.5)   # dataset rounds half up
    ok0 = g(raw_orig, "smean") == hu(g(raw_orig, "sbytes"), g(raw_orig, "spkts"))
    viol = g(raw_adv, "smean") != hu(sby, spk)
    out["smean"] = float(viol[ok0].float().mean())
    pos = dur > 0
    rate_f = (spk + dpk - 1) / dur.clamp(min=1e-9)
    viol = ~torch.isclose(g(raw_adv, "rate"), rate_f, rtol=rtol, atol=1e-3)
    out["rate"] = float(viol[pos].float().mean())
    sload_f = 8 * sby * (spk - 1) / (spk.clamp(min=1) * dur.clamp(min=1e-9))
    viol = ~torch.isclose(g(raw_adv, "sload"), sload_f, rtol=rtol, atol=1e-3)
    out["sload"] = float(viol[pos & (spk > 1)].float().mean())
    any_v = g(raw_adv, "smean") != hu(sby, spk)
    any_v |= pos & ~torch.isclose(g(raw_adv, "rate"), rate_f, rtol=rtol, atol=1e-3)
    any_v |= pos & (spk > 1) & ~torch.isclose(g(raw_adv, "sload"), sload_f, rtol=rtol, atol=1e-3)
    out["any"] = float(any_v[ok0].float().mean())
    return out
