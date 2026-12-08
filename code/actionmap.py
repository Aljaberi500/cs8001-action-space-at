"""The action-to-feature map g(x, theta) for UNSW-NB15 flow records.

theta = (dt, b, k):
  dt  extra delay in seconds, spread over the source's inter-packet gaps
  b   payload bytes added to every source packet          (integer)
  k   extra source packets, each the flow's mean size + b (integer)

Only source-side behaviour changes. Server-side features (dpkts, dbytes,
dmean, dinpkt, djit), TCP handshake timing, TTLs, cross-flow counters (ct_*)
and HTTP/FTP fields are held fixed: the actions stay inside one connection, so
connection counts do not change, and we assume the server replies as before.

Relations taken from the audit (results/audit.json) and kept exact:
  smean = round(sbytes / spkts)
  rate  = (spkts + dpkts - 1) / dur
  sload = 8 * sbytes * (spkts - 1) / (spkts * dur)
  dload scales with 1 / dur
  sinpkt = source span (ms) / (spkts - 1)
Updates are written relative to the original record, so g(x, 0) == x exactly.
"""
import torch


def ste_round(x):
    """Round in the forward pass, identity gradient in the backward pass."""
    return x + (x.round() - x).detach()


def ste_round_half_up(x):
    """UNSW-NB15 stores smean = floor(sbytes / spkts + 0.5) (100% of records)."""
    return x + (torch.floor(x + 0.5) - x).detach()


def apply_actions(raw, theta, idx, round_ints=True):
    """The map g(x, theta): flow features after adding theta = (delay s, padding bytes, extra packets)."""
    dt, b, k = theta[:, 0], theta[:, 1], theta[:, 2]
    if round_ints:
        b, k = ste_round(b), ste_round(k)
    g = lambda c: raw[:, idx[c]]
    dur, spk, sby, dpk = g("dur"), g("spkts"), g("sbytes"), g("dpkts")
    smean, sinp, rate, sload, dload = g("smean"), g("sinpkt"), g("rate"), g("sload"), g("dload")
    eps = 1e-9

    spk2 = spk + k
    sby2 = sby + b * spk + k * (smean + b)
    active = (spk2 >= 2).to(raw.dtype)          # a delay needs at least one gap
    dur2 = dur + dt * active
    smean2 = ste_round_half_up(sby2 / spk2.clamp(min=1))

    pos2 = dur2 > 0
    had = dur > 0
    # rate: relative update when the original obeys the formula, formula otherwise
    rate_f = (spk2 + dpk - 1) / dur2.clamp(min=eps)
    rate_r = rate * (spk2 + dpk - 1) / (spk + dpk - 1).clamp(min=eps) * dur / dur2.clamp(min=eps)
    rate2 = torch.where(pos2, torch.where(had & (spk + dpk > 1), rate_r, rate_f), torch.zeros_like(rate))

    load_term = lambda by, pk: by * (pk - 1) / pk.clamp(min=1)
    sload_f = 8 * load_term(sby2, spk2) / dur2.clamp(min=eps)
    sload_r = sload * load_term(sby2, spk2) / load_term(sby, spk).clamp(min=eps) * dur / dur2.clamp(min=eps)
    sload2 = torch.where(pos2, torch.where(had & (spk > 1) & (sby > 0), sload_r, sload_f), torch.zeros_like(sload))

    dload_f = 8 * load_term(g("dbytes"), dpk) / dur2.clamp(min=eps)
    dload2 = torch.where(had, dload * dur / dur2.clamp(min=eps), torch.where(pos2, dload_f, dload))

    sinp_eff = torch.where(spk >= 2, sinp, torch.zeros_like(sinp))
    span2 = sinp_eff * (spk - 1).clamp(min=0) + 1000.0 * dt * active
    sinp2 = torch.where(spk2 >= 2, span2 / (spk2 - 1).clamp(min=1), sinp)

    out = raw.clone()
    for c, v in [("spkts", spk2), ("sbytes", sby2), ("dur", dur2), ("smean", smean2),
                 ("rate", rate2), ("sload", sload2), ("dload", dload2), ("sinpkt", sinp2)]:
        out[:, idx[c]] = v
    # Records where the actions have no effect keep their stored values exactly
    # (a few raw records break the formulas, and float ratios can drift by an
    # ulp). The correction is detached, so gradients still flow at theta = 0.
    noop = ((dt * active == 0) & (b == 0) & (k == 0)).to(raw.dtype).unsqueeze(1)
    return out + ((raw - out) * noop).detach()


class Budget:
    """Upper bounds on the three actions. b is also capped so that the mean
    padded packet stays within a 1500-byte MTU."""

    def __init__(self, name, dt_max, b_max, k_max):
        self.name, self.dt_max, self.b_max, self.k_max = name, dt_max, b_max, k_max

    def bounds(self, raw, idx):
        """Largest allowed action per flow; padding is capped so the mean packet stays within 1500 bytes."""
        n = raw.shape[0]
        b_cap = (1500 - raw[:, idx["smean"]]).clamp(min=0, max=self.b_max)
        hi = torch.stack([torch.full((n,), self.dt_max), b_cap, torch.full((n,), float(self.k_max))], 1)
        return hi.to(raw)

    def as_dict(self):
        """Budget limits in a form that can be written to JSON."""
        return {"name": self.name, "dt_max_s": self.dt_max, "b_max_bytes": self.b_max, "k_max_pkts": self.k_max}


# Budgets are set relative to benign UNSW-NB15 flows (audit): median benign
# duration 0.04 s (90th pct 1.2 s), median mean packet size 73 B, median 12
# source packets.
BUDGETS = [Budget("small", 0.1, 16, 2), Budget("medium", 0.5, 64, 8), Budget("large", 2.0, 256, 32)]
