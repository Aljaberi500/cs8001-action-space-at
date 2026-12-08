"""Sanity checks for g: identity at theta = 0, consistency and integrality after actions."""
import torch

from actionmap import BUDGETS, apply_actions
from attacks import consistency_violations
from common import Encoder, load_split


def main():
    df = load_split("train")
    enc = Encoder().fit(df)
    raw = enc.raw(df)
    idx = enc.idx

    out0 = apply_actions(raw, torch.zeros(len(raw), 3), idx)
    assert torch.equal(out0, raw), "g(x, 0) must equal x"
    print("identity: ok")

    base = consistency_violations(enc, raw, raw)
    print("violations in the original data:", base)

    gen = torch.Generator().manual_seed(0)
    for bud in BUDGETS:
        hi = bud.bounds(raw, idx)
        th = torch.rand(hi.shape, generator=gen) * hi
        th[:, 1:] = th[:, 1:].round()
        adv = apply_actions(raw, th, idx)
        v = consistency_violations(enc, adv, raw)
        ints = all(torch.equal(adv[:, idx[c]], adv[:, idx[c]].round()) for c in ("spkts", "sbytes", "smean"))
        mono = all(bool((adv[:, idx[c]] >= raw[:, idx[c]]).all()) for c in ("dur", "spkts", "sbytes"))
        mtu = bool((adv[:, idx["smean"]] <= torch.maximum(raw[:, idx["smean"]], torch.tensor(1500.0))).all())
        print(f"{bud.name}: violations={v} integers={ints} monotone={mono} mtu={mtu}")
        assert ints and mono and mtu


def test_worked_examples():
    """Worked examples: k rescales the mean gap; identity holds for records
    that break a stored relation; updates are relative to stored values."""
    df = load_split("train")
    enc = Encoder().fit(df)
    idx = enc.idx
    row = torch.zeros(1, len(enc.num))
    # two source packets one second apart, 200 bytes, no server packets
    for c, v in [("dur", 1.0), ("spkts", 2), ("sbytes", 200), ("smean", 100), ("sinpkt", 1000.0),
                 ("rate", 1.0), ("sload", 800.0)]:
        row[0, idx[c]] = v
    # one extra packet, no delay: three packets over the same second -> 500 ms gaps
    out = apply_actions(row, torch.tensor([[0.0, 0.0, 1.0]]), idx)
    assert abs(float(out[0, idx["sinpkt"]]) - 500.0) < 1e-3, out[0, idx["sinpkt"]]
    assert float(out[0, idx["spkts"]]) == 3 and float(out[0, idx["sbytes"]]) == 300
    # one extra second of delay, no packets: gap becomes 2000 ms, rate halves
    out = apply_actions(row, torch.tensor([[1.0, 0.0, 0.0]]), idx)
    assert abs(float(out[0, idx["sinpkt"]]) - 2000.0) < 1e-3
    assert abs(float(out[0, idx["rate"]]) - 0.5) < 1e-6
    # a record whose stored rate breaks the formula is returned unchanged at theta = 0,
    # and an action scales the stored value instead of overwriting it with the formula
    odd = row.clone()
    odd[0, idx["rate"]] = 7.0          # formula would give (2 + 0 - 1) / 1 = 1
    assert torch.equal(apply_actions(odd, torch.zeros(1, 3), idx), odd)
    out = apply_actions(odd, torch.tensor([[1.0, 0.0, 0.0]]), idx)
    assert abs(float(out[0, idx["rate"]]) - 3.5) < 1e-5, out[0, idx["rate"]]
    print("worked examples: ok")


if __name__ == "__main__":
    main()
    test_worked_examples()
