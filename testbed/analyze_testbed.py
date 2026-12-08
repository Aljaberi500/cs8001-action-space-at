#!/usr/bin/env python3
"""Compare the action-to-feature map g with flow records measured on real traffic.

Input : results/testbed/flows.json written by run_testbed.py.
Output: results/testbed/summary.json and a printed table.

For every base flow x (as Argus recorded it) and every action theta the sender
applied, the prediction g(x, theta) is compared with the Argus record of the flow
that was actually sent with that action.  Errors are relative,
|predicted - measured| / |measured|, in percent.  The noise floor is the same
error between two unmodified runs of the same base flow.

The prediction uses the study's own map (code/actionmap.py) when PyTorch is
installed.  Without PyTorch it uses g_numpy below, a line-by-line port of
apply_actions(); `--selftest` checks the port against the unit-test cases of
code/test_actionmap.py and, when PyTorch is present, against apply_actions itself.
"""
import argparse
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

MAPPED = ["dur", "spkts", "sbytes", "smean", "rate", "sload", "dload", "sinpkt"]   # features g updates
FIXED = ["dpkts", "dbytes"]                                                        # features g holds fixed
# Every feature g holds fixed that Argus also reports: report name -> Argus field.  The map predicts
# no change for these, so the measured change between base flow and modified flow is its error.
HELD = {"dpkts": "dpkts", "dbytes": "dbytes", "dmean": "dmeansz", "dinpkt": "dintpkt", "sjit": "sjit", "djit": "djit"}
COLS = MAPPED + FIXED


def g_numpy(x, theta):
    """Port of apply_actions() in code/actionmap.py for one record (a dict of floats)."""
    dt, b, k = float(theta[0]), float(round(theta[1])), float(round(theta[2]))
    dur, spk, sby, dpk, dby = x["dur"], x["spkts"], x["sbytes"], x["dpkts"], x["dbytes"]
    smean, sinp, rate, sload, dload = x["smean"], x["sinpkt"], x["rate"], x["sload"], x["dload"]
    eps = 1e-9
    spk2 = spk + k
    sby2 = sby + b * spk + k * (smean + b)
    active = 1.0 if spk2 >= 2 else 0.0                 # a delay needs at least one gap
    if dt * active == 0 and b == 0 and k == 0:         # no effective action: the record is returned unchanged
        return dict(x)
    dur2 = dur + dt * active
    smean2 = math.floor(sby2 / max(spk2, 1) + 0.5)     # the dataset stores the mean size rounded half up
    pos2, had = dur2 > 0, dur > 0
    load_term = lambda by, pk: by * (pk - 1) / max(pk, 1)
    # rate, sload: relative update when the original obeys the formula, plain formula otherwise
    rate_f = (spk2 + dpk - 1) / max(dur2, eps)
    rate_r = rate * (spk2 + dpk - 1) / max(spk + dpk - 1, eps) * dur / max(dur2, eps)
    rate2 = (rate_r if (had and spk + dpk > 1) else rate_f) if pos2 else 0.0
    sload_f = 8 * load_term(sby2, spk2) / max(dur2, eps)
    sload_r = sload * load_term(sby2, spk2) / max(load_term(sby, spk), eps) * dur / max(dur2, eps)
    sload2 = (sload_r if (had and spk > 1 and sby > 0) else sload_f) if pos2 else 0.0
    dload_f = 8 * load_term(dby, dpk) / max(dur2, eps)
    dload2 = dload * dur / max(dur2, eps) if had else (dload_f if pos2 else dload)
    sinp_eff = sinp if spk >= 2 else 0.0
    span2 = sinp_eff * max(spk - 1, 0) + 1000.0 * dt * active
    sinp2 = span2 / max(spk2 - 1, 1) if spk2 >= 2 else sinp
    return {**x, "spkts": spk2, "sbytes": sby2, "dur": dur2, "smean": smean2, "rate": rate2,
            "sload": sload2, "dload": dload2, "sinpkt": sinp2}


def g_torch(x, theta):
    """The study's own implementation, used when PyTorch and code/actionmap.py are available."""
    import torch
    from actionmap import apply_actions
    idx = {c: i for i, c in enumerate(COLS)}
    raw = torch.tensor([[x[c] for c in COLS]], dtype=torch.float64)
    out = apply_actions(raw, torch.tensor([list(theta)], dtype=torch.float64), idx)
    return {c: float(out[0, i]) for c, i in idx.items()}


def selftest(g):
    """The worked cases of code/test_actionmap.py: two packets one second apart, 200 bytes."""
    row = dict.fromkeys(COLS, 0.0) | {"dur": 1.0, "spkts": 2, "sbytes": 200, "smean": 100,
                                       "sinpkt": 1000.0, "rate": 1.0, "sload": 800.0}
    out = g(row, (0.0, 0, 1))                          # one extra packet: three packets, 500 ms gaps
    assert abs(out["sinpkt"] - 500.0) < 1e-3 and out["spkts"] == 3 and out["sbytes"] == 300, out
    out = g(row, (1.0, 0, 0))                          # one extra second: gap doubles, rate halves
    assert abs(out["sinpkt"] - 2000.0) < 1e-3 and abs(out["rate"] - 0.5) < 1e-6, out
    odd = row | {"rate": 7.0}                          # stored rate breaks the formula: scaled, not overwritten
    assert g(odd, (0.0, 0, 0)) == odd and abs(g(odd, (1.0, 0, 0))["rate"] - 3.5) < 1e-5
    print("self-test: unit-test cases pass")


def record(argus):
    """Argus record -> the UNSW-NB15 columns the map uses."""
    return {"dur": argus["dur"], "spkts": argus["spkts"], "dpkts": argus["dpkts"],
            "sbytes": argus["sbytes"], "dbytes": argus["dbytes"], "rate": argus["rate"],
            "sload": argus["sload"], "dload": argus["dload"], "sinpkt": argus["sintpkt"],
            "smean": math.floor(argus["smeansz"] + 0.5)}


def rel_err(pred, meas):
    if pred == meas:
        return 0.0
    return 100.0 * abs(pred - meas) / max(abs(meas), 1e-9)


def rel_change(before, after):
    """Change of a held-fixed feature in % of its base value; from zero to non-zero counts as 100%."""
    if before == after:
        return 0.0
    if before == 0:
        return 100.0
    return 100.0 * abs(after - before) / abs(before)


def pct(values, q):
    v = sorted(values)
    return v[min(len(v) - 1, int(math.ceil(q * len(v))) - 1)] if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/testbed")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    g, impl = g_numpy, "g_numpy (port of apply_actions)"
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
        import torch  # noqa: F401
        g, impl = g_torch, "apply_actions (code/actionmap.py)"
    except ImportError:
        pass
    selftest(g_numpy)
    if g is g_torch:
        selftest(g_torch)
    if args.selftest:
        return

    data = json.loads((Path(args.dir) / "flows.json").read_text())
    flows = [f for f in data["flows"] if f["argus"] is not None]
    base = {f["base_id"]: f for f in flows if f["tag"] == "base"}
    errs = defaultdict(lambda: defaultdict(list))          # (proto, action) -> feature -> errors
    shift = defaultdict(lambda: defaultdict(list))         # (proto, action) -> fixed feature -> measured change
    exact = defaultdict(lambda: defaultdict(list))
    held = defaultdict(lambda: defaultdict(list))          # (proto, action) -> held-fixed feature -> change in %
    split = sum(f["argus"]["n_records"] > 1 for f in flows)
    for f in flows:
        if f["tag"] == "base" or f["base_id"] not in base:
            continue
        x0, meas = record(base[f["base_id"]]["argus"]), record(f["argus"])
        proto = f["pattern"][:3]
        if f["tag"] == "repeat":
            action, pred = "noise floor", x0               # two unmodified runs of the same flow
        else:
            action, pred = f["tag"].split(":")[1], g(x0, f["theta"])
        for key in ((proto, action), (f["pattern"], action), (proto, f["tag"])):
            for c in MAPPED:
                errs[key][c].append(rel_err(pred[c], meas[c]))
            for c in ("spkts", "sbytes", "smean"):
                exact[key][c].append(pred[c] == meas[c])
            for c in FIXED:
                shift[key][c].append(meas[c] - x0[c])
            for c, field in HELD.items():
                before, after = base[f["base_id"]]["argus"].get(field), f["argus"].get(field)
                if before is not None and after is not None:
                    held[key][c].append(rel_change(before, after))

    summary = {"implementation": impl, "meta": data["meta"], "n_flows": len(flows),
               "flows_split_into_several_records": split, "groups": {}}
    order = ["noise floor", "delay", "padding", "packets", "all"]
    print(f"\nprediction: {impl}; {len(flows)} flows with an Argus record; {split} split records")
    print("median (90th percentile) relative error of g, in %\n")
    print(f"{'protocol':9s}{'action':12s}{'n':>4s}  " + "".join(f"{c:>15s}" for c in MAPPED) + "   dpkts changed (mean)")
    for proto in ("udp", "tcp"):
        for action in order:
            e = errs.get((proto, action))
            if not e:
                continue
            cells = "".join(f"{st.median(e[c]):7.2f} ({pct(e[c], .9):5.1f})" for c in MAPPED)
            d = shift[(proto, action)]["dpkts"]
            print(f"{proto:9s}{action:12s}{len(e['dur']):4d}  {cells}   {100 * sum(v != 0 for v in d) / len(d):5.1f}% ({st.mean(d):+.1f})")
    print("\nmeasured change of the features g holds fixed, median (90th percentile) in % of the base value\n")
    print(f"{'protocol':9s}{'action':12s}  " + "".join(f"{c:>18s}" for c in HELD))
    for proto in ("udp", "tcp"):
        for action in order:
            h = held.get((proto, action))
            if h:
                print(f"{proto:9s}{action:12s}  " + "".join(f"{st.median(h[c]):9.1f} ({pct(h[c], .9):6.1f})" for c in HELD))
    for key in sorted(errs, key=str):
        e = errs[key]
        summary["groups"]["|".join(key)] = {
            "n": len(e["dur"]),
            "median_err_pct": {c: st.median(e[c]) for c in MAPPED},
            "p90_err_pct": {c: pct(e[c], .9) for c in MAPPED},
            "max_err_pct": {c: max(e[c]) for c in MAPPED},
            "exact_match_pct": {c: 100 * sum(v) / len(v) for c, v in exact[key].items()},
            "fixed_feature_change": {c: {"share_changed_pct": 100 * sum(v != 0 for v in vals) / len(vals),
                                         "mean_change": st.mean(vals)} for c, vals in shift[key].items()},
            "held_fixed_change_pct": {c: {"median": st.median(v), "p90": pct(v, .9), "n": len(v)} for c, v in held[key].items()},
        }
    (Path(args.dir) / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\nwrote", Path(args.dir) / "summary.json")


if __name__ == "__main__":
    main()
