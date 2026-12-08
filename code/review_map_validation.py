"""Does the action map g predict what a real flow extractor outputs? (offline, no traffic sent)

Synthetic TCP request/response flows are written to pcaps. Each action is applied
at packet level, Argus (an extractor used to build UNSW-NB15) produces the flow
features, and those are compared with g applied to the unperturbed record.

Packet-level realism assumptions, separate from g:
  - padding goes on packets carrying data; SYN and pure ACKs cannot carry it
  - a source delay shifts everything after it, including the server's replies
  - extra data packets are placed inside the flow, optionally with the server's
    delayed ACK (one per two data segments)

Needs scapy and Argus; the environment variables ARGUS and RA point to the binaries.
"""
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from scapy.all import IP, TCP, Raw, wrpcap  # noqa: E402
from scapy.utils import PcapWriter  # noqa: E402

FIELDS = ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sload", "dload", "smeansz", "dmeansz",
          "sintpkt", "dintpkt", "sjit", "djit", "tcprtt", "synack", "ackdat"]
CONF = """ARGUS_FLOW_STATUS_INTERVAL=3600
ARGUS_GENERATE_JITTER_DATA=yes
ARGUS_GENERATE_RESPONSE_TIME_DATA=yes
ARGUS_GENERATE_PACKET_SIZE=yes
ARGUS_GENERATE_TCP_PERF_METRIC=yes
ARGUS_GENERATE_MAC_DATA=no
"""


def make_flows(n, rng):
    """Generate n synthetic TCP request/response flows as (time, direction, payload, flag) events."""
    flows = []
    for i in range(n):
        reqs = rng.randint(2, 15)
        ev, t = [], 0.0
        rtt = float(rng.lognormal(-5.5, 0.6))
        ev += [(t, "s", 0, "S")]; t += rtt
        ev += [(t, "d", 0, "SA")]; t += rtt * rng.uniform(0.2, 1)
        ev += [(t, "s", 0, "A")]
        for _ in range(reqs):
            t += float(rng.lognormal(-4.5, 1.0))
            ev.append((t, "s", int(rng.randint(40, 700)), "PA"))
            t += rtt + float(rng.lognormal(-6, 0.8))
            ev.append((t, "d", int(rng.randint(100, 1400)), "PA"))
        t += float(rng.lognormal(-5, 0.8))
        ev += [(t, "s", 0, "FA")]; t += rtt
        ev += [(t, "d", 0, "FA")]; t += rtt
        ev += [(t, "s", 0, "A")]
        flows.append(ev)
    return flows


def perturb(ev, dt, b, k, server_acks, rng):
    """Apply delay dt, padding b and k extra packets to one flow at packet level."""
    src_i = [i for i, e in enumerate(ev) if e[1] == "s"]
    gaps = max(len(src_i) - 1, 1)
    per_gap, shift, out, seen = dt / gaps, 0.0, [], 0
    for e in ev:
        t, d, p, f = e
        if d == "s" and seen > 0:
            shift += per_gap
        if d == "s":
            seen += 1
        pay = p + b if d == "s" and p > 0 else p
        out.append((t + shift, d, pay, f))
    data = [e for e in out if e[1] == "s" and e[2] > 0]
    if k and data:
        mean_pay = int(round(np.mean([e[2] for e in data])))
        lo, hi = out[2][0], out[-3][0]
        extra = sorted(rng.uniform(lo, max(hi, lo + 1e-4), k).tolist())
        for j, t in enumerate(extra):
            out.append((t, "s", mean_pay, "PA"))
            if server_acks and j % 2 == 1:
                out.append((t + 1e-4, "d", 0, "A"))
        out.sort(key=lambda e: e[0])
    return out


def write_pcap(path, flows, base=1_700_000_000.0):
    """Write the flows to a packet capture file; nothing is sent."""
    w = PcapWriter(str(path), linktype=1, sync=False)
    from scapy.all import Ether
    start = base
    for fi, ev in enumerate(flows):
        sport = 20000 + fi
        sq, dq = 1000, 5000
        for t, d, pay, flag in ev:
            src, dst, sp, dp = ("10.0.0.1", "10.0.0.2", sport, 80) if d == "s" else ("10.0.0.2", "10.0.0.1", 80, sport)
            seq, ack = (sq, dq) if d == "s" else (dq, sq)
            pkt = Ether(src="02:00:00:00:00:01", dst="02:00:00:00:00:02") / IP(src=src, dst=dst, ttl=62) / TCP(sport=sp, dport=dp, flags=flag, seq=seq, ack=ack if "A" in flag else 0)
            if pay:
                pkt = pkt / Raw(b"x" * min(pay, 1460))
            pkt.time = start + t
            w.write(pkt)
            adv = pay + (1 if flag[0] in "SF" else 0)
            if d == "s":
                sq += adv
            else:
                dq += adv
        start += ev[-1][0] + 1.0
    w.close()


def extract(pcap, workdir):
    """Run Argus on a capture and return the flow features it reports."""
    arg, ra = os.environ["ARGUS"], os.environ["RA"]
    conf = Path(workdir) / "a.conf"
    conf.write_text(CONF)
    out = str(pcap) + ".argus"
    subprocess.run([arg, "-F", str(conf), "-r", str(pcap), "-w", out], check=True, capture_output=True)
    txt = subprocess.run([ra, "-r", out, "-n", "-c", ",", "-s", "sport", *FIELDS, "-p", "6"], check=True, capture_output=True, text=True).stdout
    rows = {}
    for r in csv.DictReader(txt.splitlines()):
        try:
            row = {k: float(v or 0) for k, v in zip(FIELDS, list(r.values())[1:])}
            for f in ("sintpkt", "dintpkt", "sjit", "djit"):  # this Argus build prints microseconds; UNSW stores ms
                row[f] /= 1000.0
            rows[int(r["Sport"])] = row
        except ValueError:
            pass
    return rows


def g_predict(rows, theta):
    """Run the project's map on Argus's unperturbed record."""
    import torch
    from actionmap import apply_actions
    names = ["dur", "spkts", "sbytes", "dbytes", "dpkts", "smean", "sinpkt", "rate", "sload", "dload"]
    arg = {"smean": "smeansz", "sinpkt": "sintpkt"}
    idx = {n: i for i, n in enumerate(names)}
    keys = sorted(rows)
    raw = torch.tensor([[rows[k][arg.get(n, n)] for n in names] for k in keys], dtype=torch.float64)
    th = torch.tensor(theta, dtype=torch.float64).repeat(len(keys), 1)
    out = apply_actions(raw, th, idx, round_ints=False).numpy()
    return keys, idx, out


def main(n=400):
    rng = np.random.RandomState(0)
    flows = make_flows(n, rng)
    work = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
    base_p = Path(work) / "base.pcap"
    write_pcap(base_p, flows)
    base = extract(base_p, work)
    assert len(base) > 0.95 * n, f"only {len(base)} records"
    # is this Argus build consistent with the relations audited on UNSW-NB15?
    B = np.array([[base[k][f] for f in FIELDS] for k in sorted(base)])
    I = {f: i for i, f in enumerate(FIELDS)}
    rate_ratio = (B[:, I["spkts"]] + B[:, I["dpkts"]] - 1) / B[:, I["dur"]] / B[:, I["rate"]]
    sl = 8 * B[:, I["sbytes"]] * (B[:, I["spkts"]] - 1) / B[:, I["spkts"]] / B[:, I["dur"]]
    report = {"n_flows": len(base), "relations_on_unperturbed": {
        "rate/formula median": float(np.median(1 / rate_ratio)),
        "sload/formula median": float(np.median(B[:, I["sload"]] / sl)),
        "sintpkt/(1000*dur/(spkts-1)) median": float(np.median(B[:, I["sintpkt"]] / (1000 * B[:, I["dur"]] / (B[:, I["spkts"]] - 1))))}}
    conds = {"delay .5s": (0.5, 0, 0, False), "pad 64B": (0, 64, 0, False), "+8 pkts, no ACKs": (0, 0, 8, False),
             "+8 pkts, server ACKs": (0, 0, 8, True), "small (.1s,16B,2)": (0.1, 16, 2, True),
             "medium (.5s,64B,8)": (0.5, 64, 8, True), "large (2s,256B,32)": (2.0, 256, 32, True)}
    mapped = {"dur": "dur", "spkts": "spkts", "sbytes": "sbytes", "smean": "smeansz", "rate": "rate",
              "sload": "sload", "dload": "dload", "sinpkt": "sintpkt"}
    fixed = ["dpkts", "dbytes", "dintpkt", "sjit", "djit", "tcprtt", "ackdat"]
    report["conditions"] = {}
    for name, (dt, b, k, acks) in conds.items():
        r = np.random.RandomState(1)
        pert = [perturb(ev, dt, b, k, acks, r) for ev in flows]
        p = Path(work) / (name.split()[0].replace("+", "p") + str(len(report["conditions"])) + ".pcap")
        write_pcap(p, pert)
        got = extract(p, work)
        keys, idx, pred = g_predict(base, (dt, b, k))
        keep = [i for i, kk in enumerate(keys) if kk in got]
        actual = {f: np.array([got[keys[i]][a] for i in keep]) for f, a in mapped.items()}
        err = {f: float(np.median(np.abs(pred[keep, idx[f]] - actual[f]) / (np.abs(actual[f]) + 1e-9))) for f in mapped}
        p90 = {f: float(np.percentile(np.abs(pred[keep, idx[f]] - actual[f]) / (np.abs(actual[f]) + 1e-9), 90)) for f in mapped}
        moved = {}
        for f in fixed:
            a0 = np.array([base[keys[i]][f] for i in keep])
            a1 = np.array([got[keys[i]][f] for i in keep])
            moved[f] = {"share_changed_gt5pct": float((np.abs(a1 - a0) > 0.05 * (np.abs(a0) + 1e-9)).mean()),
                        "median_ratio": float(np.median((a1 + 1e-9) / (a0 + 1e-9)))}
        report["conditions"][name] = {"n": len(keep), "median_rel_err": err, "p90_rel_err": p90, "held_fixed_features": moved}
        print(name, json.dumps({f: round(v, 3) for f, v in err.items()}), flush=True)
        print("   fixed:", json.dumps({f: (round(v["share_changed_gt5pct"], 2), round(v["median_ratio"], 2)) for f, v in moved.items()}), flush=True)
    out = Path(sys.argv[1]) / "map_validation.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report["relations_on_unperturbed"]))


if __name__ == "__main__":
    main()
