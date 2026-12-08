#!/usr/bin/env python3
"""Real-traffic check of the action-to-feature map g.

The study models three attacker actions on a flow (extra delay, padding bytes on
every source packet, extra source packets) and predicts the resulting flow record
with the map g (code/actionmap.py).  This script tests that prediction against
packets that are actually sent:

  1. A client and a server run on one Linux host and talk over the loopback
     interface through the normal kernel TCP/IP stack.
  2. Every base flow is sent unmodified (twice, to measure run-to-run noise) and
     then again with each action applied at the sender, at the study's three
     budgets (small, medium, large).
  3. All packets are captured to a pcap file with a raw socket, and the flow
     records are extracted with Argus, the tool that produced the Argus-derived
     features of UNSW-NB15.

Output: results/testbed/flows.json, one entry per flow with the sender's plan and
the Argus record.  analyze_testbed.py compares the records with g(x, theta).

Run as root (raw capture needs it), with `argus` and `ra` on PATH or in ARGUS_BIN:
    sudo python3 testbed/run_testbed.py --out results/testbed
Nothing leaves the machine: all traffic is on 127.0.0.1, ports 20000-29999.
"""
import argparse
import csv
import io
import itertools
import json
import os
import socket
import struct
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOST = "127.0.0.1"
PORT_LO, PORT_HI = 20000, 29999          # server ports; one per flow, so dport identifies the flow
REPLY_BYTES = 120                        # size of the server's application reply
HDR = {"udp": 14 + 20 + 8, "tcp": 14 + 20 + 32}   # on-wire header bytes (Ethernet + IP + UDP / TCP with timestamps)

# The study's attacker budgets (code/actionmap.py): seconds of delay, padding bytes, extra packets.
BUDGETS = {"small": (0.1, 16, 2), "medium": (0.5, 64, 8), "large": (2.0, 256, 32)}

# Base flows: 4 traffic patterns x 3 packet counts x 3 payload sizes x 2 inter-packet gaps.
PATTERNS = ["udp_oneway", "udp_reqresp", "tcp_upload", "tcp_reqresp"]
N_MSGS = [4, 12, 40]
PAYLOADS = [64, 256, 1024]
GAPS = [0.010, 0.040]


# --------------------------------------------------------------------------- capture
class Sniffer(threading.Thread):
    """Capture loopback packets in the testbed port range into a nanosecond pcap file."""
    SO_TIMESTAMPNS = 35
    PACKET_OUTGOING = 4      # loopback delivers every packet twice (sent + received); keep the received copy

    def __init__(self, path, iface="lo"):
        super().__init__(daemon=True)
        self.sock = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(0x0003))
        try:
            self.sock.setsockopt(socket.SOL_SOCKET, 33, 1 << 26)     # SO_RCVBUFFORCE: large buffer, no drops
        except OSError:
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 26)
        self.sock.setsockopt(socket.SOL_SOCKET, self.SO_TIMESTAMPNS, 1)   # kernel receive timestamps
        self.sock.bind((iface, 0))
        self.sock.settimeout(0.2)
        self.f = open(path, "wb")
        # pcap global header: nanosecond magic, v2.4, snaplen 262144, link type 1 (Ethernet)
        self.f.write(struct.pack("<IHHiIII", 0xA1B23C4D, 2, 4, 0, 0, 262144, 1))
        self.n = 0
        self.stop_flag = False

    def run(self):
        while not self.stop_flag:
            try:
                data, anc, _, addr = self.sock.recvmsg(70000, 64)
            except socket.timeout:
                continue
            if addr[2] == self.PACKET_OUTGOING:
                continue
            if len(data) < 38 or data[12:14] != b"\x08\x00" or data[23] not in (6, 17):
                continue                                             # IPv4 TCP/UDP only
            ihl = (data[14] & 0x0F) * 4
            sport, dport = struct.unpack("!HH", data[14 + ihl:18 + ihl])
            if not (PORT_LO <= sport <= PORT_HI or PORT_LO <= dport <= PORT_HI):
                continue
            sec, nsec = time.time_ns() // 10**9, time.time_ns() % 10**9
            for level, ctype, cdata in anc:
                if level == socket.SOL_SOCKET and ctype == self.SO_TIMESTAMPNS:
                    sec, nsec = struct.unpack("ll", cdata[:16])
            self.f.write(struct.pack("<IIII", sec, nsec, len(data), len(data)))
            self.f.write(data)
            self.n += 1

    def stop(self):
        time.sleep(0.5)                                              # let the last packets arrive
        self.stop_flag = True
        self.join()
        drops = struct.unpack("II", self.sock.getsockopt(263, 6, 8))[1]   # PACKET_STATISTICS: tp_drops
        self.sock.close()
        self.f.close()
        return self.n, drops


# --------------------------------------------------------------------------- traffic
def plan_messages(spec):
    """Sender's schedule for one flow: list of (kind, payload_bytes) and the gap between sends.

    kind 0 = real request (the server may answer), kind 1 = extra packet added by the attacker.
    Actions, exactly as the map g models them:
      padding b : every message is b bytes longer;
      extra k   : k more messages, each with on-wire size = the base flow's mean packet size + b,
                  placed inside the original time span;
      delay dt  : dt seconds spread evenly over the gaps between sends.
    """
    n, s, tau = spec["n"], spec["payload"], spec["gap"]
    dt, b, k = spec["theta"]
    hdr = HDR[spec["pattern"][:3]]
    msgs = [(0, s + b)] * n
    if k:
        extra = max(8, int(spec["base_smean"]) + b - hdr)
        slots = set(round((i + 1) * (n + k) / (k + 1)) - 1 for i in range(k))   # spread the extras evenly
        it = iter(msgs)
        msgs = [(1, extra) if j in slots else next(it, (1, extra)) for j in range(n + k)]
    m = len(msgs)
    gap = ((n - 1) * tau + dt) / (m - 1)
    return msgs, gap


def recv_exact(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def udp_server(port, answer, ready, done):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind((HOST, port))
    s.settimeout(0.05)
    ready.set()
    while not done.is_set():
        try:
            data, peer = s.recvfrom(4096)
        except socket.timeout:
            continue
        if answer and data[:1] == b"\x00":
            s.sendto(b"R" * REPLY_BYTES, peer)
    s.close()


def tcp_server(port, answer, ready, done):
    ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind((HOST, port))
    ls.listen(1)
    ready.set()
    c, _ = ls.accept()
    c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    while True:
        head = recv_exact(c, 5)                       # 1 byte kind + 4 bytes body length
        if head is None:
            break
        kind, length = head[0], struct.unpack("!I", head[1:])[0]
        if recv_exact(c, length) is None:
            break
        if answer and kind == 0:
            c.sendall(b"R" * REPLY_BYTES)
    c.close()
    ls.close()


def run_flow(spec):
    """Send one flow (client and server on this host) and return the sender's log."""
    proto, answer = spec["pattern"][:3], spec["pattern"].endswith("reqresp")
    msgs, gap = plan_messages(spec)
    ready, done = threading.Event(), threading.Event()
    srv = threading.Thread(target=udp_server if proto == "udp" else tcp_server,
                           args=(spec["port"], answer, ready, done), daemon=True)
    srv.start()
    ready.wait()
    if proto == "udp":
        c = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        c.connect((HOST, spec["port"]))
    else:
        c = socket.create_connection((HOST, spec["port"]))
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)      # one send = one segment
        c.settimeout(5)
    t0 = time.perf_counter()
    for j, (kind, size) in enumerate(msgs):
        wait = t0 + j * gap - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        if proto == "udp":
            c.send(bytes([kind]) + b"x" * (size - 1))
        else:
            c.sendall(bytes([kind]) + struct.pack("!I", size - 5) + b"x" * (size - 5))
            if answer and kind == 0:
                recv_exact(c, REPLY_BYTES)
    span = time.perf_counter() - t0
    if proto == "udp":
        time.sleep(0.05)
        done.set()
        c.close()
    else:
        c.shutdown(socket.SHUT_WR)
        try:
            while c.recv(4096):
                pass
        except OSError:
            pass
        c.close()
    srv.join(timeout=5)
    return {**spec, "sent_msgs": len(msgs), "send_gap_s": gap, "send_span_s": span}


# --------------------------------------------------------------------------- Argus
ARGUS_FIELDS = ["proto", "sport", "dport", "state", "dur", "spkts", "dpkts", "sbytes", "dbytes",
                "rate", "sload", "dload", "smeansz", "dmeansz", "sintpkt", "dintpkt", "sjit", "djit"]


def argus_records(pcap, workdir, bindir):
    """pcap -> Argus flow records, keyed by (proto, server port)."""
    out = Path(workdir) / (Path(pcap).stem + ".argus")
    exe = lambda name: str(Path(bindir) / name) if bindir else name
    # -J packet timing (inter-packet times, jitter), -Z packet sizes, -S 120: one record per flow
    subprocess.run([exe("argus"), "-J", "-Z", "-S", "120", "-r", str(pcap), "-w", str(out)],
                   check=True, capture_output=True)
    txt = subprocess.run([exe("ra"), "-X", "-r", str(out), "-n", "-u", "-p", "6", "-c", ",",
                          "-s"] + ARGUS_FIELDS, check=True, capture_output=True, text=True).stdout
    recs = {}
    rows = list(csv.reader(io.StringIO(txt)))
    for cells in rows[1:]:                                           # rows[0] is ra's own column header
        row = dict(zip(ARGUS_FIELDS, (c.strip() for c in cells)))
        key = (row["proto"], int(row["dport"]))
        vals = {f: (float(row[f]) if row[f] not in ("", "*") else 0.0) for f in ARGUS_FIELDS[4:]}
        vals["state"], vals["n_records"] = row["state"], recs.get(key, {}).get("n_records", 0) + 1
        recs[key] = vals
    return recs


def run_phase(name, specs, out, bindir, workers):
    """Capture while all flows of one phase run, then attach each flow's Argus record."""
    pcap = out / f"{name}.pcap"
    sniffer = Sniffer(pcap)
    sniffer.start()
    time.sleep(0.2)
    with ThreadPoolExecutor(workers) as pool:
        logs = list(pool.map(run_flow, specs))
    captured, dropped = sniffer.stop()
    recs = argus_records(pcap, out, bindir)
    for log in logs:
        log["argus"] = recs.get((log["pattern"][:3], log["port"]))
    print(f"{name}: {len(logs)} flows, {captured} packets captured, {dropped} dropped, "
          f"{sum(l['argus'] is None for l in logs)} flows without a record", flush=True)
    return logs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/testbed")
    ap.add_argument("--argus-bin", default=os.environ.get("ARGUS_BIN", ""), help="directory holding argus and ra")
    ap.add_argument("--workers", type=int, default=8, help="flows sent at the same time")
    ap.add_argument("--quick", action="store_true", help="a 6-flow smoke test")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    bases = list(itertools.product(PATTERNS, N_MSGS, PAYLOADS, GAPS))
    if args.quick:
        bases = [("udp_oneway", 12, 256, 0.010), ("udp_reqresp", 12, 256, 0.010),
                 ("tcp_upload", 12, 256, 0.010), ("tcp_reqresp", 12, 256, 0.010)]
    port = itertools.count(PORT_LO)
    mk = lambda i, b, theta, tag, smean=0.0: {
        "base_id": i, "pattern": b[0], "n": b[1], "payload": b[2], "gap": b[3], "theta": list(theta),
        "tag": tag, "base_smean": smean, "port": next(port)}

    # Phase 1: every base flow unmodified, twice (the second run measures run-to-run noise).
    specs = [mk(i, b, (0.0, 0, 0), tag) for i, b in enumerate(bases) for tag in ("base", "repeat")]
    phase1 = run_phase("phase1_base", specs, out, args.argus_bin, args.workers)
    smean = {l["base_id"]: int(l["argus"]["smeansz"] + 0.5) for l in phase1 if l["tag"] == "base"}

    # Phase 2: each action alone and all three together, at each budget.
    specs = []
    for i, b in enumerate(bases):
        for bname, (dt, pad, k) in BUDGETS.items():
            pad = int(min(pad, max(0, 1500 - smean[i])))             # the study's MTU cap on the mean packet
            for tag, theta in (("delay", (dt, 0, 0)), ("padding", (0.0, pad, 0)),
                               ("packets", (0.0, 0, k)), ("all", (dt, pad, k))):
                specs.append(mk(i, b, theta, f"{bname}:{tag}", smean[i]))
    phase2 = run_phase("phase2_actions", specs, out, args.argus_bin, args.workers)

    helptext = subprocess.run([str(Path(args.argus_bin) / "argus") if args.argus_bin else "argus", "-h"],
                              capture_output=True, text=True)
    version = [l.strip() for l in (helptext.stdout + helptext.stderr).splitlines() if "Version" in l][:1]
    meta = {"host": os.uname().sysname + " " + os.uname().release, "budgets": BUDGETS,
            "reply_bytes": REPLY_BYTES, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "argus_version": version, "interface": "lo", "workers": args.workers}
    (out / "flows.json").write_text(json.dumps({"meta": meta, "flows": phase1 + phase2}, indent=1))
    print("wrote", out / "flows.json")


if __name__ == "__main__":
    main()
