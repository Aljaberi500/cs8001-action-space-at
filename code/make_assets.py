#!/usr/bin/env python3
"""Figures, tables and a fact sheet for the final report, from the committed results.

Reads   results/study/{full,nottl}/metrics.json   per-seed TPRs of every detector
        results/study/{full,nottl}/{budget_curve,strength,transfer}.json
        results/study/operating_points.json
        results/testbed/summary.json              live-traffic check of the action map
        results/review/{summary,extended_summary}.json   simple baselines and attackers beyond the three actions
Writes  <out>/figures/*.pdf, <out>/tables/*.tex and prints every number quoted in the text.

Usage:  python make_assets.py --results <repo>/results --testbed results/testbed --out report
Nothing is retrained here; rerun code/run_study.sh to regenerate the inputs.
"""
import argparse
import glob
import json
import math
import statistics as st
from pathlib import Path

import matplotlib
from scipy import stats as sps
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T975_9 = 2.2622                       # t quantile for a 95% interval with 10 seeds
BUDGETS = ["small", "medium", "large"]
# Colours: two validated hues for the two strongest defences, greys for context (identity is
# also carried by marker shape and by the legend, never by colour alone).
C = {"act": "#1757ac", "fscon": "#00a888", "pgd": "#6f6f6f", "pgdq": "#a9a9a9", "clean": "#3c3c3c", "rf": "#3c3c3c"}
MK = {"act": "o", "fscon": "s", "pgd": "^", "pgdq": "v", "clean": "x", "rf": "+"}
NAME = {"act": "Action-AT (ours)", "fscon": "Constrained FS-AT", "pgd": r"PGD-AT, $\epsilon_B$",
        "pgdq": r"PGD-AT, $\epsilon_B/4$", "clean": "MLP, clean", "rf": "Random forest"}
INK, MUTED, GRID = "#1a1a1a", "#5a5a5a", "#e4e4e4"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "TeX Gyre Termes", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.axisbelow": True, "pdf.fonttype": 42,
    "lines.linewidth": 1.5, "lines.markersize": 5, "lines.markeredgewidth": 0.8, "lines.markeredgecolor": "white",
})


def ms(v):
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)


def col(m, method, key, view="test"):
    """Per-seed values of one metric for one detector, seeds in a fixed order."""
    return [m[method][s][view][key] for s in sorted(m[method], key=int)]


def paired(a, b):
    """Mean paired difference a-b over seeds with a 95% t-interval."""
    d = [x - y for x, y in zip(a, b)]
    mean, half = st.mean(d), T975_9 * st.stdev(d) / math.sqrt(len(d))
    return mean, mean - half, mean + half


def pm(v, small=True):
    mean, sd = ms(v)
    return f"{mean:.1f}\\,{{\\scriptsize$\\pm${sd:.1f}}}" if small else f"{mean:.1f} $\\pm$ {sd:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--testbed", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R, out = Path(a.results) / "study", Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    M = {f: json.loads((R / f / "metrics.json").read_text()) for f in ("full", "nottl")}
    info = {f: json.loads((R / f / "info.json").read_text()) for f in ("full", "nottl")}
    fact = lambda *x: print(*x)

    # ------------------------------------------------------------------ data facts
    i = info["full"]
    fact("DATA", {k: i[k] for k in ("train_rows_raw", "train_rows_dedup", "fit_rows", "val_rows", "test_rows", "test_novel_rows")})
    fact("EPS matched radius:", {b: round(i["eps_by_budget"][b], 3) for b in BUDGETS},
         "quarter:", {b: round(i["eps_by_budget"][b] / 4, 3) for b in BUDGETS})
    runs = [json.loads(Path(p).read_text()) for f in ("full", "nottl") for p in glob.glob(str(R / f / "*_s*.json"))]
    fact(f"RUNS {len(runs)} models; CPU time {sum(r['train_s'] + r['attack_s'] for r in runs) / 3600:.1f} h (train+attack)")
    for kind in ("clean", "pgd", "fscon", "act"):
        t = [r["train_s"] for r in runs if r["method"].split(":")[0] == kind]
        fact(f"  train time {kind}: {st.mean(t):.0f} s")

    # ------------------------------------------------------------------ Table: budget-matched main results
    rows = []
    for feat, label in (("full", "All features"), ("nottl", "Without TTL features")):
        m = M[feat]
        rows.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\")
        for kind in ("rf", "clean", "pgd", "pgdq", "fscon", "act"):
            cells = []
            for b in BUDGETS:
                meth = kind if kind in ("rf", "clean") else f"{kind}:{b}"
                cells += [pm(col(m, meth, "clean")), pm(col(m, meth, b))]
            name = NAME[kind].replace(" (ours)", "") if kind != "act" else "\\textbf{Action-AT (ours)}"
            rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
        if feat == "full":
            rows.append("\\midrule")
    (out / "tables" / "main.tex").write_text(
        "\\begin{tabular}{@{}l@{\\hspace{6pt}}cc@{\\hspace{8pt}}cc@{\\hspace{8pt}}cc@{}}\n\\toprule\n"
        " & \\multicolumn{2}{c}{Small budget} & \\multicolumn{2}{c}{Medium budget} & \\multicolumn{2}{c}{Large budget} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\n"
        "Detector & Clean & Robust & Clean & Robust & Clean & Robust \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    for feat in ("full", "nottl"):
        m = M[feat]
        fact(f"MAIN {feat}")
        for meth in ["rf", "clean"] + [f"{k}:{b}" for b in BUDGETS for k in ("pgd", "pgdq", "fscon", "act")]:
            fact(f"  {meth:14s} clean {ms(col(m, meth, 'clean'))[0]:5.1f}  S {ms(col(m, meth, 'small'))[0]:5.1f}  M {ms(col(m, meth, 'medium'))[0]:5.1f}"
                 f"  L {ms(col(m, meth, 'large'))[0]:5.1f} ±{ms(col(m, meth, 'large'))[1]:.1f}  L-novel {ms(col(m, meth, 'large_novel'))[0]:5.1f}"
                 f"  auroc {st.mean([m[meth][s]['auroc'] if not isinstance(m[meth][s]['auroc'], dict) else list(m[meth][s]['auroc'].values())[0] for s in m[meth]]):.1f}")

    # ------------------------------------------------------------------ paired differences and the dominance criterion
    delta, lines, counts = 1.0, [], {"A": 0, "B": 0, "none": 0}
    for feat, label in (("full", "All"), ("nottl", "No TTL")):
        m = M[feat]
        for b in BUDGETS:
            for kind in ("fscon", "pgd", "pgdq", "clean"):
                base = kind if kind == "clean" else f"{kind}:{b}"
                dc, dr = paired(col(m, f"act:{b}", "clean"), col(m, base, "clean")), paired(col(m, f"act:{b}", b), col(m, base, b))
                a_dom = (dc[1] > 0 and dr[1] > -delta) or (dr[1] > 0 and dc[1] > -delta)
                b_dom = (dc[2] < 0 and dr[2] < delta) or (dr[2] < 0 and dc[2] < delta)
                verdict = "Action-AT better" if a_dom and not b_dom else ("baseline better" if b_dom and not a_dom else "inconclusive")
                counts["A" if verdict.startswith("Action") else ("B" if verdict.startswith("base") else "none")] += 1
                nm = NAME[kind].replace("$\\epsilon_B", "$\\epsilon_" + b[0].upper())
                nm = nm + ", $\\epsilon_" + b[0].upper() + "$" if kind == "fscon" else nm
                lines.append(f"{label} & {b} & {nm} & {dc[0]:+.1f} [{dc[1]:+.1f}, {dc[2]:+.1f}] & {dr[0]:+.1f} [{dr[1]:+.1f}, {dr[2]:+.1f}] & {verdict} \\\\")
                fact(f"PAIRED {feat:5s} {b:6s} act vs {base:13s} clean {dc[0]:+.2f} [{dc[1]:+.2f},{dc[2]:+.2f}]  robust {dr[0]:+.2f} [{dr[1]:+.2f},{dr[2]:+.2f}]  {verdict}")
    fact("DOMINANCE counts over 24 matched comparisons:", counts)
    (out / "tables" / "paired.tex").write_text(
        "\\begin{tabular}{@{}lllccl@{}}\n\\toprule\nFeatures & Budget & Baseline & $\\Delta$ clean TPR & $\\Delta$ robust TPR & Outcome \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

    # ------------------------------------------------------------------ primary family with a multiple-testing correction
    # Action-AT against constrained FS-AT: 2 feature sets x 3 budgets x 2 axes = 12 paired tests.
    # Superiority uses Holm-adjusted two-sided p-values; "not worse" uses a one-sided lower bound at
    # level 0.05/12 (Bonferroni) that must stay above -delta.
    fam = []
    for feat, label in (("full", "All"), ("nottl", "No TTL")):
        for b in BUDGETS:
            for axis, key in (("clean", "clean"), ("robust", b)):
                d = [x - y for x, y in zip(col(M[feat], f"act:{b}", key), col(M[feat], f"fscon:{b}", key))]
                mean, se = st.mean(d), st.stdev(d) / math.sqrt(len(d))
                fam.append({"feat": label, "b": b, "axis": axis, "mean": mean, "p": 2 * sps.t.sf(abs(mean / se), len(d) - 1), "se": se, "n": len(d)})
    order = sorted(range(len(fam)), key=lambda i: fam[i]["p"])
    running = 0.0
    for rank, i in enumerate(order):                       # Holm step-down adjustment
        running = max(running, (len(fam) - rank) * fam[i]["p"])
        fam[i]["holm"] = min(1.0, running)
    for t in fam:
        t["lower"] = t["mean"] - sps.t.ppf(1 - 0.05 / len(fam), t["n"] - 1) * t["se"]
    lines, hcount = [], {"better": 0, "not worse": 0, "inconclusive": 0}
    for i in range(0, len(fam), 2):
        c, r = fam[i], fam[i + 1]
        better = (c["holm"] < 0.05 and c["mean"] > 0 and r["lower"] > -delta) or (r["holm"] < 0.05 and r["mean"] > 0 and c["lower"] > -delta)
        out_ = "Action-AT better" if better else ("not worse on either axis" if min(c["lower"], r["lower"]) > -delta else "inconclusive")
        hcount["better" if better else ("not worse" if out_.startswith("not") else "inconclusive")] += 1
        lines.append(f"{c['feat']} & {c['b']} & {c['mean']:+.2f} & {c['holm']:.3f} & {c['lower']:+.2f} & {r['mean']:+.2f} & {r['holm']:.3f} & {r['lower']:+.2f} & {out_} \\\\")
        fact(f"HOLM {c['feat']:6s} {c['b']:6s} clean {c['mean']:+.2f} p_holm {c['holm']:.3f} lower {c['lower']:+.2f} | robust {r['mean']:+.2f} p_holm {r['holm']:.3f} lower {r['lower']:+.2f} | {out_}")
    fact("HOLM counts over the 6 cases:", hcount)
    (out / "tables" / "holm.tex").write_text(
        "\\begin{tabular}{@{}llcccccc@{\\hspace{8pt}}l@{}}\n\\toprule\n"
        " & & \\multicolumn{3}{c}{Clean TPR} & \\multicolumn{3}{c}{Robust TPR} & \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n"
        "Features & Budget & $\\Delta$ & Holm $p$ & Bound & $\\Delta$ & Holm $p$ & Bound & Outcome after correction \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

    # ------------------------------------------------------------------ Table: evaluation in feature space vs action space
    lines = []
    for feat, label in (("full", "All"), ("nottl", "No TTL")):
        m = M[feat]
        for meth, nm in (("clean", "MLP, clean"), ("pgd:large", "PGD-AT, $\\epsilon_L$"), ("pgdq:large", "PGD-AT, $\\epsilon_L/4$"),
                         ("fscon:large", "Constrained FS-AT, $\\epsilon_L$"), ("act:large", "\\textbf{Action-AT, large}")):
            v = {k: ms(col(m, meth, k)) for k in ("large", "fsu", "fsu_viol", "fsc", "fsc_viol")}
            lines.append(f"{label} & {nm} & {v['large'][0]:.1f} & {v['fsu'][0]:.1f} & {v['fsu_viol'][0]:.0f} & {v['fsc'][0]:.1f} & {v['fsc_viol'][0]:.0f} \\\\")
            fact(f"FS-EVAL {feat:5s} {meth:12s} action {v['large'][0]:5.1f} | unconstrained {v['fsu'][0]:5.1f} (viol {v['fsu_viol'][0]:5.1f}) | constrained {v['fsc'][0]:5.1f} (viol {v['fsc_viol'][0]:5.1f})")
        if feat == "full":
            lines.append("\\midrule")
    (out / "tables" / "fs_eval.tex").write_text(
        "\\begin{tabular}{@{}llccccc@{}}\n\\toprule\n & & Action-space & \\multicolumn{2}{c}{Unconstrained FS-PGD} & \\multicolumn{2}{c}{Constrained FS-PGD} \\\\\n"
        "\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\nFeatures & Detector (trained at large) & robust TPR & robust TPR & \\% invalid & robust TPR & \\% invalid \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

    # ------------------------------------------------------------------ ablation and parameter tables
    m = M["full"]
    abl = [("act:large", "delay + padding + packets (full)"), ("actsub:large:tk", "delay + packets"), ("actsub:large:tb", "delay + padding"),
           ("actsub:large:bk", "padding + packets"), ("actsub:large:b", "padding only"), ("actsub:large:t", "delay only"),
           ("actsub:large:k", "packets only"), ("actmix:large", "full, half of the malicious flows perturbed"), ("clean", "none (clean MLP)")]
    lines = []
    for meth, nm in abl:
        d = paired(col(m, meth, "large"), col(m, "act:large", "large"))
        diff = "--" if meth == "act:large" else f"{d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]"
        lines.append(f"{nm} & {pm(col(m, meth, 'clean'))} & {pm(col(m, meth, 'small'))} & {pm(col(m, meth, 'medium'))} & {pm(col(m, meth, 'large'))} & {diff} \\\\")
        fact(f"ABLATION {meth:16s} clean {ms(col(m, meth, 'clean'))[0]:.1f} robust L {ms(col(m, meth, 'large'))[0]:.1f}  diff {diff}")
    (out / "tables" / "ablation.tex").write_text(
        "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n & Clean & \\multicolumn{3}{c}{Robust TPR at budget} & $\\Delta$ robust (large) \\\\\n\\cmidrule(lr){3-5}\n"
        "Actions used in training & TPR & small & medium & large & vs.\\ full \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

    lines = []
    for feat, label in (("full", "All"), ("nottl", "No TTL")):
        mm = M[feat]
        for kind, nm in (("act", "Action-AT"), ("fscon", "Constrained FS-AT"), ("pgd", "PGD-AT, $\\epsilon_B$"), ("pgdq", "PGD-AT, $\\epsilon_B/4$")):
            for tb in BUDGETS:
                vals = [ms(col(mm, f"{kind}:{tb}", eb))[0] for eb in BUDGETS]
                lines.append(f"{label} & {nm} & {tb} & {ms(col(mm, f'{kind}:{tb}', 'clean'))[0]:.1f} & " + " & ".join(f"{v:.1f}" for v in vals) + " \\\\")
                fact(f"CROSS {feat:5s} {kind:5s} trained {tb:6s}: clean {ms(col(mm, f'{kind}:{tb}', 'clean'))[0]:.1f}  eval S/M/L " + "/".join(f"{v:.1f}" for v in vals))
        if feat == "full":
            lines.append("\\midrule")
    (out / "tables" / "cross_budget.tex").write_text(
        "\\begin{tabular}{@{}lllcccc@{}}\n\\toprule\n & & Training & Clean & \\multicolumn{3}{c}{Robust TPR, evaluated at} \\\\\n\\cmidrule(l){5-7}\n"
        "Features & Method & budget & TPR & small & medium & large \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

    # operating points and threshold protocols
    lines = []
    for feat, label in (("full", "All"), ("nottl", "No TTL")):
        mm = M[feat]
        for meth, nm in (("clean", "MLP, clean"), ("pgd:small", "PGD-AT, $\\epsilon_S$"), ("pgd:large", "PGD-AT, $\\epsilon_L$"), ("pgdq:large", "PGD-AT, $\\epsilon_L/4$"),
                         ("fscon:large", "Constrained FS-AT, $\\epsilon_L$"), ("act:large", "\\textbf{Action-AT, large}")):
            cells = []
            for view in ("test_fpr0.1", "test", "test_fpr5", "dep", "val"):
                cells += [f"{ms(col(mm, meth, 'clean', view))[0]:.1f}", f"{ms(col(mm, meth, 'large', view))[0]:.1f}"]
            fprs = [ms(col(mm, meth, "fpr", v))[0] for v in ("dep", "val")]
            lines.append(f"{label} & {nm} & " + " & ".join(cells) + " \\\\")
            fact(f"VIEWS {feat:5s} {meth:12s} clean/robustL at fpr0.1 {cells[0]}/{cells[1]}  1% {cells[2]}/{cells[3]}  5% {cells[4]}/{cells[5]}  held-out {cells[6]}/{cells[7]} (fpr {fprs[0]:.2f})  val {cells[8]}/{cells[9]} (fpr {fprs[1]:.2f})")
        if feat == "full":
            lines.append("\\midrule")
    (out / "tables" / "views.tex").write_text(
        "\\begin{tabular}{@{}llcccccccccc@{}}\n\\toprule\n & & \\multicolumn{2}{c}{0.1\\% FPR} & \\multicolumn{2}{c}{1\\% FPR} & \\multicolumn{2}{c}{5\\% FPR} & \\multicolumn{2}{c}{Held-out half} & \\multicolumn{2}{c}{Validation} \\\\\n"
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\\cmidrule(l){11-12}\n"
        "Features & Detector & C & R & C & R & C & R & C & R & C & R \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    for feat in ("full", "nottl"):
        for view in ("dep", "val"):
            f_all = [ms(col(M[feat], meth, "fpr", view))[0] for meth in M[feat] if meth != "rf"]
            fact(f"ACHIEVED FPR {feat} {view}: {min(f_all):.2f}-{max(f_all):.2f}")

    # attack strength
    for feat in ("full", "nottl"):
        s = json.loads((R / feat / "strength.json").read_text())
        t = json.loads((R / feat / "transfer.json").read_text())
        fact(f"STRENGTH {feat}: n_flows {s['n_flows']}", {k: (round(v["standard"], 1), round(v["strong"], 1), round(v["max_drop"], 2)) for k, v in s["results"].items()})
        fact(f"TRANSFER {feat} union vs own:", {k: (round(v[0], 2), round(ms(col(M[feat], k, 'large'))[0], 2)) for k, v in t["union"].items()})

    # ------------------------------------------------------------------ Figure: clean vs robust TPR at matched budgets
    for feat, tag in (("full", "tradeoff"), ("nottl", "tradeoff_nottl")):
        m = M[feat]
        fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.62))
        for ax, b in zip(axes, BUDGETS):
            for kind in ("pgd", "pgdq", "fscon", "act"):
                (cx, cs), (ry, rs) = ms(col(m, f"{kind}:{b}", "clean")), ms(col(m, f"{kind}:{b}", b))
                ax.errorbar(cx, ry, xerr=cs, yerr=rs, fmt="none", ecolor=C[kind], elinewidth=0.7, alpha=0.55, zorder=2)
                ax.plot(cx, ry, MK[kind], color=C[kind], ms=6.5, zorder=3, label=NAME[kind])
            ax.set_title(f"{b.capitalize()} budget", color=INK)
            ax.set_xlabel("Clean TPR (%)")
            ax.text(0.03, 0.04, f"clean MLP: robust {ms(col(m, 'clean', b))[0]:.1f}", transform=ax.transAxes, fontsize=7, color=MUTED)
            ax.margins(0.18)
        axes[0].set_ylabel("Robust TPR (%)")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07), handletextpad=0.3, columnspacing=1.4)
        fig.tight_layout(w_pad=0.6)
        fig.savefig(out / "figures" / f"{tag}.pdf", bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)

    # ------------------------------------------------------------------ Figure: attacker budget sweep and operating points
    op = json.loads((R / "operating_points.json").read_text())
    for feat, tag in (("full", "curves"), ("nottl", "curves_nottl")):
        bc = json.loads((R / feat / "budget_curve.json").read_text())
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 1.72))
        xs = list(range(len(bc["scales"]) + 1))
        for meth, kind in (("clean", "clean"), ("pgd:large", "pgd"), ("pgdq:large", "pgdq"), ("fscon:large", "fscon"), ("act:large", "act")):
            y = bc["curves"][meth]["mean"]
            ax1.plot(xs, y, "-" + MK[kind], color=C[kind], label=NAME[kind].replace("_B", "_L"), zorder=3 if kind in ("act", "fscon") else 2)
            fact(f"BUDGET CURVE {feat} {meth:12s} seeds {bc['curves'][meth]['n_seeds']}: " + " ".join(f"{v:.1f}" for v in y))
        ax1.set_xticks(xs)
        ax1.set_xticklabels(["0"] + [f"{s:g}" + ("\n(training)" if s == 1 else "") for s in bc["scales"]])
        ax1.set_xlabel("Attacker budget (multiple of the large budget)")
        ax1.set_ylabel("Robust TPR (%)")
        ax1.axvline(xs[-2], color=MUTED, lw=0.6, zorder=1)
        fpr = op["fpr_percent"]
        for meth, kind in (("clean", "clean"), ("pgd:large", "pgd"), ("pgdq:large", "pgdq"), ("fscon:large", "fscon"), ("act:large", "act")):
            ax2.plot(fpr, op["robust_tpr_large"][feat][meth], "-" + MK[kind], color=C[kind], zorder=3 if kind in ("act", "fscon") else 2)
        ax2.plot(fpr, op["robust_tpr_large"][feat]["pgd:small"], "--", color=C["pgd"], lw=1.0, zorder=2)
        ax2.text(0.03, 0.92, r"dashed: PGD-AT, $\epsilon_S$", transform=ax2.transAxes, fontsize=6.5, color=MUTED)
        ax2.set_xscale("log")
        ax2.set_xticks(fpr)
        ax2.set_xticklabels([f"{f:g}" for f in fpr])
        ax2.minorticks_off()
        ax2.axvline(1, color=MUTED, lw=0.6, zorder=1)
        ax2.set_xlabel("False-positive rate (%)")
        ax2.set_ylabel("Robust TPR (%)")
        for k in ("act:large", "fscon:large", "pgd:small", "pgd:large", "pgdq:large", "clean"):
            fact(f"OPERATING {feat} {k:12s}: " + " ".join(f"{f:g}%:{v:.1f}" for f, v in zip(fpr, op["robust_tpr_large"][feat][k])))
        h, l = ax1.get_legend_handles_labels()
        fig.legend(h[::-1], l[::-1], loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.12), handletextpad=0.3, columnspacing=1.1)
        fig.tight_layout(w_pad=1.0)
        fig.savefig(out / "figures" / f"{tag}.pdf", bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)

    # ------------------------------------------------------------------ Figure: ablation bars and radius sweep
    m = M["full"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 1.72), gridspec_kw={"width_ratios": [1.15, 1]})
    order = [("clean", "none (clean MLP)"), ("actsub:large:k", "packets"), ("actsub:large:t", "delay"), ("actsub:large:b", "padding"),
             ("actsub:large:bk", "padding + packets"), ("actsub:large:tb", "delay + padding"), ("actsub:large:tk", "delay + packets"),
             ("act:large", "all three (Action-AT)")]
    for y, (meth, nm) in enumerate(order):
        mean, sd = ms(col(m, meth, "large"))
        ax1.barh(y, mean - 60, left=60, height=0.62, color=C["act"] if meth == "act:large" else "#9fb9d9", zorder=2)
        ax1.errorbar(mean, y, xerr=sd, fmt="none", ecolor=INK, elinewidth=0.6, zorder=3)
        ax1.text(mean + sd + 0.5, y, f"{mean:.1f}", va="center", fontsize=7, color=INK)
    ax1.set_yticks(range(len(order)))
    ax1.set_yticklabels([nm for _, nm in order], color=INK)
    ax1.set_xlim(60, 87)
    ax1.set_xlabel("Robust TPR at the large budget (%)")
    ax1.set_title("(a) Actions used in training", color=INK)
    ax1.grid(axis="y", visible=False)
    eps = info["full"]["eps_by_budget"]
    pts = sorted([(eps[b] / q, f"pgd{'q' if q == 4 else ''}:{b}") for b in BUDGETS for q in (1, 4)])
    xs = [p[0] for p in pts]
    rob, cle = [ms(col(m, p[1], "large"))[0] for p in pts], [ms(col(m, p[1], "clean"))[0] for p in pts]
    for e, meth in pts:
        fact(f"RADIUS eps {e:.3f} {meth:12s} clean {ms(col(m, meth, 'clean'))[0]:.1f} robust L {ms(col(m, meth, 'large'))[0]:.1f}")
    ax2.plot(xs, cle, "-" + MK["pgdq"], color=C["pgdq"])
    ax2.plot(xs, rob, "-" + MK["pgd"], color=C["pgd"])
    ax2.text(xs[1], 84.1, "PGD-AT, clean TPR", fontsize=6.8, color=INK, va="bottom")
    ax2.text(xs[0], rob[0] - 0.9, "PGD-AT, robust TPR", fontsize=6.8, color=INK, va="top")
    ax2.set_ylim(74.3, 84.9)
    ref = ms(col(m, "act:large", "large"))[0]
    ax2.axhline(ref, color=C["act"], lw=1.2, zorder=1)
    ax2.text(xs[0], ref + 0.25, "Action-AT, robust TPR", fontsize=6.8, color=INK, va="bottom")
    ax2.set_xscale("log")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{x:.2f}" for x in xs])
    for lab, ha in zip(ax2.get_xticklabels(), ("center", "right", "left", "center", "center", "center")):
        lab.set_ha(ha)
    ax2.minorticks_off()
    ax2.set_xlabel(r"PGD-AT training radius $\epsilon$")
    ax2.set_ylabel("TPR at 1% FPR (%)")
    ax2.set_title("(b) Radius of feature-space training", color=INK)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out / "figures" / "ablation.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    # ------------------------------------------------------------------ Testbed table
    tb = json.loads((Path(a.testbed) / "summary.json").read_text())
    feats = ["dur", "spkts", "sbytes", "smean", "rate", "sload", "dload", "sinpkt"]
    lines = []
    for proto in ("udp", "tcp"):
        for action, nm in (("noise floor", "none (repeat)"), ("delay", "delay"), ("padding", "padding"), ("packets", "extra packets"), ("all", "all three")):
            g = tb["groups"][f"{proto}|{action}"]
            cells = " & ".join(f"{g['median_err_pct'][c]:.2f} / {g['p90_err_pct'][c]:.1f}" for c in feats)
            dp = g["fixed_feature_change"]["dpkts"]["mean_change"]
            lines.append(f"{proto.upper() if action == 'noise floor' else ''} & {nm} & {g['n']} & {cells} & {dp:+.1f} \\\\")
            fact(f"TESTBED {proto} {action:11s} n={g['n']:3d} " + " ".join(f"{c}:{g['median_err_pct'][c]:.2f}/{g['p90_err_pct'][c]:.1f}" for c in feats) + f"  dpkts {dp:+.2f}")
        if proto == "udp":
            lines.append("\\midrule")
    (out / "tables" / "testbed.tex").write_text(
        "\\begin{tabular}{@{}llr@{\\hspace{5pt}}cccccccc@{\\hspace{5pt}}r@{}}\n\\toprule\n"
        " & Action & $n$ & \\texttt{dur} & \\texttt{spkts} & \\texttt{sbytes} & \\texttt{smean} & \\texttt{rate} & \\texttt{sload} & \\texttt{dload} & \\texttt{sinpkt} & $\\Delta$\\texttt{dpkts} \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    lines = []
    for pat, pn in (("udp_oneway", "UDP one-way"), ("udp_reqresp", "UDP req.--resp."), ("tcp_upload", "TCP upload"), ("tcp_reqresp", "TCP req.--resp.")):
        for action, nm in (("delay", "delay"), ("padding", "padding"), ("packets", "extra packets"), ("all", "all three")):
            g = tb["groups"][f"{pat}|{action}"]
            cells = " & ".join(f"{g['median_err_pct'][c]:.2f} / {g['p90_err_pct'][c]:.1f}" for c in feats)
            lines.append(f"{pn if action == 'delay' else ''} & {nm} & {g['n']} & {cells} & {g['fixed_feature_change']['dpkts']['mean_change']:+.1f} \\\\")
        if pat != "tcp_reqresp":
            lines.append("\\midrule")
    (out / "tables" / "testbed_patterns.tex").write_text(
        "\\begin{tabular}{@{}llr@{\\hspace{5pt}}cccccccc@{\\hspace{5pt}}r@{}}\n\\toprule\n"
        "Pattern & Action & $n$ & \\texttt{dur} & \\texttt{spkts} & \\texttt{sbytes} & \\texttt{smean} & \\texttt{rate} & \\texttt{sload} & \\texttt{dload} & \\texttt{sinpkt} & $\\Delta$\\texttt{dpkts} \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    # features the map holds fixed: measured change between base flow and modified flow (the map predicts none)
    held = ["dpkts", "dbytes", "dmean", "dinpkt", "sjit", "djit"]
    lines = []
    for pat, pn in (("udp_oneway", "UDP one-way"), ("udp_reqresp", "UDP req.--resp."), ("tcp_upload", "TCP upload"), ("tcp_reqresp", "TCP req.--resp.")):
        for action, nm in (("noise floor", "none (repeat)"), ("delay", "delay"), ("padding", "padding"), ("packets", "extra packets"), ("all", "all three")):
            g = tb["groups"][f"{pat}|{action}"]["held_fixed_change_pct"]
            cells = " & ".join(f"{g[c]['median']:.1f} / {g[c]['p90']:.0f}" for c in held)
            lines.append(f"{pn if action == 'noise floor' else ''} & {nm} & {cells} \\\\")
            fact(f"HELD {pat:12s} {action:11s} " + " ".join(f"{c}:{g[c]['median']:.1f}/{g[c]['p90']:.0f}" for c in held))
        if pat != "tcp_reqresp":
            lines.append("\\midrule")
    (out / "tables" / "testbed_fixed.tex").write_text(
        "\\begin{tabular}{@{}llcccccc@{}}\n\\toprule\n"
        "Pattern & Action & \\texttt{dpkts} & \\texttt{dbytes} & \\texttt{dmean} & \\texttt{dinpkt} & \\texttt{sjit} & \\texttt{djit} \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    for proto in ("udp", "tcp"):
        for action in ("noise floor", "delay", "padding", "packets", "all"):
            g = tb["groups"][f"{proto}|{action}"]["held_fixed_change_pct"]
            fact(f"HELD {proto} {action:11s} " + " ".join(f"{c}:{g[c]['median']:.1f}/{g[c]['p90']:.0f}" for c in held))
    fact("TESTBED meta", tb["meta"], "flows", tb["n_flows"], "impl", tb["implementation"])

    # ------------------------------------------------------------------ simple baselines and attackers beyond the three actions
    # results/review/summary.json           paired differences Action-AT minus baseline (review_summary.py)
    # results/review/extended_summary.json  mean and std over seeds under the extended attackers (review_aggregate.py)
    rv = Path(a.results) / "review"
    if (rv / "summary.json").exists():
        summ = json.loads((rv / "summary.json").read_text())
        lines = []
        for feat, label in (("full", "All"), ("nottl", "No TTL")):
            for b in BUDGETS:
                rows = [("immut-mlp", "Feature removal"), (f"rand:{b}", "Random actions")]
                if b == "large":
                    rows += [("corner:large", "Corner actions"), ("strict-mlp", "All sender features removed")]
                for key, nm in rows:
                    r = summ[feat][f"test/{b}/{key}"]
                    dc, dr = (r["clean"], *r["clean_ci"]), (r["robust"], *r["robust_ci"])
                    a_dom = (dc[1] > 0 and dr[1] > -delta) or (dr[1] > 0 and dc[1] > -delta)
                    b_dom = (dc[2] < 0 and dr[2] < delta) or (dr[2] < 0 and dc[2] < delta)
                    verdict = "Action-AT better" if a_dom and not b_dom else ("baseline better" if b_dom and not a_dom else "inconclusive")
                    lines.append(f"{label} & {b} & {nm} & {dc[0]:+.1f} [{dc[1]:+.1f}, {dc[2]:+.1f}] & {dr[0]:+.1f} [{dr[1]:+.1f}, {dr[2]:+.1f}] & {verdict} \\\\")
                    fact(f"SIMPLE {feat:5s} {b:6s} act vs {key:13s} clean {dc[0]:+.2f} [{dc[1]:+.2f},{dc[2]:+.2f}]  robust {dr[0]:+.2f} [{dr[1]:+.2f},{dr[2]:+.2f}]  {verdict}")
            if feat == "full":
                lines.append("\\midrule")
        (out / "tables" / "baselines.tex").write_text(
            "\\begin{tabular}{@{}lllccl@{}}\n\\toprule\nFeatures & Budget & Baseline & $\\Delta$ clean TPR & $\\Delta$ robust TPR & Outcome \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
        ext = json.loads((rv / "extended_summary.json").read_text())
        names = [("act:large", "\\textbf{Action-AT, large}"), ("fscon:large", "Constrained FS-AT, $\\epsilon_L$"), ("pgd:large", "PGD-AT, $\\epsilon_L$"),
                 ("pgd:small", "PGD-AT, $\\epsilon_S$"), ("clean", "MLP, clean"), ("immut-mlp", "Feature removal"), ("rand:large", "Random actions, large")]
        cols = ["clean", "V0_original", "V1", "V2", "V3", "V4", "ttl_only"]
        lines = []
        for feat, label in (("full", "All"), ("nottl", "No TTL")):
            for key, nm in names:
                e = ext[feat][key]
                cells = " & ".join(f"{e[c][0]:.1f}\\,{{\\scriptsize$\\pm${e[c][1]:.1f}}}" if c in e else "--" for c in cols)
                lines.append(f"{label} & {nm} & {cells} \\\\")
                fact(f"EXT {feat:5s} {key:12s} " + " ".join(f"{c}:{e[c][0]:.1f}±{e[c][1]:.1f}" for c in cols if c in e))
            if feat == "full":
                lines.append("\\midrule")
        (out / "tables" / "extended.tex").write_text(
            "\\begin{tabular}{@{}llccccccc@{}}\n\\toprule\n"
            "Features & Detector & Clean & Three actions & E1 & E2 & E3 & E4 & TTL only \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    print("assets written to", out)


if __name__ == "__main__":
    main()
