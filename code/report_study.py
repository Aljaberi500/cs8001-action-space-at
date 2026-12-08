"""Tables, figures and LaTeX macros for the report.

Reads results/study/{full,nottl}/ (study.py, transfer.py, strength.py,
budget_curve.py) and writes report/generated/*.
"""
import json

import matplotlib
import numpy as np

matplotlib.use("pdf")
import matplotlib.pyplot as plt

from analyze import BUDGETS, DELTA, ST, all_metrics, comparisons, holm, paired, summary, verdict
from common import ROOT, load_split

G = ROOT / "report" / "generated"
G.mkdir(parents=True, exist_ok=True)
FEATS = {"full": "all features", "nottl": "TTL-free"}
mac = []


def nc(name, val):
    """Queue a LaTeX macro for numbers.tex."""
    mac.append(rf"\newcommand{{\{name}}}{{{val}}}")


def label(m):
    """Display name of a method."""
    if m == "clean":
        return "Neural Network (MLP)"
    if m == "rf":
        return r"Random Forest$^\dagger$"
    k, *rest = m.split(":")
    B = rest[0] if rest else ""
    eps = {"small": r"\epsilon_S", "medium": r"\epsilon_M", "large": r"\epsilon_L"}.get(B, "")
    if k == "pgd":
        return rf"Free-edit (PGD-AT), ${eps}$"
    if k == "pgdq":
        return rf"Free-edit (PGD-AT), ${eps}/4$"
    if k == "fscon":
        return rf"Limited-edit (FS-AT), ${eps}$"
    if k == "act":
        return rf"\textbf{{Action-AT, {B}}}"
    if k == "actsub":
        names = {"t": "delay", "b": "padding", "k": "packets"}
        return "Action-AT, " + " + ".join(names[c] for c in rest[1]) + " only"
    if k == "actmix":
        return "Action-AT, 50\\% mixture"
    return m


ms = lambda t: f"{t[0]:.1f}\\,$\\pm$\\,{t[1]:.1f}"
fmt_ci = lambda x: f"{x['mean']:+.1f} [{x['ci95'][0]:+.1f}, {x['ci95'][1]:+.1f}]"
VERD = {"A dominates": "Action-AT dominates", "B dominates": "baseline dominates", "equivalent": "equivalent",
        "inconclusive": "inconclusive", "trade-off": "trade-off"}
SHORT = {"A dominates": "A", "B dominates": "B", "equivalent": "E", "inconclusive": "--", "trade-off": "T"}

results = {}
for feat in FEATS:
    if not (ST / feat / "info.json").exists():
        continue
    M, info, runs = all_metrics(feat)
    results[feat] = (M, info, runs)
    # compact per-seed metrics (every threshold view) so the tables can be checked without the per-flow arrays
    (ST / feat / "metrics.json").write_text(json.dumps({m: {str(sd): v for sd, v in seeds.items()} for m, seeds in M.items()}))

# ---------------------------------------------------------------- main tables
for feat, (M, info, runs) in results.items():
    S = summary(M)
    order = ["rf", "clean"] + [f"{k}:{B}" for B in BUDGETS for k in ("pgd", "pgdq", "fscon", "act")]
    rows = []
    for m in order:
        if m not in S:
            continue
        s = S[m]
        rob = [ms(s[b]) for b in BUDGETS]
        rows.append(" & ".join([label(m), ms(s["clean"]), *rob, ms(s["large_novel"]), f"{s['auroc'][0]:.1f}", str(s["n"])]) + r" \\")
        if m in ("clean", "pgdq:small", "act:small", "act:medium"):
            rows.append(r"\midrule")
    (G / f"table_main_{feat}.tex").write_text(r"""\begin{tabular}{@{}lccccccc@{}}
\toprule
 & Clean & \multicolumn{3}{c}{Robust TPR, action-space attack} & Robust (large) & & \\
\cmidrule(lr){3-5}
Detector (trained at) & TPR & small & medium & large & novel flows & AUROC & $n$ \\
\midrule
""" + "\n".join(rows).replace("\\midrule\n\\midrule", "\\midrule") + r"""
\bottomrule
\end{tabular}""")
    P = "F" if feat == "full" else "N"
    for m in order:
        if m in S:
            key = m.replace(":", "").replace("small", "S").replace("medium", "M").replace("large", "L")
            key = "".join(ch for ch in key if ch.isalpha())
            for k2, nm in [("clean", "Tpr"), ("small", "S"), ("medium", "M"), ("large", "L"), ("large_novel", "LNov"),
                           ("fsu", "FsU"), ("fsc", "FsC")]:
                if k2 in S[m]:
                    nc(f"{P}{key}{nm}", f"{S[m][k2][0]:.1f}")
                    nc(f"{P}{key}{nm}Sd", f"{S[m][k2][1]:.1f}")
    nc(f"{P}Nseeds", str(max(S[m]["n"] for m in S)))
    nc(f"{P}EpsS", f"{info['eps_by_budget']['small']:.2f}")
    nc(f"{P}EpsM", f"{info['eps_by_budget']['medium']:.2f}")
    nc(f"{P}EpsL", f"{info['eps_by_budget']['large']:.2f}")

# ---------------------------------------------------------------- decision tests (matched budgets)
primary_p, primary_keys = [], []
dec_rows = []
for feat, (M, info, runs) in results.items():
    rows_by_delta = {d: comparisons(M, "test", d) for d in (0.5, DELTA, 2.0)}
    for i, r in enumerate(rows_by_delta[DELTA]):
        if not r["matched"]:
            continue
        v = [rows_by_delta[d][i]["verdict"] for d in (0.5, DELTA, 2.0)]
        dec_rows.append((feat, r, v))
        if r["baseline"].startswith("fscon"):
            for ax in ("clean", "robust"):
                x = r[ax]
                primary_p.append(min(1.0, 2 * min(x["p_better"], x["p_worse"])))
                primary_keys.append((feat, r["train_budget"], ax))
for d, nm in ((0.5, "Half"), (DELTA, "One"), (2.0, "Two")):
    vs = [r["verdict"] for feat, (M, info, runs) in results.items() for r in comparisons(M, "test", d) if r["matched"]]
    for v, vn in (("A dominates", "Dom"), ("equivalent", "Eq"), ("inconclusive", "Inc"), ("B dominates", "Win"), ("trade-off", "Trade")):
        nc(f"Delta{nm}{vn}", str(sum(x == v for x in vs)))
adj = holm(primary_p) if primary_p else []
adj_map = dict(zip(primary_keys, adj))
for (feat, B, ax), pv in adj_map.items():
    nc(f"{'F' if feat == 'full' else 'N'}Holm{B[0].upper()}{'C' if ax == 'clean' else 'R'}", f"{pv:.3f}")
for (feat, B, ax), pv in zip(primary_keys, primary_p):
    nc(f"{'F' if feat == 'full' else 'N'}Raw{B[0].upper()}{'C' if ax == 'clean' else 'R'}", f"{pv:.3f}")
print("primary family (raw, holm):", [(k, round(a, 4), round(b, 3)) for k, a, b in zip(primary_keys, primary_p, adj)])
# family-wise version of the primary comparison (Action-AT vs FS-AT, matched budgets):
# superiority needs Holm-adjusted (two-sided) p < .05; non-inferiority needs the one-sided
# Bonferroni-adjusted lower bound (12 tests) above -delta.
from scipy import stats as _st
fw_rows = []
for feat, (M, info, runs) in results.items():
    P = "F" if feat == "full" else "N"
    for B in BUDGETS:
        cells, sup, ninf = [], {}, {}
        for ax, key in (("clean", "clean"), ("robust", B)):
            seeds = sorted(set(M[f"act:{B}"]) & set(M[f"fscon:{B}"]))
            d = np.array([M[f"act:{B}"][s_]["test"][key] - M[f"fscon:{B}"][s_]["test"][key] for s_ in seeds])
            se = d.std(ddof=1) / np.sqrt(len(d))
            lo = d.mean() - _st.t.ppf(1 - 0.05 / len(primary_keys), len(d) - 1) * se
            hp = adj_map[(feat, B, ax)]
            sup[ax] = hp < 0.05 and d.mean() > 0
            ninf[ax] = lo > -DELTA
            cells += [f"{d.mean():+.2f}", f"{hp:.3f}", f"{lo:+.2f}"]
            nc(f"{P}Fw{B[0].upper()}{'C' if ax == 'clean' else 'R'}Lo", f"{lo:+.1f}")
        if (sup["clean"] and ninf["robust"]) or (sup["robust"] and ninf["clean"]):
            fv = "Action-AT dominates"
        elif ninf["clean"] and ninf["robust"]:
            fv = "non-inferior on both axes"
        else:
            fv = "inconclusive"
        nc(f"{P}Fw{B[0].upper()}V", fv)
        fw_rows.append(" & ".join([FEATS[feat], B] + cells + [fv]) + r" \\")
(G / "table_familywise.tex").write_text(r"""\begin{tabular}{@{}llccccccl@{}}
\toprule
 & & \multicolumn{3}{c}{Clean TPR} & \multicolumn{3}{c}{Robust TPR (matched budget)} & \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Features & Budget & $\Delta$ & Holm $p$ & Lower bound & $\Delta$ & Holm $p$ & Lower bound & Family-wise verdict \\
\midrule
""" + "\n".join(fw_rows) + r"""
\bottomrule
\end{tabular}""")

lines = []
for feat, r, v in dec_rows:
    hp = ""
    if r["baseline"].startswith("fscon"):
        hp = f"{adj_map[(feat, r['train_budget'], 'clean')]:.3f} / {adj_map[(feat, r['train_budget'], 'robust')]:.3f}"
    lines.append(" & ".join([FEATS[feat], r["train_budget"], label(r["baseline"]).replace(r"\textbf", ""), fmt_ci(r["clean"]),
                             fmt_ci(r["robust"]), VERD[v[1]], "/".join(SHORT[x] for x in v), hp]) + r" \\")
(G / "table_decisions.tex").write_text(r"""\begin{tabular}{@{}lllccll c@{}}
\toprule
Features & Budget & Baseline & $\Delta$ clean TPR & $\Delta$ robust TPR & Verdict ($\delta{=}1$) & $\delta{=}0.5/1/2$ & Holm $p$ (clean/robust) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}""")
summ_verdicts = {}
for feat, r, v in dec_rows:
    summ_verdicts.setdefault(feat, []).append((r["train_budget"], r["baseline"], v[1]))
(G / "verdicts.json").write_text(json.dumps({k: v for k, v in summ_verdicts.items()}, indent=1))

# ---------------------------------------------------------------- operating-point and threshold views
for feat, (M, info, runs) in results.items():
    rows = []
    for view, name in [("test_fpr0.1", "test, 0.1\\% FPR"), ("test", "test, 1\\% FPR"), ("test_fpr5", "test, 5\\% FPR"),
                       ("val", "validation, 1\\%"), ("dep", "held-out half, 1\\%")]:
        S = summary(M, view)
        for m in ["clean", "pgd:large", "fscon:large", "act:large"]:
            if m not in S:
                continue
            rows.append(" & ".join([name, label(m), ms(S[m]["fpr"]), ms(S[m]["clean"]), ms(S[m]["large"])]) + r" \\")
        for B in ["large"]:
            c, r = paired(M, f"act:{B}", f"fscon:{B}", "clean", view), paired(M, f"act:{B}", f"fscon:{B}", B, view)
            if c and r:
                rows.append(" & ".join(["", r"\emph{Action-AT $-$ FS-AT}", "", fmt_ci(c), fmt_ci(r)]) + r" \\")
        rows.append(r"\midrule")
    (G / f"table_views_{feat}.tex").write_text(r"""\begin{tabular}{@{}llccc@{}}
\toprule
Threshold (FPR target) & Detector & Measured FPR & Clean TPR & Robust TPR (large) \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}""")

# ---------------------------------------------------------------- ablations
if "full" in results:
    M = results["full"][0]
    S = summary(M)
    order = ["act:large"] + [m for m in sorted(S) if m.startswith("actsub")] + (["actmix:large"] if "actmix:large" in S else [])
    rows = []
    for m in order:
        s = S[m]
        line = [label(m), ms(s["clean"]), *[ms(s[b]) for b in BUDGETS]]
        if m != "act:large":
            c, r = paired(M, m, "act:large", "clean"), paired(M, m, "act:large", "large")
            line += [fmt_ci(c) if c else "", fmt_ci(r) if r else ""]
        else:
            line += ["--", "--"]
        rows.append(" & ".join(line) + r" \\")
        tag = {"act:large": "Full", "actmix:large": "Mix"}.get(m) or m.split(":")[2].upper()
        nc(f"Abl{tag}Tpr", f"{s['clean'][0]:.1f}")
        nc(f"Abl{tag}L", f"{s['large'][0]:.1f}")
        nc(f"Abl{tag}M", f"{s['medium'][0]:.1f}")
    (G / "table_ablation.tex").write_text(r"""\begin{tabular}{@{}lcccccc@{}}
\toprule
 & Clean & \multicolumn{3}{c}{Robust TPR} & \multicolumn{2}{c}{Difference to full Action-AT, large} \\
\cmidrule(lr){3-5}\cmidrule(l){6-7}
Variant (trained at large) & TPR & small & medium & large & $\Delta$ clean & $\Delta$ robust (large) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# ---------------------------------------------------------------- robustness of the decisions
BASES = ["fscon", "pgd", "pgdq", "clean"]
BL = {"S": "small", "M": "medium", "L": "large"}
BNAME = {"fscon": "Fscon", "pgd": "Pgd", "pgdq": "Pgdq", "clean": "Clean", "rf": "Rf"}
VIEWS = [("test", "", ""), ("dep", "", "Dep"), ("val", "", "Val"), ("test_fpr0.1", "", "Lo"), ("test_fpr5", "", "Hi"),
         ("test", "_novel", "Nov")]


def decide(M, a, b, E, view="test", suffix="", delta=None):
    """Compare a with b on clean and attacked TPR and apply the decision rule."""
    c, r = paired(M, a, b, "clean" + suffix, view), paired(M, a, b, E + suffix, view)
    return c, r, verdict(c, r, delta)


all_verdicts = []          # every verdict computed for the report, to count trade-offs and baseline wins
grid_rows = []
for feat, (M, info, runs) in results.items():
    P = "F" if feat == "full" else "N"
    for B in BUDGETS:
        A = f"act:{B}"
        for base in BASES:
            b = base if base == "clean" else f"{base}:{B}"
            cells = []
            for view, suf, tag in VIEWS:
                c, r, v = decide(M, A, b, B, view, suf)
                all_verdicts.append((feat, B, b, tag or "Test", v))
                cells.append(SHORT[v])
                key = f"{P}{tag}Vs{BNAME[base]}{B[0].upper()}"
                nc(key + "C", f"${c['mean']:+.1f}$ [{c['ci95'][0]:+.1f}, {c['ci95'][1]:+.1f}]".replace("[", "$[").replace("]", "]$"))
                nc(key + "R", f"${r['mean']:+.1f}$ [{r['ci95'][0]:+.1f}, {r['ci95'][1]:+.1f}]".replace("[", "$[").replace("]", "]$"))
                nc(key + "V", VERD[v])
            tv = [SHORT[decide(M, A, b, B, "test", "", d)[2]] for d in (0.5, DELTA, 2.0)]
            grid_rows.append(" & ".join([FEATS[feat], B, label(b).replace(r"\textbf", ""), "/".join(tv)] + cells[1:]) + r" \\")
        grid_rows.append(r"\midrule")
(G / "table_verdict_grid.tex").write_text(r"""\begin{tabular}{@{}lllcccccc@{}}
\toprule
 & & & Test thr.\ & Held-out & Validation & Test thr. & Test thr. & Novel \\
Features & Budget & Baseline & $\delta{=}0.5/1/2$ & half & thr. & 0.1\% FPR & 5\% FPR & flows \\
\midrule
""" + "\n".join(grid_rows[:-1]) + r"""
\bottomrule
\end{tabular}""")

# every trained baseline (all three training budgets of each family, clean MLP, random forest)
allb_rows = []
for feat, (M, info, runs) in results.items():
    P = "F" if feat == "full" else "N"
    tot = {}
    for B in BUDGETS:
        A = f"act:{B}"
        bases = ["rf", "clean"] + [f"{k}:{T}" for k in ("pgd", "pgdq", "fscon") for T in BUDGETS]
        cnt, other = {}, []
        for b in bases:
            c, r, v = decide(M, A, b, B)
            all_verdicts.append((feat, B, b, "All", v))
            cnt[v] = cnt.get(v, 0) + 1
            tot[v] = tot.get(v, 0) + 1
            if v != "A dominates":
                other.append(f"{label(b).replace(chr(92) + 'textbf', '')}: {SHORT[v]}, "
                             f"$\\Delta$clean ${c['mean']:+.1f}$ $[{c['ci95'][0]:+.1f}, {c['ci95'][1]:+.1f}]$")
        allb_rows.append(" & ".join([FEATS[feat], B, str(len(bases)), str(cnt.get("A dominates", 0)),
                                     str(cnt.get("equivalent", 0)), str(cnt.get("inconclusive", 0)),
                                     str(cnt.get("B dominates", 0) + cnt.get("trade-off", 0)),
                                     "; ".join(other) if other else "--"]) + r" \\")
    nc(f"{P}AllDom", str(tot.get("A dominates", 0)))
    nc(f"{P}AllN", str(sum(tot.values())))
(G / "table_allbase.tex").write_text(r"""\begin{tabular}{@{}llccccc p{6.2cm}@{}}
\toprule
Features & Budget & Baselines & A dom. & Equiv. & Incon. & B dom. & Not dominated by Action-AT \\
\midrule
""" + "\n".join(allb_rows) + r"""
\bottomrule
\end{tabular}""")
n_bdom = sum(v in ("B dominates", "trade-off") for *_, v in all_verdicts)
for tag in ("Test", "All", "Dep", "Val", "Lo", "Hi", "Nov"):
    vs = [v for f, B, b, t, v in all_verdicts if t == tag]
    nc(f"Wins{tag}", str(sum(v == "B dominates" for v in vs)))
    nc(f"Trade{tag}", str(sum(v == "trade-off" for v in vs)))
    nc(f"Dom{tag}", str(sum(v == "A dominates" for v in vs)))
    nc(f"Tot{tag}", str(len(vs)))
    print(tag, {k: sum(v == k for v in vs) for k in set(vs)})
nc("NumBaselineWins", str(n_bdom))
nc("NumVerdicts", str(len(all_verdicts)))
for feat in results:
    P = "F" if feat == "full" else "N"
    mt = [v for f, B, b, tag, v in all_verdicts if f == feat and tag == "Test"]
    nc(f"{P}MatchedDom", str(sum(v == "A dominates" for v in mt)))
    nc(f"{P}MatchedN", str(len(mt)))
print("verdicts:", len(all_verdicts), "baseline wins or trade-offs:", n_bdom)

# feature-space vs realizable evaluation of the same detectors
fs_rows = []
fpr_range = {}
for feat, (M, info, runs) in results.items():
    S = summary(M)
    P = "F" if feat == "full" else "N"
    for m in ["clean", "pgd:large", "pgdq:large", "fscon:large", "act:large"]:
        s = S[m]
        fs_rows.append(" & ".join([FEATS[feat], label(m).replace(r"\textbf", ""), ms(s["large"]), ms(s["fsu"]), f"{s['fsu_viol'][0]:.0f}",
                                   ms(s["fsc"]), f"{s['fsc_viol'][0]:.0f}"]) + r" \\")
        key = m.replace(":", "").replace("large", "L")
        key = "".join(ch for ch in key if ch.isalpha())
        nc(f"{P}{key}FsUViol", f"{s['fsu_viol'][0]:.0f}")
        nc(f"{P}{key}FsCViol", f"{s['fsc_viol'][0]:.1f}")
        nc(f"{P}{key}GridOnly", f"{s['large_gridonly'][0]:.2f}")
    fs_rows.append(r"\midrule")
    Sv = summary(M, "val")
    fprs = [Sv[m]["fpr"][0] for m in Sv]
    nc(f"{P}ValFprLo", f"{min(fprs):.1f}")
    nc(f"{P}ValFprHi", f"{max(fprs):.1f}")
    Sd = summary(M, "dep")
    fprs = [Sd[m]["fpr"][0] for m in Sd]
    nc(f"{P}DepFprLo", f"{min(fprs):.2f}")
    nc(f"{P}DepFprHi", f"{max(fprs):.2f}")
    fpr_range.setdefault("Val", []).extend(Sv[m]["fpr"][0] for m in Sv)
    fpr_range.setdefault("Dep", []).extend(Sd[m]["fpr"][0] for m in Sd)
    go = [S[m]["large_gridonly"][0] for m in S if "large_gridonly" in S[m]]
    nc(f"{P}GridOnlyMax", f"{max(go):.2f}")
nc("ValFprMin", f"{min(fpr_range['Val']):.1f}")
nc("ValFprMax", f"{max(fpr_range['Val']):.1f}")
nc("DepFprMin", f"{min(fpr_range['Dep']):.2f}")
nc("DepFprMax", f"{max(fpr_range['Dep']):.2f}")
(G / "table_fs.tex").write_text(r"""\begin{tabular}{@{}llccccc@{}}
\toprule
 & & Realizable & \multicolumn{2}{c}{Unconstrained FS-PGD, $\epsilon_M$} & \multicolumn{2}{c}{Constrained FS-PGD, $\epsilon_M$} \\
\cmidrule(lr){4-5}\cmidrule(l){6-7}
Features & Detector (trained at large) & robust TPR & robust TPR & \% inconsistent & robust TPR & \% inconsistent \\
\midrule
""" + "\n".join(fs_rows[:-1]) + r"""
\bottomrule
\end{tabular}""")

# data facts used in the text
for feat, (M, info, runs) in results.items():
    P = "F" if feat == "full" else "N"
    cm = np.load(ST / feat / "common.npz")
    att = cm["y_test"] == 1
    nc(f"{P}NovelAtt", f"{int(cm['novel'][att].sum()):,}")
    nc(f"{P}OverlapAtt", f"{int((~cm['novel'][att]).sum()):,}")
    nc(f"{P}NumRuns", str(sum(len(v) for v in M.values())))
    for k, nm in [("train_rows_dedup", "TrainRows"), ("fit_rows", "FitRows"), ("val_rows", "ValRows"), ("test_rows", "TestRows")]:
        nc(f"{P}{nm}", f"{info[k]:,}")

# ---------------------------------------------------------------- attack strength (strong + union)
rows, union_gap, strong_drop = [], [], []
for feat in results:
    st = ST / feat / "strength.json"
    tr = ST / feat / "transfer.json"
    S = summary(results[feat][0])
    stj = json.loads(st.read_text())["results"] if st.exists() else {}
    trj = json.loads(tr.read_text())["union"] if tr.exists() else {}
    for m in ["clean", "pgdq:large", "pgd:large", "fscon:large", "act:large"]:
        if m not in S:
            continue
        a = f"{S[m]['large'][0]:.1f}"
        u = f"{trj[m][0]:.1f}" if m in trj else "--"
        s1 = f"{stj[m]['standard']:.1f} $\\to$ {stj[m]['strong']:.1f}" if m in stj else "--"
        dmax = f"{stj[m]['max_drop']:.2f}" if m in stj else "--"
        rows.append(" & ".join([FEATS[feat], label(m), a, u, s1, dmax]) + r" \\")
        P = "F" if feat == "full" else "N"
        key = "".join(ch for ch in m.replace("large", "L") if ch.isalpha())
        if m in trj:
            union_gap.append(S[m]["large"][0] - trj[m][0])
        if m in stj:
            nc(f"{P}{key}StStd", f"{stj[m]['standard']:.1f}")
            nc(f"{P}{key}StStrong", f"{stj[m]['strong']:.1f}")
            strong_drop.append(stj[m]["max_drop"])
if union_gap:
    nc("UnionGapMax", f"{max(union_gap):.2f}")
if strong_drop:
    nc("StrongDropMax", f"{max(strong_drop):.2f}")
(G / "table_strength.tex").write_text(r"""\begin{tabular}{@{}llcccc@{}}
\toprule
Features & Detector & Standard & Union & Standard $\to$ strong (subset) & Max.\ drop \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# ---------------------------------------------------------------- per-category robustness (full features, seed-averaged)
if "full" in results:
    M, info, runs = results["full"]
    te = load_split("test")
    cats = te.attack_cat.values[te.label.values == 1]
    order = ["clean", "pgd:large", "fscon:large", "act:large", "rf"]
    ucats = sorted(set(cats))
    y = np.load(ST / "full" / "common.npz")["y_test"]
    table = {}
    for m in order:
        if m not in runs:
            continue
        acc = {c: [] for c in ucats}
        for s, run in runs[m].items():
            tau = float(np.quantile(run["test"][y == 0], 0.99))
            worst = run["grid_large"] if "pgd_large" not in run else np.minimum(run["grid_large"], run["pgd_large"])
            clean = run["test"][y == 1] >= tau
            det = worst >= tau
            for c in ucats:
                k = cats == c
                acc[c].append((100 * clean[k].mean(), 100 * det[k].mean()))
        table[m] = {c: np.mean(v, 0) for c, v in acc.items()}
    counts = {c: int((cats == c).sum()) for c in ucats}
    head = " & ".join(["Category", "$n$"] + [label(m).replace(r"\textbf", "") for m in order if m in table])
    rows = []
    for c in ucats:
        rows.append(" & ".join([c, f"{counts[c]:,}"] + [f"{table[m][c][0]:.0f} $\\to$ {table[m][c][1]:.0f}" for m in order if m in table]) + r" \\")
    (G / "table_categories.tex").write_text(r"""\begin{tabular}{@{}lr""" + "c" * len(table) + r"""@{}}
\toprule
""" + head + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# ---------------------------------------------------------------- figures: Pareto at matched budgets
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "font.family": "serif",
                     "mathtext.fontset": "dejavuserif"})
style = {"pgd": ("s", "#2171b5", r"Free-edit (PGD-AT), $\epsilon_B$"), "pgdq": ("s", "#9ecae1", r"Free-edit (PGD-AT), $\epsilon_B/4$"),
         "fscon": ("^", "#6a51a3", r"Limited-edit (FS-AT), $\epsilon_B$"), "act": ("*", "#d94801", "Action-AT at budget B (ours)")}
feats = list(results)
fig, axes = plt.subplots(len(feats), 3, figsize=(6.75, 2.0 * len(feats)), squeeze=False)
for i, feat in enumerate(feats):
    S = summary(results[feat][0])
    for j, B in enumerate(BUDGETS):
        ax = axes[i][j]
        xs, ys = [], []
        for k, (mk, col, lab) in style.items():
            m = f"{k}:{B}"
            if m not in S:
                continue
            x, y_ = S[m]["clean"], S[m][B]
            ax.errorbar(x[0], y_[0], xerr=x[1], yerr=y_[1], fmt=mk, color=col, ms=7 if mk == "*" else 4,
                        elinewidth=0.6, capsize=1.2, label=lab)
            xs += [x[0] - x[1], x[0] + x[1]]
            ys += [y_[0] - y_[1], y_[0] + y_[1]]
        if xs:
            ax.set_xlim(np.floor(min(xs)) - 0.5, np.ceil(max(xs)) + 0.5)
            ax.set_ylim(np.floor(min(ys)) - 0.5, np.ceil(max(ys)) + 0.5)
        ax.set_title(f"{FEATS[feat]}, {B} budget")
        ax.grid(lw=0.3, alpha=0.5)
        if i == len(feats) - 1:
            ax.set_xlabel("clean TPR @ 1% FPR (%)")
        if j == 0:
            ax.set_ylabel("robust TPR (%)")
h, l = axes[0][0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(G / "pareto_matched.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(ST / "pareto_matched_preview.png", dpi=200, bbox_inches="tight")

# ---------------------------------------------------------------- figure: robust TPR across operating points
FPRS = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]
roc_m = {"clean": ("#7f7f7f", "Neural Network (MLP)"), "pgd:small": ("#08306b", r"Free-edit (PGD-AT), $\epsilon_S$"), "pgd:large": ("#2171b5", r"Free-edit (PGD-AT), $\epsilon_L$"),
         "pgdq:large": ("#9ecae1", r"Free-edit (PGD-AT), $\epsilon_L/4$"), "fscon:large": ("#6a51a3", r"Limited-edit (FS-AT), $\epsilon_L$"),
         "act:large": ("#d94801", "Action-AT, large (ours)")}
fig, axes = plt.subplots(1, len(feats), figsize=(6.75, 2.3), squeeze=False)
roc_out = {}
for ax, feat in zip(axes[0], feats):
    M, info, runs = results[feat]
    y = np.load(ST / feat / "common.npz")["y_test"]
    P = "F" if feat == "full" else "N"
    for m, (col, lab) in roc_m.items():
        cur = []
        for s_, run in runs[m].items():
            ben, att = run["test"][y == 0], y == 1
            worst = np.minimum(run["grid_large"], run["pgd_large"])
            cur.append([100 * float((worst >= np.quantile(ben, 1 - f / 100)).mean()) for f in FPRS])
        mu = np.mean(cur, 0)
        roc_out.setdefault(feat, {})[m] = mu.tolist()
        key = "".join(ch for ch in m.replace("large", "L").replace("small", "S") if ch.isalpha())
        for f, nm in [(0.1, "Lo"), (0.5, "Half"), (1, "One"), (5, "Hi")]:
            nc(f"{P}{key}Roc{nm}", f"{mu[FPRS.index(f)]:.1f}")
        ax.plot(FPRS, mu, marker="o", ms=2.5, lw=1, color=col, label=lab)
    ax.set_xscale("log")
    ax.set_xticks(FPRS)
    ax.set_xticklabels([f"{f:g}" for f in FPRS])
    ax.axvline(1, color="k", lw=0.5, ls=":")
    ax.set_xlabel("false-positive rate (%)")
    ax.set_title(FEATS[feat] + ", large budget")
    ax.grid(lw=0.3, alpha=0.5)
axes[0][0].set_ylabel("robust TPR (%)")
h, l = axes[0][0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(G / "operating_points.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(ST / "operating_points_preview.png", dpi=200, bbox_inches="tight")
(ST / "operating_points.json").write_text(json.dumps({"fpr_percent": FPRS, "robust_tpr_large": roc_out}, indent=1))

# ---------------------------------------------------------------- figure: success vs budget
curves = {f: json.loads((ST / f / "budget_curve.json").read_text()) for f in feats if (ST / f / "budget_curve.json").exists()}
if curves:
    fig, axes = plt.subplots(1, len(curves), figsize=(6.75, 2.1), squeeze=False)
    cols = {"clean": "#7f7f7f", "pgdq:large": "#9ecae1", "pgd:large": "#2171b5", "fscon:large": "#6a51a3", "act:large": "#d94801"}
    labs = {"clean": "Neural Network (MLP)", "pgdq:large": r"Free-edit (PGD-AT), $\epsilon_L/4$", "pgd:large": r"Free-edit (PGD-AT), $\epsilon_L$",
            "fscon:large": r"Limited-edit (FS-AT), $\epsilon_L$",
            "act:large": "Action-AT, large (ours)"}
    for ax, (feat, C) in zip(axes[0], curves.items()):
        xs = [0] + C["scales"]
        P = "F" if feat == "full" else "N"
        for m, c in C["curves"].items():
            key = "".join(ch for ch in m.replace("large", "L") if ch.isalpha())
            for sc, nm in [(2.0, "Two"), (0.5, "Half"), (0.025, "Tiny")]:
                nc(f"{P}{key}Bc{nm}", f"{c['mean'][1 + C['scales'].index(sc)]:.1f}")
        for m, c in C["curves"].items():
            mu, sd = np.array(c["mean"]), np.array(c["std"])
            ax.plot(range(len(xs)), mu, marker="o", ms=2.5, lw=1, color=cols[m], label=labs[m])
            ax.fill_between(range(len(xs)), mu - sd, mu + sd, color=cols[m], alpha=0.15, lw=0)
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels(["0"] + [f"{s:g}" for s in C["scales"]])
        ax.set_xlabel("budget (multiple of the large budget)")
        ax.set_title(FEATS[feat])
        ax.grid(lw=0.3, alpha=0.5)
    axes[0][0].set_ylabel("robust TPR @ 1% FPR (%)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(G / "budget_curve.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(ST / "budget_curve_preview.png", dpi=200, bbox_inches="tight")

# ---------------------------------------------------------------- run times (seconds, median over runs; 3 threads per run)
times = {}
for feat in results:
    for f in (ST / feat).glob("*_s*.json"):
        d = json.loads(f.read_text())
        times.setdefault(d["method"].split(":")[0], []).append((d["train_s"], d["attack_s"]))
for k, nm in [("clean", "Clean"), ("pgd", "Pgd"), ("fscon", "Fscon"), ("act", "Act"), ("rf", "Rf")]:
    if k in times:
        nc(f"Time{nm}Train", f"{np.median([a for a, b in times[k]]):.0f}")
        nc(f"Time{nm}Attack", f"{np.median([b for a, b in times[k]]):.0f}")
nc("TimeTotalHours", f"{sum(a + b for v in times.values() for a, b in v) / 3600:.1f}")
nc("NumModels", str(sum(len(v) for v in times.values())))

(G / "numbers.tex").write_text("\n".join(mac) + "\n")
print(f"wrote {len(mac)} macros; tables:", sorted(p.name for p in G.glob("*.tex")))
