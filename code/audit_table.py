"""Appendix table: which UNSW-NB15 feature relations hold, on train and test."""
import json

import numpy as np

from common import OUT, ROOT, load_split


def rel_stats(d):
    """Check each feature relation on one split and return how often it holds."""
    rows = []
    hu = lambda a, b: np.floor(a / b.clip(lower=1) + 0.5)
    m = d.spkts > 0
    rows.append((r"\texttt{smean} $= \lfloor \texttt{sbytes}/\texttt{spkts} + \tfrac12 \rfloor$", (d.smean == hu(d.sbytes, d.spkts))[m]))
    m = d.dpkts > 0
    rows.append((r"\texttt{dmean} $= \lfloor \texttt{dbytes}/\texttt{dpkts} + \tfrac12 \rfloor$", (d.dmean == hu(d.dbytes, d.dpkts))[m]))
    m = d.dur > 0
    close = lambda a, b, rt: np.isclose(a, b, rtol=rt, atol=1e-6)
    rows.append((r"\texttt{rate} $= (\texttt{spkts}+\texttt{dpkts}-1)/\texttt{dur}$", close(d.rate, (d.spkts + d.dpkts - 1) / d.dur, 1e-3)[m]))
    m2 = m & (d.spkts > 1)
    pred = 8 * d.sbytes * (d.spkts - 1) / (d.spkts * d.dur)
    rows.append((r"\texttt{sload} $= 8\,\texttt{sbytes}(\texttt{spkts}-1)/(\texttt{spkts}\,\texttt{dur})$", close(d.sload, pred, 2e-2)[m2]))
    m3 = m & (d.dpkts > 1)
    pred = 8 * d.dbytes * (d.dpkts - 1) / (d.dpkts * d.dur)
    rows.append((r"\texttt{dload} $= 8\,\texttt{dbytes}(\texttt{dpkts}-1)/(\texttt{dpkts}\,\texttt{dur})$", close(d.dload, pred, 2e-2)[m3]))
    m4 = m & (d.spkts > 1)
    rows.append((r"\texttt{sinpkt} $\le 1000\,\texttt{dur}/(\texttt{spkts}-1)$", (d.sinpkt <= 1000 * d.dur / (d.spkts - 1) * 1.02 + 1e-3)[m4]))
    m5 = d.tcprtt > 0
    rows.append((r"\texttt{tcprtt} $= \texttt{synack}+\texttt{ackdat}$", close(d.tcprtt, d.synack + d.ackdat, 1e-3)[m5]))
    return [(name, 100 * float(v.mean()), int(len(v))) for name, v in rows]


tr, te = rel_stats(load_split("train")), rel_stats(load_split("test"))
lines = [rf"{a[0]} & {a[1]:.2f} & {b[1]:.2f} \\" for a, b in zip(tr, te)]
tab = r"""\begin{tabular}{@{}lcc@{}}
\toprule
Relation (records where it applies) & Train (\%) & Test (\%) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}"""
(ROOT / "report" / "generated").mkdir(parents=True, exist_ok=True)
(ROOT / "report" / "generated" / "table_audit.tex").write_text(tab)
(OUT / "audit_relations.json").write_text(json.dumps({"train": tr, "test": te}, indent=1))
print(tab)
