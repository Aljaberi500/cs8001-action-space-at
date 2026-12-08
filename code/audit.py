"""Audit UNSW-NB15 feature definitions before fixing the action-to-feature map.

Checks, on the official partitioned train/test CSVs:
  * class counts and attack categories,
  * which algebraic relations between flow features hold (and how often),
  * exact duplicates within the training split and overlap with the test split,
  * how far TTL-derived features alone separate the classes (a known shortcut risk).
"""
import json
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from common import load_split, OUT

tr, te = load_split("train"), load_split("test")
rep = {}

for name, df in [("train", tr), ("test", te)]:
    rep[f"{name}_rows"] = int(len(df))
    rep[f"{name}_normal"] = int((df.label == 0).sum())
    rep[f"{name}_attack"] = int((df.label == 1).sum())
    rep[f"{name}_attack_cat"] = df.attack_cat.value_counts().to_dict()


def frac(mask, base):
    """Share of records in base that satisfy mask, and the size of base."""
    return float(mask[base].mean()), int(base.sum())


d = tr
rel = {}
# per-packet means: smean = sbytes / spkts (stored as an integer)
b = d.spkts > 0
rel["smean==round(sbytes/spkts)"] = frac((d.smean - (d.sbytes / d.spkts).round()).abs() <= 1, b)
b = d.dpkts > 0
rel["dmean==round(dbytes/dpkts)"] = frac((d.dmean - (d.dbytes / d.dpkts).round()).abs() <= 1, b)
# rates need a positive duration
b = d.dur > 0
for k, pred in {
    "rate==(spkts+dpkts-1)/dur": (d.spkts + d.dpkts - 1) / d.dur,
    "sload==8*sbytes/dur": 8 * d.sbytes / d.dur,
    "dload==8*dbytes/dur": 8 * d.dbytes / d.dur,
    "sload==8*(sbytes)/dur*(spkts-1)/spkts": 8 * d.sbytes / d.dur * (d.spkts - 1) / d.spkts,
}.items():
    rel[k] = frac(np.isclose(d[k.split("==")[0]], pred, rtol=1e-3, atol=1e-6), b)
# mean inter-packet time in ms over the flow's own packets
b = (d.spkts > 1) & (d.dur > 0)
rel["sinpkt==1000*dur/(spkts-1)"] = frac(np.isclose(d.sinpkt, 1000 * d.dur / (d.spkts - 1), rtol=1e-2, atol=1e-3), b)
b = (d.dpkts > 1) & (d.dur > 0)
rel["dinpkt==1000*dur/(dpkts-1)"] = frac(np.isclose(d.dinpkt, 1000 * d.dur / (d.dpkts - 1), rtol=1e-2, atol=1e-3), b)
b = d.tcprtt > 0
rel["tcprtt==synack+ackdat"] = frac(np.isclose(d.tcprtt, d.synack + d.ackdat, rtol=1e-3, atol=1e-6), b)
# zero-duration records
rel["share_dur==0"] = (float((d.dur == 0).mean()), int(len(d)))
rel["rate_when_dur==0_is_0"] = frac(d.rate == 0, d.dur == 0)
rep["relations_train"] = {k: {"holds": round(v[0], 4), "n": v[1]} for k, v in rel.items()}

# ratio of observed to predicted for the relations that are not exact (median, IQR)
b = d.dur > 0
for k, pred in {"sload/(8*sbytes/dur)": 8 * d.sbytes / d.dur, "rate/((spkts+dpkts-1)/dur)": (d.spkts + d.dpkts - 1) / d.dur}.items():
    num = d[k.split("/")[0]][b]
    r = (num / pred[b]).replace([np.inf, -np.inf], np.nan).dropna()
    rep.setdefault("ratio_quantiles", {})[k] = {q: round(float(r.quantile(q)), 4) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
b = (d.spkts > 1) & (d.dur > 0)
r = (d.sinpkt[b] / (1000 * d.dur[b] / (d.spkts[b] - 1)))
rep.setdefault("ratio_quantiles", {})["sinpkt/(1000*dur/(spkts-1))"] = {q: round(float(r.quantile(q)), 4) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}

# duplicates and split overlap (all predictors, ignoring id and labels)
feat = [c for c in tr.columns if c not in ("id", "label", "attack_cat")]
rep["train_exact_duplicate_rows"] = int(tr.duplicated(subset=feat).sum())
rep["train_conflicting_label_groups"] = int((tr.groupby(feat, dropna=False).label.nunique() > 1).sum())
key_tr = set(map(tuple, tr[feat].astype(str).values))
in_tr = np.array([tuple(r) in key_tr for r in te[feat].astype(str).values])
rep["test_rows_also_in_train"] = int(in_tr.sum())
rep["test_attack_rows_also_in_train"] = int((in_tr & (te.label.values == 1)).sum())

# TTL shortcut: how well do sttl/dttl/ct_state_ttl alone classify?
ttl = ["sttl", "dttl", "ct_state_ttl"]
dt = DecisionTreeClassifier(max_depth=3, random_state=0).fit(tr[ttl], tr.label)
rep["ttl_only_depth3_tree_test_acc"] = round(float(dt.score(te[ttl], te.label)), 4)
rep["majority_class_test_acc"] = round(float(max(te.label.mean(), 1 - te.label.mean())), 4)

# attacker-side quantities on attack flows (used to choose budgets)
a = tr[tr.label == 1]
rep["attack_flow_quantiles"] = {
    c: {q: round(float(a[c].quantile(q)), 4) for q in (0.1, 0.25, 0.5, 0.75, 0.9)} for c in ("dur", "spkts", "sbytes", "smean", "dpkts")
}
n = tr[tr.label == 0]
rep["benign_flow_quantiles"] = {
    c: {q: round(float(n[c].quantile(q)), 4) for q in (0.1, 0.25, 0.5, 0.75, 0.9)} for c in ("dur", "spkts", "sbytes", "smean", "dpkts")
}

(OUT / "audit.json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
