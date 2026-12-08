# Action-Space Adversarial Training for Network Intrusion Detection

CS8001 group project, MBZUAI, Fall 2026. Ali Aljaberi and Hazaa AlAmeri.

An attacker who controls the sending machine can delay, pad and add packets to hide from a
flow-based intrusion detector. We model how these three actions change the flow features,
then train a detector against them (**Action-AT**) and compare it with other detectors on
UNSW-NB15.

Detection rate at 1% false alarms, with all features and the large attacker budget (2 s,
256 bytes, 32 packets), mean over 10 seeds:

| Detector | Before the attacker's changes | After |
|---|---|---|
| Random Forest | 81.5% | 7.0% |
| Neural Network (MLP) | 83.2% | 67.1% |
| PGD-AT | 82.7% | 75.0% |
| Constrained FS-AT | 82.5% | 81.5% |
| **Action-AT (ours)** | **83.4%** | **81.5%** |

In the generated tables, PGD-AT is called "Free-edit (PGD-AT)" and Constrained FS-AT is
called "Limited-edit (FS-AT)".

## Required packages

Python 3.12 and the packages in `code/requirements.txt`: PyTorch, scikit-learn, SciPy,
pandas, NumPy and Matplotlib. No GPU is needed.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r code/requirements.txt
```

The check of the action map (step 5) also needs Scapy, which is in the same file, and the
[Argus](https://openargus.org) flow extractor, installed separately.

## Data

We use the partitioned CSV files of UNSW-NB15. They are not in this repository.

- Official page: https://research.unsw.edu.au/projects/unsw-nb15-dataset
- Mirrors: https://huggingface.co/datasets/Mireu-Lab/UNSW-NB15 and
  https://huggingface.co/datasets/Mouwiya/UNSW-NB15

Put the two files in `data/` under the names given in [`data/README.md`](data/README.md),
which also lists their hashes. The official release swaps the training and test file names.

## How to run

Run these from the repository root, in order.

```bash
# 1. Check the data and the action map
.venv/bin/python code/audit.py
.venv/bin/python code/audit_table.py
.venv/bin/python code/test_actionmap.py

# 2. Train and attack all 350 detectors (about 2 hours on 18 CPU cores)
code/run_study.sh

# 3. Attack-strength, transfer and budget checks (about 1 hour)
code/run_followups.sh

# 4. Simple baselines and stronger attackers
code/review_run.sh
.venv/bin/python code/review_summary.py
.venv/bin/python code/review_stats.py

# 5. Check the action map against Argus (offline, no traffic is sent)
ARGUS=/path/to/argus RA=/path/to/ra .venv/bin/python code/review_map_validation.py

# 6. Write the report's tables and figures to report/generated/
.venv/bin/python code/report_study.py

# 7. Testbed: send live flows on loopback and compare Argus with the action map
#    (Linux, root, Argus 5 built with XDR support; about 2 minutes)
sudo .venv/bin/python testbed/run_testbed.py --out results/testbed --argus-bin /path/to/argus/bin
.venv/bin/python testbed/analyze_testbed.py --dir results/testbed

# 8. Build the final report's tables and figures from the saved results (no data needed)
.venv/bin/python code/make_assets.py --results results --testbed results/testbed --out report
```

Step 7 keeps all traffic on the loopback interface (ports 20000 to 29999); `--quick` runs a
short smoke test. The committed run in `results/testbed/` is from one Linux host with
Argus 5.0.4. TCP numbers depend on the kernel's acknowledgement timing and will differ slightly
on another machine; UDP numbers should not.

To try a single detector first (a few minutes):

```bash
.venv/bin/python code/study.py --feat full --seeds 0 --methods act:large
```

Saved models and per-flow scores are too large for the repository, so step 6 needs steps 2
and 3. The results themselves are included: `results/study/*/metrics.json` has the main
numbers for every seed, and `results/review/*.json` has the results of steps 4 and 5, and `results/testbed/` has the
raw records (`flows.json`, 1,008 flows) and the summary of step 7.

## Code

| File in `code/` | What it does |
|---|---|
| `actionmap.py` | Our map from attacker actions to flow features, and the attacker budgets |
| `attacks.py` | Action-space attack (gradient and grid search) and feature-space PGD |
| `study.py`, `run_study.sh` | Train and attack every detector, including the ablations |
| `run.py` | Data preparation, the neural network and a small baseline run |
| `common.py` | Data loading and feature encoding |
| `analyze.py` | Thresholds, metrics and statistical tests |
| `audit.py`, `audit_table.py` | Which relations between features hold in the dataset |
| `test_actionmap.py` | Tests of the action map |
| `transfer.py`, `strength.py`, `budget_curve.py`, `run_followups.sh` | Transfer, stronger search, and the parameter study over attacker budgets |
| `review_baselines.py` | Simple baselines: feature removal and random actions |
| `review_extended_attack.py` | Attackers that go beyond our three actions |
| `review_map_validation.py` | Comparison of the action map with Argus on synthetic captures |
| `review_summary.py`, `review_stats.py`, `review_aggregate.py`, `review_run.sh` | Run and summarise the checks above |
| `report_study.py` | Tables and figures for the report |
| `make_assets.py` | Tables and figures of the final report, from the saved results |
| `../testbed/run_testbed.py` | Sends live flows on loopback, captures them and extracts Argus records |
| `../testbed/analyze_testbed.py` | Compares the Argus records with the action map |

## Reused code

No code was copied from other repositories. The baselines are our own implementations of
published methods, which the report cites. We use the libraries listed above and Argus.

## Contributions

- **Ali Aljaberi:** the feature audit; the action-to-feature map and its tests; the
  action-space attack; the training and evaluation pipeline; the ablation and parameter study.
- **Hazaa AlAmeri:** validation of the method: the live-traffic testbed (traffic generator,
  capture, Argus pipeline and analysis), the attack-strength checks, the attackers beyond the
  modelled actions, and the per-category analysis.
- **Both:** the threat model and action set, the choice of baselines, the statistical analysis,
  the literature review, the interpretation of the results and the report.
