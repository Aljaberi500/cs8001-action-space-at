#!/usr/bin/env bash
# Full study: 10 seeds, budget-matched baselines, both feature sets, ablations (~2 h on 18 CPU cores).
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
LOG=../results/study/logs
mkdir -p $LOG
$PY study.py --feat full --init-only && $PY study.py --feat nottl --init-only
M="act:large fscon:large pgd:large pgdq:large act:medium fscon:medium pgd:medium pgdq:medium act:small fscon:small pgd:small pgdq:small clean rf"
A="actsub:large:t actsub:large:b actsub:large:k actsub:large:tb actsub:large:tk actsub:large:bk actmix:large"
$PY study.py --feat full  --threads 3 --seeds 0 1 2 3 --methods $M > $LOG/full_a.log 2>&1 &
$PY study.py --feat full  --threads 3 --seeds 4 5 6   --methods $M > $LOG/full_b.log 2>&1 &
$PY study.py --feat full  --threads 3 --seeds 7 8 9   --methods $M > $LOG/full_c.log 2>&1 &
$PY study.py --feat nottl --threads 3 --seeds 0 1 2 3 4 --methods $M > $LOG/nottl_a.log 2>&1 &
$PY study.py --feat nottl --threads 3 --seeds 5 6 7 8 9 --methods $M > $LOG/nottl_b.log 2>&1 &
$PY study.py --feat full  --threads 3 --seeds 0 1 2 3 4 5 6 7 8 9 --methods $A > $LOG/ablation.log 2>&1 &
wait
echo "study done"
