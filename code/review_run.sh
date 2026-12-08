#!/usr/bin/env bash
# Follow-ups: extra baselines, then attackers beyond the modelled action set.
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
LOG=../results/review/logs
mkdir -p $LOG
R="immut-mlp immut-rf strict-mlp strict-rf strictnoct-mlp strictnoct-rf"
A="rand:small rand:medium rand:large corner:large rfaug:large"
X="act:large act:small fscon:large pgd:small pgd:large clean immut-mlp rand:large corner:large"
{ $PY review_baselines.py --feat full --methods $R; $PY review_baselines.py --feat nottl --methods $R; } > $LOG/removal.log 2>&1 &
$PY review_baselines.py --feat full  --seeds 0 1 2 3 4 --methods $A > $LOG/aug_full_a.log 2>&1 &
$PY review_baselines.py --feat full  --seeds 5 6 7 8 9 --methods $A > $LOG/aug_full_b.log 2>&1 &
$PY review_baselines.py --feat nottl --seeds 0 1 2 3 4 --methods $A > $LOG/aug_nottl_a.log 2>&1 &
$PY review_baselines.py --feat nottl --seeds 5 6 7 8 9 --methods $A > $LOG/aug_nottl_b.log 2>&1 &
wait
echo "baselines done"
$PY review_extended_attack.py full  0 1 2 3 4 --methods $X > $LOG/ext_full_a.log 2>&1 &
$PY review_extended_attack.py full  5 6 7 8 9 --methods $X > $LOG/ext_full_b.log 2>&1 &
$PY review_extended_attack.py nottl 0 1 2 3 4 --methods $X > $LOG/ext_nottl_a.log 2>&1 &
$PY review_extended_attack.py nottl 5 6 7 8 9 --methods $X > $LOG/ext_nottl_b.log 2>&1 &
wait
echo "extended done"
$PY review_aggregate.py
