#!/usr/bin/env bash
# Follow-up analyses on the saved study models: transfer/union attacks, a much
# stronger attack on a 5,000-flow subset, and the success-vs-budget sweep (~1 h).
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
LOG=../results/study/logs
mkdir -p $LOG
for feat in full nottl; do
  THREADS=3 $PY transfer.py     $feat > $LOG/transfer_$feat.log 2>&1 &
  THREADS=3 $PY strength.py     $feat > $LOG/strength_$feat.log 2>&1 &
  THREADS=3 $PY budget_curve.py $feat > $LOG/budget_$feat.log 2>&1 &
done
wait
echo "followups done"
