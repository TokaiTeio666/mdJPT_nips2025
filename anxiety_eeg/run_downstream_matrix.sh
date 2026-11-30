#!/bin/bash
# Wait for all SSL checkpoints, then run the downstream evaluation matrix.
set -u
cd "$(dirname "$0")"
export OMP_NUM_THREADS=6
PY=./.venv/Scripts/python.exe
ALL="demo,bp_subject,bp_window,bp_paper,bp_pls,bp_paper_pls,bp_svr,ssl_linear_subject,ssl_linear_window,scratch_finetune,ssl_finetune"
CLS="demo,bp_subject,bp_window,bp_paper,ssl_linear_subject,ssl_linear_window,scratch_finetune,ssl_finetune"
ABL="ssl_linear_subject,ssl_linear_window,ssl_finetune"

echo "[wait] waiting for 20 SSL checkpoints ..."
while true; do
  n=$(ls runs/ssl/ssl_align/seed0/*.pt runs/ssl/ssl_mae/seed0/*.pt \
         runs/ssl/ssl_cl/seed0/*.pt runs/ssl/ssl_noalign/seed0/*.pt 2>/dev/null | wc -l)
  echo "[wait] $n/20 checkpoints"
  [ "$n" -ge 20 ] && break
  sleep 60
done

set -x
# Primary: STAI-T, eyes-open
$PY -u scripts/run_downstream.py --ssl-name ssl_align --task regression --target trait --block eo --variants "$ALL"
# Primary secondary target: BIS, eyes-open
$PY -u scripts/run_downstream.py --ssl-name ssl_align --task regression --target bis --block eo --variants "$ALL"
# Eyes-closed control
$PY -u scripts/run_downstream.py --ssl-name ssl_align --task regression --target trait --block ec --variants "demo,bp_subject,bp_window,bp_paper,bp_pls,bp_paper_pls,bp_svr,ssl_linear_subject,ssl_linear_window"
# State anxiety, eyes-open (secondary)
$PY -u scripts/run_downstream.py --ssl-name ssl_align --task regression --target state --block eo --variants "demo,bp_subject,bp_paper,bp_paper_pls,ssl_linear_subject"
# Classification, STAI-T median split, eyes-open
$PY -u scripts/run_downstream.py --ssl-name ssl_align --task classification --target trait --block eo --variants "$CLS"
# Pretraining ablations on the primary endpoint
$PY -u scripts/run_downstream.py --ssl-name ssl_mae --task regression --target trait --block eo --variants "$ABL"
$PY -u scripts/run_downstream.py --ssl-name ssl_cl --task regression --target trait --block eo --variants "$ABL"
$PY -u scripts/run_downstream.py --ssl-name ssl_noalign --task regression --target trait --block eo --variants "$ABL"
# Ablation: BIS target
$PY -u scripts/run_downstream.py --ssl-name ssl_noalign --task regression --target bis --block eo --variants "$ABL"

echo "[done] downstream matrix complete"
