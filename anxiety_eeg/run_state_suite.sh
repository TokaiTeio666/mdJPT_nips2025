#!/bin/bash
set -u
cd "$(dirname "$0")"
export OMP_NUM_THREADS=6
PY=./.venv/Scripts/python.exe
ALL2="demo,bp_subject,bp_window,bp_paper,bp_pls,bp_paper_pls,bp_svr,ssl_linear_subject,ssl_linear_window,scratch_linear_subject,scratch_linear_window,scratch_finetune"
LITE="demo,bp_subject,bp_window,bp_paper,bp_paper_pls,bp_pls,bp_svr,ssl_linear_subject,ssl_linear_window,scratch_linear_subject,scratch_linear_window"
CLS2="demo,bp_subject,bp_window,bp_paper,ssl_linear_subject,ssl_linear_window,scratch_linear_subject,scratch_linear_window"
ABL="demo,bp_subject,ssl_linear_subject,scratch_linear_subject"

echo "[wait] matrix ..."
while ! grep -q "\[done\] downstream matrix complete" logs/logs_downstream_matrix.txt 2>/dev/null; do sleep 30; done

set -x
$PY -u scripts/run_downstream.py --ssl-name ssl_align --task regression --target state --block eo --variants "$ALL2" --out state_controls_eo
$PY -u scripts/run_downstream.py --ssl-name ssl_align --task regression --target state --block ec --variants "$LITE" --out state_ec
$PY -u scripts/run_downstream.py --ssl-name ssl_align --task regression --target state --block all --variants "$LITE" --out state_all
$PY -u scripts/run_downstream.py --ssl-name ssl_align --task classification --target state --block eo --variants "$CLS2" --out state_cls_eo
$PY -u scripts/run_downstream.py --ssl-name ssl_mae --task regression --target state --block eo --variants "$ABL" --out state_ssl_mae
$PY -u scripts/run_downstream.py --ssl-name ssl_cl --task regression --target state --block eo --variants "$ABL" --out state_ssl_cl
$PY -u scripts/run_downstream.py --ssl-name ssl_noalign --task regression --target state --block eo --variants "$ABL" --out state_ssl_noalign
$PY -u scripts/run_ssl.py --name ssl_align --seed 1
$PY -u scripts/run_downstream.py --ssl-name ssl_align --seed 1 --task regression --target state --block eo --variants "$ALL2" --out state_seed1
echo "[done] state suite complete"
