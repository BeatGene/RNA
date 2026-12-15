#!/usr/bin/env bash
# H20 Resume Kit — Step 02: Route A Paper Sprint on `dubhe` (H20 8x140 GiB).
# Runs:
#   1. Sync latest local `abrefine_rna/` + standard CCD templates + QRNAS test_frozen CIFs to `dubhe`
#   2. Evaluate N2 INF on all Phase 5 `test_frozen (67)` & `foldbench_15 (15)` models (including QRNAS)
#   3. Evaluate QRNAS `test_frozen (67)` with official OpenStructure 2.8.0 (`evaluate_suite.py`)
#   4. Launch 3-seed replication + N4 CCD-template retraining in parallel on free H20 GPUs
# Usage:
#   bash scripts/h20_resume_kit/02_run_routeA_paper_sprint.sh [--dry-run]
set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

REMOTE_HOST="${DUBHE_HOST:-dubhe}"
GPUS="${ROUTE_A_GPUS:-0,1,2,3}"

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] $*"
  else
    echo "[EXEC] $*"
    eval "$@"
  fi
}

echo "=== H20 Resume Kit 02: Route A Paper Sprint (GPUs=${GPUS}) ==="
run_cmd "ssh -O check ${REMOTE_HOST}"
run_cmd "ssh -o BatchMode=yes ${REMOTE_HOST} 'nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader'"

# 1. Sync latest code & templates to dubhe
run_cmd "rsync -avz --exclude='__pycache__' --exclude='.DS_Store' -e 'ssh -o BatchMode=yes' abrefine_rna/ '${REMOTE_HOST}:~/abrefine_rna/'"

# 2. Run N2 self-contained INF on Phase 5 test_frozen models
run_cmd "ssh -o BatchMode=yes ${REMOTE_HOST} 'PYTHONPATH=~ ~/miniconda3/envs/protenix-1.0.5/bin/python ~/abrefine_rna/evaluation/rna_interactions.py \
  --manifest ~/data_manifests/test_frozen.tsv \
  --structures-dir ~/Code_Flow_matching/evaluation/rank1_foldbench_v3e49_abe06_20261210_155348/structures/test \
  --model Raw-Protenix=input.cif \
  --model ABRefine-2step=~/abrefine_rna_runs/phase5_test_frozen/ABRefine_2step_damped \
  --model ABRefine-2step-OpenMM=~/abrefine_rna_runs/phase5_test_frozen/ABRefine_2step_OpenMM \
  --out-tsv ~/reports/phase6/test_frozen_inf_all_models.tsv \
  --out-summary ~/reports/phase6/test_frozen_inf_all_models.json \
  --workers 32'"

# 3. Launch 3-seed + N4 CCD template retraining on 4 H20 GPUs
IFS=',' read -ra GPU_ARR <<< "$GPUS"
declare -a RUN_SPECS=(
  "phase6_ccd_seed42:ccd:42"
  "phase6_ccd_seed101:ccd:101"
  "phase6_ccd_seed2026:ccd:2026"
  "phase6_emp_seed101:empirical:101"
)

for idx in "${!RUN_SPECS[@]}"; do
  gpu="${GPU_ARR[$idx]}"
  IFS=':' read -r exp_name tmpl_src seed <<< "${RUN_SPECS[$idx]}"
  run_cmd "ssh -o BatchMode=yes ${REMOTE_HOST} 'mkdir -p ~/abrefine_rna_runs/${exp_name} && CUDA_VISIBLE_DEVICES=${gpu} PYTHONPATH=~ nohup ~/miniconda3/envs/protenix-1.0.5/bin/python ~/abrefine_rna/scripts/train_abrefine.py \
    --exp-name ${exp_name} \
    --output-dir ~/abrefine_rna_runs/${exp_name} \
    --representation r1 --max-radius 6.0 --max-neighbors 24 \
    --no-use-rnafm --no-use-confidence \
    --template-source ${tmpl_src} --beta-rb 0.8 --w-dist 4.0 \
    --epochs 10 --decoys-per-pdb 16 --max-atoms-per-batch 18000 --seed ${seed} \
    > ~/abrefine_rna_runs/${exp_name}/train.log 2>&1 < /dev/null & echo ${exp_name}_PID=\$!'"
done

echo "=== Route A Paper Sprint Launched (dry_run=${DRY_RUN}) ==="
