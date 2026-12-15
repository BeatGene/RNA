#!/usr/bin/env bash
# H20 Resume Kit — Step 03: Route B Methodological Innovations on `dubhe` (H20 8x140 GiB).
# Launches controlled full-dataset training ablations for:
#   - N5: Hierarchical Dual-Scale EquiformerV2 (`--backbone hierarchical_equiformer`)
#   - N6: Base-Pairing & Pi-Pi Stacking Prior (`--w-base-inter 0.5`)
#   - N8: Explicit Optimal-Transport Conditional Flow Matching (`--use-ot-cfm`)
#   - N5+N6 Combined: Dual-Scale Backbone + Base-Interaction Prior + CCD Templates
# Usage:
#   bash scripts/h20_resume_kit/03_run_routeB_innovations.sh [--dry-run]
set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

REMOTE_HOST="${DUBHE_HOST:-dubhe}"
GPUS="${ROUTE_B_GPUS:-4,5,6,7}"

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] $*"
  else
    echo "[EXEC] $*"
    eval "$@"
  fi
}

echo "=== H20 Resume Kit 03: Route B Innovations (GPUs=${GPUS}) ==="
run_cmd "ssh -O check ${REMOTE_HOST}"
run_cmd "ssh -o BatchMode=yes ${REMOTE_HOST} 'nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader'"
run_cmd "rsync -avz --exclude='__pycache__' --exclude='.DS_Store' -e 'ssh -o BatchMode=yes' abrefine_rna/ '${REMOTE_HOST}:~/abrefine_rna/'"

IFS=',' read -ra GPU_ARR <<< "$GPUS"
COMMON="--representation r1 --max-radius 6.0 --max-neighbors 24 --no-use-rnafm --no-use-confidence --template-source ccd --beta-rb 0.8 --w-dist 4.0 --epochs 10 --decoys-per-pdb 16 --max-atoms-per-batch 16000 --seed 42"

declare -a JOBS=(
  "phase6_n5_hierarchical|--backbone hierarchical_equiformer --meso-radius 24.0 --meso-channels 64"
  "phase6_n6_base_inter|--backbone equiformer_v2 --w-base-inter 0.5"
  "phase6_n8_ot_cfm|--backbone equiformer_v2 --use-ot-cfm"
  "phase6_n5_n6_combined|--backbone hierarchical_equiformer --meso-radius 24.0 --meso-channels 64 --w-base-inter 0.5"
)

for idx in "${!JOBS[@]}"; do
  gpu="${GPU_ARR[$idx]}"
  IFS='|' read -r exp_name extra_flags <<< "${JOBS[$idx]}"
  run_cmd "ssh -o BatchMode=yes ${REMOTE_HOST} 'mkdir -p ~/abrefine_rna_runs/${exp_name} && CUDA_VISIBLE_DEVICES=${gpu} PYTHONPATH=~ nohup ~/miniconda3/envs/protenix-1.0.5/bin/python ~/abrefine_rna/scripts/train_abrefine.py \
    --exp-name ${exp_name} \
    --output-dir ~/abrefine_rna_runs/${exp_name} \
    ${COMMON} ${extra_flags} \
    > ~/abrefine_rna_runs/${exp_name}/train.log 2>&1 < /dev/null & echo ${exp_name}_PID=\$!'"
done

echo "=== Route B Innovations Launched (dry_run=${DRY_RUN}) ==="
