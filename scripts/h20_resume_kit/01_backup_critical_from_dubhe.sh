#!/usr/bin/env bash
# H20 Resume Kit — Step 01: Immediately back up critical checkpoints & Phase 5 test CIFs from `dubhe` to local Mac.
# Usage:
#   bash scripts/h20_resume_kit/01_backup_critical_from_dubhe.sh [--dry-run]
set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

REMOTE_HOST="${DUBHE_HOST:-dubhe}"
LOCAL_BACKUP_DIR="${LOCAL_BACKUP_DIR:-backups/dubhe_critical_$(date +%Y%m%d)}"

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] $*"
  else
    echo "[EXEC] $*"
    eval "$@"
  fi
}

echo "=== H20 Resume Kit 01: Backup Critical Checkpoints & Final CIFs ==="
echo "Remote host: ${REMOTE_HOST} | Backup target: ${LOCAL_BACKUP_DIR}"

run_cmd "ssh -O check ${REMOTE_HOST}"
run_cmd "mkdir -p '${LOCAL_BACKUP_DIR}/checkpoints' '${LOCAL_BACKUP_DIR}/phase5_test_frozen' '${LOCAL_BACKUP_DIR}/phase5_foldbench_15'"

# 1. Locked Phase 3/4/5 champion & key ablation checkpoints (~25 MB each)
for ckpt in \
  "~/abrefine_rna_runs/phase3_r1_6A_geom_only_10ep/best_ost.pt" \
  "~/abrefine_rna_runs/phase4_r1_6A_geom_aug/best_ost.pt" \
  "~/abrefine_rna_runs/phase3_r1_6A_rb08_dist4/best_ost.pt" \
  "~/abrefine_rna_runs/phase3_r1_6A_torchmd/best_ost.pt"; do
  name="$(basename "$(dirname "$ckpt")")_best_ost.pt"
  run_cmd "scp -o BatchMode=yes '${REMOTE_HOST}:${ckpt}' '${LOCAL_BACKUP_DIR}/checkpoints/${name}'"
done

# 2. Phase 5 test_frozen & foldbench_15 refined structures
run_cmd "rsync -avz -e 'ssh -o BatchMode=yes' '${REMOTE_HOST}:~/abrefine_rna_runs/phase5_foldbench_15/' '${LOCAL_BACKUP_DIR}/phase5_foldbench_15/'"
run_cmd "rsync -avz -e 'ssh -o BatchMode=yes' '${REMOTE_HOST}:~/abrefine_rna_runs/phase5_test_frozen/ABRefine_2step_damped/' '${LOCAL_BACKUP_DIR}/phase5_test_frozen/ABRefine_2step_damped/'"
run_cmd "rsync -avz -e 'ssh -o BatchMode=yes' '${REMOTE_HOST}:~/abrefine_rna_runs/phase5_test_frozen/ABRefine_2step_OpenMM/' '${LOCAL_BACKUP_DIR}/phase5_test_frozen/ABRefine_2step_OpenMM/'"

echo "=== Backup Complete (dry_run=${DRY_RUN}) ==="
