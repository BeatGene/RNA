#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [[ -r cache/connection ]]; then source cache/connection; fi
: "${H20_USER:?set H20_USER}"
[[ $H20_USER =~ ^[a-zA-Z0-9_.-]+$ ]] || exit 1
socket=${H20_SOCKET:-$HOME/.ssh/sockets/dubhe_rna.sock}
dest=$H20_USER@dubhe.lglab.ac.cn
folder=$(cat cache/latest)
ssh -p 32665 -S "$socket" -o BatchMode=yes -o ConnectTimeout=10 "$dest" 'test "$(id -un)" = '"$H20_USER"' && CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /storage9920/home/tinghao.xia/miniconda3/envs/foldbench/bin/python -IB -' < replay_ost_remote.py > "$folder/ost.part"
test "$(grep -c '^AUDIT_RESULT ' "$folder/ost.part")" = 120
mv "$folder/ost.part" "$folder/ost.log"
