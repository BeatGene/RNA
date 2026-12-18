#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source cache/connection
[[ $H20_USER =~ ^[a-zA-Z0-9_.-]+$ ]]
[[ $1 == val || $1 == test ]]
mkdir -p cache/rescore
prefix=cache/rescore/$1
remote='test "$(id -un)" = '"$H20_USER"' && cd /storage9920/home/tinghao.xia || exit 1
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1'
opts=(-p 32665 -S "$H20_SOCKET" -o BatchMode=yes -o ConnectTimeout=10 "$H20_USER@dubhe.lglab.ac.cn")
if [[ $2 == pt ]]; then
    { echo "split='$1'"; cat rescore/pt.py; } | ssh "${opts[@]}" "$remote
    for env in protenix-1.0.5 dynarna bioemu2; do
        if ls miniconda3/envs/\$env/lib/python*/site-packages/torch/__init__.py >/dev/null 2>&1; then
            exec miniconda3/envs/\$env/bin/python -IB -
        fi
    done
    exit 1" > "$prefix.pt.part"
    mv "$prefix.pt.part" "$prefix.pt"
fi
if [[ $2 == score ]]; then
    python3 -B rescore/prepare.py "$1" "${3:-all}" > "$prefix.payload"
    { cat "$prefix.payload"; cat rescore/score.py; } | ssh "${opts[@]}" "$remote
    exec miniconda3/envs/foldbench/bin/python -IB -" >> "$prefix.log" 2>> "$prefix.err"
fi
