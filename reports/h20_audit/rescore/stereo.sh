#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source cache/connection
[[ $H20_USER =~ ^[a-zA-Z0-9_.-]+$ ]]
{
  echo 'payloads=[]'
  for split in val test; do
    python3 -B rescore/prepare.py "$split" stereo
    echo 'payloads.append(payload)'
  done
  sed '/^jobs=json.loads/,$d' rescore/score.py
  sed '/^from score import/d' rescore/stereo.py
} | ssh -p 32665 -S "$H20_SOCKET" -o BatchMode=yes -o ConnectTimeout=10 "$H20_USER@dubhe.lglab.ac.cn" 'test "$(id -un)" = '"$H20_USER"' && CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /storage9920/home/tinghao.xia/miniconda3/envs/foldbench/bin/python -IB -' > cache/rescore/stereo.log 2> cache/rescore/stereo.err
