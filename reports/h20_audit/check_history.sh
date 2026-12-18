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
ssh -p 32665 -S "$socket" -o BatchMode=yes -o ConnectTimeout=10 "$dest" 'test "$(id -un)" = '"$H20_USER"' && /usr/bin/python3 -IB -' < history_digests.py > "$folder/epoch_hashes.part"
mv "$folder/epoch_hashes.part" "$folder/epoch_hashes.json"
