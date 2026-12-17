#!/usr/bin/env bash
# Mac client for the project-specific H20 connection. Default operation is read-only.
set -euo pipefail
config="$(dirname "$0")/../reports/h20_audit/cache/connection"
if [[ -r "$config" ]]; then source "$config"; fi
: "${H20_USER:?set H20_USER for your approved account}"
[[ $H20_USER =~ ^[a-zA-Z0-9_.-]+$ ]] || exit 1
socket=${H20_SOCKET:-$HOME/.ssh/sockets/dubhe_rna.sock}
host=$H20_USER@dubhe.lglab.ac.cn
ssh_options=(-S "$socket" -p 32665 -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=6)

case "${1:-check}" in
  connect)
    if ssh "${ssh_options[@]}" -O check "$host" 2>/dev/null; then
      echo 'SSH 连接已建立。'
      exit 0
    fi
    mkdir -p "$HOME/.ssh/sockets"
    exec ssh "${ssh_options[@]}" -o ControlMaster=yes -o ControlPersist=yes -fMN "$host"
    ;;
  check)
    command_line='whoami; hostname; command -v tmux; nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader'
    ;;
  *)
    echo '用法  bash scripts/h20_session.sh [check|connect]' >&2
    exit 2
    ;;
esac
ssh "${ssh_options[@]}" -O check "$host" >/dev/null 2>&1 || {
  echo '请在 Mac 终端执行 bash scripts/h20_session.sh connect 恢复 SSH 连接。' >&2
  exit 1
}
tty_options=(-T)

exec ssh "${ssh_options[@]}" -o BatchMode=yes "${tty_options[@]}" "$host" "test \"\$(id -un)\" = $H20_USER || exit 1; $command_line"
