#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
audit=reports/h20_audit
python_bin="${AUDIT_PYTHON:-$HOME/anaconda3/bin/python}"
test -x "$python_bin" || { echo '请设置 AUDIT_PYTHON 指向装有 NumPy 和 SciPy 的 Python。' >&2; exit 1; }
case "${1:-verify}" in
  verify) ;;
  refresh) bash "$audit/collect.sh"
           bash "$audit/check_history.sh" ;;
  *) echo '用法  bash scripts/h20_audit.sh [verify|refresh]' >&2; exit 2 ;;
esac
test -r "$audit/cache/latest" || { echo '本地没有完整快照。可在 SSH 已连接时执行 bash scripts/h20_audit.sh refresh' >&2; exit 1; }
{
  "$python_bin" -u -B "$audit/verify.py"
  "$python_bin" -u -B "$audit/sensitivity.py"
  if [[ -f "$audit/$(cat "$audit/cache/latest")/val6.tsv" ]]; then
    "$python_bin" -u -B "$audit/extended.py"
  fi
  if [[ -f "$audit/$(cat "$audit/cache/latest")/ost.log" ]]; then
    "$python_bin" -u -B "$audit/check_ost.py"
  fi
} | tee "$audit/cache/verify-$(date +%Y%m%d-%H%M%S).log"
