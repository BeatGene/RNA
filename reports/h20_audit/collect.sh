#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
mkdir -p cache
config="cache/connection"
if [[ -r "$config" ]]; then source "$config"; fi
: "${H20_USER:?set H20_USER for your approved account}"
[[ $H20_USER =~ ^[a-zA-Z0-9_.-]+$ ]] || exit 1
socket=${H20_SOCKET:-$HOME/.ssh/sockets/dubhe_rna.sock}
dest=$H20_USER@dubhe.lglab.ac.cn
opts=(-p 32665 -S "$socket" -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=4)
ssh "${opts[@]}" -O check "$dest"
snapshot=$(mktemp -d cache/snapshot.XXXXXXXX)
echo "$snapshot"
ssh "${opts[@]}" "$dest" 'test "$(id -un)" = '"$H20_USER"' && /usr/bin/python3 -IB -' < collect_readonly.py > "$snapshot/raw.part"
python3 -B - "$snapshot" <<'PY'
import pathlib,re,sys,tarfile,json
folder=pathlib.Path(sys.argv[1])
with tarfile.open(folder/'raw.part','r:gz') as f:
    for member in f:
        assert member.isfile() and re.fullmatch(r'(?:cif|fb)/\w+/[A-Z0-9]{4}\.cif|val6.tsv|evidence\.json|9C6J_2step_standard\.json',member.name)
        p=folder/member.name
        p.parent.mkdir(exist_ok=True,parents=True)
        with p.open('xb') as w: w.write(f.extractfile(member).read())
d=json.loads((folder/'evidence.json').read_text())
print('cache rows',len(d['cache']),'logs',len(d['logs']),'files unavailable',len(d['errors']))
(folder/'raw.part').rename(folder/'snapshot.tar.gz')
pathlib.Path('cache/latest').write_text(str(folder))
PY
