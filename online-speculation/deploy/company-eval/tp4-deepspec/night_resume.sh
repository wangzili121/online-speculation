#!/usr/bin/env bash
# One-time in-place upgrade of the already verified node7 campaign.
set -eu
test "$(hostname -s)" = node7
W=/workspace/models/wangzili/orthrus-eval-work
D="$W/results/eval-newtpf-20261226"
cd "$(cat "$D/night-path.txt")"
[[ "$PWD" == "$W"/newtpf-night.*/tp4-deepspec ]]
exec 9>"$D/.port-update.lock"
flock -n 9
tmp=$(mktemp .night.XXXXXX)
trap 'rm -f "$tmp"' EXIT
curl -fsSL --retry 4 --connect-timeout 10 --max-time 60 "https://raw.githubusercontent.com/wangzili121/online-speculation/$1/online-speculation/deploy/company-eval/tp4-deepspec/night.py" -o "$tmp"
echo "292dc79a7d47c29f5fe3a63e745203aaa7931566eab895a188d6419c045a135c  $tmp" | sha256sum -c -
python3 -B - "$D" "$tmp" <<'PY'
import json, os, signal, sys, time, subprocess
from pathlib import Path
d=Path(sys.argv[1])
here=Path.cwd()
ns={"__file__":str(here/"night.py"),"__name__":"check_patch"}
exec(compile(Path(sys.argv[2]).read_bytes(),"night.py","exec"),ns)
ns["check_ports"]()
if ns["R"]!=d or not (d/"night/matrix.json").exists() or json.loads((d/"phase1/separate/4567/runtime.json").read_text())["status"]!="passed":
    raise SystemExit("Unexpected campaign or missing separate PASS")
if not any(e["stage"]==0 and e["name"]=="384/384 preserved, Step500 verified" and e["status"]=="passed" for e in ns["events"]()):
    raise SystemExit("Missing original Step500 identity receipt")

def owned():
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if p.stat().st_uid!=os.getuid(): continue
            args=(p/"cmdline").read_bytes().decode(errors="replace").split(chr(0))
            if not Path(args[0]).name.startswith("python"): continue
            a=[s for s in args[1:] if s and not s.startswith("-")]
            if len(a)<2 or Path(a[0]).name not in ("night.py","agentx_capture.py"): continue
            file=((p/"cwd").resolve()/a[0]).resolve()
            if file==here/"night.py" and a[1] in ("run","repair","unit","verify","ais","separate"):
                yield int(p.name),a[1]
            elif file==here/"agentx_capture.py" and a[1].startswith(str(d/"night")+"/"):
                yield int(p.name),"sampler"
        except OSError: continue

for controllers in (True,False):
    for pid,mode in owned():
        if (mode in ("run","repair"))==controllers:
            try: os.kill(pid,signal.SIGTERM)
            except ProcessLookupError: pass
    time.sleep(1)
for g in ("0123","4567"):
    query=["docker","ps","-aq","--filter","label=newtpf.overnight="+str(d/"night"/g)]
    ids=subprocess.check_output(query,text=True,timeout=15).split()
    if ids:
        subprocess.run(["docker","stop","-t","20",*ids],stdout=subprocess.DEVNULL,timeout=65)
    remain=subprocess.check_output(query,text=True,timeout=15).split()
    if remain:
        subprocess.run(["docker","rm","-f",*remain],check=True,stdout=subprocess.DEVNULL,timeout=45)
    if subprocess.check_output(query,text=True,timeout=15).strip(): raise SystemExit("Residual containers "+g)
if list(owned()): raise SystemExit("Controller/worker still exiting; refusing duplicate launch")
ns["wait_idle"]("01234567",90)
print("node7 已释放 | 384/384 与 separate PASS 保留")
PY
cp -p night.py "$D/night-before-ports-$(date +%s).py"
mv -f "$tmp" night.py
nohup bash night.sh 9>&- >>"$D/night-driver.log" 2>&1 </dev/null &
pid=$!
sleep 2
kill -0 "$pid" || { tail -4 "$D/night-driver.log"; exit 1; }
echo "PID=$pid | 0123:18070 4567:19070 | $D/night-driver.log"
