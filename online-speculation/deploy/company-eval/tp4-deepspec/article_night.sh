#!/usr/bin/env bash
set -euo pipefail
D=/workspace/models/wangzili/orthrus-eval-work/article50-node8-RJyVM3
R=$D/tools-3f8396f
H=root@7.150.0.37
REV=3f8396f72017218b81830fa4b0490c4bee045ff7
cd "$(dirname "$0")"
case "$1" in
sync)
    [[ $(hostname -s) == node7 ]]
    files=(article_night.py article_night.sh eval_runtime.py newtpf_articles.py newtpf_node7.py
           newtpf_phase0.py newtpf_phase1.py newtpf_plan.py native_mtp.py cpu_layout.py
           ultimate-compat.py agentx-scheduler-metrics.py clean_v2.py)
    remote=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$H")
    dest=$("${remote[@]}" "test \"\$(hostname -s)\" = node8 && test \"\$(cat '$R/revision.txt')\" = '$REV' && mktemp -d '$R/.sync.XXXXXX'")
    tar -cf - "${files[@]}" | "${remote[@]}" "tar -xf - -C '$dest'"
    sha256sum "${files[@]}" | "${remote[@]}" "cd '$dest' && sha256sum -c - >/dev/null"
    "${remote[@]}" bash -s -- "$dest" "$R" "$D" "${files[@]}" <<'REMOTE'
set -eu
cd "$1"
target=$2/eval
lock=$3/.campaign.lock
shift 3
exec 9>"$lock"
flock -n 9
test -d "$target"
python3 -B -c 'import article_night'
bash -n article_night.sh
for name in "$@"; do mv -T "$name" "$target/$name"; done
rmdir "$PWD"
echo NODE8_REPLAY_SCRIPTS_OK
REMOTE
    ;;
bootstrap)
    [[ $(hostname -s) == node7 && $(ssh -o BatchMode=yes "$H" hostname -s) == node8 ]]
    T=$(mktemp -d /tmp/summary-tools.XXXXXX)
    mkdir -p "$T/pkg"/{source,eval}
    cp eval_runtime.py article_night.py newtpf_articles.py newtpf_node7.py article_night.sh "$T/pkg/eval/"
    git init -q "$T/repo"
    git -C "$T/repo" remote add fork https://github.com/wangzili121/Qwen3.8-27B.git
    git -C "$T/repo" -c http.version=HTTP/1.1 fetch -q --depth=1 fork refs/heads/feat/orthrus-tools-spec
    [[ $(git -C "$T/repo" rev-parse FETCH_HEAD) == "$REV" ]]
    git -C "$T/repo" archive "$REV:pypto-serving-qwen3.8-27B-tp4" serving configs run.sh pypto.pin launch_config.py |
        tar -xf - -C "$T/pkg/source"
    printf '%s\n' "$REV" > "$T/pkg/revision.txt"
    tar -C "$T/pkg" -czf "$T/package.tgz" .
    hash=$(sha256sum "$T/package.tgz" | cut -d' ' -f1)
    dest=$(ssh "$H" "mktemp -d '$D/.tools.XXXXXX'")
    scp -q "$T/package.tgz" "$H:$dest/"
    ssh "$H" bash -s -- "$D" "$dest" "$R" "$hash" <<'REMOTE'
set -euo pipefail
D=$1
cd "$2"
echo "$4  package.tgz" | sha256sum -c -
tar -xzf package.tgz
cp "$D/device_probe.py" .
cp "$D"/eval/{newtpf_phase0.py,newtpf_phase1.py,newtpf_plan.py,cpu_layout.py,native_mtp.py,ultimate-compat.py,agentx-scheduler-metrics.py} eval/
python3 -B -c 'import sys;sys.path.insert(0,"eval");import article_night'
test ! -e "$3"
mv -T "$2" "$3"
echo NODE8_TOOLS_SYNC_PASS "$3"
REMOTE
    ;;
replay)
    [[ $(hostname -s) == node8 ]]
    cd "$R/eval"
    test "$(cat ../revision.txt)" = "$REV"
    test -s "$D/verified.json"
    test -s "$R/latest.txt"
    umask 077
    log=$(mktemp "$R/replay-v2.XXXXXX.log")
    nohup python3 -B -u article_night.py replay >"$log" 2>&1 </dev/null &
    echo PID=$! "$log"
    ;;
start)
    [[ $(hostname -s) == node8 ]]
    cd "$R/eval"
    test "$(cat ../revision.txt)" = "$REV"
    test -s "$D/verified.json"
    old=$(cat "$D/latest-run.txt")
    [[ "$old" == "$D"/run-* && -d "$old" ]]
    for group in 0123 4567; do
        path=$old/$group
        printf '%s 旧摘要 %s/50\n' "$group" "$(find "$path/output" -name '*.summary.json' 2>/dev/null | wc -l)"
        ids=$(docker ps -q --filter "label=qwen38.deepspec.run=$path" --filter "name=^/newtpf500-articles-$group-[0-9]+$")
        if [[ -n "$ids" ]]; then docker stop -t 60 "$ids"; fi
    done
    for i in {1..60}; do
        if flock -n "$D/.campaign.lock" python3 -B -c 'import newtpf_phase0 as p; p.idle()' >/dev/null 2>&1; then
            echo '八卡空闲，旧任务锁已释放'
            log=$(mktemp "$R/driver.XXXXXX.log")
            printf '%s\n' "$log" > "$R/log-path.txt"
            nohup python3 -B -u article_night.py >"$log" 2>&1 </dev/null &
            echo PID=$! "$log"
            exit 0
        fi
        sleep 2
    done
    echo '旧任务未释放八卡或锁，未启动' >&2
    exit 1
    ;;
status)
    cd "$R/eval"
    python3 -B article_night.py status
    ;;
*) exit 2 ;;
esac
