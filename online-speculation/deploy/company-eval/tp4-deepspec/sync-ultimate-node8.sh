#!/usr/bin/env bash
# Copy the pinned immutable sources and eval checkout from node7; no accelerators used.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ $(hostname -s) == node7 ]] || { echo 'Run on node7'; exit 2; }
export WORK=${WORK:-/workspace/models/wangzili/orthrus-eval-work}
export BENCH_STATE="$WORK/tp4-deepspec"
export CORE_ULTIMATE=1 CORE_PR28=1 CORE_ULTIMATE_REV=1a5426883d7820c0ebd17d40c92b8218718e0e89
unset CORE_PR28_AGENTX_PREFIX_FIX CORE_PR28_AGENTX_NEXT_REV PYPTO_REPO PYPTO_REV
source ./pins.sh
remote=${NODE8_SSH:-root@7.150.0.37}
state="$WORK/tp4-ultimate-node8"
source_root=$(git rev-parse --show-toplevel)
eval_rev=$(git rev-parse HEAD)
eval_path="$WORK/eval-ultimate-$eval_rev"
[[ $(ssh -o BatchMode=yes "$remote" hostname -s) == node8 ]]
ssh "$remote" "mkdir -p '$state' '$eval_path' '$WORK/results' '$WORK/ultimate-fixtures'"
for rev in "$CORE_SOURCE_REV" "$PR28_SOURCE_REV"; do
    repo="$BENCH_STATE/serving-$rev"
    # Only prepare missing source using node7 credentials, sharing the official startup lock.
    (
        flock -w 300 6
        mkdir -p "$repo"
        [[ -d "$repo/.git" ]] || git init -q "$repo"
        if ! git -C "$repo" cat-file -e "$rev^{commit}" 2>/dev/null; then
            git -C "$repo" -c http.version=HTTP/1.1 fetch --depth 1 "$PYPTO_URL" "$rev"
        fi
        if [[ $(git -C "$repo" rev-parse HEAD 2>/dev/null || true) != "$rev" ]]; then
            git -C "$repo" checkout -q --detach "$rev"
        fi
        git -C "$repo" diff --quiet HEAD -- "$PYPTO_SUBDIR"
        [[ $(cat "$repo/$PYPTO_SUBDIR/pypto.pin") == "$PYPTO_CORE_PIN" ]]
    ) 6>"$BENCH_STATE/final-1a54268-source.lock"
    target="$state/serving-$rev"
    if ! ssh "$remote" "test \"\$(git -C '$target' rev-parse HEAD 2>/dev/null)\" = '$rev' && git -C '$target' diff --quiet HEAD -- '$PYPTO_SUBDIR'"; then
        ssh "$remote" "mkdir -p '$target'; test -d '$target/.git' || git init -q '$target'"
        rsync -a --partial --exclude='/.git/config' --exclude='/.git/config.worktree' --exclude='/.git/FETCH_HEAD' \
            "$repo/" "$remote:$target/"
    fi
    ssh "$remote" "test \"\$(git -C '$target' rev-parse HEAD)\" = '$rev' && git -C '$target' diff --quiet HEAD -- '$PYPTO_SUBDIR'"
    echo "Verified node8 serving $rev"
done
rsync -a --checksum "$HEAD_CONVERTER_DIR" "$BENCH_STATE/pypto-image" "$remote:$state/"
image=$(docker image inspect --format '{{.Id}}' "$(cat "$BENCH_STATE/pypto-image")")
ssh "$remote" "test \"\$(docker image inspect --format '{{.Id}}' '$image')\" = '$image'"
# Preserve the existing fixture SHA manifest and copy only changed bytes.
python3 ultimate-fixtures.py "$WORK/ultimate-fixtures" --seal
rsync -a --checksum "$WORK/ultimate-fixtures/" "$remote:$WORK/ultimate-fixtures/"
rsync -a --partial --exclude='/.git/' --exclude='__pycache__/' "$source_root/" "$remote:$eval_path/"
script_dir="$eval_path/online-speculation/deploy/company-eval/tp4-deepspec"
ssh "$remote" "cd '$script_dir' && python3 ultimate-fixtures.py '$WORK/ultimate-fixtures' --verify && printf '%s\n' '$image' > '$state/pypto-image' && printf '%s\n' '$script_dir' > '$WORK/results/latest-ultimate-node8-1a54268-eval.txt'"
echo NODE8_SOURCE_SYNC_PASS
