#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
root=${LONG_DATA_DIR:-${WORK:-/workspace/models/wangzili/orthrus-eval-work}/data/long}
endpoint=${HF_ENDPOINT:-https://huggingface.co}
export LC_ALL=C
if [[ -n "${SSL_CERT_FILE:-}" && -z "${CURL_CA_BUNDLE:-}" ]]; then
    export CURL_CA_BUNDLE="$SSL_CERT_FILE"
fi
checksum=(sha256sum)
if ! command -v sha256sum >/dev/null; then checksum=(shasum -a 256); fi
valid() {
    [[ -f "$1" && $(wc -c < "$1") -eq "$size" ]] && [[ $("${checksum[@]}" "$1" | cut -d ' ' -f1) == "$hash" ]]
}
trap 'if [[ -n "${part:-}" ]]; then rm -f -- "$part"; fi' EXIT
while IFS=$'\t' read -r repo rev path size hash; do
    dest="$root/$repo/$rev/$path"
    if valid "$dest"; then echo "Verified $dest"; continue; fi
    mkdir -p "$(dirname "$dest")"
    part=$(mktemp "$dest.part.XXXXXXXX")
    echo "Fetching $repo/$path ($size bytes)"
    curl -q -fsSL --proto '=https' --retry 3 --connect-timeout 20 --max-time 1800 \
        "${endpoint%/}/datasets/$repo/resolve/$rev/$path?download=true" -o "$part"
    valid "$part" || { echo "Size or SHA256 mismatch for $path" >&2; exit 1; }
    mv -f -- "$part" "$dest"
    part=
    echo "Verified $dest"
done <long-sources.tsv
