#!/usr/bin/env bash
# Rebuild the model clones from models/<name>/: clone upstream, check out the pinned commit,
# apply upstream.patch and copy the overlay files on top. Weights/checkpoints still need the
# upstream download steps (see models/<name>/docs).
# Usage: tools/setup_models.sh [-d target_root] [model ...]   (default target: $HOME, all models)
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
source "$REPO/tools/models.conf"

ROOT="$HOME"
if [ "${1:-}" = "-d" ]; then ROOT="$2"; shift 2; fi

setup_one() {
    local name="$1" src="$REPO/models/$1" clone="$ROOT/${CLONE[$1]}"
    read -r url rev < "$src/UPSTREAM"
    if [ ! -d "$clone/.git" ]; then
        git clone "$url" "$clone"
    fi
    git -C "$clone" checkout -q "$rev"
    git -C "$clone" submodule update --init --recursive -q || true
    if [ -f "$src/upstream.patch" ]; then
        git -C "$clone" apply --whitespace=nowarn "$src/upstream.patch"
    fi
    [ -d "$src/overlay" ] && cp -a "$src/overlay/." "$clone/"
    echo "set up $name in $clone"
}

for m in "${@:-${MODELS[@]}}"; do setup_one "$m"; done
