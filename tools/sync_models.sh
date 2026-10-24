#!/usr/bin/env bash
# Export the local work done inside the upstream model clones into this repo (models/<name>/).
# The clones stay the source of truth: edit there, run this before committing.
# Usage: tools/sync_models.sh [model ...]   (default: all)
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
source "$REPO/tools/models.conf"

# paths (relative to the clone) that are outputs, downloads or weights, not own work
SKIP='^(output|checkpoints|models|dataset|tracks)/|(^|/)__pycache__/|\.(pyc|mp4|pth|tar|ckpt|pt|npz|npy|pkl|torchscript)$'

sync_one() {
    local name="$1" clone="$HOME/${CLONE[$1]}" parent="$HOME/${PARENT[$1]}" dst="$REPO/models/$1"
    [ -d "$clone/.git" ] || { echo "skip $name: $clone not found"; return; }
    mkdir -p "$dst"

    printf '%s %s\n' "$(git -C "$clone" remote get-url origin)" "$(git -C "$clone" rev-parse HEAD)" > "$dst/UPSTREAM"
    git -C "$clone" diff --binary HEAD > "$dst/upstream.patch"
    [ -s "$dst/upstream.patch" ] || rm -f "$dst/upstream.patch"

    # own (untracked) files, minus large outputs/weights; .md notes are kept wherever they live
    rm -rf "$dst/overlay"
    { git -C "$clone" ls-files --others --exclude-standard | grep -Ev "$SKIP" || true
      git -C "$clone" ls-files --others --exclude-standard -- '*.md'; } \
        | sort -u | rsync -a --files-from=- "$clone/" "$dst/overlay/"

    # notes and setup files next to the clone
    rm -rf "$dst/docs" "$dst/setup"
    [ "$parent" = "$clone" ] && { echo "synced $name"; return; }
    find "$parent" -maxdepth 1 -name '*.md' -exec install -Dm644 -t "$dst/docs" {} +
    if [ -d "$parent/setup" ]; then
        find "$parent/setup" -maxdepth 1 -type f \( -name '*.txt' -o -name '*.py' -o -name '*.md' -o -name '*.sh' \) \
            -exec install -Dm644 -t "$dst/setup" {} +
    fi
    echo "synced $name"
}

for m in "${@:-${MODELS[@]}}"; do sync_one "$m"; done
