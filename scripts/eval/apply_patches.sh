#!/usr/bin/env bash
# Apply patches/*.diff to a LAPA checkout at commit 46aca51 (SimplerEnv is vendored under LAPA/SimplerEnv). Idempotent.
#   bash scripts/eval/apply_patches.sh /path/to/LAPA
set -euo pipefail
PATCHES="$(cd "$(dirname "$0")" && pwd)/patches"
cd "${1:?usage: apply_patches.sh /path/to/LAPA}"
for p in "$PATCHES"/*.diff; do
  if git apply --reverse --check "$p" 2>/dev/null; then
    echo "already applied: $(basename "$p")"
  else
    git apply "$p" && echo "applied: $(basename "$p")"
  fi
done
