#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BENCH_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
BASE_DIR=/pfs/lustref1/appl/local/laifs
source "$SCRIPT_DIR/laif_runtime.sh"

SIF=${SIF:-$(dfm_lumi_default_sif)}
COMMIT="$(git -C "$REPO_ROOT" rev-parse HEAD)"
METADATA_ROOT=${DFM_EVALS_METADATA_ROOT:-$BENCH_ROOT/.runtime/dfm-evals-metadata}
CACHE_ROOT=${DFM_EVALS_METADATA_CACHE_ROOT:-$BENCH_ROOT/.cache/dfm-evals-metadata}
TARGET="$METADATA_ROOT/$COMMIT"

[[ -f "$SIF" ]] || { echo "SIF not found: $SIF" >&2; exit 1; }
mkdir -p "$METADATA_ROOT" "$CACHE_ROOT/pip" "$CACHE_ROOT/tmp"

if [[ ! -d "$TARGET/dfm_evals-0.1.0.dist-info" ]]; then
  rm -rf "$TARGET"
  mkdir -p "$TARGET"
  singularity exec \
    -B "$REPO_ROOT:/workspace/dfm-evals" \
    -B "$METADATA_ROOT:$METADATA_ROOT" \
    -B "$CACHE_ROOT:$CACHE_ROOT" \
    "$SIF" \
    env PIP_CACHE_DIR="$CACHE_ROOT/pip" TMPDIR="$CACHE_ROOT/tmp" \
    python -m pip install \
      --no-deps \
      --no-build-isolation \
      --target "$TARGET" \
      /workspace/dfm-evals >&2
fi

printf 'export DFM_EVALS_METADATA_DIR=%q\n' "$TARGET"
printf 'export PYTHONPATH=%q:%q\n' "$REPO_ROOT" "$TARGET"
