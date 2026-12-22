#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BASE_DIR=/pfs/lustref1/appl/local/laifs
source "$SCRIPT_DIR/laif_runtime.sh"

SIF=${SIF:-$(dfm_lumi_default_sif)}
[[ -f "$SIF" ]] || { echo "SIF not found: $SIF" >&2; exit 1; }

singularity exec -B "$REPO_ROOT:/workspace/dfm-evals" "$SIF" python - <<'PY'
import importlib
import importlib.metadata
from pathlib import Path

missing = []
overrides = []
requirements = Path(
    "/workspace/dfm-evals/lumi/eval-runtime-requirements.txt"
).read_text().splitlines()
extras = Path(
    "/workspace/dfm-evals/lumi/eval-runtime-extras.txt"
).read_text().splitlines()
for line in requirements + extras:
    line = line.strip()
    if not line or line.startswith("#") or "==" not in line:
        continue
    distribution, expected = line.split("==", 1)
    try:
        version = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        version = "MISSING"
        missing.append(distribution)
    else:
        if version != expected:
            overrides.append(f"{distribution}: {version} -> {expected}")
    print(f"{distribution}: {version} (required {expected})")

runtime_errors = []
for module in (
    "inspect_ai",
    "inspect_evals",
    "inspect_harbor",
    "inspect_sandboxes",
    "instruction_following_eval",
    "langid",
):
    try:
        importlib.import_module(module)
    except Exception as exc:
        runtime_errors.append(f"{module}: {type(exc).__name__}: {exc}")

# PRIME-RL imports wandb before its vendored top-level wandb_gql module.
importlib.import_module("wandb")
try:
    importlib.import_module("wandb_gql")
except Exception as exc:
    runtime_errors.append(f"wandb_gql: {type(exc).__name__}: {exc}")

if importlib.metadata.version("wandb") != "0.27.0":
    overrides.append(
        f"wandb: {importlib.metadata.version('wandb')} -> 0.27.0"
    )

try:
    importlib.metadata.version("trl")
except importlib.metadata.PackageNotFoundError:
    pass
else:
    runtime_errors.append("trl: must be absent from the unified runtime")

if missing or overrides or runtime_errors:
    print()
    print("This unified SIF is not a complete dfm-evals runtime.")
    print("Rebuild the unified LUMI post-training SIF with the pinned eval requirements.")
    print("Missing distributions: " + ", ".join(missing))
    print("Compatibility overrides:")
    for override in overrides:
        print("  " + override)
    print("Runtime import errors:")
    for error in runtime_errors:
        print("  " + error)
    raise SystemExit(2)
PY
