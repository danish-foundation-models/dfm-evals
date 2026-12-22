#!/usr/bin/env bash
set -euo pipefail

# Regenerate lumi/eval-runtime-requirements.txt against a PRIME dependency SIF.
#
# The unified LUMI image installs this file with `pip install --no-deps`, so it
# must pin every dfm-evals core package from uv.lock (for Python 3.12 on Linux)
# that the parent image lacks or ships at a different version. The GPU stack
# that extend_sif.sbatch freezes with constraints (torch, vllm, transformers,
# numpy, ...) is never pinned here; lock differences there are reported on
# stderr and the image build's `pip check` rejects any real incompatibility.
#
# Usage:
#   SIF=/path/to/prime-rl-deps-<tag>.sif lumi/generate_runtime_requirements.sh
#   SIF=... OUT=/tmp/reqs.txt lumi/generate_runtime_requirements.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SIF=${SIF:?set SIF to the PRIME dependency image the eval layer extends}
OUT=${OUT:-$SCRIPT_DIR/eval-runtime-requirements.txt}
UV=${UV:-uv}

[[ -f "$SIF" ]] || { echo "SIF not found: $SIF" >&2; exit 1; }
OUT_DIR=$(cd "$(dirname "$OUT")" && pwd)
OUT="$OUT_DIR/$(basename "$OUT")"

locked=$(mktemp)
trap 'rm -f "$locked"' EXIT

(cd "$REPO_ROOT" && "$UV" export --frozen --no-hashes --no-dev --no-emit-project \
  --no-header --no-annotate --python 3.12) \
  | grep -vE '^\s*(#|$)' > "$locked"

# Filter inside the image so markers are evaluated for its Python and platform.
singularity exec -B "$locked" -B "$OUT_DIR" -B "$REPO_ROOT" "$SIF" /opt/venv/bin/python - \
  "$locked" "$OUT" "$(basename "$SIF")" "$REPO_ROOT/pyproject.toml" <<'FILTER'
import importlib.metadata as md, json, os, re, subprocess, sys, tempfile, tomllib
from packaging.requirements import Requirement

locked_path, out_path, sif_name, pyproject_path = sys.argv[1:]
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
# Keep in sync with the constrained set in shared/build_containers/extend_sif.sbatch.
protected = {norm(p) for p in """torch torchvision torchaudio vllm flash_attn triton triton-rocm
    deepspeed megatron-core bitsandbytes trl amdsmi transformers numpy xformers tilelang
    setuptools datasets protobuf grpcio grpcio-reflection tokenizers compressed-tensors
    numba wandb wandb-workspaces amd-aiter causal-conv1d mamba-ssm""".split()}
installed = {norm(d.metadata["Name"]): d.version for d in md.distributions() if d.metadata["Name"]}

lock, missing = {}, []
for line in open(locked_path):
    req = Requirement(line.strip())
    if req.marker is not None and not req.marker.evaluate():
        continue
    spec = list(req.specifier)
    if req.url or len(spec) != 1 or spec[0].operator != "==":
        sys.exit(f"unsupported lock entry, extend this script: {line.strip()}")
    name = norm(req.name)
    lock[name] = (req.name, spec[0].version)
    if name not in installed:
        missing.append(f"{req.name}=={spec[0].version}")

# Pass 1: let pip satisfy dfm-evals' direct core dependencies. Packages the
# image lacks are constrained to their lock versions; installed packages stay
# unless a requirement forces a change. Lock entries that only older versions
# of installed packages needed (e.g. connect-python) are therefore not pinned.
tmp = tempfile.mkdtemp()
direct = tomllib.load(open(pyproject_path, "rb"))["project"]["dependencies"]
def dry_run(reqs, extra_constraints=()):
    cpath, rpath = os.path.join(tmp, "c.txt"), os.path.join(tmp, "report.json")
    constraints = [f"{k}=={installed[k]}" for k in sorted(protected) if k in installed]
    open(cpath, "w").write("\n".join([*constraints, *extra_constraints]) + "\n")
    subprocess.run([sys.executable, "-m", "pip", "install", "--dry-run", "--quiet",
                    "--upgrade-strategy", "only-if-needed", "-c", cpath, "--report", rpath, *reqs],
                   check=True, env={**os.environ, "PIP_DISABLE_PIP_VERSION_CHECK": "1"})
    return {norm(i["metadata"]["name"]): (i["metadata"]["name"], i["metadata"]["version"])
            for i in json.load(open(rpath))["install"]}

changes = dry_run(direct, missing)

# pip's dry run only checks requirements of the packages it installs, not of
# everything already in the image (e.g. vLLM's huggingface-hub floor), so check
# a candidate version against every installed distribution's requirements.
def blockers(key, version):
    out = []
    for d in md.distributions():
        owner = d.metadata["Name"]
        if not owner or norm(owner) in changes:
            continue
        for r in d.requires or []:
            req = Requirement(r)
            if norm(req.name) != key:
                continue
            if req.marker is not None and not req.marker.evaluate({"extra": ""}):
                continue
            if not req.specifier.contains(version, prereleases=True):
                out.append(f"{owner} requires {req}")
    return out

# Pass 2: pin every change to its uv.lock version when the image accepts it,
# otherwise to pip's own choice, and check that this exact set is consistent.
pins, notes = [], []
for key, (name, version) in sorted(changes.items()):
    if key in protected:
        sys.exit(f"pip wanted to change protected package {name}=={version}")
    if key in lock:
        lock_name, lock_version = lock[key]
        blocked = blockers(key, lock_version)
        if not blocked:
            name, version = lock_name, lock_version
        elif blockers(key, version):
            sys.exit(f"no acceptable {name}: lock {lock_version} blocked by {blocked}; pip chose {version}")
        else:
            notes.append(f"{name}=={version}: lock {lock_version} rejected ({'; '.join(blocked)})")
    else:
        notes.append(f"{name}=={version}: not in uv.lock (required by a dependency)")
    pins.append(f"{name}=={version}")
    if key in installed:
        notes.append(f"{name}: image {installed[key]} -> {version}")
extra = dry_run(pins, pins)
unexpected = sorted(set(extra) - set(changes))
if unexpected:
    sys.exit(f"lock-pinned set needs further changes, extend this script: {unexpected}")

with open(out_path, "w") as f:
    f.write("# Generated by lumi/generate_runtime_requirements.sh from uv.lock for\n")
    f.write(f"# Python 3.12 on Linux, filtered against {sif_name}.\n")
    f.write("# Install with --no-deps so the image's ROCm/Torch/vLLM stack remains authoritative.\n")
    f.write("\n".join(sorted(pins, key=str.lower)) + "\n")
print(f"wrote {len(pins)} pins to {out_path}", file=sys.stderr)
for n in notes:
    print(f"  {n}", file=sys.stderr)
FILTER
