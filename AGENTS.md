# AGENTS.md

## Purpose

`dfm-evals` owns evaluation tasks, scorers, suites, sandbox integration, and
evaluation launch code. It does not own training.

Read `/scratch/project_465002751/rasmus/AGENTS.md` before you use this file.

## Start work

```bash
cd /scratch/project_465002751/rasmus/dfm-evals
git status --short --branch
```

Read `README.md` for local evaluation. Read `lumi/README.md` for LUMI work.
Check the selected suite and task IDs before you submit a job.

## Local commands

Use uv and a scratch-backed cache:

```bash
export UV_CACHE_DIR=/scratch/project_465002751/rasmus/.cache/uv
export UV_PROJECT_ENVIRONMENT=/scratch/project_465002751/rasmus/.cache/venvs/dfm-evals
uv sync --group dev
uv run evals tasks
```

Run the smallest useful local evaluation or test:

```bash
uv run evals run <task> --model <model>
uv run pytest <relevant-test-path>
```

## LUMI runtime

Use this image:

```text
/scratch/project_465002751/shared/sif/lumi-posttrain-u24r72-t213-vllm028.sif
```

Run it without `--rocm` and without an overlay. Keep this checkout as live
source. The LUMI helper creates small package metadata for the Inspect entry
point. Live source must precede that metadata on `PYTHONPATH`.

Use this Hugging Face cache setting:

```bash
export HF_HOME=/scratch/project_465002751/.cache/huggingface
```

Put evaluation outputs under
`/scratch/project_465002751/rasmus/artifacts/evaluations`. Put runtime metadata
under `/scratch/project_465002751/rasmus/.runtime`. Put caches under the bench
`.cache/` directory. Do not put heavy state in `$HOME`.

## Submit a suite

Dry-run first:

```bash
./lumi/submit.sh \
  --model <model-id-or-path> \
  --suite <suite> \
  --limit 10 \
  --dry-run
```

Remove `--dry-run` only after you inspect the command, output paths, and model
settings.

The supported LUMI path is `lumi/submit.sh` plus `lumi/run_suite.sbatch`.
Tournament, EuroEval, historical smoke, COMET maintenance, and old overlay
launchers are not part of the active LUMI path. Do not use them until they use
the same direct-SIF and live-source contract.

## Image dependencies

`lumi/eval-runtime-requirements.txt` pins the core eval dependencies.
`lumi/eval-runtime-extras.txt` pins optional integrations. Preserve the ROCm,
Torch, Triton, vLLM, Transformers, Datasets, and NumPy versions in the image.
Do not install CUDA wheels from `uv.lock` into the LUMI image.

Run this check after an image or eval dependency change:

```bash
SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r72-t213-vllm028.sif \
  ./lumi/check_sif_runtime.sh
```

The check must import the optional integrations. `pip check` alone cannot find
all API-level incompatibilities.

## Code and tests

Keep task-specific code with the task. Put shared scorer or registry behavior
in the existing shared modules. Let unexpected errors propagate. Catch errors
only for intentional retries or fault tolerance.

Use focused tests. Run `uv run evals tasks` after a registry change. Run
`bash -n` after a shell-launcher change. Run `git diff --check` before handoff.

## Maintain instructions

When an evaluation workflow fails and you fix it, update this file,
`README.md`, `lumi/README.md`, or the relevant workflow documentation in the
same change. Update a relevant skill if one exists. Record the constraint or
check that prevents the failure.

If an instruction is wrong, verify the actual behavior with code or a small
test. Then correct the instruction. Do not leave a known-bad command in the
active usage path.
