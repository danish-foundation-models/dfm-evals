#!/usr/bin/env bash

dfm_lumi_base_sif() {
  # Kept as a compatibility alias for older helper scripts.
  dfm_lumi_default_sif
}

dfm_lumi_default_sif() {
  printf '%s\n' "/scratch/project_465002751/shared/sif/lumi-posttrain-u24r72-t213-vllm028.sif"
}

dfm_lumi_legacy_overlay_dir() {
  local candidate
  for candidate in \
    "$REPO_ROOT/../.runtime/dfm-evals" \
    "$REPO_ROOT/overlay_vllm_minimal"
  do
    if [[ -d "$candidate/venv/vllm-min" ]]; then
      (cd "$candidate" && pwd)
      return
    fi
  done
  printf '%s\n' "$REPO_ROOT/../.runtime/dfm-evals"
}

dfm_lumi_default_gpu_mode() {
  local sif="${1:-}"
  case "$sif" in
    *u24r72-t213*|\
    *u24r71*|\
    *u24r70f21m50t210-20260513_121430*|\
    *u24r70f21m50t210-20260415_130625*)
      printf '%s\n' none
      ;;
    *)
      printf '%s\n' rocm
      ;;
  esac
}

dfm_lumi_init_gpu_args() {
  SINGULARITY_GPU_ARGS=()
  case "$SINGULARITY_GPU_MODE" in
    rocm)
      SINGULARITY_GPU_ARGS=(--rocm)
      ;;
    none|"")
      ;;
    *)
      die "unsupported SINGULARITY_GPU_MODE=$SINGULARITY_GPU_MODE (expected rocm or none)"
      ;;
  esac
}
