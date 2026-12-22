"""Pinned BF16 TP8/EP8 Super profile; no speculative/MTP or replay approximation."""
import json
import os
from pathlib import Path
import sys


def configure_server():
    import importlib
    import sitecustomize
    expected_source = Path(os.environ["VLLM_SRC_OVERRIDE"]).resolve()
    origins = {}
    for name, relative in sitecustomize.overrides.items():
        module = importlib.import_module(name)
        origins[name] = module.__file__
        if Path(module.__file__).resolve() != expected_source / relative:
            raise RuntimeError(f"Super override not active: {name}: {module.__file__}")
    print("Super verified source overrides: " + json.dumps(origins), flush=True)
    import vllm
    import aiter
    import torch
    expected = Path(os.environ["NEMOTRON_EVAL_LAYER_SITE"]).resolve()
    native = os.environ.get("NEMOTRON_REFERENCE_RUNTIME") == "1"
    for module in (vllm, aiter):
        target = Path("/opt/venv/lib/python3.12/site-packages") if native and module is vllm else expected
        if not Path(module.__file__).resolve().is_relative_to(target):
            raise RuntimeError(f"Optimized Super loaded wrong module: {module.__file__}")
    if "2.11" not in torch.__version__:
        raise RuntimeError("Super profile requires validated Torch 2.11")
    if ("--enforce-eager" in sys.argv and not os.environ.get("NEMOTRON_LAYER_TRACE")) or "--speculative-config" in sys.argv:
        raise RuntimeError("Unvalidated execution mode for optimized Super")
    for flag, expected_value in (("--tensor-parallel-size", "8"), ("--data-parallel-size", "1")):
        if flag not in sys.argv or sys.argv[sys.argv.index(flag) + 1] != expected_value:
            raise RuntimeError("Super profile requires TP8/DP1/EP8")
    if "--safetensors-load-strategy" in sys.argv:
        sys.argv[sys.argv.index("--safetensors-load-strategy")+1] = "prefetch"
    sys.argv.extend(["--worker-cls", "dfm_evals.nemotron_worker.VerifiedSuperWorker", "--trust-remote-code", "--enable-expert-parallel", "--enable-prefix-caching",
                     "--all2all-backend", "allgather_reducescatter", "--language-model-only",
                     "--max-num-batched-tokens", "32768", "--max-num-seqs", "8",
                     "--block-size", "2048", "--mamba-block-size", "1024", "--mamba-ssm-cache-dtype", "float32"])
    if os.environ.get("NEMOTRON_DISABLE_CUSTOM_AR", "1") != "0":
        sys.argv.append("--disable-custom-all-reduce")
    if os.environ.get("NEMOTRON_LAYER_TRACE"):
        sys.argv[sys.argv.index("--worker-cls")+1] = "super_trace_worker.TraceSuperWorker"
        sys.argv.append("--enforce-eager")
    print("Super optimized profile: " + json.dumps({"vllm": vllm.__file__, "aiter": aiter.__file__, "tp":8, "ep":8, "max_num_seqs":8, "mtp":False}), flush=True)
