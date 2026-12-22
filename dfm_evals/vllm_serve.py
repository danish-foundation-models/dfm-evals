from __future__ import annotations

import json
import os
from pathlib import Path
import sys

from dfm_evals.vllm_qwen35_text_only import apply_qwen35_text_only_patch
from dfm_evals.vllm_patches import apply_runtime_thread_safety_patches


def apply_ministral3_config_patch() -> list[str]:
    try:
        from transformers import AutoConfig, MistralConfig
        try:
            from transformers.models.ministral3.configuration_ministral3 import (
                Ministral3Config,
            )
        except Exception:  # noqa: BLE001
            class Ministral3Config(MistralConfig):
                model_type = "ministral3"

        try:
            AutoConfig.register("ministral3", Ministral3Config, exist_ok=True)
        except TypeError:
            AutoConfig.register("ministral3", Ministral3Config)
    except Exception as exc:  # noqa: BLE001
        return [f"ministral3_config_patch_failed:{type(exc).__name__}"]
    return ["ministral3_config"]


def validate_prefix_sink_runtime() -> None:
    expected = os.environ.get("DFM_EVALS_PREFIX_SINK_TOKENS")
    if expected is None:
        return
    import vllm
    from vllm.v1.kv_cache_interface import SlidingWindowSpec

    source = Path(os.environ["DFM_EVALS_VLLM_SOURCE"]).resolve()
    if not Path(vllm.__file__).resolve().is_relative_to(source):
        raise RuntimeError("Sink evaluation did not load the requested vLLM source")
    if "prefix_sink_tokens" not in SlidingWindowSpec.__dataclass_fields__:
        raise RuntimeError("Sink evaluation requires the prefix-KV cache patch")
    config = json.loads((Path(os.environ["MODEL_TAG"]) / "config.json").read_text())
    if config.get("prefix_sink_tokens") != int(expected):
        raise RuntimeError("Exported checkpoint does not preserve the requested prefix sinks")


def main() -> None:
    if os.environ.get("DFM_EVALS_SERVER_PROFILE") == "nemotron-super-optimized-v1":
        from dfm_evals.vllm_nemotron_super import configure_server
        configure_server()
    validate_prefix_sink_runtime()
    applied = apply_runtime_thread_safety_patches()
    applied.extend(apply_qwen35_text_only_patch())
    applied.extend(apply_ministral3_config_patch())
    print(
        "dfm_evals runtime patches: " + ", ".join(applied),
        file=sys.stderr,
        flush=True,
    )

    from vllm.entrypoints.cli.main import main as vllm_main

    vllm_main()


if __name__ == "__main__":
    main()
