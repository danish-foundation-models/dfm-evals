from __future__ import annotations

import copy
import re
import threading
from collections.abc import Sequence
from functools import wraps
from typing import Any

_INSTANCE_LOCK_ATTR = "_dfm_evals_thread_safe_lock"
_PATCH_LOCK = threading.Lock()
_SHARED_LOCKS: dict[int, threading.RLock] = {}


def apply_instance_method_rlock_patch(
    target_cls: type,
    method_names: Sequence[str],
) -> None:
    patch_flag = "_dfm_evals_instance_method_rlock_patch"
    if getattr(target_cls, patch_flag, False):
        return

    def get_lock_target(instance: Any) -> Any:
        backend = getattr(instance, "_tokenizer", None)
        if backend is not None:
            return backend
        return instance

    def get_instance_lock(instance: Any) -> threading.RLock:
        lock_target = get_lock_target(instance)
        if lock_target is instance:
            lock = getattr(instance, _INSTANCE_LOCK_ATTR, None)
            if lock is not None:
                return lock

        lock = _SHARED_LOCKS.get(id(lock_target))
        if lock is not None:
            return lock

        with _PATCH_LOCK:
            lock = _SHARED_LOCKS.get(id(lock_target))
            if lock is None:
                lock = threading.RLock()
                _SHARED_LOCKS[id(lock_target)] = lock

            if lock_target is instance:
                setattr(instance, _INSTANCE_LOCK_ATTR, lock)
            return lock

    for method_name in method_names:
        original = getattr(target_cls, method_name, None)
        if original is None or not callable(original):
            continue

        @wraps(original)
        def wrapped(
            self: Any,
            *args: Any,
            __original: Any = original,
            **kwargs: Any,
        ) -> Any:
            with get_instance_lock(self):
                return __original(self, *args, **kwargs)

        setattr(target_cls, method_name, wrapped)

    setattr(target_cls, patch_flag, True)


def apply_fast_tokenizer_thread_safety_patch(fast_tokenizer_cls: type) -> None:
    apply_instance_method_rlock_patch(
        fast_tokenizer_cls,
        method_names=(
            "__call__",
            "encode",
            "encode_plus",
            "batch_encode_plus",
            "_batch_encode_plus",
            "set_truncation_and_padding",
            "decode",
            "batch_decode",
        ),
    )


def monkey_patch_fast_tokenizer_thread_safety() -> None:
    from transformers.tokenization_utils_fast import PreTrainedTokenizerFast

    apply_fast_tokenizer_thread_safety_patch(PreTrainedTokenizerFast)


def apply_hermes_tool_parser_thread_safety_patch(
    hermes_parser_cls: type | None = None,
    tool_parser_cls: type | None = None,
    mistral_tokenizer_cls: type | None = None,
) -> None:
    if hermes_parser_cls is None or tool_parser_cls is None or mistral_tokenizer_cls is None:
        from vllm.transformers_utils.tokenizers.mistral import MistralTokenizer
        from vllm.tool_parsers.abstract_tool_parser import ToolParser
        from vllm.tool_parsers.hermes_tool_parser import Hermes2ProToolParser

        hermes_parser_cls = Hermes2ProToolParser
        tool_parser_cls = ToolParser
        mistral_tokenizer_cls = MistralTokenizer

    patch_flag = "_dfm_evals_hermes_thread_safety_patch"
    if getattr(hermes_parser_cls, patch_flag, False):
        return

    original = hermes_parser_cls.__init__
    lock = threading.RLock()
    cache_by_tokenizer: dict[int, dict[str, Any]] = {}
    cached_attrs = (
        "tool_call_start_token",
        "tool_call_end_token",
        "tool_call_start_token_ids",
        "tool_call_end_token_ids",
        "tool_call_start_token_array",
        "tool_call_end_token_array",
    )

    def tokenizer_backend(tokenizer: Any) -> Any:
        if isinstance(tokenizer, mistral_tokenizer_cls):
            return tokenizer.tokenizer
        return tokenizer

    @wraps(original)
    def wrapped_init(self: Any, tokenizer: Any, *args: Any, **kwargs: Any) -> None:
        backend = tokenizer_backend(tokenizer)
        cache_key = id(backend)
        with lock:
            cached = cache_by_tokenizer.get(cache_key)
            if cached is None:
                original(self, tokenizer, *args, **kwargs)
                cache_by_tokenizer[cache_key] = {
                    attr: copy.deepcopy(getattr(self, attr))
                    for attr in cached_attrs
                    if hasattr(self, attr)
                }
                return

            try:
                tool_parser_cls.__init__(self, tokenizer, *args, **kwargs)
            except TypeError:
                tool_parser_cls.__init__(self, tokenizer)
            if isinstance(tokenizer, mistral_tokenizer_cls):
                self.model_tokenizer = backend

            self.current_tool_name_sent = False
            self.prev_tool_call_arr = []
            self.current_tool_id = -1
            self.streamed_args_for_tool = []
            for attr, value in cached.items():
                setattr(self, attr, copy.deepcopy(value))
            self.buffered_delta_text = ""

    hermes_parser_cls.__init__ = wrapped_init
    setattr(hermes_parser_cls, patch_flag, True)


def apply_runtime_thread_safety_patches() -> list[str]:
    monkey_patch_fast_tokenizer_thread_safety()
    applied = [
        "transformers-fast-tokenizer",
    ]
    applied.extend(apply_qwen_reasoning_tool_call_content_patch())
    return applied


def _extract_tagged_blocks(text: str | None, start_tag: str, end_tag: str) -> str | None:
    if not text or start_tag not in text:
        return None

    pattern = re.compile(
        f"{re.escape(start_tag)}.*?{re.escape(end_tag)}",
        re.DOTALL,
    )
    blocks = [match.group(0) for match in pattern.finditer(text)]
    last_end = 0
    if blocks:
        matches = list(pattern.finditer(text))
        last_end = matches[-1].end()

    trailing_start = text.find(start_tag, last_end)
    if trailing_start != -1:
        blocks.append(text[trailing_start:])

    if not blocks:
        return text[text.find(start_tag):]
    return "\n".join(blocks)


def _extract_qwen_tool_content(
    text: str | None,
    tool_call_start_tag: str = "<tool_call>",
    tool_call_end_tag: str = "</tool_call>",
) -> str | None:
    tool_call_content = _extract_tagged_blocks(
        text,
        tool_call_start_tag,
        tool_call_end_tag,
    )
    if tool_call_content:
        return tool_call_content

    return _extract_tagged_blocks(text, "<function=", "</function>")


def apply_qwen_reasoning_tool_call_content_patch() -> list[str]:
    from importlib.util import find_spec

    # vLLM 0.24 uses the parser engine adapter; the legacy patch does not apply.
    if find_spec("vllm.reasoning.qwen3_reasoning_parser") is None:
        return []
    from vllm.reasoning.qwen3_reasoning_parser import Qwen3ReasoningParser

    patch_flag = "_dfm_evals_reasoning_tool_call_content_patch"
    if getattr(Qwen3ReasoningParser, patch_flag, False):
        return []

    original = Qwen3ReasoningParser.extract_reasoning

    @wraps(original)
    def extract_reasoning_with_tool_content(
        self: Any,
        model_output: str,
        request: Any,
    ) -> tuple[str | None, str | None]:
        reasoning, content = original(self, model_output, request)
        if not getattr(request, "tools", None):
            return reasoning, content

        start_tag = getattr(self, "_tool_call_tag", "<tool_call>")
        end_tag = getattr(self, "_tool_call_end_tag", "</tool_call>")
        if content and (start_tag in content or "<function=" in content):
            return reasoning, content

        tool_content = _extract_qwen_tool_content(reasoning, start_tag, end_tag)
        if not tool_content:
            return reasoning, content

        if content:
            content = f"{tool_content}\n{content}"
        else:
            content = tool_content
        return reasoning, content

    Qwen3ReasoningParser.extract_reasoning = extract_reasoning_with_tool_content
    setattr(Qwen3ReasoningParser, patch_flag, True)
    return ["qwen-reasoning-tool-call-content"]
