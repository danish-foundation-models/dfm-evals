#!/usr/bin/env python3
"""Measure streamed long-context completions against an OpenAI-compatible server."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import aiohttp


@dataclass
class RequestResult:
    stage: str
    request_id: int
    concurrency: int
    input_tokens: int
    requested_output_tokens: int
    prompt_tokens: int
    completion_tokens: int
    status: int
    success: bool
    error: str | None
    latency_s: float
    ttft_s: float | None
    tpot_s: float | None
    output_tokens_per_s: float


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    weight = index - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def summarize(stage: str, concurrency: int, results: list[RequestResult], elapsed_s: float) -> dict[str, Any]:
    successful = [result for result in results if result.success]
    latencies = [result.latency_s for result in successful]
    ttfts = [result.ttft_s for result in successful if result.ttft_s is not None]
    tpots = [result.tpot_s for result in successful if result.tpot_s is not None]
    prompt_tokens = sum(result.prompt_tokens for result in successful)
    completion_tokens = sum(result.completion_tokens for result in successful)
    return {
        "stage": stage,
        "concurrency": concurrency,
        "requests": len(results),
        "successful_requests": len(successful),
        "failed_requests": len(results) - len(successful),
        "elapsed_s": elapsed_s,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prompt_tokens_per_s": prompt_tokens / elapsed_s if elapsed_s else 0.0,
        "completion_tokens_per_s": completion_tokens / elapsed_s if elapsed_s else 0.0,
        "total_tokens_per_s": (prompt_tokens + completion_tokens) / elapsed_s if elapsed_s else 0.0,
        "latency_mean_s": statistics.fmean(latencies) if latencies else None,
        "latency_p50_s": percentile(latencies, 0.50),
        "latency_p95_s": percentile(latencies, 0.95),
        "ttft_mean_s": statistics.fmean(ttfts) if ttfts else None,
        "ttft_p50_s": percentile(ttfts, 0.50),
        "ttft_p95_s": percentile(ttfts, 0.95),
        "tpot_mean_s": statistics.fmean(tpots) if tpots else None,
        "tpot_p50_s": percentile(tpots, 0.50),
        "tpot_p95_s": percentile(tpots, 0.95),
    }


def make_prompt(
    input_tokens: int,
    stage_salt: int,
    request_id: int,
    prompt_corpus: list[list[int]] | None,
    prompt_seed: int,
) -> list[int]:
    if prompt_corpus:
        rng = random.Random(prompt_seed + stage_salt * 1_000_003 + request_id)
        prompt: list[int] = []
        order = list(range(len(prompt_corpus)))
        cycle = 0
        while len(prompt) < input_tokens:
            rng.shuffle(order)
            for corpus_index in order:
                source = prompt_corpus[corpus_index]
                offset = (
                    prompt_seed * 257
                    + stage_salt * 67
                    + request_id * 17
                    + cycle * 13
                ) % len(source)
                prompt.extend(source[offset:])
                prompt.extend(source[:offset])
                if len(prompt) >= input_tokens:
                    break
            cycle += 1
        return prompt[:input_tokens]

    # Differ in the first token so prefix-cache block hashes cannot be shared across
    # requests or stages. The remaining token is an ordinary vocabulary id.
    unique_token = 1000 + ((prompt_seed * 1009 + stage_salt * 257 + request_id) % 100_000)
    return [unique_token] + [42] * (input_tokens - 1)


async def run_request(
    session: aiohttp.ClientSession,
    *,
    url: str,
    model: str,
    stage: str,
    stage_salt: int,
    request_id: int,
    concurrency: int,
    input_tokens: int,
    output_tokens: int,
    prompt_corpus: list[list[int]] | None,
    prompt_seed: int,
) -> RequestResult:
    payload = {
        "model": model,
        "prompt": make_prompt(
            input_tokens,
            stage_salt,
            request_id,
            prompt_corpus,
            prompt_seed,
        ),
        "max_tokens": output_tokens,
        "min_tokens": output_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "add_special_tokens": False,
        "stream": True,
        "stream_options": {"include_usage": True},
        "seed": request_id,
    }
    started = time.perf_counter()
    first_token_at: float | None = None
    last_token_at: float | None = None
    stream_events = 0
    prompt_tokens = input_tokens
    completion_tokens = 0
    status = 0
    error: str | None = None

    try:
        async with session.post(url, json=payload) as response:
            status = response.status
            if response.status != 200:
                error = await response.text()
            else:
                buffer = ""
                async for chunk in response.content.iter_any():
                    buffer += chunk.decode("utf-8")
                    while "\n\n" in buffer:
                        event, buffer = buffer.split("\n\n", 1)
                        for line in event.splitlines():
                            if not line.startswith("data:"):
                                continue
                            data = line[5:].strip()
                            if not data or data == "[DONE]":
                                continue
                            message = json.loads(data)
                            usage = message.get("usage")
                            if usage:
                                prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                                completion_tokens = int(usage.get("completion_tokens", completion_tokens))
                            choices = message.get("choices") or []
                            if choices:
                                now = time.perf_counter()
                                if first_token_at is None:
                                    first_token_at = now
                                last_token_at = now
                                stream_events += 1
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    finished = time.perf_counter()
    latency = finished - started
    if completion_tokens == 0 and error is None:
        completion_tokens = stream_events
    ttft = first_token_at - started if first_token_at is not None else None
    tpot = None
    if first_token_at is not None and last_token_at is not None and completion_tokens > 1:
        tpot = (last_token_at - first_token_at) / (completion_tokens - 1)
    success = status == 200 and error is None and completion_tokens == output_tokens
    return RequestResult(
        stage=stage,
        request_id=request_id,
        concurrency=concurrency,
        input_tokens=input_tokens,
        requested_output_tokens=output_tokens,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        status=status,
        success=success,
        error=error,
        latency_s=latency,
        ttft_s=ttft,
        tpot_s=tpot,
        output_tokens_per_s=completion_tokens / latency if latency else 0.0,
    )


async def save_metrics(session: aiohttp.ClientSession, metrics_url: str, path: Path) -> None:
    async with session.get(metrics_url) as response:
        path.write_text(await response.text())


async def main_async(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prompt_corpus = None
    if args.prompt_corpus is not None:
        prompt_payload = json.loads(args.prompt_corpus.read_text())
        prompt_corpus = prompt_payload["sequences"]
        if not prompt_corpus or any(not sequence for sequence in prompt_corpus):
            raise ValueError("prompt corpus must contain non-empty token sequences")
    (args.output_dir / "prompt_config.json").write_text(
        json.dumps(
            {
                "prompt_corpus": str(args.prompt_corpus)
                if args.prompt_corpus is not None
                else None,
                "prompt_seed": args.prompt_seed,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    timeout = aiohttp.ClientTimeout(total=args.timeout_s, connect=120)
    connector = aiohttp.TCPConnector(limit=0, ttl_dns_cache=300)
    summaries: list[dict[str, Any]] = []

    async with aiohttp.ClientSession(timeout=timeout, connector=connector,
            headers={"Authorization": "Bearer " + os.environ.get("VLLM_API_KEY", "EMPTY")}) as session:
        model_response = await session.get(f"{args.base_url}/v1/models")
        model_response.raise_for_status()
        model_payload = await model_response.json()
        model = args.model or model_payload["data"][0]["id"]

        warmup = await run_request(
            session,
            url=f"{args.base_url}/v1/completions",
            model=model,
            stage="warmup",
            stage_salt=0,
            request_id=0,
            concurrency=1,
            input_tokens=args.warmup_input_tokens,
            output_tokens=args.warmup_output_tokens,
            prompt_corpus=prompt_corpus,
            prompt_seed=args.prompt_seed,
        )
        (args.output_dir / "warmup.json").write_text(json.dumps(asdict(warmup), indent=2) + "\n")
        if not warmup.success:
            raise RuntimeError(f"warmup failed: {warmup}")

        for stage_index, concurrency in enumerate(args.concurrency, start=1):
            stage = f"long128k_c{concurrency}"
            await save_metrics(
                session,
                f"{args.base_url}/metrics",
                args.output_dir / f"{stage}_metrics_before.prom",
            )
            started = time.perf_counter()
            results = await asyncio.gather(
                *[
                    run_request(
                        session,
                        url=f"{args.base_url}/v1/completions",
                        model=model,
                        stage=stage,
                        stage_salt=stage_index,
                        request_id=request_id,
                        concurrency=concurrency,
                        input_tokens=args.input_tokens,
                        output_tokens=args.output_tokens,
                        prompt_corpus=prompt_corpus,
                        prompt_seed=args.prompt_seed,
                    )
                    for request_id in range(concurrency)
                ]
            )
            elapsed = time.perf_counter() - started
            summary = summarize(stage, concurrency, results, elapsed)
            summaries.append(summary)
            with (args.output_dir / "requests.jsonl").open("a") as handle:
                for result in results:
                    handle.write(json.dumps(asdict(result), sort_keys=True) + "\n")
            (args.output_dir / f"{stage}_summary.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n"
            )
            await save_metrics(
                session,
                f"{args.base_url}/metrics",
                args.output_dir / f"{stage}_metrics_after.prom",
            )
            print(json.dumps(summary, sort_keys=True), flush=True)
            if summary["failed_requests"]:
                break

    (args.output_dir / "summary.json").write_text(json.dumps(summaries, indent=2, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-tokens", type=int, default=130_560)
    parser.add_argument("--output-tokens", type=int, default=512)
    parser.add_argument("--warmup-input-tokens", type=int, default=4096)
    parser.add_argument("--warmup-output-tokens", type=int, default=32)
    parser.add_argument("--prompt-corpus", type=Path)
    parser.add_argument("--prompt-seed", type=int, default=0)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 6, 8, 12, 16, 24, 32])
    parser.add_argument("--timeout-s", type=float, default=14_400)
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
