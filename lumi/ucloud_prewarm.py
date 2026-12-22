from __future__ import annotations

import argparse
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ucloud_sandboxes_sdk import Image, SandboxClient


DEFAULT_CPUS = 1.0
DEFAULT_MEMORY_MB = 2048
DEFAULT_DISK_MB = 10_240
DEFAULT_TTL_SECONDS = 1800


@dataclass(frozen=True)
class PrewarmResources:
    cpus: float
    memory_mb: int
    disk_mb: int


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _int_env(name: str, default: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    return int(raw)


def _float_env(name: str, default: float) -> float:
    raw = _env(name)
    if not raw:
        return default
    return float(raw)


def _bool_env(name: str, default: bool) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _split_csv(values: Iterable[str]) -> list[str]:
    items: list[str] = []
    for value in values:
        for item in value.split(","):
            item = item.strip()
            if item:
                items.append(item)
    return items


def _default_prepare_id_prefix() -> str:
    job_id = _env("SLURM_JOB_ID") or _env("SLURM_JOBID")
    label = _env("DFM_EVALS_RUN_LABEL")
    if label:
        label = re.sub(r"[^A-Za-z0-9_.-]+", "-", label).strip("_.-")[:80]
    if label and job_id:
        return f"{label}-{job_id}"
    if job_id:
        return f"dfm-evals-{job_id}"
    return "dfm-evals"


def _client() -> SandboxClient:
    base_url = _env("UCLOUD_SANDBOX_URL") or _env("UCLOUD_SANDBOX_API_URL")
    if not base_url:
        raise ValueError("UCLOUD_SANDBOX_URL or UCLOUD_SANDBOX_API_URL is required")
    headers: dict[str, str] = {}
    token = _env("UCLOUD_SANDBOX_API_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return SandboxClient(base_url, headers=headers, timeout_seconds=30)


def _image_refs_from_filter(client: SandboxClient, pattern: str, limit: int) -> list[str]:
    regex = re.compile(pattern)
    refs: list[str] = []
    for record in client.list_images():
        tag = str(record.get("tag") or "")
        image_id = str(record.get("id") or "")
        if not tag:
            continue
        if record.get("available_to_sandboxes") is False:
            continue
        if regex.search(tag) or regex.search(image_id):
            refs.append(tag)
            if limit > 0 and len(refs) >= limit:
                break
    return refs


def _unique(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _resources_from_args(args: argparse.Namespace) -> PrewarmResources:
    return PrewarmResources(
        cpus=args.cpus,
        memory_mb=args.memory_mb,
        disk_mb=args.disk_mb,
    )


def _print_action(action: str, payload: Any) -> None:
    print(f"ucloud_prewarm {action}: {payload}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Send generic UCloud sandbox capacity, builder, and image prewarm hints.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=_int_env(
            "DFM_EVALS_UCLOUD_PREWARM_COUNT",
            _int_env("MAX_CONNECTIONS", _int_env("MAX_TASKS", 1)),
        ),
        help="Sandbox capacity count to request.",
    )
    parser.add_argument(
        "--builders",
        type=int,
        default=_int_env("DFM_EVALS_UCLOUD_PREWARM_BUILDERS", 0),
        help="Builder capacity count to request.",
    )
    parser.add_argument(
        "--ttl-seconds",
        type=int,
        default=_int_env("DFM_EVALS_UCLOUD_PREWARM_TTL_SECONDS", DEFAULT_TTL_SECONDS),
        help="TTL for prepared capacity and builders.",
    )
    parser.add_argument(
        "--prepare-id-prefix",
        default=_env("DFM_EVALS_UCLOUD_PREWARM_ID_PREFIX") or _default_prepare_id_prefix(),
        help="Prefix used for prepare ids.",
    )
    parser.add_argument(
        "--cpus",
        type=float,
        default=_float_env("UCLOUD_SANDBOX_CPUS", DEFAULT_CPUS),
        help="Sandbox CPU shape for capacity and image-pull hints.",
    )
    parser.add_argument(
        "--memory-mb",
        type=int,
        default=_int_env("UCLOUD_SANDBOX_MEMORY_MB", DEFAULT_MEMORY_MB),
        help="Sandbox memory shape for capacity and image-pull hints.",
    )
    parser.add_argument(
        "--disk-mb",
        type=int,
        default=_int_env("UCLOUD_SANDBOX_DISK_MB", DEFAULT_DISK_MB),
        help="Sandbox disk shape for capacity and image-pull hints.",
    )
    parser.add_argument(
        "--image",
        action="append",
        default=[],
        help="Registry image ref to pull/prewarm. May be repeated or comma-separated.",
    )
    parser.add_argument(
        "--image-filter",
        default=_env("DFM_EVALS_UCLOUD_PREWARM_IMAGE_FILTER"),
        help="Regex matched against gateway image tags/ids from list_images().",
    )
    parser.add_argument(
        "--max-filtered-images",
        type=int,
        default=_int_env("DFM_EVALS_UCLOUD_PREWARM_MAX_FILTERED_IMAGES", 0),
        help="Maximum image refs to take from --image-filter; 0 means no limit.",
    )
    parser.add_argument(
        "--image-count",
        type=int,
        default=_int_env("DFM_EVALS_UCLOUD_PREWARM_IMAGE_COUNT", 1),
        help="Node count for each image pull/prewarm hint.",
    )
    parser.add_argument(
        "--pull-images",
        action=argparse.BooleanOptionalAction,
        default=_bool_env("DFM_EVALS_UCLOUD_PREWARM_PULL_IMAGES", True),
        help="Call pull_image() for image refs.",
    )
    parser.add_argument(
        "--prepare-images",
        action=argparse.BooleanOptionalAction,
        default=_bool_env("DFM_EVALS_UCLOUD_PREWARM_PREPARE_IMAGES", False),
        help="Also send prepare_capacity(..., image=...) for image refs.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    resources = _resources_from_args(args)
    client = _client()

    if args.count > 0:
        response = client.prepare_capacity(
            prepare_id=f"{args.prepare_id_prefix}-capacity",
            count=args.count,
            cpus=resources.cpus,
            memory_mb=resources.memory_mb,
            disk_mb=resources.disk_mb,
            ttl_seconds=args.ttl_seconds,
        )
        _print_action("prepare_capacity", response)

    if args.builders > 0:
        response = client.prepare_builder(
            prepare_id=f"{args.prepare_id_prefix}-builders",
            count=args.builders,
            ttl_seconds=args.ttl_seconds,
        )
        _print_action("prepare_builder", response)

    image_refs = _split_csv(args.image)
    image_refs.extend(_split_csv([_env("DFM_EVALS_UCLOUD_PREWARM_IMAGES")]))
    if args.image_filter:
        image_refs.extend(
            _image_refs_from_filter(client, args.image_filter, args.max_filtered_images)
        )
    image_refs = _unique(image_refs)
    if image_refs:
        _print_action("selected_images", len(image_refs))

    for index, image_ref in enumerate(image_refs, start=1):
        image = Image.from_registry(image_ref)
        if args.pull_images and args.image_count > 0:
            response = client.pull_image(
                image,
                count=args.image_count,
                cpus=resources.cpus,
                memory_mb=resources.memory_mb,
                disk_mb=resources.disk_mb,
            )
            _print_action("pull_image", response)
        if args.prepare_images and args.image_count > 0:
            response = client.prepare_capacity(
                prepare_id=f"{args.prepare_id_prefix}-image-{index}",
                count=args.image_count,
                cpus=resources.cpus,
                memory_mb=resources.memory_mb,
                disk_mb=resources.disk_mb,
                image=image,
                ttl_seconds=args.ttl_seconds,
            )
            _print_action("prepare_capacity_image", response)

    if not image_refs:
        _print_action("images", "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
