"""Sum routed experts without reading workspace rows skipped by EP dispatch."""
import torch
from vllm.triton_utils import triton, tl


@triton.jit
def _sum_local_experts(X, IDS, MAP, OUT, WIDTH: tl.constexpr, TOPK: tl.constexpr,
                       EXPERTS: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    token = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    choices = tl.arange(0, BLOCK_K)
    ids = tl.load(IDS + token * TOPK + choices, choices < TOPK, other=-1)
    local = tl.load(MAP + ids, (choices < TOPK) & (ids >= 0) & (ids < EXPERTS), other=-1)
    offsets = (token.to(tl.int64) * TOPK + choices[:, None]) * WIDTH + columns[None, :]
    values = tl.load(X + offsets, (choices[:, None] < TOPK) & (local[:, None] >= 0) &
                     (columns[None, :] < WIDTH), other=0).to(tl.float32)
    tl.store(OUT + token.to(tl.int64) * WIDTH + columns, tl.sum(values, axis=0), columns < WIDTH)


def sum_local_experts(values: torch.Tensor, output: torch.Tensor,
                      topk_ids: torch.Tensor, expert_map: torch.Tensor) -> None:
    """Skipped nonlocal rows can contain stale GEMM values or NaNs; never load them."""
    tokens, topk, width = values.shape
    assert values.is_contiguous() and output.is_contiguous() and topk_ids.is_contiguous()
    assert topk_ids.shape == (tokens, topk) and output.shape == (tokens, width)
    _sum_local_experts[(tokens, triton.cdiv(width, 128))](
        values, topk_ids, expert_map, output, width, topk, expert_map.numel(),
        triton.next_power_of_2(topk), 128, num_warps=4)
