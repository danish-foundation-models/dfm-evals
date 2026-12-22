"""Regression: ignored EP assignments leave poison in aliased GEMM workspace."""
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU kernel test")


@pytest.mark.parametrize("tokens,topk,width", [(1, 2, 128), (26, 22, 1024), (257, 22, 130)])
@pytest.mark.parametrize("all_remote", [False, True])
def test_ep_sum_never_reads_skipped_workspace(tokens, topk, width, all_remote):
    from dfm_evals.nemotron_moe import sum_local_experts
    torch.manual_seed(123)
    mapping = torch.tensor([0, -1, 1, -1], device="cuda", dtype=torch.int32)
    ids = torch.randint(0, 4, (tokens, topk), device="cuda", dtype=torch.int32)
    if all_remote:
        ids.fill_(3)
    valid = mapping[ids.long()] >= 0
    values = torch.randint(-4, 5, (tokens, topk, width), device="cuda").to(torch.bfloat16)
    expected = torch.where(valid[..., None], values, 0).float().sum(1).to(torch.bfloat16)
    values.masked_fill_(~valid[..., None], float("nan"))
    actual = torch.empty((tokens, width), device="cuda", dtype=torch.bfloat16)
    sum_local_experts(values, actual, ids, mapping)
    assert torch.equal(actual, expected)
