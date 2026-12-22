"""Warm the fixed TP8/BF16 profile before any API request can time out."""
import torch
import aiter
from dfm_evals.nemotron_prefill import flash_attn_varlen_func
from csrc.cpp_itfs.pa.pa import compile

for loops in (1, 2, 4, 8, 16):
    compile(gqa_ratio=4, head_size=128, npar_loops=loops,
            dtype='__hip_bfloat16', kv_dtype='__hip_bfloat16', fp8_kv_dtype='auto',
            out_dtype='__hip_bfloat16', block_size=2048, alibi_enabled='false',
            mtp=1, quant_method='vllm::Fp8QuantMethod::kPerTensor', v_shuffle=True)
with torch.inference_mode():
    q=torch.randn((2,4,128),dtype=torch.bfloat16,device='cuda')
    k=torch.randn((2,1,128),dtype=torch.bfloat16,device='cuda');v=torch.randn_like(k)
    cu=torch.tensor([0,2],dtype=torch.int32,device='cuda')
    for causal,lse in ((True,False),(True,True),(False,True)):
        actual=flash_attn_varlen_func(q,k,v,cu,cu,max_seqlen_q=2,max_seqlen_k=2,min_seqlen_q=2,
                              causal=causal,return_lse=lse)
        output=actual[0] if lse else actual
        assert output.isfinite().all() and output.abs().max()>0, "Broken prefill kernel"
        torch.cuda.synchronize()
print('NEMOTRON_KERNELS_WARMED',flush=True)
