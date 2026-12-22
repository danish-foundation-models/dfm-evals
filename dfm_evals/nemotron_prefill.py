"""FA2 prefill bridge for the gfx90a Super profile; AITER remains the decode backend."""
import torch


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k,
                          max_seqlen_q, max_seqlen_k, min_seqlen_q=None,
                          dropout_p=0.0, softmax_scale=None, causal=False,
                          window_size=None, alibi_slopes=None, return_lse=False,
                          out=None, sink_ptr=None):
    from flash_attn import flash_attn_varlen_func as fa2
    if sink_ptr is not None or q.dtype not in (torch.float16, torch.bfloat16) or dropout_p != 0:
        raise ValueError('Validated Super prefill requires FP16/BF16, no sinks, and zero dropout')
    result = fa2(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                 dropout_p=0.0, softmax_scale=softmax_scale, causal=causal,
                 window_size=(-1,-1) if window_size is None else window_size,
                 alibi_slopes=alibi_slopes, return_attn_probs=return_lse)
    # FA2 does not allocate the quadratic attention matrix when dropout is zero.
    value, lse = (result[0], result[1]) if return_lse else (result, None)
    if out is not None:
        out.copy_(value)
        value = out
    return (value, lse) if return_lse else value
