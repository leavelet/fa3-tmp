"""
Correctness Tests: flash_attn_with_kvcache with Sparse Mask

Tests the integration of sparse mask (topk-based sparse attention) with KV cache operations.
Supports both Decode and Prefill scenarios as described in plans/deepseek_v3_masked_mha.md.

DeepSeek v3.2 MLA Unabsorbed Mode Parameters:
- headdim = 192 (128 nope + 64 rope)
- headdim_v = 128
- topk = 2048
- dtype = bfloat16
"""

import math
from typing import Tuple, Optional
import pytest
import torch
import torch.nn.functional as F


def prepare_sparse_mask_kvcache(
    topk_indices: torch.Tensor,      # [batch, seqlen_q, topk] int32, -1 indicates invalid
    cache_seqlens: torch.Tensor,     # [batch] int32, K sequence lengths
    k_block_size: int,               # kBlockN, determined by tile_size
    q_tile_size: int,                # kBlockM, determined by tile_size
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generates sparse mask for flash_attn_with_kvcache.
    
    For KV cache scenario:
    - Q shape: [batch, seqlen_q, nheads, headdim]
    - K cache shape: [batch, cache_seqlen, nheads_kv, headdim]
    - topk_indices are local K indices within each batch (0 to cache_seqlens[b]-1)
    
    Args:
        topk_indices: [batch, seqlen_q, topk] Selected K token indices for each Q token
        cache_seqlens: [batch] The actual K sequence length for each batch
        k_block_size: K block size (kBlockN)
        q_tile_size: Q tile size (kBlockM)
    
    Returns:
        fine_mask: [batch * seqlen_q, max_k_blocks, num_int64_per_block] int64
        coarse_mask: [total_m_blocks, max_k_blocks] bool
        cu_m_blocks_q: [batch + 1] int32, cumulative Q tile counts
    """
    device = topk_indices.device
    batch_size, seqlen_q, topk = topk_indices.shape
    total_q = batch_size * seqlen_q
    
    max_cache_seqlen = cache_seqlens.max().item()
    num_int64_per_block = (k_block_size + 63) // 64
    max_k_blocks = (max_cache_seqlen + k_block_size - 1) // k_block_size
    
    # Calculate cu_m_blocks_q
    m_blocks_per_batch = (seqlen_q + q_tile_size - 1) // q_tile_size
    cu_m_blocks_q = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    cu_m_blocks_q[1:] = torch.arange(1, batch_size + 1, device=device) * m_blocks_per_batch
    total_m_blocks = cu_m_blocks_q[-1].item()
    
    # Generate fine mask on CPU (single element |= is unreliable on CUDA)
    fine_mask = torch.zeros(
        total_q, max_k_blocks, num_int64_per_block,
        dtype=torch.int64, device='cpu'
    )
    topk_indices_cpu = topk_indices.cpu()
    cache_seqlens_cpu = cache_seqlens.cpu()
    
    for batch_idx in range(batch_size):
        cache_len = cache_seqlens_cpu[batch_idx].item()
        for local_q_idx in range(seqlen_q):
            global_q_idx = batch_idx * seqlen_q + local_q_idx
            for k_idx in topk_indices_cpu[batch_idx, local_q_idx]:
                k_idx_val = k_idx.item()
                if k_idx_val >= 0 and k_idx_val < cache_len:
                    block_idx = k_idx_val // k_block_size
                    token_in_block = k_idx_val % k_block_size
                    word_idx = token_in_block // 64
                    bit_idx = token_in_block % 64
                    fine_mask[global_q_idx, block_idx, word_idx] |= (1 << bit_idx)
    
    # Generate coarse mask
    coarse_mask = torch.zeros(total_m_blocks, max_k_blocks, dtype=torch.bool, device='cpu')
    
    for batch_idx in range(batch_size):
        m_block_offset = cu_m_blocks_q[batch_idx].item()
        for local_q_idx in range(seqlen_q):
            global_q_idx = batch_idx * seqlen_q + local_q_idx
            m_block = local_q_idx // q_tile_size
            global_m_block = m_block_offset + m_block
            
            for k_block in range(max_k_blocks):
                if fine_mask[global_q_idx, k_block].any():
                    coarse_mask[global_m_block, k_block] = True
    
    # Move to device
    fine_mask = fine_mask.to(device)
    coarse_mask = coarse_mask.to(device)
    
    return fine_mask, coarse_mask, cu_m_blocks_q


def reference_sparse_attention_kvcache(
    q: torch.Tensor,               # [batch, seqlen_q, nheads, headdim]
    k_cache: torch.Tensor,         # [batch, cache_seqlen, nheads_kv, headdim]
    v_cache: torch.Tensor,         # [batch, cache_seqlen, nheads_kv, headdim_v]
    topk_indices: torch.Tensor,    # [batch, seqlen_q, topk] local K indices
    cache_seqlens: torch.Tensor,   # [batch] actual K lengths
    softmax_scale: Optional[float] = None,
) -> torch.Tensor:
    """
    Reference implementation for sparse attention with KV cache using PyTorch SDPA.
    
    Args:
        q: Query tensor [batch, seqlen_q, nheads, headdim]
        k_cache: Key cache [batch, cache_seqlen, nheads_kv, headdim]
        v_cache: Value cache [batch, cache_seqlen, nheads_kv, headdim_v]
        topk_indices: Selected K token indices [batch, seqlen_q, topk]
        cache_seqlens: Actual K sequence lengths [batch]
        softmax_scale: Scaling factor, default 1/sqrt(headdim)
    
    Returns:
        out: [batch, seqlen_q, nheads, headdim_v]
    """
    batch_size, seqlen_q, nheads, headdim = q.shape
    _, cache_seqlen, nheads_kv, _ = k_cache.shape
    headdim_v = v_cache.shape[-1]
    
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(headdim)
    
    # Handle GQA: expand K/V heads to match Q heads
    if nheads != nheads_kv:
        assert nheads % nheads_kv == 0
        repeats = nheads // nheads_kv
        k_cache = k_cache.repeat_interleave(repeats, dim=2)
        v_cache = v_cache.repeat_interleave(repeats, dim=2)
    
    out_list = []
    
    for b in range(batch_size):
        cache_len = cache_seqlens[b].item()
        
        q_batch = q[b]  # [seqlen_q, nheads, headdim]
        k_batch = k_cache[b, :cache_len]  # [cache_len, nheads, headdim]
        v_batch = v_cache[b, :cache_len]  # [cache_len, nheads, headdim_v]
        topk_batch = topk_indices[b]  # [seqlen_q, topk]
        
        # Build attention mask [seqlen_q, cache_len]
        attn_mask = torch.zeros(seqlen_q, cache_len, dtype=torch.bool, device=q.device)
        
        valid_mask = topk_batch >= 0
        q_idx = torch.arange(seqlen_q, device=q.device).unsqueeze(1).expand_as(topk_batch)
        
        valid_q_idx = q_idx[valid_mask]
        valid_k_idx = topk_batch[valid_mask].clamp(0, cache_len - 1)
        
        attn_mask[valid_q_idx, valid_k_idx] = True
        
        # Handle edge case: no K tokens selected
        # When attn_mask is all False, return zeros (consistent with FA3 behavior)
        if not attn_mask.any():
            out_batch = torch.zeros(seqlen_q, nheads, headdim_v, dtype=q.dtype, device=q.device)
            out_list.append(out_batch)
            continue
        
        # SDPA format: [1, nheads, seqlen_q, headdim]
        q_sdpa = q_batch.transpose(0, 1).unsqueeze(0)
        k_sdpa = k_batch.transpose(0, 1).unsqueeze(0)
        v_sdpa = v_batch.transpose(0, 1).unsqueeze(0)
        attn_mask_sdpa = attn_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seqlen_q, cache_len]
        
        out_sdpa = F.scaled_dot_product_attention(
            q_sdpa, k_sdpa, v_sdpa,
            attn_mask=attn_mask_sdpa,
            dropout_p=0.0,
            is_causal=False,
            scale=softmax_scale,
        )
        
        out_batch = out_sdpa.squeeze(0).transpose(0, 1)  # [seqlen_q, nheads, headdim_v]
        out_list.append(out_batch)
    
    out = torch.stack(out_list, dim=0)  # [batch, seqlen_q, nheads, headdim_v]
    return out


def check_and_print_results(
    out_fa3: torch.Tensor,
    out_ref: torch.Tensor,
    test_name: str,
    abs_tol: float = 1e-2,
    rel_tol: float = 0.05,
    min_val_for_rel: float = 1e-3,
) -> bool:
    """
    Check and print results using the same logic as test_sparse_mask_correctness.py.
    
    Args:
        out_fa3: FA3 output tensor
        out_ref: Reference output tensor
        test_name: Name of the test for printing
        abs_tol: Absolute error threshold
        rel_tol: Relative error threshold
        min_val_for_rel: Minimum value to check relative error
    
    Returns:
        bool: True if test passed, False otherwise
    """
    diff = (out_fa3 - out_ref).abs()
    max_val = torch.maximum(out_ref.abs(), out_fa3.abs())
    rel_diff = diff / max_val.clamp(min=1e-6)
    
    # Check if each element passes:
    # 1. Absolute error < abs_tol, OR
    # 2. Relative error < rel_tol for large values (> min_val_for_rel)
    large_values = max_val > min_val_for_rel
    passed_mask = (diff <= abs_tol) | (large_values & (rel_diff <= rel_tol))
    
    max_abs_diff = diff.max().item()
    mean_abs_diff = diff.mean().item()
    max_rel_diff = rel_diff.max().item()
    mean_rel_diff = rel_diff.mean().item()
    
    # Stats for relative error on large values
    if large_values.any():
        large_rel_diff = rel_diff[large_values]
        max_rel_diff_large = large_rel_diff.max().item()
    else:
        max_rel_diff_large = 0.0
    
    print(f"  Max Absolute Error: {max_abs_diff:.6e}")
    print(f"  Mean Absolute Error: {mean_abs_diff:.6e}")
    print(f"  Max Relative Error (All): {max_rel_diff:.6e}")
    print(f"  Max Relative Error (Large Values): {max_rel_diff_large:.6e}")
    print(f"  Mean Relative Error: {mean_rel_diff:.6e}")
    
    if passed_mask.all():
        print(f"  ✓ {test_name} Passed (Abs Error < {abs_tol} or Large Value Rel Error < {rel_tol})")
        return True
    else:
        # Count failed elements
        failed_mask = ~passed_mask
        num_failed = failed_mask.sum().item()
        total_elements = failed_mask.numel()
        print(f"  ✗ {test_name} Failed ({num_failed}/{total_elements} elements out of tolerance)")
        
        # Print debug info
        print(f"    out_fa3 sample (first 10): {out_fa3.flatten()[:10]}")
        print(f"    out_ref sample (first 10): {out_ref.flatten()[:10]}")
        
        # Find first mismatch
        if failed_mask.any():
            mismatch_indices = torch.nonzero(failed_mask, as_tuple=False)
            first_mismatch = mismatch_indices[0]
            indices = tuple(first_mismatch[i].item() for i in range(len(first_mismatch)))
            fa3_val = out_fa3[indices].item()
            ref_val = out_ref[indices].item()
            abs_err = diff[indices].item()
            rel_err = rel_diff[indices].item()
            print(f"    First mismatch position: {indices}")
            print(f"    out_fa3 = {fa3_val:.6e}, out_ref = {ref_val:.6e}")
            print(f"    Abs Error: {abs_err:.6e}, Rel Error: {rel_err:.6e}")
        
        return False


def generate_random_topk_indices(
    batch_size: int,
    seqlen_q: int,
    cache_seqlens: torch.Tensor,  # [batch]
    topk: int,
    causal: bool = True,
    device: torch.device = torch.device("cuda"),
) -> torch.Tensor:
    """
    Generates random topk indices for KV cache testing.
    
    Args:
        batch_size: Batch size
        seqlen_q: Query sequence length
        cache_seqlens: [batch] Actual cache lengths
        topk: Number of K tokens to select per Q token
        causal: If True, Q[i] can only attend to K[0:cache_seqlens[b]] 
               (all positions are valid in decode/prefill with cache)
        device: Device
    
    Returns:
        topk_indices: [batch, seqlen_q, topk] int32
    """
    topk_indices = torch.full((batch_size, seqlen_q, topk), -1, dtype=torch.int32, device=device)
    cache_seqlens_cpu = cache_seqlens.cpu()
    
    for b in range(batch_size):
        cache_len = cache_seqlens_cpu[b].item()
        for q_idx in range(seqlen_q):
            # For KV cache: all K positions up to cache_len are available
            available_k = cache_len
            num_select = min(topk, available_k)
            
            if num_select > 0:
                selected = torch.randperm(available_k, device=device)[:num_select]
                topk_indices[b, q_idx, :num_select] = selected.to(torch.int32)
    
    return topk_indices


def generate_all_selected_topk_indices(
    batch_size: int,
    seqlen_q: int,
    cache_seqlens: torch.Tensor,  # [batch]
    device: torch.device = torch.device("cuda"),
) -> torch.Tensor:
    """
    Generates topk indices where ALL K tokens are selected (dense attention).
    
    Returns:
        topk_indices: [batch, seqlen_q, max_cache_len] int32
    """
    max_cache_len = cache_seqlens.max().item()
    topk_indices = torch.full((batch_size, seqlen_q, max_cache_len), -1, dtype=torch.int32, device=device)
    cache_seqlens_cpu = cache_seqlens.cpu()
    
    for b in range(batch_size):
        cache_len = cache_seqlens_cpu[b].item()
        indices = torch.arange(cache_len, dtype=torch.int32, device=device)
        for q_idx in range(seqlen_q):
            topk_indices[b, q_idx, :cache_len] = indices
    
    return topk_indices


def generate_no_selected_topk_indices(
    batch_size: int,
    seqlen_q: int,
    topk: int,
    device: torch.device = torch.device("cuda"),
) -> torch.Tensor:
    """
    Generates topk indices where NO K tokens are selected (all -1).
    
    Returns:
        topk_indices: [batch, seqlen_q, topk] int32, all values are -1
    """
    return torch.full((batch_size, seqlen_q, topk), -1, dtype=torch.int32, device=device)


def generate_contiguous_topk_indices(
    batch_size: int,
    seqlen_q: int,
    cache_seqlens: torch.Tensor,  # [batch]
    topk: int,
    from_end: bool = True,
    device: torch.device = torch.device("cuda"),
) -> torch.Tensor:
    """
    Generates contiguous topk indices (either last topk or first topk K tokens).
    
    Args:
        from_end: If True, select last topk tokens; if False, select first topk tokens
    
    Returns:
        topk_indices: [batch, seqlen_q, topk] int32
    """
    topk_indices = torch.full((batch_size, seqlen_q, topk), -1, dtype=torch.int32, device=device)
    cache_seqlens_cpu = cache_seqlens.cpu()
    
    for b in range(batch_size):
        cache_len = cache_seqlens_cpu[b].item()
        num_select = min(topk, cache_len)
        
        if num_select > 0:
            if from_end:
                # Select last num_select tokens
                start_idx = cache_len - num_select
                indices = torch.arange(start_idx, cache_len, dtype=torch.int32, device=device)
            else:
                # Select first num_select tokens
                indices = torch.arange(num_select, dtype=torch.int32, device=device)
            
            for q_idx in range(seqlen_q):
                topk_indices[b, q_idx, :num_select] = indices
    
    return topk_indices


def generate_single_token_topk_indices(
    batch_size: int,
    seqlen_q: int,
    cache_seqlens: torch.Tensor,  # [batch]
    topk: int,
    select_first: bool = True,
    device: torch.device = torch.device("cuda"),
) -> torch.Tensor:
    """
    Generates topk indices where only a single K token is selected per Q.
    
    Args:
        select_first: If True, select first K token; if False, select last K token
    
    Returns:
        topk_indices: [batch, seqlen_q, topk] int32
    """
    topk_indices = torch.full((batch_size, seqlen_q, topk), -1, dtype=torch.int32, device=device)
    cache_seqlens_cpu = cache_seqlens.cpu()
    
    for b in range(batch_size):
        cache_len = cache_seqlens_cpu[b].item()
        if cache_len > 0:
            idx = 0 if select_first else (cache_len - 1)
            for q_idx in range(seqlen_q):
                topk_indices[b, q_idx, 0] = idx
    
    return topk_indices


def generate_strided_topk_indices(
    batch_size: int,
    seqlen_q: int,
    cache_seqlens: torch.Tensor,  # [batch]
    topk: int,
    stride: int = 2,
    device: torch.device = torch.device("cuda"),
) -> torch.Tensor:
    """
    Generates strided topk indices (e.g., every 2nd K token).
    
    Args:
        stride: Select every stride-th K token
    
    Returns:
        topk_indices: [batch, seqlen_q, topk] int32
    """
    topk_indices = torch.full((batch_size, seqlen_q, topk), -1, dtype=torch.int32, device=device)
    cache_seqlens_cpu = cache_seqlens.cpu()
    
    for b in range(batch_size):
        cache_len = cache_seqlens_cpu[b].item()
        # Generate strided indices: 0, stride, 2*stride, ...
        strided_indices = torch.arange(0, cache_len, stride, dtype=torch.int32, device=device)
        num_select = min(topk, len(strided_indices))
        
        if num_select > 0:
            for q_idx in range(seqlen_q):
                topk_indices[b, q_idx, :num_select] = strided_indices[:num_select]
    
    return topk_indices


def generate_mixed_selection_topk_indices(
    batch_size: int,
    seqlen_q: int,
    cache_seqlens: torch.Tensor,  # [batch]
    topk: int,
    selection_pattern: list,  # list of floats [0, 1], representing selection ratio per batch
    device: torch.device = torch.device("cuda"),
) -> torch.Tensor:
    """
    Generates mixed selection topk indices with different selection ratios per batch.
    
    Args:
        selection_pattern: List of floats [0, 1] representing selection ratio per batch
                          0 = no selection, 1 = all selected, 0.5 = half selected
    
    Returns:
        topk_indices: [batch, seqlen_q, topk] int32
    """
    topk_indices = torch.full((batch_size, seqlen_q, topk), -1, dtype=torch.int32, device=device)
    cache_seqlens_cpu = cache_seqlens.cpu()
    
    for b in range(batch_size):
        cache_len = cache_seqlens_cpu[b].item()
        ratio = selection_pattern[b % len(selection_pattern)]
        
        if ratio <= 0 or cache_len == 0:
            continue  # Leave all as -1
        
        # Calculate number of tokens to select
        if ratio >= 1.0:
            num_select = min(topk, cache_len)
        else:
            num_select = min(topk, max(1, int(cache_len * ratio)))
        
        if num_select > 0:
            selected = torch.randperm(cache_len, device=device)[:num_select].to(torch.int32)
            for q_idx in range(seqlen_q):
                topk_indices[b, q_idx, :num_select] = selected
    
    return topk_indices


# ============================================================================
# Pytest Test Functions
# ============================================================================

@pytest.mark.parametrize("batch_size", [1, 4, 16])
@pytest.mark.parametrize("cache_seqlen", [256, 512, 1024])
@pytest.mark.parametrize("topk", [64, 128, 256])
@pytest.mark.parametrize("headdim", [64, 128])
@pytest.mark.parametrize("nheads_kv", [4, 8])
@pytest.mark.parametrize("gqa_ratio", [1, 4])
def test_flash_attn_kvcache_sparse_decode(
    batch_size, cache_seqlen, topk, headdim, nheads_kv, gqa_ratio
):
    """
    Test sparse attention with KV cache in decode scenario (seqlen_q = 1).
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    dtype = torch.bfloat16
    
    seqlen_q = 1  # Decode: single query token
    nheads = nheads_kv * gqa_ratio
    headdim_v = headdim  # Same as headdim for simplicity
    
    # Get tile sizes
    kBlockM, kBlockN = get_tile_size(
        headdim=headdim,
        headdim_v=headdim_v,
        qkv_dtype=dtype,
        is_causal=False,
        window_size_left=-1,
        window_size_right=-1,
        has_softcap=False,
    )
    
    # Generate inputs (batch format for reference)
    q = torch.randn(batch_size, seqlen_q, nheads, headdim, dtype=dtype, device=device)
    k_cache = torch.randn(batch_size, cache_seqlen, nheads_kv, headdim, dtype=dtype, device=device)
    v_cache = torch.randn(batch_size, cache_seqlen, nheads_kv, headdim_v, dtype=dtype, device=device)
    cache_seqlens = torch.full((batch_size,), cache_seqlen, dtype=torch.int32, device=device)
    
    # Generate topk indices
    topk_indices = generate_random_topk_indices(
        batch_size, seqlen_q, cache_seqlens, topk, device=device
    )
    
    # Generate sparse mask
    fine_mask, coarse_mask, cu_m_blocks_q = prepare_sparse_mask_kvcache(
        topk_indices, cache_seqlens, kBlockN, kBlockM
    )
    
    # Compute reference
    out_ref = reference_sparse_attention_kvcache(
        q, k_cache, v_cache, topk_indices, cache_seqlens
    )
    
    # For sparse mask with kvcache, we need to use varlen-Q mode
    # Convert Q from batch format [batch, seqlen_q, nheads, headdim] to varlen format [total_q, nheads, headdim]
    total_q = batch_size * seqlen_q
    q_varlen = q.reshape(total_q, nheads, headdim)
    cu_seqlens_q = torch.arange(0, (batch_size + 1) * seqlen_q, seqlen_q, dtype=torch.int32, device=device)
    
    # Compute FA3 with sparse mask
    out_fa3 = flash_attn_with_kvcache(
        q=q_varlen,
        k_cache=k_cache,
        v_cache=v_cache,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=seqlen_q,
        sparse_mask_fine=fine_mask,
        sparse_mask_coarse=coarse_mask,
        cu_m_blocks_q=cu_m_blocks_q,
    )
    
    # Convert output back to batch format for comparison
    out_fa3 = out_fa3.reshape(batch_size, seqlen_q, nheads, headdim_v)
    
    # Compare results
    print(f"\nDecode test: batch={batch_size}, cache={cache_seqlen}, topk={topk}, "
          f"headdim={headdim}, nheads={nheads}")
    return check_and_print_results(out_fa3, out_ref, "Decode Test")


def test_flash_attn_kvcache_sparse_variable_cache_lens():
    """
    Test with variable cache lengths per batch (simulating real inference).
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    dtype = torch.bfloat16
    
    batch_size = 4
    seqlen_q = 1
    max_cache_seqlen = 1024
    headdim = 128
    headdim_v = 128
    nheads = 8
    nheads_kv = 8
    topk = 64
    
    # Variable cache lengths
    cache_seqlens = torch.tensor([256, 512, 768, 1024], dtype=torch.int32, device=device)
    
    kBlockM, kBlockN = get_tile_size(
        headdim=headdim, headdim_v=headdim_v, qkv_dtype=dtype,
        is_causal=False, window_size_left=-1, window_size_right=-1, has_softcap=False
    )
    
    q = torch.randn(batch_size, seqlen_q, nheads, headdim, dtype=dtype, device=device)
    k_cache = torch.randn(batch_size, max_cache_seqlen, nheads_kv, headdim, dtype=dtype, device=device)
    v_cache = torch.randn(batch_size, max_cache_seqlen, nheads_kv, headdim_v, dtype=dtype, device=device)
    
    topk_indices = generate_random_topk_indices(
        batch_size, seqlen_q, cache_seqlens, topk, device=device
    )
    
    fine_mask, coarse_mask, cu_m_blocks_q = prepare_sparse_mask_kvcache(
        topk_indices, cache_seqlens, kBlockN, kBlockM
    )
    
    out_ref = reference_sparse_attention_kvcache(q, k_cache, v_cache, topk_indices, cache_seqlens)
    
    # For sparse mask with kvcache, we need to use varlen-Q mode
    # Convert Q from batch format [batch, seqlen_q, nheads, headdim] to varlen format [total_q, nheads, headdim]
    total_q = batch_size * seqlen_q
    q_varlen = q.reshape(total_q, nheads, headdim)
    cu_seqlens_q = torch.arange(0, (batch_size + 1) * seqlen_q, seqlen_q, dtype=torch.int32, device=device)
    
    out_fa3 = flash_attn_with_kvcache(
        q=q_varlen, k_cache=k_cache, v_cache=v_cache,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=seqlen_q,
        sparse_mask_fine=fine_mask,
        sparse_mask_coarse=coarse_mask,
        cu_m_blocks_q=cu_m_blocks_q,
    )
    
    # Convert output back to batch format for comparison
    out_fa3 = out_fa3.reshape(batch_size, seqlen_q, nheads, headdim_v)
    
    print(f"\nVariable cache lens test: cache_seqlens={cache_seqlens.tolist()}, topk={topk}")
    return check_and_print_results(out_fa3, out_ref, "Variable Cache Lens Test")


@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("seqlen_q", [1, 64, 256])
@pytest.mark.parametrize("cache_seqlen", [1024, 4096])
@pytest.mark.parametrize("topk", [512, 2048])
def test_flash_attn_kvcache_sparse_mla(batch_size, seqlen_q, cache_seqlen, topk):
    """
    Test with DeepSeek v3.2 MLA Unabsorbed mode configuration.
    
    Configuration:
    - headdim = 192 (128 nope + 64 rope)
    - headdim_v = 128
    - num_heads = 128
    - topk = 2048 (index_topk from DeepSeek config)
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    dtype = torch.bfloat16
    
    # DeepSeek v3.2 MLA Unabsorbed mode parameters
    headdim = 192      # 128 (qk_nope_head_dim) + 64 (qk_rope_head_dim)
    headdim_v = 128    # v_head_dim
    nheads = 8         # Use fewer heads for testing (128 in production)
    nheads_kv = nheads # MLA unabsorbed mode has same Q/KV heads
    
    # Get tile sizes (should be kBlockM=128, kBlockN=128 for this config)
    kBlockM, kBlockN = get_tile_size(
        headdim=headdim,
        headdim_v=headdim_v,
        qkv_dtype=dtype,
        is_causal=False,
        window_size_left=-1,
        window_size_right=-1,
        has_softcap=False,
    )
    print(f"MLA tile sizes: kBlockM={kBlockM}, kBlockN={kBlockN}")
    
    # Generate inputs (batch format for reference)
    q = torch.randn(batch_size, seqlen_q, nheads, headdim, dtype=dtype, device=device)
    k_cache = torch.randn(batch_size, cache_seqlen, nheads_kv, headdim, dtype=dtype, device=device)
    v_cache = torch.randn(batch_size, cache_seqlen, nheads_kv, headdim_v, dtype=dtype, device=device)
    cache_seqlens = torch.full((batch_size,), cache_seqlen, dtype=torch.int32, device=device)
    
    # Limit topk to available cache
    actual_topk = min(topk, cache_seqlen)
    
    # Generate topk indices
    topk_indices = generate_random_topk_indices(
        batch_size, seqlen_q, cache_seqlens, actual_topk, device=device
    )
    
    # Generate sparse mask
    fine_mask, coarse_mask, cu_m_blocks_q = prepare_sparse_mask_kvcache(
        topk_indices, cache_seqlens, kBlockN, kBlockM
    )
    
    # Compute reference
    out_ref = reference_sparse_attention_kvcache(
        q, k_cache, v_cache, topk_indices, cache_seqlens
    )
    
    # For sparse mask with kvcache, we need to use varlen-Q mode
    # Convert Q from batch format [batch, seqlen_q, nheads, headdim] to varlen format [total_q, nheads, headdim]
    total_q = batch_size * seqlen_q
    q_varlen = q.reshape(total_q, nheads, headdim)
    cu_seqlens_q = torch.arange(0, (batch_size + 1) * seqlen_q, seqlen_q, dtype=torch.int32, device=device)
    
    # Compute FA3 with sparse mask
    out_fa3 = flash_attn_with_kvcache(
        q=q_varlen,
        k_cache=k_cache,
        v_cache=v_cache,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=seqlen_q,
        sparse_mask_fine=fine_mask,
        sparse_mask_coarse=coarse_mask,
        cu_m_blocks_q=cu_m_blocks_q,
    )
    
    # Convert output back to batch format for comparison
    out_fa3 = out_fa3.reshape(batch_size, seqlen_q, nheads, headdim_v)
    
    # Compare results
    print(f"\nMLA test: batch={batch_size}, seqlen_q={seqlen_q}, cache={cache_seqlen}, "
          f"topk={actual_topk}, headdim={headdim}, headdim_v={headdim_v}")
    return check_and_print_results(out_fa3, out_ref, "MLA Test")


@pytest.mark.parametrize("batch_size", [1, 2, 4])
@pytest.mark.parametrize("seqlen_q", [8, 64, 128, 256])
@pytest.mark.parametrize("cache_seqlen", [512, 1024, 2048])
@pytest.mark.parametrize("topk", [64, 128, 512])
@pytest.mark.parametrize("headdim", [64, 128])
@pytest.mark.parametrize("nheads_kv", [4, 8])
@pytest.mark.parametrize("gqa_ratio", [1, 2])
def test_flash_attn_kvcache_sparse_prefill(
    batch_size, seqlen_q, cache_seqlen, topk, headdim, nheads_kv, gqa_ratio
):
    """
    Test sparse attention with KV cache in prefill scenario (seqlen_q > 1).
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    dtype = torch.bfloat16
    
    nheads = nheads_kv * gqa_ratio
    headdim_v = headdim
    
    # Get tile sizes
    kBlockM, kBlockN = get_tile_size(
        headdim=headdim,
        headdim_v=headdim_v,
        qkv_dtype=dtype,
        is_causal=False,
        window_size_left=-1,
        window_size_right=-1,
        has_softcap=False,
    )
    
    # Generate inputs (batch format for reference)
    q = torch.randn(batch_size, seqlen_q, nheads, headdim, dtype=dtype, device=device)
    k_cache = torch.randn(batch_size, cache_seqlen, nheads_kv, headdim, dtype=dtype, device=device)
    v_cache = torch.randn(batch_size, cache_seqlen, nheads_kv, headdim_v, dtype=dtype, device=device)
    cache_seqlens = torch.full((batch_size,), cache_seqlen, dtype=torch.int32, device=device)
    
    # Generate topk indices
    topk_indices = generate_random_topk_indices(
        batch_size, seqlen_q, cache_seqlens, topk, device=device
    )
    
    # Generate sparse mask
    fine_mask, coarse_mask, cu_m_blocks_q = prepare_sparse_mask_kvcache(
        topk_indices, cache_seqlens, kBlockN, kBlockM
    )
    
    # Compute reference
    out_ref = reference_sparse_attention_kvcache(
        q, k_cache, v_cache, topk_indices, cache_seqlens
    )
    
    # For sparse mask with kvcache, we need to use varlen-Q mode
    # Convert Q from batch format [batch, seqlen_q, nheads, headdim] to varlen format [total_q, nheads, headdim]
    total_q = batch_size * seqlen_q
    q_varlen = q.reshape(total_q, nheads, headdim)
    cu_seqlens_q = torch.arange(0, (batch_size + 1) * seqlen_q, seqlen_q, dtype=torch.int32, device=device)
    
    # Compute FA3 with sparse mask
    out_fa3 = flash_attn_with_kvcache(
        q=q_varlen,
        k_cache=k_cache,
        v_cache=v_cache,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=seqlen_q,
        sparse_mask_fine=fine_mask,
        sparse_mask_coarse=coarse_mask,
        cu_m_blocks_q=cu_m_blocks_q,
    )
    
    # Convert output back to batch format for comparison
    out_fa3 = out_fa3.reshape(batch_size, seqlen_q, nheads, headdim_v)
    
    # Compare results
    print(f"\nPrefill test: batch={batch_size}, seqlen_q={seqlen_q}, cache={cache_seqlen}, "
          f"topk={topk}, headdim={headdim}, nheads={nheads}")
    return check_and_print_results(out_fa3, out_ref, "Prefill Test")


# ============================================================================
# New Decode Tests - Edge Cases and Special Scenarios
# ============================================================================

def _run_decode_test_helper(
    batch_size: int,
    cache_seqlens: torch.Tensor,
    topk_indices: torch.Tensor,
    headdim: int = 128,
    headdim_v: int = 128,
    nheads: int = 8,
    nheads_kv: int = 8,
    test_name: str = "Test",
):
    """Helper function to run a decode test with given parameters."""
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
        return False
    
    device = torch.device("cuda")
    dtype = torch.bfloat16
    seqlen_q = 1
    
    max_cache_seqlen = cache_seqlens.max().item()
    
    kBlockM, kBlockN = get_tile_size(
        headdim=headdim, headdim_v=headdim_v, qkv_dtype=dtype,
        is_causal=False, window_size_left=-1, window_size_right=-1, has_softcap=False
    )
    
    q = torch.randn(batch_size, seqlen_q, nheads, headdim, dtype=dtype, device=device)
    k_cache = torch.randn(batch_size, max_cache_seqlen, nheads_kv, headdim, dtype=dtype, device=device)
    v_cache = torch.randn(batch_size, max_cache_seqlen, nheads_kv, headdim_v, dtype=dtype, device=device)
    
    fine_mask, coarse_mask, cu_m_blocks_q = prepare_sparse_mask_kvcache(
        topk_indices, cache_seqlens, kBlockN, kBlockM
    )
    
    out_ref = reference_sparse_attention_kvcache(q, k_cache, v_cache, topk_indices, cache_seqlens)
    
    total_q = batch_size * seqlen_q
    q_varlen = q.reshape(total_q, nheads, headdim)
    cu_seqlens_q = torch.arange(0, (batch_size + 1) * seqlen_q, seqlen_q, dtype=torch.int32, device=device)
    
    out_fa3 = flash_attn_with_kvcache(
        q=q_varlen, k_cache=k_cache, v_cache=v_cache,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=seqlen_q,
        sparse_mask_fine=fine_mask,
        sparse_mask_coarse=coarse_mask,
        cu_m_blocks_q=cu_m_blocks_q,
    )
    
    out_fa3 = out_fa3.reshape(batch_size, seqlen_q, nheads, headdim_v)
    
    return check_and_print_results(out_fa3, out_ref, test_name)


@pytest.mark.parametrize("batch_size", [1, 4, 8, 16])
@pytest.mark.parametrize("cache_seqlen", [128, 256, 512, 1024, 2048])
def test_decode_all_selected_mask(batch_size, cache_seqlen):
    """
    Test decode with ALL K tokens selected (equivalent to dense attention).
    This verifies sparse mask implementation correctness when topk = cache_seqlen.
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    seqlen_q = 1
    
    cache_seqlens = torch.full((batch_size,), cache_seqlen, dtype=torch.int32, device=device)
    topk_indices = generate_all_selected_topk_indices(
        batch_size, seqlen_q, cache_seqlens, device=device
    )
    
    print(f"\nAll selected mask test: batch={batch_size}, cache={cache_seqlen}, "
          f"topk={topk_indices.shape[-1]} (all)")
    return _run_decode_test_helper(
        batch_size, cache_seqlens, topk_indices, test_name="All Selected Mask"
    )


@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("cache_seqlen", [64, 256])
def test_decode_no_selected_mask(batch_size, cache_seqlen):
    """
    Test decode with NO K tokens selected (all -1).
    This is an edge case where output should match reference (NaN or 0).
    Note: This test may produce NaN outputs which is expected behavior.
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    dtype = torch.bfloat16
    seqlen_q = 1
    topk = 64
    headdim = 128
    headdim_v = 128
    nheads = 8
    nheads_kv = 8
    
    cache_seqlens = torch.full((batch_size,), cache_seqlen, dtype=torch.int32, device=device)
    topk_indices = generate_no_selected_topk_indices(batch_size, seqlen_q, topk, device=device)
    
    kBlockM, kBlockN = get_tile_size(
        headdim=headdim, headdim_v=headdim_v, qkv_dtype=dtype,
        is_causal=False, window_size_left=-1, window_size_right=-1, has_softcap=False
    )
    
    q = torch.randn(batch_size, seqlen_q, nheads, headdim, dtype=dtype, device=device)
    k_cache = torch.randn(batch_size, cache_seqlen, nheads_kv, headdim, dtype=dtype, device=device)
    v_cache = torch.randn(batch_size, cache_seqlen, nheads_kv, headdim_v, dtype=dtype, device=device)
    
    fine_mask, coarse_mask, cu_m_blocks_q = prepare_sparse_mask_kvcache(
        topk_indices, cache_seqlens, kBlockN, kBlockM
    )
    
    out_ref = reference_sparse_attention_kvcache(q, k_cache, v_cache, topk_indices, cache_seqlens)
    
    total_q = batch_size * seqlen_q
    q_varlen = q.reshape(total_q, nheads, headdim)
    cu_seqlens_q = torch.arange(0, (batch_size + 1) * seqlen_q, seqlen_q, dtype=torch.int32, device=device)
    
    out_fa3 = flash_attn_with_kvcache(
        q=q_varlen, k_cache=k_cache, v_cache=v_cache,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=seqlen_q,
        sparse_mask_fine=fine_mask,
        sparse_mask_coarse=coarse_mask,
        cu_m_blocks_q=cu_m_blocks_q,
    )
    out_fa3 = out_fa3.reshape(batch_size, seqlen_q, nheads, headdim_v)
    
    print(f"\nNo selected mask test: batch={batch_size}, cache={cache_seqlen}")
    
    # For no selection, both outputs should be NaN (or match in some other way)
    # Check if both are NaN or both match
    fa3_nan = torch.isnan(out_fa3).all()
    ref_nan = torch.isnan(out_ref).all()
    
    if fa3_nan and ref_nan:
        print("  ✓ Both outputs are NaN (expected for no selection)")
        return True
    elif fa3_nan or ref_nan:
        print(f"  ✗ NaN mismatch: FA3 all NaN={fa3_nan}, Ref all NaN={ref_nan}")
        return False
    else:
        return check_and_print_results(out_fa3, out_ref, "No Selected Mask")


def test_decode_extreme_variable_cache_lens():
    """
    Test decode with extremely variable cache lengths across batches.
    Includes very short caches (less than kBlockN) and very long caches.
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    seqlen_q = 1
    topk = 64
    
    # Extreme variation: 1, 64, 4096, 128
    cache_seqlens = torch.tensor([1, 64, 4096, 128], dtype=torch.int32, device=device)
    batch_size = len(cache_seqlens)
    
    topk_indices = generate_random_topk_indices(
        batch_size, seqlen_q, cache_seqlens, topk, device=device
    )
    
    print(f"\nExtreme variable cache lens test: cache_seqlens={cache_seqlens.tolist()}")
    return _run_decode_test_helper(
        batch_size, cache_seqlens, topk_indices, test_name="Extreme Variable Cache Lens"
    )


@pytest.mark.parametrize("cache_seqlen", [1, 2, 10, 63, 64, 65, 127, 128, 129, 255, 256, 257])
def test_decode_single_batch_edge_cases(cache_seqlen):
    """
    Test decode with single batch and various cache lengths around block boundaries.
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    batch_size = 1
    seqlen_q = 1
    topk = min(64, cache_seqlen)
    
    cache_seqlens = torch.tensor([cache_seqlen], dtype=torch.int32, device=device)
    topk_indices = generate_random_topk_indices(
        batch_size, seqlen_q, cache_seqlens, topk, device=device
    )
    
    print(f"\nSingle batch edge case: cache_seqlen={cache_seqlen}, topk={topk}")
    return _run_decode_test_helper(
        batch_size, cache_seqlens, topk_indices, test_name=f"Single Batch (cache={cache_seqlen})"
    )


@pytest.mark.parametrize("batch_size", [32, 64, 128])
def test_decode_large_batch(batch_size):
    """
    Test decode with large batch sizes (simulating high-throughput inference).
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    seqlen_q = 1
    cache_seqlen = 512
    topk = 64
    
    cache_seqlens = torch.full((batch_size,), cache_seqlen, dtype=torch.int32, device=device)
    topk_indices = generate_random_topk_indices(
        batch_size, seqlen_q, cache_seqlens, topk, device=device
    )
    
    print(f"\nLarge batch test: batch={batch_size}, cache={cache_seqlen}, topk={topk}")
    return _run_decode_test_helper(
        batch_size, cache_seqlens, topk_indices, test_name=f"Large Batch ({batch_size})"
    )


@pytest.mark.parametrize("cache_seqlen", [64, 128, 192, 256, 384, 512])
def test_decode_block_alignment(cache_seqlen):
    """
    Test decode with cache lengths that are/aren't multiples of kBlockN.
    kBlockN is typically 64 or 128, so we test various alignments.
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    dtype = torch.bfloat16
    batch_size = 4
    seqlen_q = 1
    headdim = 128
    headdim_v = 128
    
    kBlockM, kBlockN = get_tile_size(
        headdim=headdim, headdim_v=headdim_v, qkv_dtype=dtype,
        is_causal=False, window_size_left=-1, window_size_right=-1, has_softcap=False
    )
    
    # Test topk that spans multiple blocks
    topk = min(256, cache_seqlen)
    
    cache_seqlens = torch.full((batch_size,), cache_seqlen, dtype=torch.int32, device=device)
    topk_indices = generate_random_topk_indices(
        batch_size, seqlen_q, cache_seqlens, topk, device=device
    )
    
    is_aligned = (cache_seqlen % kBlockN) == 0
    print(f"\nBlock alignment test: cache={cache_seqlen}, kBlockN={kBlockN}, "
          f"aligned={is_aligned}, topk={topk}")
    return _run_decode_test_helper(
        batch_size, cache_seqlens, topk_indices, 
        test_name=f"Block Alignment (cache={cache_seqlen}, aligned={is_aligned})"
    )


@pytest.mark.parametrize("topk", [1, 2, 16, 64, 128, 256, 512])
def test_decode_topk_edge_cases(topk):
    """
    Test decode with various topk values including boundary cases.
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    batch_size = 4
    seqlen_q = 1
    cache_seqlen = 512
    
    cache_seqlens = torch.full((batch_size,), cache_seqlen, dtype=torch.int32, device=device)
    actual_topk = min(topk, cache_seqlen)
    topk_indices = generate_random_topk_indices(
        batch_size, seqlen_q, cache_seqlens, actual_topk, device=device
    )
    
    print(f"\nTopk edge case: topk={topk} (actual={actual_topk}), cache={cache_seqlen}")
    return _run_decode_test_helper(
        batch_size, cache_seqlens, topk_indices, test_name=f"Topk Edge Case (topk={topk})"
    )


def test_decode_topk_greater_than_cache():
    """
    Test decode when topk > cache_seqlen (should auto-limit to cache_seqlen).
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    batch_size = 4
    seqlen_q = 1
    cache_seqlen = 64
    topk = 256  # Greater than cache_seqlen
    
    cache_seqlens = torch.full((batch_size,), cache_seqlen, dtype=torch.int32, device=device)
    topk_indices = generate_random_topk_indices(
        batch_size, seqlen_q, cache_seqlens, topk, device=device
    )
    
    # Verify that actual selection is limited to cache_seqlen
    valid_count = (topk_indices >= 0).sum(dim=-1)
    assert (valid_count <= cache_seqlen).all(), "topk should be limited to cache_seqlen"
    
    print(f"\nTopk > cache test: topk={topk}, cache={cache_seqlen}, "
          f"actual_selected={valid_count[0].item()}")
    return _run_decode_test_helper(
        batch_size, cache_seqlens, topk_indices, test_name="Topk > Cache"
    )


@pytest.mark.parametrize("pattern", ["first", "last", "first_only", "last_only"])
def test_decode_special_topk_patterns(pattern):
    """
    Test decode with special topk selection patterns.
    - first: Select first topk K tokens
    - last: Select last topk K tokens  
    - first_only: Select only the first K token
    - last_only: Select only the last K token
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    batch_size = 4
    seqlen_q = 1
    cache_seqlen = 256
    topk = 64
    
    cache_seqlens = torch.full((batch_size,), cache_seqlen, dtype=torch.int32, device=device)
    
    if pattern == "first":
        topk_indices = generate_contiguous_topk_indices(
            batch_size, seqlen_q, cache_seqlens, topk, from_end=False, device=device
        )
    elif pattern == "last":
        topk_indices = generate_contiguous_topk_indices(
            batch_size, seqlen_q, cache_seqlens, topk, from_end=True, device=device
        )
    elif pattern == "first_only":
        topk_indices = generate_single_token_topk_indices(
            batch_size, seqlen_q, cache_seqlens, topk, select_first=True, device=device
        )
    elif pattern == "last_only":
        topk_indices = generate_single_token_topk_indices(
            batch_size, seqlen_q, cache_seqlens, topk, select_first=False, device=device
        )
    
    print(f"\nSpecial pattern test: pattern={pattern}, cache={cache_seqlen}, topk={topk}")
    return _run_decode_test_helper(
        batch_size, cache_seqlens, topk_indices, test_name=f"Special Pattern ({pattern})"
    )


@pytest.mark.parametrize("stride", [2, 4, 8, 16])
def test_decode_strided_selection(stride):
    """
    Test decode with strided K token selection (e.g., every 2nd, 4th token).
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    batch_size = 4
    seqlen_q = 1
    cache_seqlen = 512
    topk = 128
    
    cache_seqlens = torch.full((batch_size,), cache_seqlen, dtype=torch.int32, device=device)
    topk_indices = generate_strided_topk_indices(
        batch_size, seqlen_q, cache_seqlens, topk, stride=stride, device=device
    )
    
    expected_selected = min(topk, (cache_seqlen + stride - 1) // stride)
    print(f"\nStrided selection test: stride={stride}, expected_selected={expected_selected}")
    return _run_decode_test_helper(
        batch_size, cache_seqlens, topk_indices, test_name=f"Strided Selection (stride={stride})"
    )


def test_decode_mixed_batch_selection():
    """
    Test decode where different batches have different selection ratios.
    Some batches select all, some select none, some select partial.
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    batch_size = 4
    seqlen_q = 1
    cache_seqlen = 256
    topk = 128
    
    cache_seqlens = torch.full((batch_size,), cache_seqlen, dtype=torch.int32, device=device)
    
    # Pattern: [all, half, quarter, tenth]
    selection_pattern = [1.0, 0.5, 0.25, 0.1]
    topk_indices = generate_mixed_selection_topk_indices(
        batch_size, seqlen_q, cache_seqlens, topk, selection_pattern, device=device
    )
    
    print(f"\nMixed batch selection test: pattern={selection_pattern}")
    return _run_decode_test_helper(
        batch_size, cache_seqlens, topk_indices, test_name="Mixed Batch Selection"
    )


@pytest.mark.parametrize("cache_seqlen", [1, 2, 5, 10, 32, 63])
def test_decode_very_short_cache(cache_seqlen):
    """
    Test decode with very short cache lengths (less than one block).
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    batch_size = 4
    seqlen_q = 1
    topk = min(32, cache_seqlen)
    
    cache_seqlens = torch.full((batch_size,), cache_seqlen, dtype=torch.int32, device=device)
    topk_indices = generate_random_topk_indices(
        batch_size, seqlen_q, cache_seqlens, topk, device=device
    )
    
    print(f"\nVery short cache test: cache={cache_seqlen}, topk={topk}")
    return _run_decode_test_helper(
        batch_size, cache_seqlens, topk_indices, test_name=f"Very Short Cache ({cache_seqlen})"
    )


@pytest.mark.parametrize("cache_seqlen", [2048, 4096, 8192])
def test_decode_long_cache(cache_seqlen):
    """
    Test decode with long cache lengths.
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    batch_size = 4
    seqlen_q = 1
    topk = 512
    
    cache_seqlens = torch.full((batch_size,), cache_seqlen, dtype=torch.int32, device=device)
    topk_indices = generate_random_topk_indices(
        batch_size, seqlen_q, cache_seqlens, topk, device=device
    )
    
    print(f"\nLong cache test: cache={cache_seqlen}, topk={topk}")
    return _run_decode_test_helper(
        batch_size, cache_seqlens, topk_indices, test_name=f"Long Cache ({cache_seqlen})"
    )


@pytest.mark.parametrize("headdim,headdim_v", [(64, 64), (128, 128), (192, 128), (256, 256)])
def test_decode_headdim_combinations(headdim, headdim_v):
    """
    Test decode with various headdim and headdim_v combinations.
    Includes MLA configuration (headdim=192, headdim_v=128).
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    dtype = torch.bfloat16
    batch_size = 4
    seqlen_q = 1
    cache_seqlen = 512
    topk = 64
    nheads = 8
    nheads_kv = 8
    
    cache_seqlens = torch.full((batch_size,), cache_seqlen, dtype=torch.int32, device=device)
    topk_indices = generate_random_topk_indices(
        batch_size, seqlen_q, cache_seqlens, topk, device=device
    )
    
    print(f"\nHeaddim combination test: headdim={headdim}, headdim_v={headdim_v}")
    return _run_decode_test_helper(
        batch_size, cache_seqlens, topk_indices,
        headdim=headdim, headdim_v=headdim_v, nheads=nheads, nheads_kv=nheads_kv,
        test_name=f"Headdim ({headdim}/{headdim_v})"
    )


@pytest.mark.parametrize("gqa_ratio", [1, 2, 4, 8])
def test_decode_gqa_ratios(gqa_ratio):
    """
    Test decode with various GQA (Grouped Query Attention) ratios.
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    batch_size = 4
    seqlen_q = 1
    cache_seqlen = 512
    topk = 64
    nheads_kv = 4
    nheads = nheads_kv * gqa_ratio
    
    cache_seqlens = torch.full((batch_size,), cache_seqlen, dtype=torch.int32, device=device)
    topk_indices = generate_random_topk_indices(
        batch_size, seqlen_q, cache_seqlens, topk, device=device
    )
    
    print(f"\nGQA ratio test: gqa_ratio={gqa_ratio}, nheads={nheads}, nheads_kv={nheads_kv}")
    return _run_decode_test_helper(
        batch_size, cache_seqlens, topk_indices,
        nheads=nheads, nheads_kv=nheads_kv,
        test_name=f"GQA Ratio ({gqa_ratio}x)"
    )


def test_decode_mqa():
    """
    Test decode with MQA (Multi-Query Attention) where nheads_kv = 1.
    """
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        pytest.skip("flash_attn_3 not installed")
    
    device = torch.device("cuda")
    batch_size = 4
    seqlen_q = 1
    cache_seqlen = 512
    topk = 64
    nheads = 8
    nheads_kv = 1  # MQA
    
    cache_seqlens = torch.full((batch_size,), cache_seqlen, dtype=torch.int32, device=device)
    topk_indices = generate_random_topk_indices(
        batch_size, seqlen_q, cache_seqlens, topk, device=device
    )
    
    print(f"\nMQA test: nheads={nheads}, nheads_kv={nheads_kv}")
    return _run_decode_test_helper(
        batch_size, cache_seqlens, topk_indices,
        nheads=nheads, nheads_kv=nheads_kv,
        test_name="MQA"
    )


# ============================================================================
# Main function for standalone testing
# ============================================================================

def main():
    """Run tests as a standalone script."""
    print("=" * 80)
    print("flash_attn_with_kvcache Sparse Mask Tests (Decode Focus)")
    print("=" * 80)
    
    if not torch.cuda.is_available():
        print("CUDA not available, skipping tests")
        return
    
    print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch Version: {torch.__version__}")
    print()
    
    try:
        from flash_attn_interface import flash_attn_with_kvcache, get_tile_size
    except ImportError:
        print("flash_attn_3 not installed. Please run: cd hopper && pip install -e .")
        return
    
    all_passed = True
    test_count = 0
    
    # ==================== Basic Tests ====================
    print("=" * 80)
    print("SECTION 1: Basic Tests")
    print("=" * 80)
    
    # Test 1: Basic decode
    test_count += 1
    print(f"\n{'='*60}")
    print(f"Test {test_count}: Basic Decode (seqlen_q=1)")
    print("=" * 60)
    passed = test_flash_attn_kvcache_sparse_decode(
        batch_size=4, cache_seqlen=512, topk=64, headdim=128, nheads_kv=8, gqa_ratio=1
    )
    all_passed = all_passed and passed
    
    # Test 2: Basic prefill
    test_count += 1
    print(f"\n{'='*60}")
    print(f"Test {test_count}: Basic Prefill (seqlen_q=64)")
    print("=" * 60)
    passed = test_flash_attn_kvcache_sparse_prefill(
        batch_size=2, seqlen_q=64, cache_seqlen=512, topk=128, headdim=128, nheads_kv=8, gqa_ratio=1
    )
    all_passed = all_passed and passed
    
    # Test 3: MLA config
    test_count += 1
    print(f"\n{'='*60}")
    print(f"Test {test_count}: DeepSeek MLA Configuration")
    print("=" * 60)
    passed = test_flash_attn_kvcache_sparse_mla(
        batch_size=2, seqlen_q=1, cache_seqlen=1024, topk=512
    )
    all_passed = all_passed and passed
    
    # ==================== Variable Length Tests ====================
    print("\n" + "=" * 80)
    print("SECTION 2: Variable Length Tests")
    print("=" * 80)
    
    # Test 4: Variable cache lengths
    test_count += 1
    print(f"\n{'='*60}")
    print(f"Test {test_count}: Variable Cache Lengths")
    print("=" * 60)
    passed = test_flash_attn_kvcache_sparse_variable_cache_lens()
    all_passed = all_passed and passed
    
    # Test 5: Extreme variable cache lengths
    test_count += 1
    print(f"\n{'='*60}")
    print(f"Test {test_count}: Extreme Variable Cache Lengths")
    print("=" * 60)
    passed = test_decode_extreme_variable_cache_lens()
    all_passed = all_passed and passed
    
    # ==================== Mask Selection Tests ====================
    print("\n" + "=" * 80)
    print("SECTION 3: Mask Selection Edge Cases")
    print("=" * 80)
    
    # Test 6: All selected mask (dense attention)
    test_count += 1
    print(f"\n{'='*60}")
    print(f"Test {test_count}: All Selected Mask (Dense Attention)")
    print("=" * 60)
    passed = test_decode_all_selected_mask(batch_size=4, cache_seqlen=1024)
    all_passed = all_passed and passed
    
    # Test 7: No selected mask
    test_count += 1
    print(f"\n{'='*60}")
    print(f"Test {test_count}: No Selected Mask")
    print("=" * 60)
    passed = test_decode_no_selected_mask(batch_size=4, cache_seqlen=256)
    all_passed = all_passed and passed
    
    # Test 8: Mixed batch selection
    test_count += 1
    print(f"\n{'='*60}")
    print(f"Test {test_count}: Mixed Batch Selection")
    print("=" * 60)
    passed = test_decode_mixed_batch_selection()
    all_passed = all_passed and passed
    
    # ==================== Special Pattern Tests ====================
    print("\n" + "=" * 80)
    print("SECTION 4: Special Selection Patterns")
    print("=" * 80)
    
    # Test 9-12: Special patterns
    for pattern in ["first", "last", "first_only", "last_only"]:
        test_count += 1
        print(f"\n{'='*60}")
        print(f"Test {test_count}: Special Pattern - {pattern}")
        print("=" * 60)
        passed = test_decode_special_topk_patterns(pattern)
        all_passed = all_passed and passed
    
    # Test 13: Strided selection
    test_count += 1
    print(f"\n{'='*60}")
    print(f"Test {test_count}: Strided Selection (stride=4)")
    print("=" * 60)
    passed = test_decode_strided_selection(stride=4)
    all_passed = all_passed and passed
    
    # ==================== Cache Length Edge Cases ====================
    print("\n" + "=" * 80)
    print("SECTION 5: Cache Length Edge Cases")
    print("=" * 80)
    
    # Test 14: Very short cache
    test_count += 1
    print(f"\n{'='*60}")
    print(f"Test {test_count}: Very Short Cache (cache=10)")
    print("=" * 60)
    passed = test_decode_very_short_cache(cache_seqlen=10)
    all_passed = all_passed and passed
    
    # Test 15: Cache length = 1
    test_count += 1
    print(f"\n{'='*60}")
    print(f"Test {test_count}: Minimal Cache (cache=1)")
    print("=" * 60)
    passed = test_decode_single_batch_edge_cases(cache_seqlen=1)
    all_passed = all_passed and passed
    
    # Test 16: Long cache
    test_count += 1
    print(f"\n{'='*60}")
    print(f"Test {test_count}: Long Cache (cache=4096)")
    print("=" * 60)
    passed = test_decode_long_cache(cache_seqlen=4096)
    all_passed = all_passed and passed
    
    # ==================== Block Alignment Tests ====================
    print("\n" + "=" * 80)
    print("SECTION 6: Block Alignment Tests")
    print("=" * 80)
    
    # Test 17-18: Block alignment
    for cache_len in [128, 129]:
        test_count += 1
        print(f"\n{'='*60}")
        print(f"Test {test_count}: Block Alignment (cache={cache_len})")
        print("=" * 60)
        passed = test_decode_block_alignment(cache_seqlen=cache_len)
        all_passed = all_passed and passed
    
    # ==================== Topk Edge Cases ====================
    print("\n" + "=" * 80)
    print("SECTION 7: Topk Edge Cases")
    print("=" * 80)
    
    # Test 19: topk=1
    test_count += 1
    print(f"\n{'='*60}")
    print(f"Test {test_count}: Minimal Topk (topk=1)")
    print("=" * 60)
    passed = test_decode_topk_edge_cases(topk=1)
    all_passed = all_passed and passed
    
    # Test 20: topk > cache
    test_count += 1
    print(f"\n{'='*60}")
    print(f"Test {test_count}: Topk > Cache Length")
    print("=" * 60)
    passed = test_decode_topk_greater_than_cache()
    all_passed = all_passed and passed
    
    # ==================== Batch Size Tests ====================
    print("\n" + "=" * 80)
    print("SECTION 8: Batch Size Tests")
    print("=" * 80)
    
    # Test 21: Large batch
    test_count += 1
    print(f"\n{'='*60}")
    print(f"Test {test_count}: Large Batch (batch=64)")
    print("=" * 60)
    passed = test_decode_large_batch(batch_size=64)
    all_passed = all_passed and passed
    
    # ==================== Headdim Tests ====================
    print("\n" + "=" * 80)
    print("SECTION 9: Headdim Combinations")
    print("=" * 80)
    
    # Test 22-23: Various headdim
    for headdim, headdim_v in [(128, 128), (192, 128)]:
        test_count += 1
        print(f"\n{'='*60}")
        print(f"Test {test_count}: Headdim Combination ({headdim}/{headdim_v})")
        print("=" * 60)
        passed = test_decode_headdim_combinations(headdim, headdim_v)
        all_passed = all_passed and passed
    
    # ==================== GQA/MQA Tests ====================
    print("\n" + "=" * 80)
    print("SECTION 10: GQA/MQA Tests")
    print("=" * 80)
    
    # Test 24: GQA ratio 4
    test_count += 1
    print(f"\n{'='*60}")
    print(f"Test {test_count}: GQA Ratio 4x")
    print("=" * 60)
    passed = test_decode_gqa_ratios(gqa_ratio=4)
    all_passed = all_passed and passed
    
    # Test 25: MQA
    test_count += 1
    print(f"\n{'='*60}")
    print(f"Test {test_count}: MQA (nheads_kv=1)")
    print("=" * 60)
    passed = test_decode_mqa()
    all_passed = all_passed and passed
    
    # ==================== Summary ====================
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    print(f"Total tests run: {test_count}")
    if all_passed:
        print("✓ All tests passed!")
    else:
        print("✗ Some tests failed!")
    print("=" * 80)


if __name__ == "__main__":
    main()
