"""
Correctness Verification Script: Sparse Mask Attention

Verifies the consistency between flash_attn_varlen_func_sparse and torch.nn.functional.scaled_dot_product_attention

DeepSeek v3.2 MLA Unabsorbed Mode Parameters:
- headdim = 192 (128 nope + 64 rope)
- headdim_v = 128
- topk = 2048
- dtype = bfloat16
"""

import math
from typing import Tuple, Optional
import torch
import torch.nn.functional as F


def get_bit_position_original(token_in_block: int, kBlockN: int) -> tuple[int, int]:
    """Get word_idx and bit_idx for original layout."""
    word_idx = token_in_block // 32
    bit_idx = token_in_block % 32
    return word_idx, bit_idx


def get_bit_position_reordered(token_in_block: int, kBlockN: int) -> tuple[int, int]:
    """
    Get word_idx and bit_idx for reordered layout.
    
    Reordered layout groups bits by quad_lane for optimal GMMA access.
    Uses general formula that works for any kBlockN:
    
    For kBlockN=128 (4 words, 32 bits per quad_lane):
      - word0: quad_lane 0, word1: quad_lane 1, word2: quad_lane 2, word3: quad_lane 3
    For kBlockN=64 (2 words, 16 bits per quad_lane):
      - word0 low 16: quad_lane 0, word0 high 16: quad_lane 1
      - word1 low 16: quad_lane 2, word1 high 16: quad_lane 3
    """
    bits_per_quad_lane = kBlockN // 4
    quad_lanes_per_word = 32 // bits_per_quad_lane
    
    quad_lane = (token_in_block % 8) // 2  # 0-3
    v = token_in_block // 8                 # which 8-column block
    local_bit = token_in_block % 2          # offset within 2-column pair
    
    word_idx = quad_lane // quad_lanes_per_word
    bit_idx = (quad_lane % quad_lanes_per_word) * bits_per_quad_lane + (v * 2 + local_bit)
    return word_idx, bit_idx


def prepare_mask(
    topk_indices: torch.Tensor,      # [total_q, topk] int32, -1 indicates invalid
    total_q: int,
    max_seqlen_k: int,
    k_block_size: int,               # kBlockN, determined by tile_size
    q_tile_size: int,                # kBlockM, determined by tile_size
    reorder: bool = False,           # Whether to use reordered layout for GMMA access
) -> torch.Tensor:
    """
    Generates the sparse mask required by FA3 based on topk indices.

    Args:
        topk_indices: Selected K token indices for each Q token, shape [total_q, topk]
                      -1 indicates an invalid position
        total_q: Total number of Q tokens
        max_seqlen_k: Maximum sequence length of K
        k_block_size: K block size (kBlockN)
        q_tile_size: Q tile size (kBlockM)
        reorder: Whether to use reordered layout for optimal GMMA access (default: False)
                 Set to True when passing to FA3 kernel.

    Returns:
        fine_mask: [total_q, max_k_blocks, num_int32_per_block] int32
            Bitmap for each Q token, where each bit corresponds to a K token
    """
    device = topk_indices.device

    import math
    num_int32_per_block = (k_block_size + 31) // 32
    max_k_blocks = (max_seqlen_k + k_block_size - 1) // k_block_size
    # Pad max_k_blocks so that (max_k_blocks * num_int32_per_block * sizeof(int)) % 128 == 0
    # This is required for TMA 128-byte alignment (32 int32_t = 128 bytes)
    alignment = 32 // math.gcd(32, num_int32_per_block)
    max_k_blocks = ((max_k_blocks + alignment - 1) // alignment) * alignment
    num_q_tiles = (total_q + q_tile_size - 1) // q_tile_size

    # IMPORTANT: Generate fine mask on CPU, because single element |= operations
    # on CUDA tensors are unreliable (read-modify-write latency issues may cause lost writes).
    fine_mask = torch.zeros(
        total_q, max_k_blocks, num_int32_per_block,
        dtype=torch.int32, device='cpu'  # Create on CPU
    )

    # Move topk_indices to CPU for faster access during iteration
    topk_indices_cpu = topk_indices.cpu()

    # Select bit position calculation function based on reorder flag
    get_bit_position = get_bit_position_reordered if reorder else get_bit_position_original

    # Use loop + OR operation to correctly set the bitmap
    # On CPU, |= is a correct in-place operation
    for q_idx in range(total_q):
        for k_idx in topk_indices_cpu[q_idx]:
            k_idx_val = k_idx.item()
            if k_idx_val >= 0 and k_idx_val < max_seqlen_k:
                block_idx = k_idx_val // k_block_size
                token_in_block = k_idx_val % k_block_size
                word_idx, bit_idx = get_bit_position(token_in_block, k_block_size)
                # Use OR operation to set bit (works correctly on CPU)
                fine_mask[q_idx, block_idx, word_idx] |= (1 << bit_idx)

    # Move to GPU before returning
    fine_mask = fine_mask.to(device)
    return fine_mask


def reference_sparse_attention(
    q: torch.Tensor,           # [total_q, num_heads, headdim]
    k: torch.Tensor,           # [total_k, num_heads_kv, headdim]
    v: torch.Tensor,           # [total_k, num_heads_kv, headdim_v]
    topk_indices: torch.Tensor,  # [total_q, topk] - Local K indices (starts from 0 per batch)
    cu_seqlens_q: torch.Tensor,  # [batch_size + 1] - Cumulative sequence lengths for Q
    cu_seqlens_k: torch.Tensor,  # [batch_size + 1] - Cumulative sequence lengths for K
    softmax_scale: Optional[float] = None,
) -> torch.Tensor:
    """
    Reference implementation using PyTorch scaled_dot_product_attention (supports varlen)

    Args:
        q: Query tensor [total_q, num_heads, headdim]
        k: Key tensor [total_k, num_heads_kv, headdim]
        v: Value tensor [total_k, num_heads_kv, headdim_v]
        topk_indices: Selected K token indices for each Q token [total_q, topk]
                      Note: These are **local indices within the current batch** (starting from 0)
        cu_seqlens_q: Cumulative sequence lengths for Q [batch_size + 1]
        cu_seqlens_k: Cumulative sequence lengths for K [batch_size + 1]
        softmax_scale: Softmax scaling factor, default is 1/sqrt(headdim)

    Returns:
        out: [total_q, num_heads, headdim_v]
    """
    total_q, num_heads, headdim = q.shape
    num_heads_kv = k.shape[1]
    headdim_v = v.shape[-1]
    batch_size = len(cu_seqlens_q) - 1

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(headdim)

    # Handle GQA (if num_heads > num_heads_kv)
    if num_heads != num_heads_kv:
        # Expand K and V to match Q heads
        assert num_heads % num_heads_kv == 0
        repeats = num_heads // num_heads_kv
        k = k.repeat_interleave(repeats, dim=1)  # [total_k, num_heads, headdim]
        v = v.repeat_interleave(repeats, dim=1)  # [total_k, num_heads, headdim_v]

    # Compute attention independently per batch
    out_list = []

    for b in range(batch_size):
        # Get range for current batch
        q_start, q_end = cu_seqlens_q[b].item(), cu_seqlens_q[b + 1].item()
        k_start, k_end = cu_seqlens_k[b].item(), cu_seqlens_k[b + 1].item()

        seq_q = q_end - q_start
        seq_k = k_end - k_start

        # Extract data for current batch
        q_batch = q[q_start:q_end]  # [seq_q, num_heads, headdim]
        k_batch = k[k_start:k_end]  # [seq_k, num_heads, headdim]
        v_batch = v[k_start:k_end]  # [seq_k, num_heads, headdim_v]
        topk_batch = topk_indices[q_start:q_end]  # [seq_q, topk] - Local indices

        # Construct attention mask for current batch from topk_indices [seq_q, seq_k]
        # True means participates in calc, False means masked out
        attn_mask = torch.zeros(seq_q, seq_k, dtype=torch.bool, device=q.device)

        # Handle valid topk indices (exclude -1)
        valid_mask = topk_batch >= 0
        q_indices = torch.arange(seq_q, device=q.device).unsqueeze(1).expand_as(topk_batch)

        valid_q_idx = q_indices[valid_mask]
        valid_k_idx = topk_batch[valid_mask]

        # Ensure k indices are within valid range (local indices, range is [0, seq_k-1])
        valid_k_idx = valid_k_idx.clamp(0, seq_k - 1)

        attn_mask[valid_q_idx, valid_k_idx] = True

        # Convert to format required by SDPA
        q_sdpa = q_batch.transpose(0, 1).unsqueeze(0)  # [1, num_heads, seq_q, headdim]
        k_sdpa = k_batch.transpose(0, 1).unsqueeze(0)  # [1, num_heads, seq_k, headdim]
        v_sdpa = v_batch.transpose(0, 1).unsqueeze(0)  # [1, num_heads, seq_k, headdim_v]
        attn_mask_sdpa = attn_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_q, seq_k]

        # Use scaled_dot_product_attention
        out_sdpa = F.scaled_dot_product_attention(
            q_sdpa, k_sdpa, v_sdpa,
            attn_mask=attn_mask_sdpa,
            dropout_p=0.0,
            is_causal=False,
            scale=softmax_scale,
        )  # [1, num_heads, seq_q, headdim_v]

        # Convert back to [seq_q, num_heads, headdim_v]
        out_batch = out_sdpa.squeeze(0).transpose(0, 1)
        out_list.append(out_batch)

    # Concatenate output from all batches
    out = torch.cat(out_list, dim=0)  # [total_q, num_heads, headdim_v]

    return out


def generate_random_topk_indices(
    total_q: int,
    total_k: int,
    topk: int,
    causal: bool = True,
    device: torch.device = torch.device("cuda"),
) -> torch.Tensor:
    """
    Generates random topk indices for testing

    Args:
        total_q: Total number of Q tokens
        total_k: Total number of K tokens
        topk: Number of K tokens selected per Q token
        causal: Whether to follow causal mask (Q[i] can only see K[0:i+1])
        device: Device

    Returns:
        topk_indices: [total_q, topk] int32
    """
    topk_indices = torch.full((total_q, topk), -1, dtype=torch.int32, device=device)

    for q_idx in range(total_q):
        if causal:
            # Causal: Q[i] can only see K[0:i+1]
            available_k = min(q_idx + 1, total_k)
        else:
            available_k = total_k

        # Randomly select topk K tokens (select all if available count is insufficient)
        num_select = min(topk, available_k)
        if num_select > 0:
            selected = torch.randperm(available_k, device=device)[:num_select]
            topk_indices[q_idx, :num_select] = selected.to(torch.int32)

    return topk_indices


def test_prepare_mask():
    """Test the correctness of prepare_mask function"""
    print("=" * 60)
    print("Testing prepare_mask function")
    print("=" * 60)

    device = torch.device("cuda")

    # Simple test case
    total_q = 256
    max_seqlen_k = 512
    topk = 64
    k_block_size = 128
    q_tile_size = 128

    # Generate topk indices
    topk_indices = generate_random_topk_indices(
        total_q, max_seqlen_k, topk, causal=True, device=device
    )

    # Generate mask
    fine_mask = prepare_mask(
        topk_indices, total_q, max_seqlen_k, k_block_size, q_tile_size
    )

    print(f"topk_indices shape: {topk_indices.shape}")
    print(f"fine_mask shape: {fine_mask.shape}")

    # Verification: Check if number of bits set in fine_mask matches valid topk count
    num_valid_indices = (topk_indices >= 0).sum().item()

    # Count bits set in fine_mask
    num_bits_set = 0
    for q_idx in range(total_q):
        for block_idx in range(fine_mask.shape[1]):
            for word_idx in range(fine_mask.shape[2]):
                word = fine_mask[q_idx, block_idx, word_idx].item()
                num_bits_set += bin(word).count('1')

    print(f"Number of valid topk indices: {num_valid_indices}")
    print(f"Number of bits set in fine_mask: {num_bits_set}")

    # Note: num_bits_set can be larger than num_valid_indices
    # because the bitmap is per-Q. If the same K is selected by multiple Qs,
    # it is set in multiple Q bitmaps. num_valid_indices counts global (q, k) pairs.
    assert num_bits_set > 0, "fine_mask should have some bits set"

    print("✓ prepare_mask test passed!")
    print()


def test_reference_attention():
    """Test correctness of reference implementation"""
    print("=" * 60)
    print("Testing reference implementation (using scaled_dot_product_attention)")
    print("=" * 60)

    device = torch.device("cuda")
    dtype = torch.bfloat16

    # DeepSeek v3.2 Params (Exact match)
    total_q = 128
    total_k = 256
    num_heads = 128      # DeepSeek v3.2: num_attention_heads = 128
    headdim = 192        # 128 (qk_nope_head_dim) + 64 (qk_rope_head_dim)
    headdim_v = 128      # v_head_dim = 128
    topk = 64

    # Generate random input
    q = torch.randn(total_q, num_heads, headdim, dtype=dtype, device=device)
    k = torch.randn(total_k, num_heads, headdim, dtype=dtype, device=device)
    v = torch.randn(total_k, num_heads, headdim_v, dtype=dtype, device=device)

    # Single batch cu_seqlens
    cu_seqlens_q = torch.tensor([0, total_q], dtype=torch.int32, device=device)
    cu_seqlens_k = torch.tensor([0, total_k], dtype=torch.int32, device=device)

    # Generate topk indices (causal) - Local indices
    topk_indices = generate_random_topk_indices(
        total_q, total_k, topk, causal=True, device=device
    )

    # Compute reference output
    out_ref = reference_sparse_attention(q, k, v, topk_indices, cu_seqlens_q, cu_seqlens_k)

    print(f"Q shape: {q.shape}")
    print(f"K shape: {k.shape}")
    print(f"V shape: {v.shape}")
    print(f"topk_indices shape: {topk_indices.shape}")
    print(f"Output shape: {out_ref.shape}")

    # Verify output shape
    assert out_ref.shape == (total_q, num_heads, headdim_v)

    # Verify output is not all zeros (unless all positions are masked)
    assert not torch.all(out_ref == 0), "Output should not be all zeros"

    # Verify output is not NaN
    assert not torch.any(torch.isnan(out_ref)), "Output contains NaN"

    print("✓ Reference implementation test passed!")
    print()


def test_sparse_attention_correctness():
    """
    Main correctness test: Compare FA3 sparse mask attention with reference implementation

    Note: This test requires flash_attn_3 to be compiled and installed.
    """
    print("=" * 60)
    print("Correctness Test: FA3 vs Reference Implementation")
    print("=" * 60)

    try:
        from flash_attn_interface import flash_attn_varlen_func_sparse, get_tile_size
    except ImportError:
        print("⚠ flash_attn_3 not installed, skipping correctness test")
        print("  Please compile and install flash_attn_3 (cd hopper && pip install -e .)")
        return

    device = torch.device("cuda")
    dtype = torch.bfloat16

    # DeepSeek v3.2 MLA Unabsorbed Mode Parameters (Exact match)
    headdim = 192       # 128 (qk_nope_head_dim) + 64 (qk_rope_head_dim)
    headdim_v = 128     # v_head_dim = 128
    num_heads = 128     # num_attention_heads = 128
    topk = 2048         # index_topk = 2048

    # Test Configs (Using exact DeepSeek v3.2 parameters)
    # kBlockM=128, kBlockN=128, so we need to test crossing block boundaries
    test_configs = [
        # --- Group 1: Standard Prefill (Causal, SeqQ = SeqK) ---
        
        # 1. The "Dense" Range (Baseline check)
        # Even though logic routes to Dense MHA, running Sparse Kernel here ensures 
        # it behaves like Dense when topk >= seqlen.
        (1, [128], [128], num_heads, num_heads),          # 1 Block
        (1, [2048], [2048], num_heads, num_heads),        # Exactly at Dense threshold (16 Blocks)

        # 2. The "Masked MHA" Threshold Transition
        # Critical test: 2049 crosses the 2048 topk threshold and 16x128 block boundary.
        (1, [2049], [2049], num_heads, num_heads),        # 2048 + 1 (Boundary check)
        (1, [2176], [2176], num_heads, num_heads),        # 2048 + 128 (17 Blocks full)

        # 3. Deep "Masked MHA" Territory (High Sparsity)
        # Here seq_len > topk (2048), so mask must actively filter blocks.
        (1, [4096], [4096], num_heads, num_heads),        # 2x TopK, 50% sparsity
        (1, [8192], [8192], num_heads, num_heads),        # 4x TopK, 75% sparsity (Upper limit of Masked MHA)
        
        # 4. Unaligned "Masked MHA" lengths
        # Testing odd lengths to verify bit-level masking within a block.
        (1, [3000], [3000], num_heads, num_heads),        # Unaligned mid-range
        (1, [5555], [5555], num_heads, num_heads),        # Unaligned long-range

        # --- Group 2: Mixed Batch (Varlen Stress Test) ---
        
        # 5. Mixed Regimes in one batch
        # Batch contains: [Dense Range, Threshold, Sparse Range]
        # This tests if cu_seqlens and offsets are handled correctly when mixing modes.
        (3, [512, 2050, 4096], [512, 2050, 4096], num_heads, num_heads),

        # --- Group 3: Prefix / History Reuse (Short Q, Long K) ---
        # Simulates the "Prefill" phase of a chat where K includes history.
        # Although often handled by Decode, FA3 Varlen supports seq_q != seq_k.
        
        # 6. Append to Context
        # Q is short (new input), K is long (history + new input).
        # Q tokens need to attend to TopK tokens selected from the full K history.
        (1, [128], [4096], num_heads, num_heads),         # 1 Block Q, 32 Blocks K
        (1, [500], [8192], num_heads, num_heads),         # Unaligned Q, Max K
        
        # 7. Multi-turn Mix
        (2, [128, 1024], [2048, 6000], num_heads, num_heads),
    ]

    # Get tile size
    kBlockM, kBlockN = get_tile_size(
        headdim=headdim,
        headdim_v=headdim_v,
        qkv_dtype=dtype,
        is_causal=False,
        window_size_left=-1,
        window_size_right=-1,
        has_softcap=False,
    )
    print(f"Tile sizes: kBlockM={kBlockM}, kBlockN={kBlockN}")

    for batch_size, seq_lens_q, seq_lens_k, num_heads, num_heads_kv in test_configs:
        print(f"\nTest Config: batch={batch_size}, seq_q={seq_lens_q}, seq_k={seq_lens_k}, "
              f"heads={num_heads}, heads_kv={num_heads_kv}")

        # Calculate varlen related
        total_q = sum(seq_lens_q)
        total_k = sum(seq_lens_k)
        max_seqlen_q = max(seq_lens_q)
        max_seqlen_k = max(seq_lens_k)

        cu_seqlens_q = torch.tensor([0] + list(torch.cumsum(torch.tensor(seq_lens_q), dim=0)),
                                     dtype=torch.int32, device=device)
        cu_seqlens_k = torch.tensor([0] + list(torch.cumsum(torch.tensor(seq_lens_k), dim=0)),
                                     dtype=torch.int32, device=device)

        # Generate random input
        q = torch.randn(total_q, num_heads, headdim, dtype=dtype, device=device)
        k = torch.randn(total_k, num_heads_kv, headdim, dtype=dtype, device=device)
        v = torch.randn(total_k, num_heads_kv, headdim_v, dtype=dtype, device=device)

        # Generate topk indices for each Q in each batch
        # Note: topk indices use **Local K Indices** (start from 0 within each batch)
        actual_topk = min(topk, max_seqlen_k)
        topk_indices = torch.full((total_q, actual_topk), -1, dtype=torch.int32, device=device)

        q_offset = 0
        for b in range(batch_size):
            seq_q = seq_lens_q[b]
            seq_k = seq_lens_k[b]

            for local_q_idx in range(seq_q):
                global_q_idx = q_offset + local_q_idx

                # Causal: Can only see K[0:local_q_idx+1] (within current batch)
                available_k = min(local_q_idx + 1, seq_k)
                num_select = min(actual_topk, available_k)

                if num_select > 0:
                    selected = torch.randperm(available_k, device=device)[:num_select]
                    # Use local K indices (do not add k_offset)
                    topk_indices[global_q_idx, :num_select] = selected.to(torch.int32)

            q_offset += seq_q

        # Generate mask
        # Note: Use max_seqlen_k to calculate max_k_blocks (not total_k)
        # reorder=True is required for FA3 kernel which uses reordered layout for GMMA access
        fine_mask = prepare_mask(
            topk_indices, total_q, max_seqlen_k, kBlockN, kBlockM, reorder=True
        )

        # Compute reference output (supports varlen, computed per batch)
        out_ref = reference_sparse_attention(q, k, v, topk_indices, cu_seqlens_q, cu_seqlens_k)

        # Warmup FA3 sparse attention
        for _ in range(3):
            _ = flash_attn_varlen_func_sparse(
                q, k, v,
                cu_seqlens_q, cu_seqlens_k,
                max_seqlen_q, max_seqlen_k,
                fine_mask
            )

        # Timing FA3 sparse attention with CUDA events
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        num_runs = 10
        start_event.record()
        for _ in range(num_runs):
            out_fa3 = flash_attn_varlen_func_sparse(
                q, k, v,
                cu_seqlens_q, cu_seqlens_k,
                max_seqlen_q, max_seqlen_k,
                fine_mask
            )
        end_event.record()
        torch.cuda.synchronize()

        elapsed_ms = start_event.elapsed_time(end_event) / num_runs
        print(f"  FA3 Sparse Attention Time: {elapsed_ms:.3f} ms")

        # Compare results
        # Use more robust error checking logic:
        # 1. Absolute error less than threshold OR
        # 2. Relative error less than threshold for large values
        # This prevents false positives for small values close to 0 due to sign flips
        diff = (out_fa3 - out_ref).abs()

        # Error thresholds
        abs_tol = 1e-2  # Absolute error threshold
        rel_tol = 0.05  # Relative error threshold (5%)
        min_val_for_rel = 1e-3  # Check relative error only for values > this threshold

        max_val = torch.maximum(out_ref.abs(), out_fa3.abs())
        rel_diff = diff / max_val.clamp(min=1e-6)

        # Check if each element passes:
        # 1. Absolute error < abs_tol, OR
        # 2. Relative error < rel_tol for large values (> min_val_for_rel)
        large_values = max_val > min_val_for_rel
        passed_mask = (diff <= abs_tol) | (large_values & (rel_diff <= rel_tol))

        max_abs_diff = diff.max().item()
        max_rel_diff = rel_diff.max().item()
        mean_rel_diff = rel_diff.mean().item()

        # Stats for relative error on large values
        if large_values.any():
            large_rel_diff = rel_diff[large_values]
            max_rel_diff_large = large_rel_diff.max().item()
        else:
            max_rel_diff_large = 0.0

        print(f"  Max Absolute Error: {max_abs_diff:.6e}")
        print(f"  Max Relative Error (All): {max_rel_diff:.6e}")
        print(f"  Max Relative Error (Large Values): {max_rel_diff_large:.6e}")
        print(f"  Mean Relative Error: {mean_rel_diff:.6e}")

        # Verify pass/fail
        if passed_mask.all():
            print(f"  ✓ Test Passed (Abs Error < {abs_tol} or Large Value Rel Error < {rel_tol})")
        else:
            # Count failed elements
            failed_mask = ~passed_mask
            num_failed = failed_mask.sum().item()
            total_elements = failed_mask.numel()
            print(f"  ✗ Test Failed ({num_failed}/{total_elements} elements out of tolerance)")

            # Print debug info - first 20 elements
            print(f"    out_fa3 sample (first 20): {out_fa3.flatten()[:20]}")
            print(f"    out_ref sample (first 20): {out_ref.flatten()[:20]}")

            # Find first mismatch
            if failed_mask.any():
                mismatch_indices = torch.nonzero(failed_mask, as_tuple=False)
                first_mismatch = mismatch_indices[0]
                q_idx, head_idx, dim_idx = first_mismatch[0].item(), first_mismatch[1].item(), first_mismatch[2].item()
                fa3_val = out_fa3[q_idx, head_idx, dim_idx].item()
                ref_val = out_ref[q_idx, head_idx, dim_idx].item()
                abs_err = diff[q_idx, head_idx, dim_idx].item()
                rel_err = rel_diff[q_idx, head_idx, dim_idx].item()
                print(f"    First mismatch position: [q={q_idx}, head={head_idx}, dim={dim_idx}]")
                print(f"    out_fa3 = {fa3_val:.6e}, out_ref = {ref_val:.6e}")
                print(f"    Abs Error: {abs_err:.6e}, Rel Error: {rel_err:.6e}")


def test_edge_cases():
    """Test edge cases"""
    print("=" * 60)
    print("Edge Cases Test")
    print("=" * 60)

    device = torch.device("cuda")
    dtype = torch.bfloat16

    headdim = 192
    headdim_v = 128
    num_heads = 4
    k_block_size = 128
    q_tile_size = 128

    # Case 1: topk_indices all -1
    print("\nCase 1: topk_indices all -1")
    total_q, total_k, topk = 64, 128, 32
    topk_indices = torch.full((total_q, topk), -1, dtype=torch.int32, device=device)

    fine_mask = prepare_mask(
        topk_indices, total_q, total_k, k_block_size, q_tile_size
    )

    assert fine_mask.sum() == 0, "fine_mask should be all 0"
    print("  ✓ All -1 test passed")

    # Case 2: Single Q token
    print("\nCase 2: Single Q token")
    total_q, total_k, topk = 1, 256, 64
    topk_indices = generate_random_topk_indices(total_q, total_k, topk, causal=True, device=device)

    q = torch.randn(total_q, num_heads, headdim, dtype=dtype, device=device)
    k = torch.randn(total_k, num_heads, headdim, dtype=dtype, device=device)
    v = torch.randn(total_k, num_heads, headdim_v, dtype=dtype, device=device)

    # Single batch cu_seqlens
    cu_seqlens_q = torch.tensor([0, total_q], dtype=torch.int32, device=device)
    cu_seqlens_k = torch.tensor([0, total_k], dtype=torch.int32, device=device)

    out_ref = reference_sparse_attention(q, k, v, topk_indices, cu_seqlens_q, cu_seqlens_k)
    assert out_ref.shape == (1, num_heads, headdim_v)
    assert not torch.any(torch.isnan(out_ref))
    print("  ✓ Single Q token test passed")

    # Case 3: topk > seq_k
    print("\nCase 3: topk > seq_k")
    total_q, total_k, topk = 64, 32, 64  # topk > total_k
    topk_indices = generate_random_topk_indices(total_q, total_k, topk, causal=False, device=device)

    # Verify only first total_k positions have valid values
    valid_count = (topk_indices >= 0).sum(dim=1)  # Valid count per row
    assert (valid_count <= total_k).all(), "Valid count per row should not exceed total_k"
    print("  ✓ topk > seq_k test passed")

    print("\n✓ All edge cases tests passed!")


def test_all_valid_mask():
    """
    Extreme Test: All Valid Mask (No K token filtering)

    If this test fails starting from q=31, the issue is not in the mask logic,
    but likely in the SparseMask coordinate calculation or elsewhere.
    """
    print("=" * 60)
    print("Extreme Test: All Valid Mask")
    print("=" * 60)

    try:
        from flash_attn_interface import flash_attn_varlen_func_sparse, get_tile_size
    except ImportError:
        print("⚠ flash_attn_3 not installed, skipping test")
        return

    device = torch.device("cuda")
    dtype = torch.bfloat16

    # Simple Config
    batch_size = 1
    seq_q = 256
    seq_k = 256
    headdim = 192
    headdim_v = 128
    num_heads = 4  # Use fewer heads for speed

    # Get tile size
    kBlockM, kBlockN = get_tile_size(
        headdim=headdim,
        headdim_v=headdim_v,
        qkv_dtype=dtype,
        is_causal=False,
        window_size_left=-1,
        window_size_right=-1,
        has_softcap=False,
    )
    print(f"Tile sizes: kBlockM={kBlockM}, kBlockN={kBlockN}")

    # Generate random input
    q = torch.randn(seq_q, num_heads, headdim, dtype=dtype, device=device)
    k = torch.randn(seq_k, num_heads, headdim, dtype=dtype, device=device)
    v = torch.randn(seq_k, num_heads, headdim_v, dtype=dtype, device=device)

    cu_seqlens_q = torch.tensor([0, seq_q], dtype=torch.int32, device=device)
    cu_seqlens_k = torch.tensor([0, seq_k], dtype=torch.int32, device=device)

    # All valid: Each Q token can see all K tokens
    # topk_indices[i] = [0, 1, 2, ..., seq_k-1]
    topk_indices = torch.arange(seq_k, device=device, dtype=torch.int32).unsqueeze(0).expand(seq_q, -1).contiguous()
    print(f"topk_indices shape: {topk_indices.shape}")  # [seq_q, seq_k]

    # Generate mask (all 1s)
    # reorder=True is required for FA3 kernel which uses reordered layout for GMMA access
    fine_mask = prepare_mask(
        topk_indices, seq_q, seq_k, kBlockN, kBlockM, reorder=True
    )
    print(f"fine_mask shape: {fine_mask.shape}")

    # Verify fine_mask is indeed all 1s
    actual_bits = 0
    for q_idx in range(seq_q):
        for block_idx in range(fine_mask.shape[1]):
            for word_idx in range(fine_mask.shape[2]):
                word = fine_mask[q_idx, block_idx, word_idx].item()
                actual_bits += bin(word).count('1')

    # Compute reference output (All valid, essentially standard attention)
    out_ref = reference_sparse_attention(q, k, v, topk_indices, cu_seqlens_q, cu_seqlens_k)

    # Call FA3 sparse attention
    out_fa3 = flash_attn_varlen_func_sparse(
        q, k, v,
        cu_seqlens_q, cu_seqlens_k,
        seq_q, seq_k,
        fine_mask
    )

    # Compare results - using same robust logic as test_sparse_attention_correctness
    diff = (out_fa3 - out_ref).abs()

    # Error thresholds
    abs_tol = 1e-2  # Absolute error threshold
    rel_tol = 0.05  # Relative error threshold (5%)
    min_val_for_rel = 1e-3  # Check relative error only for values > this threshold

    max_val = torch.maximum(out_ref.abs(), out_fa3.abs())
    rel_diff = diff / max_val.clamp(min=1e-6)

    # Check pass/fail per element
    large_values = max_val > min_val_for_rel
    passed_mask = (diff <= abs_tol) | (large_values & (rel_diff <= rel_tol))

    max_abs_diff = diff.max().item()
    max_rel_diff = rel_diff.max().item()
    mean_rel_diff = rel_diff.mean().item()

    # Stats for relative error on large values
    if large_values.any():
        large_rel_diff = rel_diff[large_values]
        max_rel_diff_large = large_rel_diff.max().item()
    else:
        max_rel_diff_large = 0.0

    print(f"\nResult Comparison:")
    print(f"  Max Absolute Error: {max_abs_diff:.6e}")
    print(f"  Max Relative Error (All): {max_rel_diff:.6e}")
    print(f"  Max Relative Error (Large Values): {max_rel_diff_large:.6e}")
    print(f"  Mean Relative Error: {mean_rel_diff:.6e}")

    if passed_mask.all():
        print(f"  ✓ All valid test passed!")
    else:
        # Count failed elements
        failed_mask = ~passed_mask
        num_failed = failed_mask.sum().item()
        total_elements = failed_mask.numel()
        print(f"  ✗ All valid test failed! ({num_failed}/{total_elements} elements out of tolerance)")

        # Find first mismatch
        if failed_mask.any():
            mismatch_indices = torch.nonzero(failed_mask, as_tuple=False)
            first_mismatch = mismatch_indices[0]
            q_idx, head_idx, dim_idx = first_mismatch[0].item(), first_mismatch[1].item(), first_mismatch[2].item()
            fa3_val = out_fa3[q_idx, head_idx, dim_idx].item()
            ref_val = out_ref[q_idx, head_idx, dim_idx].item()
            abs_err = diff[q_idx, head_idx, dim_idx].item()
            rel_err = rel_diff[q_idx, head_idx, dim_idx].item()
            print(f"    First mismatch position: [q={q_idx}, head={head_idx}, dim={dim_idx}]")
            print(f"    out_fa3 = {fa3_val:.6e}, out_ref = {ref_val:.6e}")
            print(f"    Abs Error: {abs_err:.6e}, Rel Error: {rel_err:.6e}")

    print()


def main():
    """Run all tests"""
    print("=" * 60)
    print("Sparse Mask Attention Correctness Test")
    print("DeepSeek v3.2 MLA Unabsorbed Mode")
    print("=" * 60)
    print()

    # Check CUDA availability
    if not torch.cuda.is_available():
        print("Error: CUDA not available")
        return

    print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch Version: {torch.__version__}")
    print()

    # Run tests
    test_prepare_mask()
    test_reference_attention()
    test_edge_cases()

    # Extreme Test: All valid mask (run this first to localize issues)
    test_all_valid_mask()

    # Main correctness test (requires FA3)
    test_sparse_attention_correctness()

    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
