"""
Performance Benchmark Script: Sparse Mask Attention

Benchmarks the performance of flash_attn_varlen_func_sparse with multiple runs
to compute average latency, standard deviation, and throughput.

DeepSeek v3.2 MLA Unabsorbed Mode Parameters:
- headdim = 192 (128 nope + 64 rope)
- headdim_v = 128
- topk = 2048
- dtype = bfloat16
"""

import math
import time
import argparse
from typing import List, Tuple, Optional, Dict
import torch
import numpy as np


def prepare_mask(
    topk_indices: torch.Tensor,      # [total_q, topk] int32, -1 indicates invalid
    total_q: int,
    max_seqlen_k: int,
    k_block_size: int,               # kBlockN, determined by tile_size
    q_tile_size: int,                # kBlockM, determined by tile_size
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

    Returns:
        fine_mask: [total_q, max_k_blocks, num_int32_per_block] int32
            Bitmap for each Q token, where each bit corresponds to a K token
    """
    device = topk_indices.device

    num_int32_per_block = (k_block_size + 31) // 32
    max_k_blocks = (max_seqlen_k + k_block_size - 1) // k_block_size
    # Pad max_k_blocks so that (max_k_blocks * num_int32_per_block * sizeof(int)) % 128 == 0
    # This is required for TMA 128-byte alignment (32 int32_t = 128 bytes)
    alignment = 32 // math.gcd(32, num_int32_per_block)
    max_k_blocks = ((max_k_blocks + alignment - 1) // alignment) * alignment

    # Generate fine mask on CPU for correctness
    fine_mask = torch.zeros(
        total_q, max_k_blocks, num_int32_per_block,
        dtype=torch.int32, device='cpu'
    )

    topk_indices_cpu = topk_indices.cpu()

    for q_idx in range(total_q):
        for k_idx in topk_indices_cpu[q_idx]:
            k_idx_val = k_idx.item()
            if k_idx_val >= 0 and k_idx_val < max_seqlen_k:
                block_idx = k_idx_val // k_block_size
                token_in_block = k_idx_val % k_block_size
                word_idx = token_in_block // 32
                bit_idx = token_in_block % 32
                fine_mask[q_idx, block_idx, word_idx] |= (1 << bit_idx)

    fine_mask = fine_mask.to(device)
    return fine_mask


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
            available_k = min(q_idx + 1, total_k)
        else:
            available_k = total_k

        num_select = min(topk, available_k)
        if num_select > 0:
            selected = torch.randperm(available_k, device=device)[:num_select]
            topk_indices[q_idx, :num_select] = selected.to(torch.int32)

    return topk_indices


def calculate_flops(
    batch_size: int,
    seq_q: int,
    seq_k: int,
    num_heads: int,
    headdim: int,
    headdim_v: int,
    topk: int,
    causal: bool = True,
) -> float:
    """
    Calculate theoretical FLOPs for sparse attention.
    
    For sparse attention, we only compute attention for topk K tokens per Q token.
    FLOPs = 2 * batch * heads * seq_q * topk * (headdim + headdim_v)
    
    - Q @ K^T: 2 * seq_q * topk * headdim
    - softmax: ~5 * seq_q * topk (negligible compared to matmul)
    - Attn @ V: 2 * seq_q * topk * headdim_v
    """
    # Effective topk per Q position (average for causal)
    if causal:
        # For causal, Q[i] can only attend to min(i+1, topk) positions
        # Average effective topk ≈ min(avg_available, topk)
        avg_available = (seq_q + 1) / 2
        effective_topk = min(avg_available, topk)
    else:
        effective_topk = min(topk, seq_k)
    
    # Q @ K^T and Attn @ V
    flops = 2 * batch_size * num_heads * seq_q * effective_topk * (headdim + headdim_v)
    
    return flops


def benchmark_single_config(
    batch_size: int,
    seq_lens_q: List[int],
    seq_lens_k: List[int],
    num_heads: int,
    num_heads_kv: int,
    headdim: int,
    headdim_v: int,
    topk: int,
    dtype: torch.dtype,
    num_warmup: int = 10,
    num_runs: int = 50,
    causal: bool = True,
) -> Dict:
    """
    Benchmark a single configuration.
    
    Returns:
        Dictionary containing timing statistics
    """
    try:
        from flash_attn_interface import flash_attn_varlen_func_sparse, get_tile_size
    except ImportError:
        raise ImportError("flash_attn_3 not installed. Please compile and install: cd hopper && pip install -e .")
    
    device = torch.device("cuda")
    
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
    
    # Calculate varlen related values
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
    
    # Generate topk indices
    actual_topk = min(topk, max_seqlen_k)
    topk_indices = torch.full((total_q, actual_topk), -1, dtype=torch.int32, device=device)
    
    q_offset = 0
    for b in range(batch_size):
        seq_q = seq_lens_q[b]
        seq_k = seq_lens_k[b]
        
        for local_q_idx in range(seq_q):
            global_q_idx = q_offset + local_q_idx
            
            if causal:
                available_k = min(local_q_idx + 1, seq_k)
            else:
                available_k = seq_k
            
            num_select = min(actual_topk, available_k)
            if num_select > 0:
                selected = torch.randperm(available_k, device=device)[:num_select]
                topk_indices[global_q_idx, :num_select] = selected.to(torch.int32)
        
        q_offset += seq_q
    
    # Generate mask
    fine_mask = prepare_mask(
        topk_indices, total_q, max_seqlen_k, kBlockN, kBlockM
    )
    
    # Warmup
    for _ in range(num_warmup):
        _ = flash_attn_varlen_func_sparse(
            q, k, v,
            cu_seqlens_q, cu_seqlens_k,
            max_seqlen_q, max_seqlen_k,
            fine_mask
        )
    
    # Benchmark with CUDA events
    torch.cuda.synchronize()
    
    times_ms = []
    for _ in range(num_runs):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        out = flash_attn_varlen_func_sparse(
            q, k, v,
            cu_seqlens_q, cu_seqlens_k,
            max_seqlen_q, max_seqlen_k,
            fine_mask
        )
        end_event.record()
        
        torch.cuda.synchronize()
        elapsed_ms = start_event.elapsed_time(end_event)
        times_ms.append(elapsed_ms)
    
    # Calculate statistics
    times_ms = np.array(times_ms)
    mean_ms = np.mean(times_ms)
    std_ms = np.std(times_ms)
    min_ms = np.min(times_ms)
    max_ms = np.max(times_ms)
    median_ms = np.median(times_ms)
    
    # Calculate TFLOPS
    flops = calculate_flops(
        batch_size, max_seqlen_q, max_seqlen_k, 
        num_heads, headdim, headdim_v, topk, causal
    )
    tflops = flops / (mean_ms / 1000) / 1e12  # Convert ms to s, then to TFLOPS
    
    return {
        "mean_ms": mean_ms,
        "std_ms": std_ms,
        "min_ms": min_ms,
        "max_ms": max_ms,
        "median_ms": median_ms,
        "tflops": tflops,
        "times_ms": times_ms,
    }


def print_benchmark_header():
    """Print benchmark result table header"""
    print()
    print("=" * 120)
    print(f"{'Config':<50} | {'Mean (ms)':<12} | {'Std (ms)':<10} | {'Min (ms)':<10} | {'Max (ms)':<10} | {'TFLOPS':<10}")
    print("=" * 120)


def print_benchmark_result(config_name: str, result: Dict):
    """Print a single benchmark result row"""
    print(f"{config_name:<50} | {result['mean_ms']:<12.3f} | {result['std_ms']:<10.3f} | "
          f"{result['min_ms']:<10.3f} | {result['max_ms']:<10.3f} | {result['tflops']:<10.2f}")


def run_benchmarks(
    num_warmup: int = 10,
    num_runs: int = 50,
    causal: bool = True,
):
    """
    Run all benchmark configurations.
    """
    print("=" * 80)
    print("Sparse Mask Attention Performance Benchmark")
    print("DeepSeek v3.2 MLA Unabsorbed Mode")
    print("=" * 80)
    
    # Check CUDA availability
    if not torch.cuda.is_available():
        print("Error: CUDA not available")
        return
    
    print(f"\nCUDA Device: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"Warmup runs: {num_warmup}")
    print(f"Benchmark runs: {num_runs}")
    print(f"Causal: {causal}")
    
    # DeepSeek v3.2 MLA Parameters
    headdim = 192       # 128 (qk_nope_head_dim) + 64 (qk_rope_head_dim)
    headdim_v = 128     # v_head_dim = 128
    num_heads = 128     # num_attention_heads = 128
    topk = 2048         # index_topk = 2048
    dtype = torch.bfloat16
    
    print(f"\nModel Parameters:")
    print(f"  headdim: {headdim}")
    print(f"  headdim_v: {headdim_v}")
    print(f"  num_heads: {num_heads}")
    print(f"  topk: {topk}")
    print(f"  dtype: {dtype}")
    
    # Benchmark configurations
    # Format: (batch_size, seq_lens_q, seq_lens_k, description)
    benchmark_configs = [
        # --- Single batch, varying sequence lengths ---
        # Short sequences (Dense regime)
        (1, [128], [128], "B=1, SeqQ=SeqK=128"),
        (1, [256], [256], "B=1, SeqQ=SeqK=256"),
        (1, [512], [512], "B=1, SeqQ=SeqK=512"),
        (1, [1024], [1024], "B=1, SeqQ=SeqK=1024"),
        (1, [2048], [2048], "B=1, SeqQ=SeqK=2048"),
        
        # Masked MHA regime (seq > topk)
        (1, [4096], [4096], "B=1, SeqQ=SeqK=4096"),
        (1, [8192], [8192], "B=1, SeqQ=SeqK=8192"),
        (1, [16384], [16384], "B=1, SeqQ=SeqK=16384"),
        
        # --- Unaligned lengths ---
        (1, [3000], [3000], "B=1, SeqQ=SeqK=3000 (unaligned)"),
        (1, [5555], [5555], "B=1, SeqQ=SeqK=5555 (unaligned)"),
        
        # --- Short Q, Long K (Prefix/History reuse) ---
        (1, [128], [4096], "B=1, SeqQ=128, SeqK=4096"),
        (1, [256], [8192], "B=1, SeqQ=256, SeqK=8192"),
        (1, [512], [16384], "B=1, SeqQ=512, SeqK=16384"),
        
        # --- Multi-batch ---
        (2, [2048, 2048], [2048, 2048], "B=2, SeqQ=SeqK=2048"),
        (4, [1024, 1024, 1024, 1024], [1024, 1024, 1024, 1024], "B=4, SeqQ=SeqK=1024"),
        (8, [512] * 8, [512] * 8, "B=8, SeqQ=SeqK=512"),
        
        # --- Mixed batch (varlen stress test) ---
        (3, [512, 2050, 4096], [512, 2050, 4096], "B=3, mixed lengths"),
    ]
    
    print_benchmark_header()
    
    results = []
    for batch_size, seq_lens_q, seq_lens_k, description in benchmark_configs:
        try:
            result = benchmark_single_config(
                batch_size=batch_size,
                seq_lens_q=seq_lens_q,
                seq_lens_k=seq_lens_k,
                num_heads=num_heads,
                num_heads_kv=num_heads,
                headdim=headdim,
                headdim_v=headdim_v,
                topk=topk,
                dtype=dtype,
                num_warmup=num_warmup,
                num_runs=num_runs,
                causal=causal,
            )
            print_benchmark_result(description, result)
            results.append((description, result))
        except Exception as e:
            print(f"{description:<50} | ERROR: {str(e)[:60]}")
            results.append((description, None))
    
    print("=" * 120)
    
    # Summary statistics
    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    
    valid_results = [(desc, r) for desc, r in results if r is not None]
    if valid_results:
        avg_tflops = np.mean([r["tflops"] for _, r in valid_results])
        max_tflops = max([r["tflops"] for _, r in valid_results])
        best_config = max(valid_results, key=lambda x: x[1]["tflops"])
        
        print(f"Total configurations tested: {len(results)}")
        print(f"Successful runs: {len(valid_results)}")
        print(f"Average TFLOPS: {avg_tflops:.2f}")
        print(f"Peak TFLOPS: {max_tflops:.2f}")
        print(f"Best configuration: {best_config[0]}")
    
    return results


def run_detailed_benchmark(
    seq_len: int,
    num_warmup: int = 10,
    num_runs: int = 100,
    causal: bool = True,
):
    """
    Run a detailed benchmark for a specific sequence length.
    Provides more detailed statistics and timing distribution.
    """
    print("=" * 80)
    print(f"Detailed Benchmark: SeqLen={seq_len}")
    print("=" * 80)
    
    if not torch.cuda.is_available():
        print("Error: CUDA not available")
        return
    
    print(f"\nCUDA Device: {torch.cuda.get_device_name(0)}")
    print(f"Warmup runs: {num_warmup}")
    print(f"Benchmark runs: {num_runs}")
    
    # DeepSeek v3.2 MLA Parameters
    headdim = 192
    headdim_v = 128
    num_heads = 128
    topk = 2048
    dtype = torch.bfloat16
    
    result = benchmark_single_config(
        batch_size=1,
        seq_lens_q=[seq_len],
        seq_lens_k=[seq_len],
        num_heads=num_heads,
        num_heads_kv=num_heads,
        headdim=headdim,
        headdim_v=headdim_v,
        topk=topk,
        dtype=dtype,
        num_warmup=num_warmup,
        num_runs=num_runs,
        causal=causal,
    )
    
    times_ms = result["times_ms"]
    
    print(f"\nTiming Statistics (ms):")
    print(f"  Mean:   {result['mean_ms']:.4f}")
    print(f"  Std:    {result['std_ms']:.4f}")
    print(f"  Median: {result['median_ms']:.4f}")
    print(f"  Min:    {result['min_ms']:.4f}")
    print(f"  Max:    {result['max_ms']:.4f}")
    
    # Percentiles
    percentiles = [50, 90, 95, 99]
    print(f"\nPercentiles (ms):")
    for p in percentiles:
        val = np.percentile(times_ms, p)
        print(f"  P{p}: {val:.4f}")
    
    print(f"\nThroughput:")
    print(f"  TFLOPS: {result['tflops']:.2f}")
    
    # Distribution histogram (text-based)
    print(f"\nTiming Distribution:")
    hist, bin_edges = np.histogram(times_ms, bins=10)
    max_count = max(hist)
    for i in range(len(hist)):
        bar_len = int(hist[i] / max_count * 40) if max_count > 0 else 0
        bar = "█" * bar_len
        print(f"  [{bin_edges[i]:7.3f} - {bin_edges[i+1]:7.3f}] | {bar} ({hist[i]})")
    
    return result


def main():
    parser = argparse.ArgumentParser(description="Benchmark Sparse Mask Attention")
    parser.add_argument("--warmup", type=int, default=10, help="Number of warmup runs")
    parser.add_argument("--runs", type=int, default=50, help="Number of benchmark runs")
    parser.add_argument("--no-causal", action="store_true", help="Disable causal masking")
    parser.add_argument("--detailed", type=int, default=None, 
                        help="Run detailed benchmark for specific sequence length")
    parser.add_argument("--detailed-runs", type=int, default=100,
                        help="Number of runs for detailed benchmark")
    
    args = parser.parse_args()
    
    causal = not args.no_causal
    
    if args.detailed is not None:
        run_detailed_benchmark(
            seq_len=args.detailed,
            num_warmup=args.warmup,
            num_runs=args.detailed_runs,
            causal=causal,
        )
    else:
        run_benchmarks(
            num_warmup=args.warmup,
            num_runs=args.runs,
            causal=causal,
        )


if __name__ == "__main__":
    main()
