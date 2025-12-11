"""
对拍测试程序: Sparse Mask Attention 正确性验证

验证 flash_attn_varlen_func_sparse 与 torch.nn.functional.scaled_dot_product_attention 的结果一致性

DeepSeek v3.2 MLA Unabsorbed 模式参数:
- headdim = 192 (128 nope + 64 rope)
- headdim_v = 128
- topk = 2048
- dtype = bfloat16
"""

import math
from typing import Tuple, Optional
import torch
import torch.nn.functional as F


def prepare_mask(
    topk_indices: torch.Tensor,      # [total_q, topk] int32, -1表示无效
    total_q: int,
    max_seqlen_k: int,
    k_block_size: int,               # kBlockN，由 tile_size 决定
    q_tile_size: int,                # kBlockM，由 tile_size 决定
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    根据 topk indices 生成 FA3 需要的 sparse mask。
    
    Args:
        topk_indices: 每个 Q token 选中的 K token indices, shape [total_q, topk]
                      -1 表示无效位置
        total_q: 总的 Q token 数量
        max_seqlen_k: K 的最大序列长度
        k_block_size: K block 大小 (kBlockN)
        q_tile_size: Q tile 大小 (kBlockM)
    
    Returns:
        fine_mask: [total_q, max_k_blocks, num_int64_per_block] int64
            每个 Q token 的 bitmap，每 bit 对应一个 K token
        coarse_mask: [num_q_tiles, max_k_blocks] bool
            Q tile 级别的粗粒度 mask
    """
    device = topk_indices.device
    
    num_int64_per_block = (k_block_size + 63) // 64
    max_k_blocks = (max_seqlen_k + k_block_size - 1) // k_block_size
    num_q_tiles = (total_q + q_tile_size - 1) // q_tile_size
    
    # 初始化 fine mask
    fine_mask = torch.zeros(
        total_q, max_k_blocks, num_int64_per_block, 
        dtype=torch.int64, device=device
    )
    
    # 处理有效的 topk indices (排除 -1)
    valid_mask = topk_indices >= 0  # [total_q, topk]
    
    # 获取 Q 索引 (每行的索引)
    q_indices = torch.arange(total_q, device=device).unsqueeze(1).expand_as(topk_indices)  # [total_q, topk]
    
    # 只处理有效位置
    valid_q_indices = q_indices[valid_mask]  # [num_valid]
    valid_k_indices = topk_indices[valid_mask]  # [num_valid]
    
    # 计算 block 和 bit 位置
    block_idx = valid_k_indices // k_block_size  # [num_valid]
    token_in_block = valid_k_indices % k_block_size  # [num_valid]
    word_idx = token_in_block // 64  # [num_valid]
    bit_idx = token_in_block % 64  # [num_valid]
    
    # 计算要设置的 bit 值
    bit_values = (1 << bit_idx).to(torch.int64)  # [num_valid]
    
    # 使用 scatter_add 来累积 bit 值 (使用 OR 操作的近似)
    # 注意：scatter_add 是加法，但由于每个 bit 位置最多出现一次，结果等同于 OR
    # 创建线性索引
    linear_idx = valid_q_indices * (max_k_blocks * num_int64_per_block) + \
                 block_idx * num_int64_per_block + word_idx
    
    flat_fine_mask = fine_mask.view(-1)
    flat_fine_mask.scatter_add_(0, linear_idx, bit_values)
    fine_mask = flat_fine_mask.view(total_q, max_k_blocks, num_int64_per_block)
    
    # 生成 coarse mask
    # 如果 Q-tile 中任意 token 需要某个 K-block，则 coarse mask 为 True
    coarse_mask = torch.zeros(num_q_tiles, max_k_blocks, dtype=torch.bool, device=device)
    
    # 检查每个 Q-tile 的 fine mask 是否有非零值
    for q_tile in range(num_q_tiles):
        q_start = q_tile * q_tile_size
        q_end = min(q_start + q_tile_size, total_q)
        # 如果该 Q-tile 范围内有任何 K-block 的 mask 非零，则设为 True
        tile_mask = fine_mask[q_start:q_end]  # [tile_size, max_k_blocks, num_int64_per_block]
        # 对所有 Q token 和 int64 words 求 OR
        block_has_valid = tile_mask.any(dim=0).any(dim=-1)  # [max_k_blocks]
        coarse_mask[q_tile] = block_has_valid
    
    return fine_mask, coarse_mask


def reference_sparse_attention(
    q: torch.Tensor,           # [total_q, num_heads, headdim]
    k: torch.Tensor,           # [total_k, num_heads_kv, headdim]
    v: torch.Tensor,           # [total_k, num_heads_kv, headdim_v]
    topk_indices: torch.Tensor,  # [total_q, topk] - 局部 K 索引 (每个 batch 从 0 开始)
    cu_seqlens_q: torch.Tensor,  # [batch_size + 1] - Q 的累积序列长度
    cu_seqlens_k: torch.Tensor,  # [batch_size + 1] - K 的累积序列长度
    softmax_scale: Optional[float] = None,
) -> torch.Tensor:
    """
    使用 PyTorch scaled_dot_product_attention 的参考实现 (支持 varlen)
    
    Args:
        q: Query tensor [total_q, num_heads, headdim]
        k: Key tensor [total_k, num_heads_kv, headdim]
        v: Value tensor [total_k, num_heads_kv, headdim_v]
        topk_indices: 每个 Q token 选中的 K token indices [total_q, topk]
                      注意: 这里存储的是 **当前 batch 内的局部索引** (从 0 开始)
        cu_seqlens_q: Q 的累积序列长度 [batch_size + 1]
        cu_seqlens_k: K 的累积序列长度 [batch_size + 1]
        softmax_scale: softmax 缩放因子，默认 1/sqrt(headdim)
    
    Returns:
        out: [total_q, num_heads, headdim_v]
    """
    total_q, num_heads, headdim = q.shape
    num_heads_kv = k.shape[1]
    headdim_v = v.shape[-1]
    batch_size = len(cu_seqlens_q) - 1
    
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(headdim)
    
    # 处理 GQA (num_heads > num_heads_kv 的情况)
    if num_heads != num_heads_kv:
        # 扩展 K 和 V 以匹配 Q 的 head 数
        assert num_heads % num_heads_kv == 0
        repeats = num_heads // num_heads_kv
        k = k.repeat_interleave(repeats, dim=1)  # [total_k, num_heads, headdim]
        v = v.repeat_interleave(repeats, dim=1)  # [total_k, num_heads, headdim_v]
    
    # 按 batch 独立计算 attention
    out_list = []
    
    for b in range(batch_size):
        # 获取当前 batch 的范围
        q_start, q_end = cu_seqlens_q[b].item(), cu_seqlens_q[b + 1].item()
        k_start, k_end = cu_seqlens_k[b].item(), cu_seqlens_k[b + 1].item()
        
        seq_q = q_end - q_start
        seq_k = k_end - k_start
        
        # 提取当前 batch 的数据
        q_batch = q[q_start:q_end]  # [seq_q, num_heads, headdim]
        k_batch = k[k_start:k_end]  # [seq_k, num_heads, headdim]
        v_batch = v[k_start:k_end]  # [seq_k, num_heads, headdim_v]
        topk_batch = topk_indices[q_start:q_end]  # [seq_q, topk] - 局部索引
        
        # 从 topk_indices 构造当前 batch 的 attention mask [seq_q, seq_k]
        # True 表示该位置参与计算，False 表示 mask 掉
        attn_mask = torch.zeros(seq_q, seq_k, dtype=torch.bool, device=q.device)
        
        # 处理有效的 topk indices (排除 -1)
        valid_mask = topk_batch >= 0
        q_indices = torch.arange(seq_q, device=q.device).unsqueeze(1).expand_as(topk_batch)
        
        valid_q_idx = q_indices[valid_mask]
        valid_k_idx = topk_batch[valid_mask]
        
        # 确保 k 索引在有效范围内 (局部索引，范围是 [0, seq_k-1])
        valid_k_idx = valid_k_idx.clamp(0, seq_k - 1)
        
        attn_mask[valid_q_idx, valid_k_idx] = True
        
        # 转换为 SDPA 需要的格式
        q_sdpa = q_batch.transpose(0, 1).unsqueeze(0)  # [1, num_heads, seq_q, headdim]
        k_sdpa = k_batch.transpose(0, 1).unsqueeze(0)  # [1, num_heads, seq_k, headdim]
        v_sdpa = v_batch.transpose(0, 1).unsqueeze(0)  # [1, num_heads, seq_k, headdim_v]
        attn_mask_sdpa = attn_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_q, seq_k]
        
        # 使用 scaled_dot_product_attention
        out_sdpa = F.scaled_dot_product_attention(
            q_sdpa, k_sdpa, v_sdpa,
            attn_mask=attn_mask_sdpa,
            dropout_p=0.0,
            is_causal=False,
            scale=softmax_scale,
        )  # [1, num_heads, seq_q, headdim_v]
        
        # 转换回 [seq_q, num_heads, headdim_v]
        out_batch = out_sdpa.squeeze(0).transpose(0, 1)
        out_list.append(out_batch)
    
    # 拼接所有 batch 的输出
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
    生成随机的 topk indices，用于测试
    
    Args:
        total_q: Q token 总数
        total_k: K token 总数  
        topk: 每个 Q token 选择的 K token 数量
        causal: 是否遵循 causal mask (Q[i] 只能看到 K[0:i+1])
        device: 设备
    
    Returns:
        topk_indices: [total_q, topk] int32
    """
    topk_indices = torch.full((total_q, topk), -1, dtype=torch.int32, device=device)
    
    for q_idx in range(total_q):
        if causal:
            # Causal: Q[i] 只能看到 K[0:i+1]
            available_k = min(q_idx + 1, total_k)
        else:
            available_k = total_k
        
        # 随机选择 topk 个 K token (如果可用数量不足则全选)
        num_select = min(topk, available_k)
        if num_select > 0:
            selected = torch.randperm(available_k, device=device)[:num_select]
            topk_indices[q_idx, :num_select] = selected.to(torch.int32)
    
    return topk_indices


def test_prepare_mask():
    """测试 prepare_mask 函数的正确性"""
    print("=" * 60)
    print("测试 prepare_mask 函数")
    print("=" * 60)
    
    device = torch.device("cuda")
    
    # 简单测试用例
    total_q = 256
    max_seqlen_k = 512
    topk = 64
    k_block_size = 128
    q_tile_size = 128
    
    # 生成 topk indices
    topk_indices = generate_random_topk_indices(
        total_q, max_seqlen_k, topk, causal=True, device=device
    )
    
    # 生成 mask
    fine_mask, coarse_mask = prepare_mask(
        topk_indices, total_q, max_seqlen_k, k_block_size, q_tile_size
    )
    
    print(f"topk_indices shape: {topk_indices.shape}")
    print(f"fine_mask shape: {fine_mask.shape}")
    print(f"coarse_mask shape: {coarse_mask.shape}")
    
    # 验证: 检查 fine_mask 中设置的 bit 数量是否与有效 topk 数量一致
    num_valid_indices = (topk_indices >= 0).sum().item()
    
    # 统计 fine_mask 中设置的 bit 数量
    num_bits_set = 0
    for q_idx in range(total_q):
        for block_idx in range(fine_mask.shape[1]):
            for word_idx in range(fine_mask.shape[2]):
                word = fine_mask[q_idx, block_idx, word_idx].item()
                num_bits_set += bin(word).count('1')
    
    print(f"有效 topk indices 数量: {num_valid_indices}")
    print(f"fine_mask 中设置的 bit 数量: {num_bits_set}")
    
    # 由于可能有重复的 k index，num_bits_set <= num_valid_indices
    assert num_bits_set <= num_valid_indices, "fine_mask 中设置的 bit 过多!"
    
    # 验证 coarse_mask: 检查是否正确标记了有效的 K blocks
    num_q_tiles = coarse_mask.shape[0]
    for q_tile in range(num_q_tiles):
        q_start = q_tile * q_tile_size
        q_end = min(q_start + q_tile_size, total_q)
        
        # 收集该 Q-tile 中所有的 k indices
        tile_k_indices = topk_indices[q_start:q_end]
        valid_k = tile_k_indices[tile_k_indices >= 0]
        
        if len(valid_k) > 0:
            # 计算涉及的 K blocks
            k_blocks = (valid_k // k_block_size).unique()
            
            for block_idx in k_blocks:
                if block_idx < coarse_mask.shape[1]:
                    assert coarse_mask[q_tile, block_idx], \
                        f"coarse_mask[{q_tile}, {block_idx}] 应该为 True"
    
    print("✓ prepare_mask 测试通过!")
    print()


def test_reference_attention():
    """测试参考实现的正确性"""
    print("=" * 60)
    print("测试参考实现 (使用 scaled_dot_product_attention)")
    print("=" * 60)
    
    device = torch.device("cuda")
    dtype = torch.bfloat16
    
    # DeepSeek v3.2 参数 (完全一致)
    total_q = 128
    total_k = 256
    num_heads = 128      # DeepSeek v3.2: num_attention_heads = 128
    headdim = 192        # 128 (qk_nope_head_dim) + 64 (qk_rope_head_dim)
    headdim_v = 128      # v_head_dim = 128
    topk = 64
    
    # 生成随机输入
    q = torch.randn(total_q, num_heads, headdim, dtype=dtype, device=device)
    k = torch.randn(total_k, num_heads, headdim, dtype=dtype, device=device)
    v = torch.randn(total_k, num_heads, headdim_v, dtype=dtype, device=device)
    
    # 单 batch 的 cu_seqlens
    cu_seqlens_q = torch.tensor([0, total_q], dtype=torch.int32, device=device)
    cu_seqlens_k = torch.tensor([0, total_k], dtype=torch.int32, device=device)
    
    # 生成 topk indices (causal) - 局部索引
    topk_indices = generate_random_topk_indices(
        total_q, total_k, topk, causal=True, device=device
    )
    
    # 计算参考输出
    out_ref = reference_sparse_attention(q, k, v, topk_indices, cu_seqlens_q, cu_seqlens_k)
    
    print(f"Q shape: {q.shape}")
    print(f"K shape: {k.shape}")
    print(f"V shape: {v.shape}")
    print(f"topk_indices shape: {topk_indices.shape}")
    print(f"Output shape: {out_ref.shape}")
    
    # 验证输出形状
    assert out_ref.shape == (total_q, num_heads, headdim_v)
    
    # 验证输出不是全零 (除非 mask 了所有位置)
    assert not torch.all(out_ref == 0), "输出不应该全为零"
    
    # 验证输出不是 NaN
    assert not torch.any(torch.isnan(out_ref)), "输出包含 NaN"
    
    print("✓ 参考实现测试通过!")
    print()


def test_sparse_attention_correctness():
    """
    主对拍测试: 比较 FA3 sparse mask attention 与参考实现
    
    注意: 这个测试需要 flash_attn_3 已编译并安装
    """
    print("=" * 60)
    print("对拍测试: FA3 vs Reference Implementation")
    print("=" * 60)
    
    try:
        from flash_attn_interface import flash_attn_varlen_func_sparse, get_tile_size
    except ImportError:
        print("⚠ flash_attn_3 未安装，跳过对拍测试")
        print("  请先编译安装 flash_attn_3 (cd hopper && pip install -e .)")
        return
    
    device = torch.device("cuda")
    dtype = torch.bfloat16
    
    # DeepSeek v3.2 MLA Unabsorbed 模式参数 (完全一致)
    headdim = 192       # 128 (qk_nope_head_dim) + 64 (qk_rope_head_dim)
    headdim_v = 128     # v_head_dim = 128
    num_heads = 128     # num_attention_heads = 128
    topk = 2048         # index_topk = 2048
    
    # 测试配置 (使用 DeepSeek v3.2 完全一致的参数)
    # kBlockM=128, kBlockN=128，所以需要测试跨 block 边界的情况
    test_configs = [
        # (batch_size, seq_lens_q, seq_lens_k, num_heads, num_heads_kv)
        # MLA 模式: num_heads_kv = num_heads (Unabsorbed 模式下 K/V 都展开了)
        
        # 1. Block 对齐的情况
        (1, [256], [256], num_heads, num_heads),        # 正好 2 个 block
        (1, [512], [1024], num_heads, num_heads),       # 正好 4/8 个 block
        
        # 2. 跨 block 边界 (seq_len 不是 kBlockN=128 的整数倍)
        (1, [300], [300], num_heads, num_heads),        # 300 = 2*128 + 44, 跨 3 个 block
        (1, [150], [350], num_heads, num_heads),        # Q=150, K=350 都不对齐
        (1, [65], [193], num_heads, num_heads),         # 小于 1 个 block 到跨 2 个 block
        
        # 3. varlen (混合对齐和不对齐)
        (2, [128, 256], [256, 512], num_heads, num_heads),      # 对齐的 varlen
        (2, [100, 200], [250, 400], num_heads, num_heads),      # 不对齐的 varlen
        (3, [64, 129, 257], [130, 260, 500], num_heads, num_heads),  # 多 batch 不对齐
        
        # 4. 中等序列 (模拟实际使用场景: topk < seq_k)
        (1, [2048], [4096], num_heads, num_heads),      # 大序列，topk=2048 < seq_k=4096
        (1, [3000], [5000], num_heads, num_heads),      # 不对齐的大序列
    ]
    
    # 获取 tile size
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
        print(f"\n测试配置: batch={batch_size}, seq_q={seq_lens_q}, seq_k={seq_lens_k}, "
              f"heads={num_heads}, heads_kv={num_heads_kv}")
        
        # 计算 varlen 相关
        total_q = sum(seq_lens_q)
        total_k = sum(seq_lens_k)
        max_seqlen_q = max(seq_lens_q)
        max_seqlen_k = max(seq_lens_k)
        
        cu_seqlens_q = torch.tensor([0] + list(torch.cumsum(torch.tensor(seq_lens_q), dim=0)), 
                                     dtype=torch.int32, device=device)
        cu_seqlens_k = torch.tensor([0] + list(torch.cumsum(torch.tensor(seq_lens_k), dim=0)), 
                                     dtype=torch.int32, device=device)
        
        # 生成随机输入
        q = torch.randn(total_q, num_heads, headdim, dtype=dtype, device=device)
        k = torch.randn(total_k, num_heads_kv, headdim, dtype=dtype, device=device)
        v = torch.randn(total_k, num_heads_kv, headdim_v, dtype=dtype, device=device)
        
        # 为每个 batch 中的每个 Q 生成 topk indices
        # 注意: topk indices 使用 **局部 K 索引** (每个 batch 内从 0 开始)
        actual_topk = min(topk, max_seqlen_k)
        topk_indices = torch.full((total_q, actual_topk), -1, dtype=torch.int32, device=device)
        
        q_offset = 0
        for b in range(batch_size):
            seq_q = seq_lens_q[b]
            seq_k = seq_lens_k[b]
            
            for local_q_idx in range(seq_q):
                global_q_idx = q_offset + local_q_idx
                
                # Causal: 只能看到 K[0:local_q_idx+1] (在当前 batch 内)
                available_k = min(local_q_idx + 1, seq_k)
                num_select = min(actual_topk, available_k)
                
                if num_select > 0:
                    selected = torch.randperm(available_k, device=device)[:num_select]
                    # 使用局部 K 索引 (不加 k_offset)
                    topk_indices[global_q_idx, :num_select] = selected.to(torch.int32)
            
            q_offset += seq_q
        
        # 生成 mask
        # 注意: 使用 max_seqlen_k 计算 max_k_blocks (不是 total_k)
        fine_mask, coarse_mask = prepare_mask(
            topk_indices, total_q, max_seqlen_k, kBlockN, kBlockM
        )
        
        # 计算参考输出 (支持 varlen，按 batch 独立计算)
        out_ref = reference_sparse_attention(q, k, v, topk_indices, cu_seqlens_q, cu_seqlens_k)
        
        # 调用 FA3 sparse attention
        out_fa3 = flash_attn_varlen_func_sparse(
            q, k, v,
            cu_seqlens_q, cu_seqlens_k,
            max_seqlen_q, max_seqlen_k,
            fine_mask, coarse_mask,
        )
        
        # 比较结果
        # 使用更稳健的相对误差计算公式
        diff = (out_fa3 - out_ref).abs()
        max_val = torch.maximum(out_ref.abs(), out_fa3.abs()).clamp(min=1e-6)
        rel_diff = diff / max_val
        
        max_abs_diff = diff.max().item()
        max_rel_diff = rel_diff.max().item()
        mean_rel_diff = rel_diff.mean().item()
        
        print(f"  最大绝对误差: {max_abs_diff:.6e}")
        print(f"  最大相对误差: {max_rel_diff:.6e}")
        print(f"  平均相对误差: {mean_rel_diff:.6e}")
        
        # 判断是否通过
        # BF16 精度，允许一定误差
        tolerance = 1e-2
        if max_rel_diff < tolerance:
            print(f"  ✓ 测试通过 (相对误差 < {tolerance})")
        else:
            print(f"  ✗ 测试失败 (相对误差 >= {tolerance})")
            
            # 打印更多调试信息 - 前 20 个元素
            print(f"    out_fa3 sample (first 20): {out_fa3.flatten()[:20]}")
            print(f"    out_ref sample (first 20): {out_ref.flatten()[:20]}")
            
            # 找出第一个不匹配的元素 (绝对误差超过阈值)
            abs_tol = 1e-2  # 绝对误差阈值
            mismatch_mask = diff > abs_tol
            if mismatch_mask.any():
                # 找到第一个不匹配的位置
                mismatch_indices = torch.nonzero(mismatch_mask, as_tuple=False)
                first_mismatch = mismatch_indices[0]
                q_idx, head_idx, dim_idx = first_mismatch[0].item(), first_mismatch[1].item(), first_mismatch[2].item()
                fa3_val = out_fa3[q_idx, head_idx, dim_idx].item()
                ref_val = out_ref[q_idx, head_idx, dim_idx].item()
                abs_err = diff[q_idx, head_idx, dim_idx].item()
                rel_err = rel_diff[q_idx, head_idx, dim_idx].item()
                print(f"    第一个不匹配位置: [q={q_idx}, head={head_idx}, dim={dim_idx}]")
                print(f"    out_fa3[{q_idx},{head_idx},{dim_idx}] = {fa3_val:.6f}")
                print(f"    out_ref[{q_idx},{head_idx},{dim_idx}] = {ref_val:.6f}")
                print(f"    绝对误差: {abs_err:.6e}, 相对误差: {rel_err:.6e}")
                print(f"    总不匹配元素数: {mismatch_mask.sum().item()} / {mismatch_mask.numel()}")
            else:
                print(f"    所有元素的绝对误差都 < {abs_tol}，但相对误差超过阈值")
                # 找相对误差最大的位置
                max_rel_idx = rel_diff.argmax()
                max_rel_flat = max_rel_idx.item()
                q_idx = max_rel_flat // (rel_diff.shape[1] * rel_diff.shape[2])
                head_idx = (max_rel_flat // rel_diff.shape[2]) % rel_diff.shape[1]
                dim_idx = max_rel_flat % rel_diff.shape[2]
                fa3_val = out_fa3[q_idx, head_idx, dim_idx].item()
                ref_val = out_ref[q_idx, head_idx, dim_idx].item()
                print(f"    最大相对误差位置: [q={q_idx}, head={head_idx}, dim={dim_idx}]")
                print(f"    out_fa3 = {fa3_val:.6e}, out_ref = {ref_val:.6e}")


def test_edge_cases():
    """测试边界情况"""
    print("=" * 60)
    print("边界情况测试")
    print("=" * 60)
    
    device = torch.device("cuda")
    dtype = torch.bfloat16
    
    headdim = 192
    headdim_v = 128
    num_heads = 4
    k_block_size = 128
    q_tile_size = 128
    
    # Case 1: topk_indices 全为 -1
    print("\nCase 1: topk_indices 全为 -1")
    total_q, total_k, topk = 64, 128, 32
    topk_indices = torch.full((total_q, topk), -1, dtype=torch.int32, device=device)
    
    fine_mask, coarse_mask = prepare_mask(
        topk_indices, total_q, total_k, k_block_size, q_tile_size
    )
    
    assert fine_mask.sum() == 0, "fine_mask 应该全为 0"
    assert coarse_mask.sum() == 0, "coarse_mask 应该全为 False"
    print("  ✓ 全 -1 测试通过")
    
    # Case 2: 单个 Q token
    print("\nCase 2: 单个 Q token")
    total_q, total_k, topk = 1, 256, 64
    topk_indices = generate_random_topk_indices(total_q, total_k, topk, causal=True, device=device)
    
    q = torch.randn(total_q, num_heads, headdim, dtype=dtype, device=device)
    k = torch.randn(total_k, num_heads, headdim, dtype=dtype, device=device)
    v = torch.randn(total_k, num_heads, headdim_v, dtype=dtype, device=device)
    
    # 单 batch 的 cu_seqlens
    cu_seqlens_q = torch.tensor([0, total_q], dtype=torch.int32, device=device)
    cu_seqlens_k = torch.tensor([0, total_k], dtype=torch.int32, device=device)
    
    out_ref = reference_sparse_attention(q, k, v, topk_indices, cu_seqlens_q, cu_seqlens_k)
    assert out_ref.shape == (1, num_heads, headdim_v)
    assert not torch.any(torch.isnan(out_ref))
    print("  ✓ 单 Q token 测试通过")
    
    # Case 3: topk > seq_k
    print("\nCase 3: topk > seq_k")
    total_q, total_k, topk = 64, 32, 64  # topk > total_k
    topk_indices = generate_random_topk_indices(total_q, total_k, topk, causal=False, device=device)
    
    # 验证只有前 total_k 个位置有有效值
    valid_count = (topk_indices >= 0).sum(dim=1)  # 每行有效数量
    assert (valid_count <= total_k).all(), "每行有效数量不应超过 total_k"
    print("  ✓ topk > seq_k 测试通过")
    
    print("\n✓ 所有边界情况测试通过!")


def main():
    """运行所有测试"""
    print("=" * 60)
    print("Sparse Mask Attention 对拍测试")
    print("DeepSeek v3.2 MLA Unabsorbed 模式")
    print("=" * 60)
    print()
    
    # 检查 CUDA 可用性
    if not torch.cuda.is_available():
        print("错误: CUDA 不可用")
        return
    
    print(f"CUDA 设备: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch 版本: {torch.__version__}")
    print()
    
    # 运行测试
    test_prepare_mask()
    test_reference_attention()
    test_edge_cases()
    
    # 主对拍测试 (需要 FA3)
    test_sparse_attention_correctness()
    
    print("\n" + "=" * 60)
    print("所有测试完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
