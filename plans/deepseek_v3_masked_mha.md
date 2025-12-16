在短序列（Prefill）阶段，Attention 的计算复杂度是 $O(L^2)$。此时如果维度（Head Dim）过大，计算量会爆炸。MLA 的"吸收（Absorb）"技巧虽然减少了显存占用，但把计算维度从 192（128+64）撑大到了 576（512+64），导致短序列下计算量激增 3.4 倍。


### 1. DeepSeek MLA 混合计算模式说明文档

这份文档旨在指导如何在工程实现中，根据序列长度动态切换 MLA 的计算路径。

#### 1.1 核心原理：吸收 (Absorbed) vs. 不吸收 (Unabsorbed)
MLA (Multi-Head Latent Attention) 的核心在于通过低秩投影压缩 KV Cache。在推理时，通常将投影矩阵 $W_{UK}$ 吸收到 Query 中以模拟 MQA 行为。

  * **KV Compression Latent Vector**: $c_{KV} \in \mathbb{R}^{512}$
  * **Up-Projection Matrices**: $W_{UK} \in \mathbb{R}^{512 \times 128H}, W_{UV} \in \mathbb{R}^{512 \times 128H}$
  * **Decoupled RoPE Key**: $k_{rope} \in \mathbb{R}^{64}$

#### 1.2 路径 A：Dense MHA / Masked MHA (Unabsorbed)

**适用场景**：
- **Dense MHA**: $SeqLen \le 2048$ (Prefill 阶段短序列)
- **Masked MHA**: $2048 < SeqLen \le 8192$ (中等长度序列，使用 sparse mask)

**核心逻辑**：显式地将 $c_{KV}$ 投影回标准 Head 空间，降低 Attention 计算时的维度。

1.  **输入**: $c_{KV}$ (512), $c_Q$ (Latent Query), RoPE 部分。
2.  **Decompression (还原)**:
      * $k_{nope} = c_{KV} \cdot W_{UK}^T \rightarrow \text{Shape: } [L, H, 128]$
      * $v = c_{KV} \cdot W_{UV}^T \rightarrow \text{Shape: } [L, H, 128]$
      * $q_{nope} = c_Q \cdot W_{UQ}^T \rightarrow \text{Shape: } [L, H, 128]$
3.  **Concat (拼接 RoPE)**:
      * $K_{full} = \text{Concat}(k_{nope}, k_{rope}) \rightarrow \text{Dim: } 128 + 64 = 192$
      * $Q_{full} = \text{Concat}(q_{nope}, q_{rope}) \rightarrow \text{Dim: } 128 + 64 = 192$
4.  **Compute (FlashAttention)**:
      * 计算 $QK^T$ (维度 192) 和 $PV$ (维度 128)。
      * **Masked MHA**: 额外应用 sparse mask 过滤无效 token

**计算量公式**：
- Dense MHA: $\text{Cost} \propto 320 L^2$
- Masked MHA: $\text{Cost} \propto 320 L \times \text{TopK}$ + mask overhead

#### 1.3 路径 B：Sparse MLA (Absorbed)

**适用场景**：$SeqLen > 8192$ (长序列或 Decoding)
**核心逻辑**：利用矩阵结合律，将 $W_{UK}$ 吸收到 Query 中，直接在 Latent 空间计算。配合 Sparse Kernel 只计算 TopK。

1.  **输入**: $c_{KV}$ (512), $k_{rope}$ (64)。
2.  **Absorb (吸收)**:
      * $Q_{absorbed} = (q_{nope} \cdot W_{UK}^T) \rightarrow \text{Dim: } 512$
3.  **Concat**:
      * $Q_{total} = \text{Concat}(Q_{absorbed}, q_{rope}) \rightarrow \text{Dim: } 576$
      * $K_{total} = \text{Concat}(c_{KV}, k_{rope}) \rightarrow \text{Dim: } 576$
4.  **Compute (Sparse Kernel)**:
      * 计算 $Q_{total} K_{total}^T$ (维度 576) 得到分数。
      * 选出 TopK Tokens。
      * 计算 Score $\times c_{KV}$ (维度 512)。

**计算量公式**：
$$\text{Cost}_{Sparse} \propto (576 + 512) \times L \times \text{TopK} = 1088 L \cdot \text{TopK}$$

#### 1.4 性能对比推导

为什么短序列不要用 Sparse 模式？即便忽略 Sparse 的 Overhead，仅看稠密部分：

  * **计算密度比**: $\frac{\text{Absorbed Dim}}{\text{Unabsorbed Dim}} = \frac{576+512}{192+128} = \frac{1088}{320} = 3.4$
  * 当序列很短时，$L^2$ 很小，Sparse 的优势（跳过无效块）体现不出来，反而因为**单次点积的维度大了 3.4 倍**，导致性能显著下降。

---

## 2. 技术实现详细设计

### 2.1 DeepSeek v3.2 MLA 参数确认

基于 DeepSeek v3.2 配置文件：

| 参数 | 值 | 说明 |
|------|-----|------|
| `qk_nope_head_dim` | 128 | Q/K 非 RoPE 部分 |
| `qk_rope_head_dim` | 64 | Q/K RoPE 部分 |
| `v_head_dim` | 128 | 输出 V 维度 |
| `kv_lora_rank` | 512 | c_KV latent 维度 |
| `index_topk` | 2048 | NSA topk |
| `num_attention_heads` | 128 | Q heads |
| `num_key_value_heads` | 128 | KV heads (MLA 模式下为 1) |

### 2.2 FA3 Tile Size 配置分析

**⚠️ 关键发现：kBlockM 和 kBlockN 取决于 headdim 和 headdim_v！**

FA3 在 `tile_size.h` 中根据 `headdim`、`headdim_v` 等参数动态选择 tile size。

**两种计算模式对应不同的 tile size：**

| 模式 | headdim | headdim_v | kBlockM | kBlockN | 用途 |
|------|---------|-----------|---------|---------|------|
| **Absorbed MLA** | 64 (rope) | 512 (c_KV) | 64 | 64 | 当前 NSA Sparse |
| **Unabsorbed MHA** | 192 (128+64) | 128 | 128 | 128 | Dense MHA / Masked MHA |

**tile_size.h 相关代码：**
```cpp
// Unabsorbed MHA: headdim=192, headdim_v=128
if (headdim <= 192) {
    return {128, headdim_v <= 128 ? 128 : 112, true, true};  // kBlockM=128, kBlockN=128
}
```

### 2.3 Masked MHA 实现计划

#### 核心思路

Masked MHA = Dense MHA + Sparse Mask

- **输入格式**：与 Dense MHA 完全一致（解压后的 Q/K/V）
- **额外输入**：Sparse mask tensor
- **Tile Size**：headdim=192, headdim_v=128 → **kBlockM=128, kBlockN=128**

#### Filtering Strategy (Fine-grained)

Apply per-token masking using a **bitmap** after the GEMM and before the Softmax operation.

### 2.4 Bitmap Mask 设计（灵活支持不同 kBlockN）

#### Fine-grained Mask

```
Shape: [total_q_tokens, max_k_blocks, num_int64_per_block]
DType: int64

num_int64_per_block = ceil(kBlockN / 64)
max_k_blocks = ceil(max_seq_len_k / kBlockN)
```

**示例配置：**
| kBlockN | num_int64_per_block | 每 K-Block 存储 |
|---------|---------------------|-----------------|
| 64      | 1                   | 1 × int64       |
| 96      | 2                   | 2 × int64 (padding) |
| 112     | 2                   | 2 × int64 (padding) |
| 128     | 2                   | 2 × int64       |
| 192     | 3                   | 3 × int64       |

**对于 Masked MHA (kBlockN=128)**：
- `num_int64_per_block = 2`
- 每个 K-Block 用 2 个 int64，共 128 bits，每 bit 对应一个 K token


### 2.5 sglang 侧 `prepare_mask` 函数规范

```python
def prepare_mask(
    topk_indices: torch.Tensor,      # [total_q, topk=2048] int32, -1表示无效
    cu_seqlens_q: torch.Tensor,      # [batch+1] int32
    seq_lens_k: torch.Tensor,        # [batch] int32
    k_block_size: int,               # kBlockN，由 tile_size 决定
    q_tile_size: int,                # kBlockM，由 tile_size 决定
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    根据 topk indices 生成 FA3 需要的 mask。
    
    Args:
        topk_indices: 每个 Q token 选中的 K token indices
        cu_seqlens_q: Q 的 cumulative seqlens
        seq_lens_k: 每个 batch 的 K 长度
        k_block_size: K block 大小 (kBlockN)
        q_tile_size: Q tile 大小 (kBlockM)
    
    Returns:
        fine_mask: [total_q, max_k_blocks, num_int64_per_block] int64
            每个 Q token 的 bitmap，每 bit 对应一个 K token
    """
    num_int64_per_block = (k_block_size + 63) // 64
    max_k_blocks = (max(seq_lens_k) + k_block_size - 1) // k_block_size
    
    fine_mask = torch.zeros(total_q, max_k_blocks, num_int64_per_block, dtype=torch.int64, device=topk_indices.device)
    
    # 根据 topk_indices 填充 bitmap
    for q_idx in range(total_q):
        for k_idx in topk_indices[q_idx]:
            if k_idx >= 0:
                block_idx = k_idx // k_block_size
                token_in_block = k_idx % k_block_size
                word_idx = token_in_block // 64
                bit_idx = token_in_block % 64
                fine_mask[q_idx, block_idx, word_idx] |= (1 << bit_idx)
    
    return fine_mask
```

### 2.6 FA3 Kernel 修改点

#### `Flash_fwd_params` 新增字段

```cpp
struct Flash_fwd_params : public Qkv_params {
    // Sparse Mask for Masked MHA
    int64_t * __restrict__ sparse_mask_fine;       // [total_q, max_k_blocks, num_int64_per_block]
    
    int sparse_mask_k_block_size;                  // kBlockN
    int sparse_mask_num_int64_per_block;           // ceil(kBlockN / 64)
    int sparse_mask_max_k_blocks;                  // max number of K blocks
    
    index_t sparse_mask_fine_k_stride;             // = num_int64_per_block
    index_t sparse_mask_fine_q_stride;             // = max_k_blocks * num_int64_per_block
    
    bool use_sparse_mask;
};
```

#### 内核中使用

```cpp
// 通用的 bit 检查函数
__device__ bool is_token_valid(
    const int64_t* mask_ptr,
    int num_int64_per_block,
    int token_in_block
) {
    int word_idx = token_in_block / 64;
    int bit_idx = token_in_block % 64;
    return (mask_ptr[word_idx] >> bit_idx) & 1;
}
```

### 2.7 完整工作流程

```
sglang Forward (MLA 场景):
│
├─ seq_len <= topk (2048)
│   └─ 调用标准 Dense MHA (flash_attn_varlen_func)
│       - headdim=192, headdim_v=128
│       - kBlockM=128, kBlockN=128
│
├─ topk < seq_len <= 8192 (Masked MHA，新增)
│   ├─ 1. 解压 K/V (Unabsorbed mode)
│   ├─ 2. NSA Indexer 计算 topk_indices [total_q, 2048]
│   ├─ 3. prepare_mask(k_block_size=128, q_tile_size=128)
│   ├─ 4. 调用 flash_attn_varlen_func + sparse_mask
│   └─ 5. FA3 kernel 使用 mask 跳过/过滤
│
└─ seq_len > 8192 (Sparse MLA, Absorbed)
    └─ 现有 NSA 逻辑
        - headdim=64, headdim_v=512
        - kBlockM=64, kBlockN=64
```

### 2.8 性能预期

| 场景 | 序列长度 | headdim | headdim_v | kBlock | 计算量 |
|------|----------|---------|-----------|--------|--------|
| Dense MHA | ≤ 2048 | 192 | 128 | 128×128 | $320 L^2$ |
| **Masked MHA** | 2048-8192 | 192 | 128 | 128×128 | $320 L \times 2048$ + overhead |
| Sparse MLA | > 8192 | 64 | 512 | 64×64 | $1088 L \times 2048$ |

**Masked MHA vs Sparse MLA（同样 topk=2048）：**
- QK+V 维度：320 vs 1088 → **3.4x 计算量减少**
- 适用于中等长度序列，避免 absorbed 模式的维度膨胀

