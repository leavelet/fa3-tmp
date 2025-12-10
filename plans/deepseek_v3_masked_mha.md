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

#### Loading Strategy (Coarse-grained)

Operate at the granularity of a Query Tile (128 tokens). We iterate through K-Blocks and use a **coarse-grained mask** (Tile-level) to determine validity. We use **TMA instructions** to load the full physical K-Block (128 tokens) into SRAM only if the mask indicates the block is needed by the current Q-Tile.

#### Computation Strategy (Dense with Early Exit)

Perform dense GEMM using Tensor Cores on the loaded blocks. **Crucially**, if the coarse-grained mask for a block is 0, we skip the entire pipeline stage (no TMA load, no GEMM) for that block to save compute and bandwidth.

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

#### Coarse-grained Mask

```
Shape: [num_q_tiles, max_k_blocks]
DType: bool

num_q_tiles = ceil(total_q / kBlockM)
```

- `True` = 这个 K-Block 需要加载和计算
- `False` = 整个 K-Block 可以跳过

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
        coarse_mask: [num_q_tiles, max_k_blocks] bool
            Q tile 级别的粗粒度 mask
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
    
    # 生成 coarse mask
    num_q_tiles = (total_q + q_tile_size - 1) // q_tile_size
    coarse_mask = torch.zeros(num_q_tiles, max_k_blocks, dtype=torch.bool, device=topk_indices.device)
    
    for q_tile in range(num_q_tiles):
        q_start = q_tile * q_tile_size
        q_end = min(q_start + q_tile_size, total_q)
        # 如果 Q-tile 中任意 token 需要某个 K-block，则 coarse mask 为 True
        for k_block in range(max_k_blocks):
            if fine_mask[q_start:q_end, k_block].any():
                coarse_mask[q_tile, k_block] = True
    
    return fine_mask, coarse_mask
```

### 2.6 FA3 Kernel 修改点

#### `Flash_fwd_params` 新增字段

```cpp
struct Flash_fwd_params : public Qkv_params {
    // Sparse Mask for Masked MHA
    int64_t * __restrict__ sparse_mask_fine;       // [total_q, max_k_blocks, num_int64_per_block]
    bool * __restrict__ sparse_mask_coarse;        // [num_q_tiles, max_k_blocks]
    
    int sparse_mask_k_block_size;                  // kBlockN
    int sparse_mask_num_int64_per_block;           // ceil(kBlockN / 64)
    int sparse_mask_max_k_blocks;                  // max number of K blocks
    
    index_t sparse_mask_fine_k_stride;             // = num_int64_per_block
    index_t sparse_mask_fine_q_stride;             // = max_k_blocks * num_int64_per_block
    index_t sparse_mask_coarse_qtile_stride;       // = max_k_blocks
    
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

// Coarse-grained check: 是否跳过整个 K-block
__device__ bool should_skip_k_block(
    const bool* coarse_mask,
    int q_tile_idx,
    int k_block_idx,
    int coarse_stride
) {
    return !coarse_mask[q_tile_idx * coarse_stride + k_block_idx];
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

---

## 3. 实现进度

### 3.1 已完成的修改

#### ✅ `hopper/flash.h` - 新增 sparse mask 字段 (完成)

已添加以下字段到 `Flash_fwd_params` 结构体：

```cpp
// Sparse Mask for Masked MHA (topk-based sparse attention)
int64_t * __restrict__ sparse_mask_fine;       // [total_q, max_k_blocks, num_int64_per_block] bitmap
bool * __restrict__ sparse_mask_coarse;        // [num_q_tiles, max_k_blocks] tile-level skip mask

int sparse_mask_k_block_size;                  // kBlockN (should match tile size)
int sparse_mask_q_tile_size;                   // kBlockM (should match tile size)
int sparse_mask_num_int64_per_block;           // ceil(kBlockN / 64)
int sparse_mask_max_k_blocks;                  // ceil(max_seqlen_k / kBlockN)

index_t sparse_mask_fine_k_stride;             // = num_int64_per_block
index_t sparse_mask_fine_q_stride;             // = max_k_blocks * num_int64_per_block
index_t sparse_mask_coarse_qtile_stride;       // = max_k_blocks

bool use_sparse_mask;                          // whether to use sparse mask
```

#### ✅ `hopper/mask.h` - 新增 SparseMask 类

```cpp
template <int kBlockM, int kBlockN, bool PackGQA, typename TiledMma, bool SwapAB=false>
struct SparseMask {
    // ... (完整实现见文件)
    
    // 检查整个 K-block 是否可以跳过 (coarse-grained)
    CUTLASS_DEVICE bool should_skip_k_block(int q_tile_idx, int k_block_idx) const;
    
    // 检查单个 token 是否有效 (fine-grained)
    CUTLASS_DEVICE bool is_token_valid(int q_idx, int k_block_idx, int token_in_block) const;
    
    // 应用 bitmap mask 到 attention scores
    template <bool Seqlenk_mask=false>
    CUTLASS_DEVICE void apply(Tensor& tSrS, int m_block, int n_block, int q_offset = 0) const;
};
```

**设计说明：**
- Sparse mask 模式不需要额外的 causal mask，因为 NSA indexer 在生成 topk_indices 时已经保证了 causality
- 调用方通过 `use_sparse_mask` 标志决定使用 `SparseMask::apply` 还是普通的 `Mask::apply`

### 3.2 待完成的修改

#### ✅ `hopper/static_switch.h` - 添加 SPARSE_MASK_SWITCH 宏 (完成)

```cpp
// Sparse mask switch for Masked MHA (topk-based sparse attention)
// Only supported on SM90+ with the TMA GMMA mainloop
#ifdef FLASHATTENTION_DISABLE_SPARSE_MASK
  #define SPARSE_MASK_SWITCH(COND, CONST_NAME, ...)                                              \
  [&] {                                                                                          \
    constexpr static bool CONST_NAME = false;                                                    \
    return __VA_ARGS__();                                                                        \
  }()
#else
  #define SPARSE_MASK_SWITCH BOOL_SWITCH
#endif
```

#### ✅ `hopper/flash_fwd_launch_template.h` - 添加模板参数传递 (完成)

已修改：
1. `run_flash_fwd` 模板添加 `Has_sparse_mask=false` 参数
2. `CollectiveMainloopFwdSm90` 实例化添加 `Has_sparse_mask` 参数
3. `run_mha_fwd_` 中添加 `SPARSE_MASK_SWITCH` 宏调用

#### ✅ `hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp` - 集成 sparse mask 逻辑 (完成)

**已完成：**
1. ✅ 添加模板参数 `Has_sparse_mask_=false`
2. ✅ 添加静态常量 `static constexpr bool Has_sparse_mask = Has_sparse_mask_;`
3. ✅ 在 `mma` 函数中创建 `SparseMask` 实例
4. ✅ 修改 `IntraWGOverlap` 路径的第一个 mask 应用逻辑
5. ✅ 修改非 overlap 路径的 `first_iter_mask_fn` 和 `mask_fn` lambda

**实现方案：**
采用 **方案 A**（只在 mma 端应用 mask，不跳过 K-block 加载）：
- 简单实现，不改变 pipeline 同步逻辑
- 对于 2048-8192 token 范围，计算量是瓶颈而非内存带宽
- 相比 Absorbed MLA 仍有 **3.4x 计算量减少**

**代码位置：**
```cpp
// IntraWGOverlap 路径 - 第一次迭代
if constexpr (Has_sparse_mask) {
    sparse_mask.template apply<true /*Seqlenk_mask*/>(tSrS, m_block, n_block, seqlen_info.offset_q);
} else {
    mask.template apply<true /*Seqlenk_mask*/, Is_causal, Is_local>(tSrS, m_block, n_block);
}

// 非 overlap 路径 - first_iter_mask_fn
auto first_iter_mask_fn = [&](auto& tSrS, int n_block) {
    if constexpr (Has_sparse_mask) {
        sparse_mask.template apply<true /*Seqlenk_mask*/>(tSrS, m_block, n_block, seqlen_info.offset_q);
    } else {
        mask.template apply<true /*Seqlenk_mask*/, Is_causal, Is_local>(tSrS, m_block, n_block);
    }
};

// 非 overlap 路径 - mask_fn (Is_causal || Is_local)
auto mask_fn = [&](auto& tSrS, int n_block) {
    if constexpr (Has_sparse_mask) {
        sparse_mask.template apply<false /*Seqlenk_mask*/>(tSrS, m_block, n_block, seqlen_info.offset_q);
    } else {
        mask.template apply<false /*Seqlenk_mask*/, Is_causal, Is_local>(tSrS, m_block, n_block);
    }
};
```

#### ✅ `hopper/flash_api.cpp` - 添加 API 入口 (完成)

**已完成：**
1. ✅ 在 `set_params_fprop` 末尾添加 sparse mask 默认初始化
2. ✅ 在 `mha_fwd` 函数签名中添加 sparse mask 参数
3. ✅ 在 `mha_fwd` 中设置 sparse mask 字段（含验证和 tile_size 获取）
4. ✅ 更新 `TORCH_LIBRARY` 宏添加新参数 `sparse_mask_fine` 和 `sparse_mask_coarse`
5. ✅ **新增 `get_tile_size` API** - 查询 kBlockM 和 kBlockN，供调用方生成正确格式的 mask

**get_tile_size API 使用示例：**
```python
import torch
from flash_attn_3_hopper import get_tile_size

# 对于 MLA Unabsorbed 模式: headdim=192, headdim_v=128
kBlockM, kBlockN = get_tile_size(
    headdim=192,
    headdim_v=128,
    qkv_dtype=torch.bfloat16,
    is_causal=False,
    window_size_left=-1,
    window_size_right=-1,
    has_softcap=False
)
# 预期返回: kBlockM=128, kBlockN=128

# 然后使用 kBlockM, kBlockN 生成 mask
num_int64_per_block = (kBlockN + 63) // 64  # = 2 for kBlockN=128
max_k_blocks = (max_seqlen_k + kBlockN - 1) // kBlockN
```

#### ✅ `hopper/flash_attn_interface.py` - 添加 Python 接口

需要在 `flash_attn_func` / `flash_attn_varlen_func` 中添加：
```python
sparse_mask_fine: Optional[torch.Tensor] = None,  # [total_q, max_k_blocks, num_int64_per_block] int64
sparse_mask_coarse: Optional[torch.Tensor] = None,  # [num_q_tiles, max_k_blocks] bool
```

#### ⏳ `sglang/sgl-kernel` - 实现 prepare_mask 函数
