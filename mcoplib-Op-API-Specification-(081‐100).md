## 81. gather_and_maybe_dequant_cache

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def gather_and_maybe_dequant_cache(
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    batch_size: int,
    kv_cache_dtype: str,
    scale: torch.Tensor,
    seq_starts: Optional[torch.Tensor] = None
) -> None:
    pass
```

### 功能描述

`gather_and_maybe_dequant_cache` 算子用于将分散在不同物理显存块（Paged Block）中的 KV Cache 数据聚合（Gather）到连续的显存空间中。在聚合过程中，它支持根据配置将低精度（如 FP8）的缓存数据反量化为高精度（如 FP16/BF16/Float32）数据。
该算子通常用于大语言模型推理的 Decoding 阶段，将非连续的 Paged KV Cache 重组为连续的 Tensor，以便于后续注意力层（Attention Layer）的高效计算。
核心逻辑：
假设当前处理第 $i$ 个序列（Sequence）的第 $j$ 个 Token。
设 $L$ 为块大小（block_size）， $\gamma$ 为量化缩放因子（scale）。

1. 目标位置映射：
	根据累积序列长度 cu_seq_lens，计算该 Token 在目标张量 dst 中的全局线性索引 $pos$ ：

$$
    pos = \text{cu\\_seq\\_lens}[i] + j
$$

2. 源物理地址计算：
	根据 block_table 查找该 Token 所在的物理块 ID ($B_{id}$) 和块内偏移 ($B_{off}$)：

$$
    B_{id} = \text{block\\_table}[i][\lfloor j / L \rfloor]
$$



$$
    B_{off} = j \pmod L
$$

3. 数据搬运与反量化：
	读取源数据并根据 kv_cache_dtype 进行反量化（若需要），写入目标位置：

$$
    \text{dst}[pos] = \text{Dequant}(\text{src\\_cache}[B_{id}][B_{off}], \gamma)
$$

**主要功能包括：**

- Paged Gather：解析 Block Table，将离散显存映射为连续逻辑视图。
- Online Dequantization：支持 "auto", "fp8", "fp8_e4m3" 模式，在搬运时完成数据类型转换。
- Layout Agnostic：通过 stride 机制支持 `[num_blocks, block_size, num_heads, head_size]` 等多种内存布局。

### 参数说明

- **src_cache** (torch.Tensor, 入参): 源 KV Cache 张量，形状通常为 `[num_blocks, block_size, num_kv_heads, head_size]`。包含所有分散的物理块数据。
- **dst** (torch.Tensor, 出参): 目标 KV Cache 张量，形状为 `[total_tokens, num_kv_heads, head_size]`。用于存储聚合后的连续数据。
- **block_table** (torch.Tensor, 入参): 块索引映射表，形状为 `[batch_size, max_blocks_per_seq]`，类型必须为 `int32`。记录了逻辑序列块到物理显存块的映射。
- **cu_seq_lens** (torch.Tensor, 入参): 累积序列长度张量，形状为 `[batch_size + 1]`，类型必须为 `int32`。`cu_seq_lens[i]` 表示第 $i$ 个序列在 `dst` 中的起始 Offset。
- **batch_size** (int, 入参): 批次大小，用于计算 Kernel 的 Grid 维度。
- **kv_cache_dtype** (str, 入参): 指定 KV Cache 的原始存储数据类型。
- `"auto"`: 根据 Tensor 类型自动决定。
- `"fp8"` / `"fp8_e4m3"`: 强制视为 FP8 E4M3 类型进行处理。
- **scale** (torch.Tensor, 入参): 反量化缩放因子。通常为标量，用于将量化数据恢复为高精度数据（`dst = src * scale`）。
- **seq_starts** (Optional[torch.Tensor], 入参): 可选参数，类型为 `int32`。若提供，表示每个序列在逻辑视图中的起始偏移量（单位为 Token 数），通常用于处理 Sliding Window 或被截断的序列。若不使用，需传入 `None`。

### 返回值

无返回值。计算结果直接写入 `dst` 张量。

### 约束与调用

- 数据类型：`block_table`, `cu_seq_lens`, `seq_starts` 必须为 `torch.int32`。
- 设备一致性：所有输入 Tensor 必须位于同一个 CUDA 设备上。
- 形状匹配：`dst` 的第一维（Token 总数）必须匹配 `cu_seq_lens` 计算出的总长度。`src_cache` 的块容量必须足以覆盖 `block_table` 中的索引。
- 参数传递：若不使用 `seq_starts`，务必显式传递 `None`，以匹配底层 C++ 签名 `std::optional`。

### 调用示例

```Python
import torch
import mcoplib._C
# ================= 配置参数 =================
BATCH_SIZE = 2
NUM_BLOCKS = 32
BLOCK_SIZE = 16
NUM_KV_HEADS = 8
HEAD_SIZE = 128
DEVICE = "cuda"
DTYPE = torch.float16
# 初始化环境
torch.manual_seed(42)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 构造源 Paged KV Cache
# 形状: [NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE]
src_cache = torch.randn((NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE), dtype=DTYPE)
# 2. 构造 Block Table (Int32)
# 假设每个序列使用 2 个 Block
# Seq 0 -> Block [0, 1], Seq 1 -> Block [2, 3]
block_table = torch.zeros((BATCH_SIZE, 4), dtype=torch.int32)
block_table[0, :2] = torch.tensor([0, 1], dtype=torch.int32)
block_table[1, :2] = torch.tensor([2, 3], dtype=torch.int32)
# 3. 构造累积序列长度 cu_seq_lens (Int32)
# Seq 0 长度 20, Seq 1 长度 20 -> 总 Token 数 40
cu_seq_lens = torch.tensor([0, 20, 40], dtype=torch.int32)
# 4. 构造目标连续 Tensor
total_tokens = 40
dst = torch.zeros((total_tokens, NUM_KV_HEADS, HEAD_SIZE), dtype=DTYPE)
# 5. 准备其他参数
scale = torch.tensor([1.0], dtype=torch.float32) # 缩放因子
kv_type = "auto" # 自动推断类型
# ================= 算子执行 =================
print("Running gather_and_maybe_dequant_cache...")
# 假设算子已注册在 torch.ops._C_cache_ops 命名空间下
torch.ops._C_cache_ops.gather_and_maybe_dequant_cache(
    src_cache,
    dst,
    block_table,
    cu_seq_lens,
    BATCH_SIZE,
    kv_type,
    scale,
    None  # seq_starts 为空时必须传 None
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print(">>> 算子执行完毕 <<<")
# ================= 结果验证 (部分) =================
# 验证 Seq 0 的第 0 个 Token (位于 Block 0 的 offset 0)
# Src: Block 0, offset 0 -> Dst: index 0
diff = (dst[0] - src_cache[0, 0]).abs().sum().item()
print(f"Token 0 Difference: {diff:.6f}")
```
## 82. cp_gather_cache

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def cp_gather_cache(
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    batch_size: int,
    seq_starts: Optional[torch.Tensor] = None
) -> None:
    pass
```

### 功能描述

cp_gather_cache 算子用于将非连续存储的分页 KV Cache（Paged KV Cache）数据聚合（Gather）到连续的显存空间中。
该算子主要用于大语言模型推理的 Decoding 阶段，将分散在不同物理显存块中的 KV 数据直接拷贝并重组为连续的 Tensor。与支持反量化的 gather 算子不同，本算子仅执行纯粹的数据搬运（Copy），保持源数据的数值和精度不变。
核心逻辑：
算子根据 block_table 提供的逻辑到物理的映射关系，以及 cu_seq_lens 提供的序列长度信息，遍历每个请求的 Token，将其从物理块中搬运至目标 Tensor 的连续位置。
假设 $L$ 为块大小（`block_size`），对于第 $i$ 个序列的第 $j$ 个 Token：

1. 目标位置：

$$
    pos = \text{cu\\_seq\\_lens}[i] + j
$$

2. 源物理位置：
	若提供了 seq_starts，则逻辑偏移 $j' = j + \text{seq\\_starts}[i]$ ；否则 $j' = j$ 。

$$
    B_{id} = \text{block\\_table}[i][\lfloor j' / L \rfloor]
$$



$$
    B_{off} = j' \pmod L
$$

3. 数据拷贝：

$$
    \text{dst}[pos] \leftarrow \text{src\\_cache}[B_{id}][B_{off}]
$$

**主要功能包括：**

- Paged Gather：基于 Block Table 将分散的物理显存映射回连续的逻辑视图。
- Type Agnostic：基于元素位宽（Bit Width）进行内核分发，支持 8-bit (如 int8, uint8, fp8), 16-bit (如 fp16, bf16), 32-bit (如 fp32, int32) 数据类型。
- Zero-Conversion：仅做内存复制，不涉及数据类型转换或量化/反量化。

### 参数说明

- **src_cache** (torch.Tensor, 入参): 源 KV Cache 张量，采用分页存储结构。形状通常为 `[num_blocks, block_size, ...]`（如 `[num_blocks, block_size, num_heads, head_size]`）。
- **dst** (torch.Tensor, 出参): 目标 KV Cache 张量，连续存储。形状为 `[total_tokens, ...]`。数据类型必须与 `src_cache` 完全一致。
- **block_table** (torch.Tensor, 入参): 块索引映射表，形状为 `[batch_size, max_blocks_per_seq]`。数据类型必须为 `int32`。
- **cu_seq_lens** (torch.Tensor, 入参): 累积序列长度张量（Prefix Sum），形状为 `[batch_size + 1]`。数据类型必须为 `int32`。
- **batch_size** (int, 入参): 当前批次的序列数量。
- **seq_starts** (Optional[torch.Tensor], 入参): 可选参数，形状为 `[batch_size]`，类型为 `int32`。若提供，表示每个序列在逻辑视图中的起始偏移（用于处理滑动窗口或部分解码场景）。

### 返回值

无返回值。聚合结果直接写入 `dst` 张量中。

### 约束与调用

- 数据一致性：`src_cache` 和 `dst` 的数据类型（dtype）必须严格一致。
- 类型支持：算子底层基于位宽分发，仅支持元素位宽为 8, 16, 32 位的类型。
- 索引类型：`block_table`、`cu_seq_lens` 和 `seq_starts` 必须为 `torch.int32`。
- 设备一致性：所有输入 Tensor 必须位于同一个 CUDA 设备上。
- 参数传递：若不使用 `seq_starts`，务必显式传入 `None`。

### 调用示例

```Python
import torch
import mcoplib._C
# ================= 配置参数 =================
BATCH_SIZE = 2
NUM_BLOCKS = 16
BLOCK_SIZE = 16
NUM_KV_HEADS = 8
HEAD_SIZE = 128
DEVICE = "cuda"
DTYPE = torch.float16 # 16-bit 类型
# 初始化环境
torch.manual_seed(42)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 KV Cache Tensors (Paged)
# 形状: [NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE]
src_cache = torch.randn((NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE), dtype=DTYPE)
# 2. 准备 Block Table (int32)
# Seq 0 -> Block 0
# Seq 1 -> Block 1, 2
block_table = torch.zeros((BATCH_SIZE, 4), dtype=torch.int32)
block_table[0, 0] = 0
block_table[1, 0] = 1
block_table[1, 1] = 2
# 3. 准备 cu_seq_lens (int32)
# Seq 0 长度 10, Seq 1 长度 20 -> Total 30
cu_seq_lens = torch.tensor([0, 10, 30], dtype=torch.int32)
# 4. 创建目标 Tensor (Contiguous)
total_tokens = 30
dst = torch.zeros((total_tokens, NUM_KV_HEADS, HEAD_SIZE), dtype=DTYPE)
# ================= 算子执行 =================
print(f"Running cp_gather_cache...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 假设算子注册在 torch.ops._C_cache_ops 下
# 注意：seq_starts 为可选参数，不使用时需传入 None
torch.ops._C_cache_ops.cp_gather_cache(
    src_cache,
    dst,
    block_table,
    cu_seq_lens,
    BATCH_SIZE,
    None
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print(">>> 算子执行完毕 <<<")
# ================= 结果验证 =================
# 验证 Seq 1 的第 0 个 Token (在 dst 中的 index 为 10)
# 它对应 block_table[1][0] -> Block 1 的第 0 个位置
dst_token = dst[10]
src_token = src_cache[1, 0] # Block 1, Offset 0
diff = (dst_token - src_token).abs().sum().item()
if diff < 1e-3:
    print("验证通过：数据复制正确。")
else:
    print(f"验证失败：差异为 {diff}")
```
## 83. indexer_k_cache

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def indexer_k_cache(
    k: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor
) -> None:
    pass
```

### 功能描述

indexer_k_cache 算子用于将计算生成的 Key (K) 张量写入到分页存储的 KV Cache 中。该算子通常在大语言模型推理的 Prefill 或 Decoding 阶段使用，根据 slot_mapping 提供的物理地址映射关系，将当前批次中每个 Token 的 Key 向量离散地存储到对应的显存块（Block）中。
此功能主要应用于以下场景：

1. Cache Update：在 Attention 计算前或计算后，将当前步骤生成的 K 向量保存到 KV Cache，以供后续步骤使用。
2. Paged Memory Management：支持将连续的 Token 数据“散射”（Scatter）到不连续的物理显存页中。

- 操作逻辑：
	算子遍历输入 k 中的每个 Token。
	对于第 $i$ 个 Token，根据 slot_mapping[i] 获取其在 KV Cache 中的物理槽位索引。
	算子计算物理块索引（Block Index）和块内偏移（Block Offset），将 k[i] 的数据写入 kv_cache 的对应位置。

$$
    \forall i, \quad \text{kv\\_cache}[B_{idx}][B_{off}] \leftarrow \text{k}[i]
$$

    其中 $B_{idx}$ 和 $B_{off}$ 由 slot_mapping[i] 和块大小推导得出。

**主要功能包括**：

- 高效的 K 向量写入操作。
- 支持基于 Slot Mapping 的非连续显存写入。
- 自动处理向量化读写以优化显存带宽（基于 `vec_size`）。

### 参数说明

- **k** (torch.Tensor, 入参): 当前批次的 Key 张量，形状为 `[num_tokens, head_dim]`，包含需要写入 Cache 的数据
- **kv_cache** (torch.Tensor, 出参): 目标 KV Cache 张量，形状为 `[num_blocks, block_size, cache_stride]`。其中 `cache_stride` 通常等于 `head_dim` 或包含填充
- **slot_mapping** (torch.Tensor, 入参): 物理槽位映射张量，形状为 `[num_tokens]`，数据类型通常为 int64 或 int32。每个元素存储对应 Token 在 Cache 中的全局物理索引（flat index）

### 返回值

无返回值，写入结果直接更新到 `kv_cache` 张量中

### 约束与调用

- `k` 和 `kv_cache` 必须在相同的计算设备上
- `k` 和 `slot_mapping` 必须在相同的计算设备上
- `k` 的数据类型与 `kv_cache` 的数据类型必须一致
- `k` 的第二维（head_dim）大小应适配 `kv_cache` 的 stride 设置
- `slot_mapping` 中的索引值必须在 `kv_cache` 的有效容量范围内

### 调用示例

```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
# 维度设置
NUM_TOKENS = 4
HEAD_DIM = 64
NUM_BLOCKS = 8
BLOCK_SIZE = 16
CACHE_STRIDE = 64 # 等于 HEAD_DIM
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入 K Tensor
k = torch.randn((NUM_TOKENS, HEAD_DIM), dtype=DTYPE)
# 2. 创建目标 KV Cache
kv_cache = torch.zeros((NUM_BLOCKS, BLOCK_SIZE, CACHE_STRIDE), dtype=DTYPE)
# 3. 创建 Slot Mapping (物理位置映射)
# 假设我们要将这4个Token分别存入:
# Token 0 -> Block 0, Offset 0 (Slot 0)
# Token 1 -> Block 0, Offset 1 (Slot 1)
# Token 2 -> Block 1, Offset 0 (Slot 16)
# Token 3 -> Block 1, Offset 1 (Slot 17)
slot_mapping = torch.tensor([0, 1, 16, 17], dtype=torch.long)
# 算子执行
print(f"Running indexer_k_cache...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C_cache_ops.indexer_k_cache(
    k,
    kv_cache,
    slot_mapping
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果 (以 Token 2 -> Block 1, Offset 0 为例)
# kv_cache[1][0] 应该等于 k[2]
diff = (kv_cache[1][0] - k[2]).abs().sum()
print("执行成功。")
print(f"Diff (Token 2 -> Cache[1][0]): {diff.item()}")
```
## 84. fused_kda_decode

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```python
def fused_kda_decode(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    conv_state: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor,
    lower_bound: Optional[float] = None,
    output_gate: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-5
) -> None
```

### 功能描述

fused_kda_decode 算子是面向 KDA（Kimi Delta Attention）解码阶段的融合算子，将因果卷积（Causal Convolution）、门控机制（Gating Mechanism）与线性注意力状态更新（Linear Attention State Update）合并为单步 CUDA 核函数执行。该算子接收当前输入特征与历史卷积状态，通过门控参数（raw_g、raw_beta）控制信息流动，利用 A_log 与 dt_bias 计算衰减系数，完成线性注意力状态的读取、更新与输出计算，同时支持可选的输出门控（output_gate）与 RMS 归一化（norm_weight），减少解码阶段的内存读写开销与 kernel 启动次数，提升大模型推理效率。

- 计算公式：

因果卷积计算，对输入 x 与卷积核 weight 执行深度可分离因果卷积（卷积核宽度为 4），融合历史卷积状态 conv_state：

$$ \text{convout}[b, h, d] = \sum_{k=0}^{3} \text{weight}[h, k] \cdot \text{xwindow}[b, h, d, k] + \text{bias}[h] $$

其中 `xwindow` 包含当前输入与 `conv_state` 中缓存的历史 3 步输入，卷积后更新 conv_state 供下一步使用。

门控参数计算，对原始门控输入应用 softplus 或下界约束（若传入 lower_bound），并计算衰减系数：

$$ \text{dt}[b, h] = \text{softplus}(\text{rawg}[b, h] + \text{dtbias}[h]) $$

$$ \text{g}[b, h] = \exp(-\text{dt}[b, h] \cdot \exp(\text{Alog}[h])) $$

$$ \text{beta}[b, h] = \text{rawbeta}[b, h] $$

线性注意力状态更新，根据 state_indices 索引读取历史状态，执行门控状态转移：

$$ \text{state'}[i, h, :, :] = \text{g}[b, h] \cdot \text{state}[i, h, :, :] + \text{beta}[b, h] \cdot \text{k}[b, h]^{T} \cdot \text{v}[b, h] $$

其中 $i = \text{stateindices}[b]$ 为当前 token 对应的缓存槽位索引，k 与 v 由卷积输出拆分得到。

输出计算，将更新后的状态与当前查询向量相乘，得到注意力输出：

$$ \text{attnout}[b, h, :] = \text{q}[b, h, :] \cdot \text{state'}[i, h, :, :] $$

可选输出门控，若传入 output_gate，对输出应用门控：

$$ \text{gatedout}[b, h, :] = \text{attnout}[b, h, :] \odot \text{outputgate}[b, h, :] $$

可选 RMS 归一化，若传入 norm_weight，对输出应用逐头 RMS 归一化：

$$ \text{out}[b, h, d] = \frac{\text{gatedout}[b, h, d]}{\sqrt{\frac{1}{D} \sum_{d'=0}^{D-1} \text{gatedout}[b, h, d']^{2} + \text{normeps}}} \cdot \text{normweight}[h, d] $$

其中：

- $b \in [0, B)$ ：batch 内 token 索引，$B$ 为 batch size
- $h \in [0, H)$ ：注意力头索引，$H$ 为头数
- $d \in [0, 128)$ ：头内特征维度索引（kHeadDim = 128）
- `x` ：当前输入特征，形状为 $[B, H, 128]$
- `weight` ：因果卷积核（卷积宽度为 4），形状为 $[H, 4]$
- `bias` ：卷积偏置（可选），形状为 $[H]$
- `conv_state` ：卷积历史状态缓存（入参/出参），形状为 $[B, H, 3, 128]$
- `raw_g` ：原始门控输入，形状为 $[B, H]$
- `raw_beta` ：原始 beta 输入，形状为 $[B, H]$
- `A_log` ：对数衰减参数，形状为 $[H]$
- `dt_bias` ：dt 偏置参数，形状为 $[H]$
- `state_indices` ：状态缓存槽位索引，形状为 $[B]$
- `state` ：线性注意力状态缓存（入参/出参），形状为 $[\text{nblk}, H, 128, 128]$
- `out` ：输出张量（出参），形状为 $[B, H, 128]$
- `lower_bound` ：dt 值的下界约束（可选）
- `output_gate` ：输出门控张量（可选），形状为 $[B, H, 128]$
- `norm_weight` ：RMS 归一化权重（可选），形状为 $[H, 128]$
- `norm_eps` ：归一化数值稳定小量，默认 1e-5

### 参数说明

- **x** (torch.Tensor, 入参): 当前输入特征张量，形状为 [B, H, 128]，数据类型为 bfloat16
- **weight** (torch.Tensor, 入参): 因果卷积核张量，形状为 [H, 4]，数据类型为 bfloat16
- **bias** (Optional[torch.Tensor], 入参): 可选的卷积偏置张量，形状为 [H]，数据类型为 bfloat16
- **conv_state** (torch.Tensor, 入参/出参): 卷积历史状态缓存张量，形状为 [B, H, 3, 128]，数据类型为 bfloat16
- **raw_g** (torch.Tensor, 入参): 原始门控输入张量，形状为 [B, H]，数据类型为 bfloat16
- **raw_beta** (torch.Tensor, 入参): 原始 beta 输入张量，形状为 [B, H]，数据类型为 bfloat16
- **A_log** (torch.Tensor, 入参): 对数衰减参数张量，形状为 [H]，数据类型为 bfloat16
- **dt_bias** (torch.Tensor, 入参): dt 偏置参数张量，形状为 [H]，数据类型为 bfloat16
- **state_indices** (torch.Tensor, 入参): 状态缓存槽位索引张量，形状为 [B]，数据类型为 int64
- **state** (torch.Tensor, 入参/出参): 线性注意力状态缓存张量，形状为 [nblk, H, 128, 128]，数据类型为 bfloat16
- **out** (torch.Tensor, 出参): 输出张量，形状为 [B, H, 128]，数据类型为 bfloat16
- **lower_bound** (Optional[float], 入参): 可选的 dt 值下界约束
- **output_gate** (Optional[torch.Tensor], 入参): 可选的输出门控张量，形状为 [B, H, 128]，数据类型为 bfloat16
- **norm_weight** (Optional[torch.Tensor], 入参): 可选的 RMS 归一化权重张量，形状为 [H, 128]，数据类型为 bfloat16
- **norm_eps** (float, 入参): 归一化数值稳定小量，默认值为 1e-5

### 返回值

无返回值，计算结果直接写入出参张量 conv_state、state 与 out 中。

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 支持的数据类型：bfloat16
- x 形状必须为 [B, H, 128]，其中 128 为固定的头维度（kHeadDim）
- weight 形状必须为 [H, 4]，其中 4 为固定的卷积宽度（kConvWidth）
- conv_state 形状必须为 [B, H, 3, 128]，存储前序 3 步输入（卷积宽度 - 1）
- raw_g、raw_beta 形状必须为 [B, H]，A_log、dt_bias 形状必须为 [H]
- state_indices 形状必须为 [B]，数据类型必须为 int64，其元素值需满足 $0 \leq \text{stateindices}[b] < \text{nblk}$
- state 形状必须为 [nblk, H, 128, 128]，第一维（nblk）需足够容纳 state_indices 中的最大索引
- out 形状必须为 [B, H, 128]，与输入 x 形状一致
- 若传入 bias，其形状必须为 [H]，数据类型与 x 一致
- 若传入 output_gate，其形状必须为 [B, H, 128]，数据类型与 x 一致
- 若传入 norm_weight，其形状必须为 [H, 128]，数据类型与 x 一致
- lower_bound 若传入必须为正浮点数，用于约束 dt 值的下界
- norm_eps 必须为正数，通常取 1e-5，防止归一化数值不稳定
- 算子内部通过 PDL（Programmatic Dependent Launch）机制优化 kernel 启动延迟

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"

batch_size = 4
num_heads = 64
num_blocks = 128

x = torch.randn(batch_size, num_heads, 128, dtype=torch.bfloat16, device=device)
weight = torch.randn(num_heads, 4, dtype=torch.bfloat16, device=device)
bias = torch.randn(num_heads, dtype=torch.bfloat16, device=device)

conv_state = torch.zeros(batch_size, num_heads, 3, 128, dtype=torch.bfloat16, device=device)

raw_g = torch.randn(batch_size, num_heads, dtype=torch.bfloat16, device=device)
raw_beta = torch.randn(batch_size, num_heads, dtype=torch.bfloat16, device=device)
A_log = torch.randn(num_heads, dtype=torch.bfloat16, device=device)
dt_bias = torch.randn(num_heads, dtype=torch.bfloat16, device=device)

state_indices = torch.randint(0, num_blocks, (batch_size,), dtype=torch.int64, device=device)
state = torch.zeros(num_blocks, num_heads, 128, 128, dtype=torch.bfloat16, device=device)

out = torch.empty(batch_size, num_heads, 128, dtype=torch.bfloat16, device=device)

lower_bound = 0.001
output_gate = torch.randn(batch_size, num_heads, 128, dtype=torch.bfloat16, device=device)
norm_weight = torch.randn(num_heads, 128, dtype=torch.bfloat16, device=device)
norm_eps = 1e-5

op.fused_kda_decode(
    x, weight, bias, conv_state, raw_g, raw_beta, A_log, dt_bias,
    state_indices, state, out, lower_bound, output_gate, norm_weight, norm_eps
)

print("fused_kda_decode computation completed")
print(f"x shape: {x.shape}, dtype: {x.dtype}")
print(f"conv_state shape: {conv_state.shape}, dtype: {conv_state.dtype}")
print(f"state shape: {state.shape}, dtype: {state.dtype}")
print(f"out shape: {out.shape}, dtype: {out.dtype}")
```
## 85. top_k_per_row_decode

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```python
def top_k_per_row_decode(
    logits: torch.Tensor,
    next_n: int,
    seq_lens: torch.Tensor,
    indices: torch.Tensor,
    numRows: int,
    stride0: int,
    stride1: int
) -> None
```

### 功能描述

top_k_per_row_decode 是面向大语言模型解码阶段的算子，用于对 logits 张量按行提取 top k 对应的索引：结合解码相关的 next_n 参数与序列长度张量 seq_lens，针对 logits 的每一行（对应解码过程中各位置的概率输出）计算 top k 结果，将索引写入 indices 张量，支撑解码阶段的候选 token 选择流程。

- 计算公式：
	当前版本中，top_k_per_row_decode 算子用于解码阶段，对每个序列对应的 logits 子区间，筛选出 top-k 的元素并记录其对应的索引。
	对于第 $r$ 个序列（行索引， $0 \leq r < \text{numRows}$ ），设其在 $\text{logits}$ 中的目标区间为 $[\text{start}_r, \text{start}_r + \text{next\\_n}]$ （其中 $\text{start}_r = \text{seq\\_lens}[r]$ ），则：

$$
\text{indices}[r, i] = \arg\max_{\substack{x \in [\text{start}_r, \text{start}_r + \text{next\\_n}) \\ x \notin \{ \text{indices}[r, 0], ..., \text{indices}[r, i-1] \}}} \text{logits}[x]
$$

其中 $i$ 为 top-k 的位次索引，满足 $0 \leq i < k$ （ $k$ 为预设的 top-k 筛选数量）。

- $\text{logits}$ ：输入张量，存储待筛选的 logits 数值，其元素实际位置由 $\text{stride0}$ 、 $\text{stride1}$ 适配
- $\text{next\\_n}$ ：标量，每个序列对应的 logits 子区间的长度
- $\text{seq\\_lens}$ ：输入张量，形状为 $(\text{numRows})$ ， $\text{seq\\_lens}[r]$ 表示第 $r$ 个序列在 $\text{logits}$ 中的起始位置
- $\text{indices}$ ：输出张量，形状为 $(\text{numRows}, k)$ ， $\text{indices}[r, i]$ 存储第 $r$ 个序列第 $i$ 大 logits 对应的索引
- $\text{numRows}$ ：标量，代表待处理的序列（行）总数
- $\text{stride0}$ 、 $\text{stride1}$ ：标量， $\text{logits}$ 张量的存储步幅，用于定位元素的实际存储位置
- $r$ ：序列（行）索引，满足 $0 \leq r < \text{numRows}$
- $i$ ：top-k 的位次索引，满足 $0 \leq i < k$
- $\arg\max$ ：取最大值对应的索引，且需排除已选入 top-k 的索引

### 参数说明

- **logits** (torch.Tensor, 入参): 待计算的 logits 张量，存储各位置的概率输出数据，需与 numRows、stride0/stride1 匹配内存布局
- **next_n** (int, 入参): 解码阶段的步长控制参数，用于限定解码相关的计算范围
- **seq_lens** (torch.Tensor, 入参): 序列长度张量，标识每个样本的有效序列长度，支撑解码过程的长度边界判断
- **indices** (torch.Tensor, 出参): 输出张量，用于存储每行 top k 对应的索引结果，形状需匹配 numRows 与 top k 的数量要求
- **numRows** (int, 入参): logits 张量的行数，即待计算 top k 的行数量
- **stride0** (int, 入参): logits 张量的第一维度步幅，用于匹配其内存布局
- **stride1** (int, 入参): logits 张量的第二维度步幅，用于匹配其内存布局

### 返回值

算子无返回值，top k 对应的索引结果直接写入`indices`张量中

### 约束与调用

- 所有张量必须部署在 Metax 系列对应的加速计算设备上
- `logits`的行数必须与`numRows`的取值一致，且其内存布局需与`stride0`、`stride1`匹配
- `seq_lens`的元素数量需与解码阶段的样本数量（batch size）对应
- `indices`的形状需满足：行数等于`numRows`、列数等于 top k 的数量（需与算子内部 top k 配置匹配）
- 支持的数据类型：logits 需为浮点类类型（如 float16（at::ScalarType::Half）、bfloat16（at::ScalarType::BFloat16））
- `next_n`的取值需为正整数，且不超过解码阶段的有效计算范围

### 调用示例

```python
import torch
import mcoplib._C
# --- 配置参数 ---
DEVICE = "cuda"
NUM_ROWS = 4        # 批次大小 (Batch Size)
VOCAB_SIZE = 32000  # 词表大小
NEXT_N = 50         # 对应 C++ 签名的 next_n，即解码时每行取前多少个结果
torch.set_default_device(DEVICE)
# 1. 准备输入数据
logits = torch.randn(NUM_ROWS, VOCAB_SIZE, dtype=torch.float32)
seq_lens = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
# 2. 准备输出数据
indices = torch.empty((NUM_ROWS, NEXT_N), dtype=torch.int32)
# 3. 提取步长 (Strides)
stride0 = logits.stride(0)
stride1 = logits.stride(1)
# 4. 算子执行
print(f"Running top_k_per_row_decode with NUM_ROWS={NUM_ROWS}, NEXT_N={NEXT_N}...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 调用算子
torch.ops._C.top_k_per_row_decode(
    logits,      # const torch::Tensor& logits
    NEXT_N,      # int64_t next_n
    seq_lens,    # const torch::Tensor& seq_lens
    indices,     # torch::Tensor& indices
    NUM_ROWS,    # int64_t numRows
    stride0,     # int64_t stride0
    stride1      # int64_t stride1
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 5. 打印输出结果
print("执行成功。")
print("-" * 30)
print(f"Input Logits Shape:   {logits.shape}")
print(f"Input Seq Lens:       {seq_lens.tolist()}")
print(f"Output Indices Shape: {indices.shape} (Expect: [{NUM_ROWS}, {NEXT_N}])")
# 简单验证一下输出是否由 tensor 填充
print(f"Sample Output (Row 0, first 10 indices): {indices[0, :10].tolist()}")
```
## 86. cp_gather_indexer_k_cache

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```python
def cp_gather_indexer_k_cache(
    kv_cache: torch.Tensor,
    dst_k: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor
) -> None
```

### 功能描述

cp_gather_indexer_k_cache 算子是用于收集量化 K 缓存的提取函数，主要服务于大语言模型的推理流程：从 KV 缓存中针对性地读取量化后的 K 部分数据，实现缓存数据的高效提取，支撑模型推理过程中的 K 缓存调用。

- 计算公式：
	当前版本中，cp_gather_indexer_k_cache 算子用于从 K 缓存中，结合块表与序列长度信息，收集对应位置的 K 数据，生成目标 K 张量。

$$
\text{dst\\_k}[t, :] = \text{kv\\_cache}[\text{block\\_idx}, \text{block\\_inner\\_pos}, :\text{head\\_dim}]
$$

其中，对于任意 token 全局索引 $t$ （ $0 \leq t < \text{num\\_tokens}$ ），需通过以下步骤确定索引：

1. 确定 token 所属 batch 索引： $\text{batch\\_idx}$ 满足 $\text{seq\\_lens}[\text{batch\\_idx}] \leq t < \text{seq\\_lens}[\text{batch\\_idx} + 1]$
2. 计算 batch 内局部偏移： $\text{batch\\_token\\_offset} = t - \text{seq\\_lens}[\text{batch\\_idx}]$
3. 定位缓存块索引： $\text{block\\_idx} = \text{block\\_table}[\text{batch\\_idx}, \text{batch\\_token\\_offset} // \text{block\\_size}]$
4. 定位块内 token 位置： $\text{block\\_inner\\_pos} = \text{batch\\_token\\_offset} \% \text{block\\_size}$
	参数说明：

- $\text{kv\\_cache}$ ：输入张量，形状记为 $(\text{num\\_blocks}, \text{block\\_size}, \text{cache\\_stride})$ ，存储 K 缓存数据
- $\text{dst\\_k}$ ：输出张量，形状为 $(\text{num\\_tokens}, \text{head\\_dim})$ ，存储收集到的 K 数据
- $\text{block\\_table}$ ：输入张量，形状为 $(\text{batch\\_size}, \text{num\\_blocks})$ ，记录每个 batch 对应的缓存块索引映射
- $\text{seq\\_lens}$ ：输入张量，形状为 $(\text{batch\\_size} + 1)$ ，标记各 batch 的 token 起始/结束位置（ $\text{seq\\_lens}[0] = 0$ ， $\text{seq\\_lens}[\text{batch\\_size}] = \text{num\\_tokens}$ ）
- $t$ ：token 全局索引，满足 $0 \leq t < \text{num\\_tokens}$
- $\text{block\\_size}$ ：缓存块的 token 容量，为标量正整数
- $\text{head\\_dim}$ ：注意力头的维度，为标量正整数，用于截取 $\text{kv\\_cache}$ 的对应维度区间

### 参数说明

- **kv_cache** (torch.Tensor, 入参): 量化的 KV 缓存张量，存储待提取的 K 缓存数据，形状为 `[num_blocks, block_size, cache_stride]`
- **dst_k** (torch.Tensor, 出参): 输出张量，用于存储收集后的 K 缓存数据，形状为 `[num_tokens, head_dim]`
- **block_table** (torch.Tensor, 入参): 块索引表张量，用于定位 KV 缓存中的目标块，形状为 `[batch_size, num_blocks]`
- **cu_seq_lens** (torch.Tensor, 入参): 序列长度累积张量，标识每个 batch 的序列长度边界，形状为 `[batch_size + 1]`

### 返回值

算子无返回值，收集后的 K 缓存数据直接写入`dst_k`张量中

### 约束与调用

- 所有张量必须部署在 Metax 系列对应的加速计算设备上
- `kv_cache`的`num_blocks`维度大小需与`block_table`的`num_blocks`维度大小一致
- `cu_seq_lens`的长度必须等于`block_table`的`batch_size` + 1
- 支持的数据类型：需匹配量化 K 缓存对应的类型（如量化整数类型、压缩浮点类型等）
- `dst_k`的形状需与实际待收集的 token 数量、头维度要求一致（即`[num_tokens, head_dim]`需满足推理流程的数据维度约束）

### 调用示例

```python
import torch
import mcoplib._C 
# --- 配置参数 ---
DEVICE = "cuda"
BATCH_SIZE = 2        
HEAD_DIM = 64        
BLOCK_SIZE = 16        
NUM_PHYSICAL_BLOCKS = 100 
CACHE_STRIDE = HEAD_DIM 
torch.set_default_device(DEVICE)
torch.manual_seed(0) 
# 1. 准备输入数据
# 1.1 构造序列长度信息
seq_lens_list = [10, 20]
total_tokens = sum(seq_lens_list)
# cu_seq_lens: [0, 10, 30] -> Shape: [batch_size + 1]
cu_seq_lens = torch.tensor([0, 10, 30], dtype=torch.int32)
# 1.2 构造 Block Table (逻辑块 -> 物理块 ID 的映射)
max_blocks = 2
block_table = torch.full((BATCH_SIZE, max_blocks), -1, dtype=torch.int32)
block_table[0, 0] = 7
block_table[1, 0] = 3
block_table[1, 1] = 5
# 1.3 构造物理 KV Cache (Source)
# Shape: [num_blocks, block_size, cache_stride]
# 这里用 float16 模拟半精度缓存，如果是量化缓存(int8/fp8)请修改 dtype
kv_cache = torch.randn(NUM_PHYSICAL_BLOCKS, BLOCK_SIZE, CACHE_STRIDE, dtype=torch.float16)
# 2. 准备输出数据 (Destination)
dst_k = torch.empty((total_tokens, HEAD_DIM), dtype=torch.float16)
# 3. 算子执行
print(f"Running cp_gather_indexer_k_cache...")
print(f"  Batch Size: {BATCH_SIZE}, Total Tokens: {total_tokens}")
print(f"  KV Cache Shape: {kv_cache.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 调用算子
torch.ops._C_cache_ops.cp_gather_indexer_k_cache(
    kv_cache,      # const torch::Tensor& kv_cache
    dst_k,         # torch::Tensor& dst_k (输出)
    block_table,   # const torch::Tensor& block_table
    cu_seq_lens    # const torch::Tensor& cu_seq_lens
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 4. 打印输出结果与验证
print("执行成功。")
print("-" * 30)
print(f"Dst K Shape: {dst_k.shape} (Expect: [{total_tokens}, {HEAD_DIM}])")
```
## 87. cp_gather_indexer_k_quant_cache

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```python
def cp_gather_indexer_k_quant_cache(
    kv_cache: torch.Tensor,
    dst_k: torch.Tensor,
    dst_scale: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor
) -> void
```

### 功能描述

cp_gather_indexer_k_quant_cache 是面向 GPU 优化的量化 K 缓存提取算子，用于从分块存储的量化 KV 缓存中，收集对应 token 的 K 数据及配套缩放因子，减少显存冗余读写开销，常用于大语言模型的推理流程（需配合量化 KV 缓存的存储格式使用）。

- 计算公式：
	当前版本中，cp_gather_indexer_k_quant_cache 算子用于从量化的 K 缓存中，结合块表与序列长度信息，收集对应位置的量化数据，生成目标 K 张量及配套缩放因子张量。
	对于任意 token 全局索引 $t$ （ $0 \leq t < \text{num\\_tokens}$ ）：

1. 确定 token 所属 batch 索引 $\text{batch\\_idx}$ ，满足 $\text{seq\\_lens}[\text{batch\\_idx}] \leq t < \text{seq\\_lens}[\text{batch\\_idx} + 1]$
2. 计算 token 在所属 batch 内的局部偏移： $\text{batch\\_token\\_offset} = t - \text{seq\\_lens}[\text{batch\\_idx}]$
3. 定位缓存块索引： $\text{block\\_idx} = \text{block\\_table}[\text{batch\\_idx}, \text{batch\\_token\\_offset} // \text{block\\_size}]$
4. 定位块内 token 位置： $\text{block\\_inner\\_pos} = \text{batch\\_token\\_offset} \% \text{block\\_size}$
5. 收集量化数据与缩放因子：

$$
\text{dst\\_k}[t, :] = \text{kv\\_cache}[\text{block\\_idx}, \text{block\\_inner\\_pos}, :\text{head\\_dim / quant\\_block\\_size * 4}]
$$



$$
\text{dst\\_scale}[t, :, :] = \text{kv\\_cache}[\text{block\\_idx}, \text{block\\_inner\\_pos}, \text{head\\_dim / quant\\_block\\_size * 4}:]
$$

其中：

- $\text{kv\\_cache}$ ：输入张量，形状为 $(\text{num\\_blocks}, \text{block\\_size}, \text{cache\\_stride})$ ，存储量化后的 K 缓存（包含量化值与对应缩放因子）
- $\text{dst\\_k}$ ：输出张量，形状为 $(\text{num\\_tokens}, \text{head\\_dim / quant\\_block\\_size * 4})$ ，存储收集到的量化 K 数据
- $\text{dst\\_scale}$ ：输出张量，形状为 $(\text{num\\_tokens}, \text{heads}, \text{dim / quant\\_block\\_size})$ ，存储与量化 K 数据匹配的缩放因子
- $\text{block\\_table}$ ：输入张量，形状为 $(\text{batch\\_size}, \text{num\\_blocks})$ ，记录每个 batch 对应的缓存块索引映射
- $\text{seq\\_lens}$ ：输入张量，形状为 $(\text{batch\\_size} + 1)$ ，标记各 batch 的 token 起始/结束位置（ $\text{seq\\_lens}[0]=0$ ， $\text{seq\\_lens}[\text{batch\\_size}]=\text{num\\_tokens}$ ）
- $t$ ：token 全局索引，满足 $0 \leq t < \text{num\\_tokens}$
- $\text{batch\\_idx}$ ：token 所属 batch 的索引，满足 $0 \leq \text{batch\\_idx} < \text{batch\\_size}$
- $\text{block\\_size}$ ：缓存块的 token 容量，为标量正整数
- $\text{head\\_dim}$ ：注意力头的维度， $\text{quant\\_block\\_size}$ 为量化块尺寸，二者共同划分 $\text{kv\\_cache}$ 的维度区间

### 参数说明

- **kv_cache** (torch.Tensor, 入参): 量化后的 KV 缓存张量，形状为 `[num_blocks, block_size, cache_stride]`，存储分块形式的量化 K 缓存数据
- **dst_k** (torch.Tensor, 出参): 输出的 K 数据张量，形状为 `[num_tokens, head_dim]`，用于存储收集后的 K 数据
- **dst_scale** (torch.Tensor, 出参): 输出的量化缩放因子张量，形状为 `[num_tokens, head_dim / quant_block_size * 4]`，用于存储量化 K 对应的缩放信息
- **block_table** (torch.Tensor, 入参): 分块索引表张量，形状为 `[batch_size, num_blocks]`，记录各批次对应的缓存分块索引
- **cu_seq_lens** (torch.Tensor, 入参): 序列长度累积张量，形状为 `[batch_size + 1]`，记录各批次序列长度的累积信息

### 返回值

无返回值，收集后的 K 数据与缩放因子直接存储在 `dst_k`、`dst_scale` 出参张量中

### 约束与调用

- 所有张量必须位于 CUDA 设备上
- 各张量的维度需严格匹配（如 `num_tokens` 需与序列长度、分块信息保持一致）
- 需配合预设量化规则使用：`quant_block_size` 需为 `head_dim` 的约数
- 数据类型约束：`kv_cache`/`dst_k` 为低精度量化类型（如 int4/int8），`dst_scale` 为浮点类型（如 float32），`block_table`/`cu_seq_lens` 为 int64（torch.int64）

### 调用示例

```python
import torch
import mcoplib._C 
# --- 配置参数 ---
DEVICE = "cuda"
BATCH_SIZE = 2          # 批次大小
HEAD_DIM = 64           # 注意力头维度
BLOCK_SIZE = 16         # 每个 Block 包含的 Token 数
NUM_PHYSICAL_BLOCKS = 100 
CACHE_STRIDE = HEAD_DIM # Cache Stride
QUANT_BLOCK_SIZE = 32   
torch.set_default_device(DEVICE)
torch.manual_seed(0) 
# 1. 准备输入数据
seq_lens_list = [10, 20]
total_tokens = sum(seq_lens_list)
cu_seq_lens = torch.tensor([0, 10, 30], dtype=torch.int32)
# 1.2 构造 Block Table
max_blocks = 2
block_table = torch.full((BATCH_SIZE, max_blocks), -1, dtype=torch.int32)
block_table[0, 0] = 7
block_table[1, 0] = 3
block_table[1, 1] = 5
# 1.3 构造物理 KV Cache (Source) - 量化版
kv_cache = torch.randint(-127, 127, (NUM_PHYSICAL_BLOCKS, BLOCK_SIZE, CACHE_STRIDE), dtype=torch.int8)
# 2. 准备输出数据 (Destination)
dst_k = torch.empty((total_tokens, HEAD_DIM), dtype=torch.int8)
# 2.2 dst_scale (量化缩放因子)
scale_dim_bytes = (HEAD_DIM // QUANT_BLOCK_SIZE) * 4
dst_scale = torch.empty((total_tokens, scale_dim_bytes), dtype=torch.uint8)
# 3. 算子执行
print(f"Running cp_gather_indexer_k_quant_cache...")
print(f"  Shape Info:")
print(f"- KV Cache: {kv_cache.shape} (int8)")
print(f"- Dst K:    {dst_k.shape} (int8)")
print(f"- Dst Scale:{dst_scale.shape} (uint8 view of float32 scales)")
print(f"    (Calculated from HEAD_DIM={HEAD_DIM}, QUANT_BLOCK_SIZE={QUANT_BLOCK_SIZE})")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.cp_gather_indexer_k_quant_cache(
    kv_cache,      # const torch::Tensor& kv_cache
    dst_k,         # torch::Tensor& dst_k
    dst_scale,     # torch::Tensor& dst_scale
    block_table,   # const torch::Tensor& block_table
    cu_seq_lens    # const torch::Tensor& cu_seq_lens
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 4. 打印输出结果与验证
print("执行成功。")
print("-" * 30)
print(f"Output Dst K Sample (Row 0, first 10): {dst_k[0, :10].tolist()}")
print(f"Output Dst Scale Shape: {dst_scale.shape}")
```
## 88. topk_softmax

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def topk_softmax(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor
) -> None:
    pass
```

### 功能描述

topk_softmax 算子用于 Mixture of Experts (MoE) 模型中的门控网络（Gating Network）计算。该算子接收门控网络的原始输出 logits，高效地筛选出得分最高的 Top-K 个专家，并计算这 K 个专家的归一化概率权重，同时生成用于辅助 Token 路由（Routing）的专家索引。

- 操作逻辑：
	1. Top-K 筛选：对于输入 `gating_output` 中的每个 Token 对应的 Logits 向量 $G_i$ ，选出数值最大的 $K$ 个值及其对应的专家索引。
	2. Softmax 归一化：对选出的 $K$ 个 Logits 进行 Softmax 变换，得到最终的专家权重。

$$
       w_{i, j} = \text{softmax}(\text{topk\\_logits}_i)_j = \frac{e^{G_{i, \text{idx}_{i, j}}}}{\sum_{m=1}^{K} e^{G_{i, \text{idx}_{i, m}}}}
$$

       其中 $\text{idx}_{i, j}$ 表示第 $i$ 个 Token 选择的第 $j$ 个专家的索引。
    3. 索引生成：

 - `topk_indices`：记录每个 Token 选中的 $K$ 个专家的原始 ID。
 - `token_expert_indices`：生成用于后续 MoE 路由操作（如 Permutation/Unpermutation）的辅助索引。
	**主要功能包括：**
- 融合了 Top-K 排序与 Softmax 计算，提升 Kernel 执行效率。
- 针对专家数量为 2 的幂次或较小规模（<= 256）的场景进行了特定的显存与计算优化。
- 支持多种索引数据类型（Int32, Int64）的输出。

### 参数说明

- **topk_weights** (torch.Tensor, 出参): 存储计算后的 Top-K 专家权重，形状为 `[num_tokens, topk]`，数据类型通常为 float32。
- **topk_indices** (torch.Tensor, 出参): 存储选中的 Top-K 专家索引，形状为 `[num_tokens, topk]`，数据类型支持 int32 或 int64。
- **token_expert_indices** (torch.Tensor, 出参): 存储用于路由的 Token-Expert 映射索引，形状为 `[num_tokens, topk]`，数据类型通常为 int32。
- **gating_output** (torch.Tensor, 入参): 门控网络的输出 Logits，形状为 `[num_tokens, num_experts]`，数据类型通常为 float16, bfloat16 或 float32。

### 返回值

无返回值，计算结果直接写入 `topk_weights`、`topk_indices` 和 `token_expert_indices` 张量中。

### 约束与调用

- `gating_output` 必须为 2D 张量。
- 输出张量 (`topk_weights`, `topk_indices`, `token_expert_indices`) 的形状必须匹配 `[num_tokens, topk]`。
- `topk` 值由输出张量的最后一维大小决定，且必须小于等于 `num_experts`。
- `topk_indices` 的数据类型支持 `torch.int32` 或 `torch.int64`。
- 所有输入输出张量必须位于同一 CUDA 设备上。

### 调用示例

```Python
import torch
import mcoplib._moe_C
# 配置参数
SEED = 0
DEVICE = "cuda"
NUM_TOKENS = 16
NUM_EXPERTS = 8
TOP_K = 2
DTYPE = torch.float32
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入 Tensor (模拟门控网络输出)
gating_output = torch.randn(NUM_TOKENS, NUM_EXPERTS, dtype=DTYPE)
# 2. 创建输出 Tensor
topk_weights = torch.empty(NUM_TOKENS, TOP_K, dtype=torch.float32)
topk_indices = torch.empty(NUM_TOKENS, TOP_K, dtype=torch.int32)
token_expert_indices = torch.empty(NUM_TOKENS, TOP_K, dtype=torch.int32)
# 算子执行
print(f"Running topk_softmax...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._moe_C.topk_softmax(
    topk_weights,
    topk_indices,
    token_expert_indices,
    gating_output
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"TopK Weights Shape: {topk_weights.shape}")
print(f"First Token Indices: {topk_indices[0].tolist()}")
print(f"First Token Weights: {topk_weights[0].tolist()}")
```
## 89. moe_sum

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```python
def moe_sum(
    input: torch.Tensor,
    output: torch.Tensor
) -> None:
    pass
```

### 功能描述

`moe_sum` 算子用于混合专家模型（Mixture of Experts, MoE）的推理阶段，执行专家计算结果的最终聚合。该算子将所有被选中专家（Selected Experts）对同一 Token 产生的偏置或加权结果进行求和，生成最终的隐藏层状态。
此实现旨在通过 CUDA 内核高效地处理 MoE 架构中的归约操作，避免了显式的 Python 循环或低效的张量操作。

- 计算公式：
	MoE 聚合求和公式：

$$
    \text{Output}_{i, d} = \sum_{k=0}^{K-1} \text{Input}_{i, k, d}
$$

    其中：

- $\text{Input} \in \mathbb{R}^{N \times K \times D}$ 是输入张量，包含每个 Token 对应的 $K$ 个选中专家的部分计算结果。
- $\text{Output} \in \mathbb{R}^{N \times D}$ 是输出张量，存储聚合后的结果。
- $N$ 是批次中的 Token 总数 (`num_tokens`)。
- $K$ 是每个 Token 选中的专家数量 (`top_k`)。
- $D$ 是隐藏层维度 (`hidden_size`)。
	**主要功能包括：**
- 对输入张量的特定维度（通常是 `top_k` 维度）进行降维求和。
- 支持原位（In-place）或非原位写入输出张量（取决于调用方式，但在 C++ 层面通过 output 引用传递结果）。
- 针对 GPU 架构优化了内存访问模式，以处理大规模 MoE 模型的中间结果聚合。

### 参数说明

- **input** (torch.Tensor, 入参): 输入张量，通常包含来自各个专家的计算结果。形状通常为 `[num_tokens, top_k, hidden_size]`。
- **output** (torch.Tensor, 出参): 输出张量，用于存储求和后的结果。形状通常为 `[num_tokens, hidden_size]`。

### 返回值

无返回值，计算结果直接写入输出张量 output 中。

### 约束与调用

- 所有输入张量必须位于 CUDA 设备上。
- `input` 和 `output` 的数据类型必须一致（如 float16, bfloat16, float32）。
- `input` 的总元素数量必须是 `output` 总元素数量的整数倍（倍数为 `top_k`）。
- `input` 的最后一维（`hidden_size`）必须与 `output` 的最后一维大小一致。
- 内存布局要求：输入输出张量建议是连续存储的。

### 调用示例

```python
import torch
import mcoplib._moe_C
# 配置参数
DEVICE = "cuda"
DTYPE = torch.float16
NUM_TOKENS = 16
HIDDEN_SIZE = 1024
TOP_K = 2
# 初始化环境
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 模拟来自 TOP_K 个专家的部分结果
# Shape: [NUM_TOKENS, TOP_K, HIDDEN_SIZE]
input_tensor = torch.randn(NUM_TOKENS, TOP_K, HIDDEN_SIZE, dtype=DTYPE)
# 准备输出张量
# Shape: [NUM_TOKENS, HIDDEN_SIZE]
output_tensor = torch.empty(NUM_TOKENS, HIDDEN_SIZE, dtype=DTYPE)
# ================= 算子执行 =================
print(f"Running moe_sum...")
print(f"Input shape: {input_tensor.shape}")
print(f"Output shape: {output_tensor.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 调用算子
torch.ops._moe_C.moe_sum(input_tensor, output_tensor)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
# 验证结果 (使用 PyTorch 原生操作进行对比)
expected = input_tensor.sum(dim=1)
diff = (output_tensor - expected).abs().max()
print(f"Max difference: {diff.item():.6f}")
```
## 90. moe_align_block_size

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```python
def moe_align_block_size(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    experts_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor
) -> None:
    pass
```

### 功能描述

`moe_align_block_size` 算子用于混合专家模型（MoE）推理预处理阶段。该算子主要负责对 Token 进行重排（Reordering）和对齐（Alignment），以便后续的计算核能够以块（Block）为单位高效处理每个专家的负载。
该算子根据输入的 `topk_ids`（每个 Token 选中的专家索引），统计每个专家的负载，计算并填充 `sorted_token_ids` 和 `experts_ids`，同时计算每个专家在经过块大小对齐后的 Token 数量信息。

- 核心逻辑：
	算子执行类似计数排序（Counting Sort）的操作：
	1. 统计（Count）：计算分配给每个专家 $e$ 的 Token 总数。
	2. 排序（Sort）：生成 `sorted_token_ids`，将分配给同一专家的 Token 索引在内存中连续存放。
	3. 对齐（Align）：根据输入的 `block_size`，计算每个专家所需的计算块数量及填充后的总 Token 数，结果存入 `num_tokens_post_pad`。
- 优化策略：
	算子内部根据 `num_experts` 和输入规模采用了不同的 CUDA 内核策略：
- 小批次/少专家模式：当 `topk_ids` 元素少于 1024 且专家数少于 64 时，使用 `moe_align_block_size_small_batch_expert_kernel` 进行快速处理。
- 特定专家数优化：针对 128 和 512 个专家的情况，分别使用了优化的内核路径（如 `opt_128_expert_kernel` 和两阶段的 `opt_sql_moe_align_block_size_kernel`）。
- 通用模式：使用 `moe_align_block_size_kernel` 配合 `count_and_sort_expert_tokens_kernel` 进行通用的直方图统计和排序。
	**主要功能包括：**
- 生成按专家分组的 Token 索引列表 (`sorted_token_ids`)。
- 生成对应的专家索引列表 (`experts_ids`)。
- 计算块对齐后的专家负载信息 (`num_tokens_post_pad`)，用于指导后续 MoE 计算算子（如 `moe_sum` 或 MLP 计算）的并行调度。

### 参数说明

- **topk_ids** (torch.Tensor, 入参): 形状为 `[num_tokens, top_k]` 或展平后的 `[total_ids]`，包含每个 Token 选中的专家 ID。数据类型通常为 `int32` 或 `int64`。
- **num_experts** (int, 入参): 模型的专家总数。
- **block_size** (int, 入参): 对齐的块大小，后续计算核通常以此大小为单位进行并行处理。
- **sorted_token_ids** (torch.Tensor, 出参): 排序后的 Token 索引张量，形状与 `topk_ids` 相同。存储了重排后的 Token ID，使得属于同一专家的 Token 连续。
- **experts_ids** (torch.Tensor, 出参): 排序后的专家索引张量，形状与 `topk_ids` 相同。存储了与 `sorted_token_ids` 对应的专家 ID。
- **num_tokens_post_pad** (torch.Tensor, 出参): 存储每个专家对齐后的 Token 计数或累积计数信息。形状通常为 `[num_experts + 1]` 或相关大小，取决于具体实现需求。

### 返回值

无返回值，计算结果直接写入 `sorted_token_ids`, `experts_ids`, `num_tokens_post_pad` 等输出张量中。

### 约束与调用

- 所有输入张量必须位于 CUDA 设备上。
- `topk_ids`, `sorted_token_ids`, `experts_ids` 的元素总数必须一致。
- `num_experts` 必须与模型配置一致，且内部实现对专家数量有一定限制（如代码中 `padded_num_experts < 1024` 的检查）。
- `block_size` 应设置为正整数，通常为 CUDA 线程块大小或其倍数。

### 调用示例

```python
import torch
import mcoplib._moe_C
# 配置参数
DEVICE = "cuda"
NUM_TOKENS = 16
TOP_K = 2
NUM_EXPERTS = 8
BLOCK_SIZE = 32
# 初始化环境
torch.set_default_device(DEVICE)
torch.manual_seed(42) 
# 数据准备
topk_ids = torch.randint(0, NUM_EXPERTS, (NUM_TOKENS, TOP_K), dtype=torch.int32).flatten()
# 准备输出张量 (预留足够空间以防止 Padding 导致越界)
max_possible_size = NUM_TOKENS * TOP_K + (NUM_EXPERTS * BLOCK_SIZE)
sorted_token_ids = torch.empty((max_possible_size,), dtype=torch.int32)
experts_ids = torch.empty((max_possible_size,), dtype=torch.int32)
num_tokens_post_pad = torch.zeros(NUM_EXPERTS + 1, dtype=torch.int32)
# 算子执行
print(f"Running moe_align_block_size...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._moe_C.moe_align_block_size(
    topk_ids,
    NUM_EXPERTS,
    BLOCK_SIZE,
    sorted_token_ids,
    experts_ids,
    num_tokens_post_pad
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
# 结果展示
total_valid_tokens = torch.sum(num_tokens_post_pad[:NUM_EXPERTS]).item()
print(f"Total Padded Tokens Count: {total_valid_tokens}")
print(f"Sorted Token IDs (First 64): {sorted_token_ids[:64]}")
print(f"Num tokens post pad: {num_tokens_post_pad[:NUM_EXPERTS]}")
```
## 91. fused_kimi_k3_mla_decode_q_concat_ds_mla_insert

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```python
def fused_kimi_k3_mla_decode_q_concat_ds_mla_insert(
    ql_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    mqa_q: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    cache_block_size: int,
    position_ids: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None
) -> None
```

### 功能描述

fused_kimi_k3_mla_decode_q_concat_ds_mla_insert 算子是面向 Kimi K3 MLA（Multi-head Latent Attention）解码阶段的 DS-MLA（DeepSeek-MLA 风格）融合算子，将查询（Query）张量的拼接重组与键值（KV）缓存插入操作合并执行。该算子接收拆分后的 Q 分量（ql_nope 与 q_pe）以及 KV 分量（kv_c_normed 与 k_pe），通过单步 CUDA 核函数完成多头查询张量的拼接写入与分页字节型 KV 缓存的定向插入，减少解码阶段的内存读写开销与 kernel 启动次数，提升大模型推理效率。

- 计算公式：

查询张量拼接重组，将 ql_nope 与 q_pe 沿特征维度拼接，生成完整的 MQA 查询张量：

$$ \text{mqaq}[b, h, :] = \text{concat}\left(\text{qlnope}[b, h, :], \text{qpe}[b, h, :]\right) $$

其中拼接后特征维度满足：

$$ d_{\text{mqaq}} = d_{\text{nope}} + d_{\text{pe}} = 512 + 64 = 576 $$

KV 缓存插入，根据 slot_mapping 提供的缓存槽位索引，将 kv_c_normed 与 k_pe 拼接后写入分页字节型 KV 缓存：

$$ \text{kcache}\left[\left\lfloor \frac{\text{slotmapping}[b]}{\text{cacheblocksize}} \right\rfloor, \text{slotmapping}[b] \bmod \text{cacheblocksize}, :\right] = \text{concat}\left(\text{kvcnormed}[b, :], \text{kpe}[b, :]\right) $$

其中：

- $b \in [0, B)$ ：batch 内 token 索引，$B$ 为 batch size（num_tokens）
- $h \in [0, H)$ ：注意力头索引，$H$ 为查询头数（num_heads）
- `ql_nope` ：查询张量的 nope（非位置编码）分量，形状为 $[B, H, 512]$，bfloat16
- `q_pe` ：查询张量的 pe（位置编码）分量，形状为 $[B, H, 64]$，bfloat16
- `kv_c_normed` ：KV 缓存的压缩表示（已归一化），形状为 $[B, 512]$，bfloat16
- `k_pe` ：键张量的 pe 分量，形状为 $[B, 64]$，bfloat16
- `mqa_q` ：拼接重组后的 MQA 查询张量（出参），形状为 $[B, H, 576]$，bfloat16
- `k_cache` ：分页字节型 KV 缓存张量（出参），形状为 $[\text{nblk}, \text{cacheblocksize}, 656]$，uint8
- `slot_mapping` ：缓存槽位映射张量，形状为 $[B]$，int64
- `cache_block_size` ：单个缓存块的槽位数量（分页大小）

注意：DS-MLA 缓存布局中，每行 656 字节包含 512 字节的 kv_c_normed 与 64 字节的 k_pe，以及额外的 80 字节保留/对齐空间（656 = 512 + 64 + 80）。

可选 RoPE 旋转位置编码，若传入 position_ids 与 cos_sin_cache，则对 q_pe 与 k_pe 分量先执行旋转位置编码变换，再执行上述拼接与缓存插入：

$$
\begin{cases}
\text{qpe'}[b, h, 2i] = \text{qpe}[b, h, 2i] \cdot \cos(\theta_i) - \text{qpe}[b, h, 2i+1] \cdot \sin(\theta_i) \\
\text{qpe'}[b, h, 2i+1] = \text{qpe}[b, h, 2i] \cdot \sin(\theta_i) + \text{qpe}[b, h, 2i+1] \cdot \cos(\theta_i)
\end{cases}
$$

$$
\begin{cases}
\text{kpe'}[b, 2i] = \text{kpe}[b, 2i] \cdot \cos(\theta_i) - \text{kpe}[b, 2i+1] \cdot \sin(\theta_i) \\
\text{kpe'}[b, 2i+1] = \text{kpe}[b, 2i] \cdot \sin(\theta_i) + \text{kpe}[b, 2i+1] \cdot \cos(\theta_i)
\end{cases}
$$

其中 $\theta_i$ 为旋转角度，由 position_ids 索引 cos_sin_cache 获取。

### 参数说明

- **ql_nope** (torch.Tensor, 入参): 查询张量的 nope 分量，形状为 [B, H, 512]，数据类型为 bfloat16
- **q_pe** (torch.Tensor, 入参): 查询张量的 pe 分量，形状为 [B, H, 64]，数据类型为 bfloat16
- **kv_c_normed** (torch.Tensor, 入参): KV 缓存的压缩表示（已归一化），形状为 [B, 512]，数据类型为 bfloat16
- **k_pe** (torch.Tensor, 入参): 键张量的 pe 分量，形状为 [B, 64]，数据类型为 bfloat16
- **mqa_q** (torch.Tensor, 出参): 拼接重组后的 MQA 查询张量，形状为 [B, H, 576]，数据类型为 bfloat16
- **k_cache** (torch.Tensor, 出参): 分页字节型 KV 缓存张量，形状为 [nblk, cacheblocksize, 656]，数据类型为 uint8
- **slot_mapping** (torch.Tensor, 入参): 缓存槽位映射张量，形状为 [B]，数据类型为 int64
- **cache_block_size** (int, 入参): 单个缓存块的槽位数量（分页大小）
- **position_ids** (Optional[torch.Tensor], 入参): 可选的序列位置索引张量，形状为 [B]，数据类型为 int64
- **cos_sin_cache** (Optional[torch.Tensor], 入参): 可选的旋转位置编码缓存张量，数据类型为 float32

### 返回值

无返回值，计算结果直接写入出参张量 mqa_q 与 k_cache 中。

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 输入张量（ql_nope、q_pe、kv_c_normed、k_pe）支持的数据类型：bfloat16
- 输出张量 mqa_q 的数据类型必须为 bfloat16，与输入张量 ql_nope 完全一致
- 输出张量 k_cache 的数据类型必须为 uint8
- ql_nope 形状必须为 [B, H, 512]，q_pe 形状必须为 [B, H, 64]，kv_c_normed 形状必须为 [B, 512]，k_pe 形状必须为 [B, 64]
- mqa_q 形状必须为 [B, H, 576]，且第一维（B）与第二维（H）需与 ql_nope 完全匹配
- k_cache 必须为 3 维连续张量，形状为 [nblk, cacheblocksize, 656]，且最后一维 stride 必须为 1（内存连续），第二维（cacheblocksize）需与传入参数一致
- slot_mapping 形状必须为 [B]，数据类型必须为 int64，其元素值需满足 $0 \leq \text{slotmapping}[b] < \text{nblk} \times \text{cacheblocksize}$
- 若传入 position_ids，其形状必须为 [B]，数据类型必须为 int64；若传入 cos_sin_cache，其数据类型必须为 float32
- position_ids 与 cos_sin_cache 需同时传入或同时不传，单独传入其中一个将触发检查错误
- 当 num_tokens（B）为 0 时，算子直接返回，不执行任何计算
- 算子内部通过 PDL（Programmatic Dependent Launch）机制优化 kernel 启动延迟

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"

batch_size = 4
num_heads = 64
cache_block_size = 16
num_blocks = 128

ql_nope = torch.randn(batch_size, num_heads, 512, dtype=torch.bfloat16, device=device)
q_pe = torch.randn(batch_size, num_heads, 64, dtype=torch.bfloat16, device=device)

kv_c_normed = torch.randn(batch_size, 512, dtype=torch.bfloat16, device=device)
k_pe = torch.randn(batch_size, 64, dtype=torch.bfloat16, device=device)

mqa_q = torch.empty(batch_size, num_heads, 576, dtype=torch.bfloat16, device=device)
k_cache = torch.empty(num_blocks, cache_block_size, 656, dtype=torch.uint8, device=device)

slot_mapping = torch.randint(0, num_blocks * cache_block_size, (batch_size,), dtype=torch.int64, device=device)

position_ids = torch.arange(batch_size, dtype=torch.int64, device=device)
max_position = 2048
cos_sin_cache = torch.randn(max_position, 64, dtype=torch.float32, device=device)

op.fused_kimi_k3_mla_decode_q_concat_ds_mla_insert(
    ql_nope, q_pe, kv_c_normed, k_pe,
    mqa_q, k_cache, slot_mapping, cache_block_size,
    position_ids, cos_sin_cache
)

print("fused_kimi_k3_mla_decode_q_concat_ds_mla_insert computation completed")
print(f"ql_nope shape: {ql_nope.shape}, dtype: {ql_nope.dtype}")
print(f"q_pe shape: {q_pe.shape}, dtype: {q_pe.dtype}")
print(f"mqa_q shape: {mqa_q.shape}, dtype: {mqa_q.dtype}")
print(f"k_cache shape: {k_cache.shape}, dtype: {k_cache.dtype}")
print(f"slot_mapping shape: {slot_mapping.shape}, dtype: {slot_mapping.dtype}")
```
## 92. batched_moe_align_block_size

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```python
def batched_moe_align_block_size(
    max_tokens_per_batch: int64_t,
    block_size: int64_t,
    num_experts: int64_t,
    sorted_ids: torch::Tensor,
    expert_ids: torch::Tensor,
    num_tokens_post_pad: torch::Tensor
) -> None
```

### 功能描述

batched_moe_align_block_size 是面向 MoE（混合专家模型）场景优化的批处理算子，用于对齐 token 分块大小，同步调整 token 的排序索引、对应专家 ID 及 padding 后的 token 数量，减少 MoE 计算中数据读写与分块匹配的开销，适用于大语言模型 MoE 架构的训练与推理流程。

- 计算公式：
	当前版本中，batched_moe_align_block_size 算子用于混合专家（MoE）场景下，将每个专家的 token 数量对齐到指定 block_size（不足 block_size 整数倍的部分填充），同时调整 token 索引与专家归属的对应关系。

$$
\text{num\\_tokens\\_post\\_pad}[e] = \left\lceil \frac{\text{expert\\_num\\_tokens}[e]}{\text{block\\_size}} \right\rceil \times \text{block\\_size}
$$

对于任意位置索引 $i$ （ $0 \leq i < \text{max\\_tokens\\_per\\_batch}$ ），若 $i$ 属于专家 $e$ 的 token 区域（即 $\sum_{e'=0}^{e-1} \text{num\\_tokens\\_post\\_pad}[e'] \leq i < \sum_{e'=0}^{e} \text{num\\_tokens\\_post\\_pad}[e']$ ）：

$$
\begin{cases}
\text{sorted\\_ids}[i] = \text{原专家}e\text{的token索引}, & i - \sum_{e'=0}^{e-1} \text{num\\_tokens\\_post\\_pad}[e'] < \text{expert\\_num\\_tokens}[e] \\
\text{sorted\\_ids}[i] = \text{填充值}, & \text{否则}
\end{cases}
$$



$$
\text{expert\\_ids}[i] = e
$$

其中：

- $\text{max\\_tokens\\_per\\_batch}$ ：标量，代表单个 batch 允许的最大 token 总数，用于约束张量维度规模
- $\text{block\\_size}$ ：标量，代表分块对齐的目标尺寸，为正整数
- $\text{expert\\_num\\_tokens}$ ：输入张量，形状为 $(E)$ （ $E$ 为专家总数）， $\text{expert\\_num\\_tokens}[e]$ 表示专家 $e$ 初始的 token 数量
- $\text{sorted\\_ids}$ ：输入输出张量，形状为 $(\text{max\\_tokens\\_per\\_batch})$ ，存储按专家分组并对齐 block_size 后的 token 索引，填充区域取值为预设填充值
- $\text{expert\\_ids}$ ：输入输出张量，形状为 $(\text{max\\_tokens\\_per\\_batch})$ ， $\text{expert\\_ids}[i]$ 表示位置 $i$ 的 token 对应的专家 id
- $\text{num\\_tokens\\_post\\_pad}$ ：输出张量，形状为 $(E)$ ， $\text{num\\_tokens\\_post\\_pad}[e]$ 表示专家 $e$ 对齐 block_size 后的 token 数量
- $e$ ：专家索引，满足 $0 \leq e < E$
- $\lceil \cdot \rceil$ ：向上取整运算，用于确保 $\text{num\\_tokens\\_post\\_pad}[e]$ 为 $\text{block\\_size}$ 的整数倍
- $\sum_{e'=0}^{e-1} \text{num\\_tokens\\_post\\_pad}[e']$ ：表示专家 $e$ 对应的 token 区域在全局张量中的起始位置（当 $e=0$ 时，求和结果为 0）

### 参数说明

- **max_tokens_per_batch** (int64_t, 入参): 单个批次支持的最大 token 数量，需为正整数
- **block_size** (int64_t, 入参): MoE 计算中每个分块的 token 数量，需为正整数
- **num_experts** (int64_t, 入参): MoE 架构中专家的总数量，需为正整数
- **sorted_ids** (torch::Tensor, 入参): 存储 token 排序索引的张量，操作会直接修改该张量内容
- **expert_ids** (torch::Tensor, 入参): 存储每个 token 对应专家 ID 的张量，操作会直接修改该张量内容
- **num_tokens_post_pad** (torch::Tensor, 入参): 存储 padding 后各分块 token 数量的张量，操作会直接修改该张量内容

### 返回值

void: 无返回值，所有操作结果直接作用于输入的张量参数

### 约束与调用

- 所有张量必须位于 CUDA 设备上
- sorted_ids、expert_ids、num_tokens_post_pad 的数据类型需为 int64（即 at::ScalarType::Long）
- max_tokens_per_batch、block_size、num_experts 需为大于 0 的整数
- 张量的形状需与批处理规模、token 数量及专家数量匹配

### 调用示例

```python
import torch
import mcoplib._moe_C
# --- 配置参数 ---
DEVICE = "cuda"
BLOCK_SIZE = 8       
NUM_EXPERTS = 4      
NUM_TOKENS = 32        
DTYPE_INT = torch.int32
torch.set_default_device(DEVICE)
# 1. 准备输入数据
expert_num_tokens = torch.tensor([7, 11, 6, 8], dtype=DTYPE_INT)
# 2. 准备输出数据
max_capacity_arg = NUM_TOKENS
aligned_capacity = (max_capacity_arg + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE
rect_sorted_size = NUM_EXPERTS * aligned_capacity
rect_block_size = rect_sorted_size // BLOCK_SIZE
sorted_ids = torch.empty(rect_sorted_size, dtype=DTYPE_INT)
block_ids_out = torch.empty(rect_block_size, dtype=DTYPE_INT)
num_tokens_post_pad = torch.empty(1, dtype=DTYPE_INT) # 必须是大小为 1 的标量 Tensor
# 3. 算子执行
print(f"Running batched_moe_align_block_size with NUM_EXPERTS={NUM_EXPERTS}, BLOCK_SIZE={BLOCK_SIZE}...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 调用算子
torch.ops._moe_C.batched_moe_align_block_size(
    max_capacity_arg,    # int scalar
    BLOCK_SIZE,          # int scalar
    expert_num_tokens,   # const torch::Tensor& (int32)
    sorted_ids,          # torch::Tensor& (int32)
    block_ids_out,       # torch::Tensor& (int32)
    num_tokens_post_pad  # torch::Tensor& (int32, size=[1])
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 4. 打印输出结果
print("执行成功。")
print("-" * 30)
print(f"Input Expert Tokens:      {expert_num_tokens.tolist()}")
print(f"Output Sorted IDs Shape:  {sorted_ids.shape} (Expect: [{rect_sorted_size}])")
print(f"Output Block IDs Shape:   {block_ids_out.shape} (Expect: [{rect_block_size}])")
print(f"Total Post-Pad Tokens:    {num_tokens_post_pad.item()}")
# 简单验证一下输出
print(f"Sample Sorted IDs (First 10): {sorted_ids[:10].tolist()}")
```
## 93. moe_lora_align_block_size

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```python
def moe_lora_align_block_size(
    topk_ids: torch.Tensor,
    token_lora_mapping: torch.Tensor,
    num_experts: int,
    block_size: int,
    max_loras: int,
    max_num_tokens_padded: int,
    max_num_m_blocks: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    adapter_enabled: torch.Tensor,
    lora_ids: torch.Tensor
) -> void
```

### 功能描述

moe_lora_align_block_size 是面向 MoE-LoRA 混合架构优化的批处理算子，用于对齐 token 分块大小，同步处理 token 的 LoRA 映射关系、专家 ID、排序索引及 padding 后 token 数量等信息，减少 MoE-LoRA 场景下数据分块与映射的显存读写开销，适用于大语言模型 MoE-LoRA 架构的训练与推理流程。

- 计算公式：
	当前版本中，moe_lora_align_block_size 算子用于 MoE 结合 LoRA 的场景，实现每个专家与有效 LoRA 组合的 token 数量向 block_size 对齐，并完成 token 索引、专家 ID、LoRA ID 的映射。

$$
\text{num\\_tokens\\_post\\_pad}[e, l] = 
\begin{cases} 
\left\lceil \frac{\text{orig\\_token\\_cnt}[e, l]}{\text{block\\_size}} \right\rceil \times \text{block\\_size}, & \text{当 } \text{adapter\\_enabled}[l] = 1 \\
0, & \text{当 } \text{adapter\\_enabled}[l] = 0
\end{cases}
$$

对于全局 token 位置 $i$ （ $0 \leq i < \text{max\\_num\\_tokens\\_padded}$ ），若 $i$ 处于专家 $e$ 与有效 LoRA $l$ 对应的对齐后区域（ $\text{region\\_start} \leq i < \text{region\\_end}$ ，其中 $\text{region\\_start}$ 为该区域在全局的起始位置， $\text{region\\_end} = \text{region\\_start} + \text{num\\_tokens\\_post\\_pad}[e, l]$ ），则：

$$
\text{sorted\\_token\\_ids}[i] = 
\begin{cases} 
\text{topk\\_ids}[t], & i - \text{region\\_start} < \text{orig\\_token\\_cnt}[e, l] \quad (t为该位置对应的原始token索引) \\
\text{预设填充值}, & \text{否则}
\end{cases}
$$



$$
\text{expert\\_ids}[i] = e
$$



$$
\text{lora\\_ids}[i] = l
$$

其中：

- $\text{topk\\_ids}$ ：输入张量，形状为 $(T)$ （ $T$ 为原始 token 总数），存储原始 token 的 topk 索引。
- $\text{token\\_lora\\_mapping}$ ：输入张量，形状为 $(T)$ ， $\text{token\\_lora\\_mapping}[t]$ 表示原始 token $t$ 对应的 LoRA 标识。
- $\text{num\\_experts}$ ：标量，专家的总数量。
- $\text{block\\_size}$ ：标量，分块对齐的目标尺寸，为正整数。
- $\text{max\\_loras}$ ：标量，支持的最大 LoRA 数量。
- $\text{max\\_num\\_tokens\\_padded}$ ：标量，填充后允许的最大 token 总数，约束输出张量的维度规模。
- $\text{max\\_num\\_m\\_blocks}$ ：标量，专家与 LoRA 组合对应的最大分块数量。
- $\text{adapter\\_enabled}$ ：输入张量，形状为 $(\text{max\\_loras})$ ， $\text{adapter\\_enabled}[l]$ 表示 LoRA 标识 $l$ 是否处于有效状态。
- $\text{sorted\\_token\\_ids}$ ：输出张量，形状为 $(\text{max\\_num\\_tokens\\_padded})$ ，存储按专家-有效 LoRA 组合对齐 block_size 后的 token 索引，填充区域取值为预设填充值。
- $\text{expert\\_ids}$ ：输出张量，形状为 $(\text{max\\_num\\_tokens\\_padded})$ ， $\text{expert\\_ids}[i]$ 表示位置 $i$ 的 token 对应的专家 ID。
- $\text{num\\_tokens\\_post\\_pad}$ ：输出张量，形状为 $(\text{num\\_experts}, \text{max\\_loras})$ ， $\text{num\\_tokens\\_post\\_pad}[e, l]$ 表示专家 $e$ 与 LoRA $l$ 组合对齐 block_size 后的 token 数量。
- $\text{lora\\_ids}$ ：输出张量，形状为 $(\text{max\\_num\\_tokens\\_padded})$ ， $\text{lora\\_ids}[i]$ 表示位置 $i$ 的 token 对应的 LoRA 标识。
- $e$ ：专家索引，满足 $0 \leq e < \text{num\\_experts}$ 。
- $l$ ：LoRA 标识，满足 $0 \leq l < \text{max\\_loras}$ 。
- $\text{orig\\_token\\_cnt}[e, l]$ ：标量，专家 $e$ 与 LoRA $l$ 组合对应的原始 token 数量。
- $\lceil \cdot \rceil$ ：向上取整运算，确保 $\text{num\\_tokens\\_post\\_pad}[e, l]$ 为 $\text{block\\_size}$ 的整数倍。

### 参数说明

- **topk_ids** (torch.Tensor, 入参): 存储 topk 选择对应的 token 索引的张量
- **token_lora_mapping** (torch.Tensor, 入参): 存储每个 token 对应的 LoRA 适配器映射关系的张量
- **num_experts** (int, 入参): MoE 架构中专家的总数量，需为正整数
- **block_size** (int, 入参): MoE-LoRA 计算中每个分块的 token 数量，需为正整数
- **max_loras** (int, 入参): 架构支持的最大 LoRA 适配器数量，需为正整数
- **max_num_tokens_padded** (int, 入参): 单个批次中 padding 后的最大 token 数量，需为正整数
- **max_num_m_blocks** (int, 入参): 计算中支持的最大分块数量，需为正整数
- **sorted_token_ids** (torch.Tensor, 入参): 存储 token 排序后索引的张量，算子会直接修改该张量内容
- **expert_ids** (torch.Tensor, 入参): 存储每个 token 对应专家 ID 的张量，算子会直接修改该张量内容
- **num_tokens_post_pad** (torch.Tensor, 入参): 存储每个分块 padding 后 token 数量的张量，算子会直接修改该张量内容
- **adapter_enabled** (torch.Tensor, 入参): 存储各 LoRA 适配器启用状态的张量
- **lora_ids** (torch.Tensor, 入参): 存储每个 token 对应的 LoRA 适配器 ID 的张量

### 返回值

void: 无返回值，所有操作结果直接作用于输入的张量参数

### 约束与调用

- 所有张量必须位于 CUDA 设备上
- 所有张量的数据类型需为 int64（即 torch.int64）
- num_experts、block_size、max_loras 等整数参数需为大于 0 的正整数
- block_size 需满足大于 0 的约束（算子内部包含该校验逻辑）
- 各张量的形状需与批次规模、token 数量、专家数量及 LoRA 适配器数量匹配

### 调用示例

```python
import torch
import mcoplib._moe_C
# --- 配置参数 ---
DEVICE = "cuda"
BLOCK_SIZE = 8
NUM_EXPERTS = 8        
MAX_LORAS = 4          
NUM_TOKENS = 64        
CAPACITY_PER_LORA = 64 
# 确保 Capacity 是 Block Size 的倍数
MAX_NUM_TOKENS_PADDED = (CAPACITY_PER_LORA + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE
MAX_NUM_M_BLOCKS = MAX_NUM_TOKENS_PADDED // BLOCK_SIZE
DTYPE_INT = torch.int32 
torch.set_default_device(DEVICE)
print(f"Capacity per LoRA: {MAX_NUM_TOKENS_PADDED} (Safe for {NUM_TOKENS} tokens)")
# 1. 准备输入数据
topk_ids = torch.randint(0, NUM_EXPERTS, (NUM_TOKENS, 1), dtype=DTYPE_INT)
token_lora_mapping = torch.randint(0, MAX_LORAS, (NUM_TOKENS,), dtype=DTYPE_INT)
# 2. 准备输出数据 
out_sorted_size = MAX_LORAS * MAX_NUM_TOKENS_PADDED
sorted_token_ids = torch.zeros(out_sorted_size, dtype=DTYPE_INT)
# expert_ids 大小
expert_ids = torch.zeros(MAX_LORAS * MAX_NUM_M_BLOCKS * NUM_EXPERTS, dtype=DTYPE_INT) 
num_tokens_post_pad = torch.zeros(MAX_LORAS, dtype=DTYPE_INT)
adapter_enabled = torch.ones(MAX_LORAS, dtype=DTYPE_INT)
lora_ids = torch.zeros(MAX_LORAS, dtype=DTYPE_INT)
# 3. 算子执行
print(f"Running moe_lora_align_block_size...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._moe_C.moe_lora_align_block_size(
    topk_ids,               
    token_lora_mapping,     
    NUM_EXPERTS,            
    BLOCK_SIZE,             
    MAX_LORAS,              
    MAX_NUM_TOKENS_PADDED,  
    MAX_NUM_M_BLOCKS,       
    sorted_token_ids,       
    expert_ids,             
    num_tokens_post_pad,    
    adapter_enabled,        
    lora_ids                
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print("-" * 30)
print(f"Num Tokens Post Pad (Per LoRA): {num_tokens_post_pad.tolist()}")
# 验证一下总数是否接近 64 (会有 padding)
print(f"Total tokens aligned: {num_tokens_post_pad.sum().item()}")
```
## 94. reshape_and_cache_new

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```cpp
def reshape_and_cache_new(
    torch::Tensor& key,
    torch::Tensor& value,
    torch::Tensor& key_cache,
    torch::Tensor& value_cache,
    torch::Tensor& slot_mapping,
    const std::string& kv_cache_dtype,
    const double kv_scale,
    const double v_scale
) -> None
```

### 功能描述

reshape_and_cache_new 算子用于 Transformer 注意力机制的 KV 缓存管理：对输入的 key、value 张量进行形状重塑，通过 kv_scale、v_scale 完成缩放处理，再借助 slot_mapping 映射到对应缓存位置，最终将处理结果写入 key_cache 和 value_cache。该算子融合了重塑、缩放、缓存映射流程，减少了内存交互开销，提升了 KV 缓存的存储与访问效率。

### 参数说明

- **key** (torch.Tensor, 入参): 注意力机制的 key 输入张量
- **value** (torch.Tensor, 入参): 注意力机制的 value 输入张量
- **key_cache** (torch.Tensor, 入参/出参): 存储处理后 key 的缓存张量，计算结果会写入其中
- **value_cache** (torch.Tensor, 入参/出参): 存储处理后 value 的缓存张量，计算结果会写入其中
- **slot_mapping** (torch.Tensor, 入参): 缓存位置映射张量，用于定位 key/value 在缓存中的存储地址
- **kv_cache_dtype** (std::string, 入参): KV 缓存使用的数据类型描述字符串
- **kv_scale** (double, 入参): key 与 value 的通用缩放因子
- **v_scale** (double, 入参): value 张量的额外精细化缩放因子

### 约束与调用

- 所有张量必须部署在目标加速设备（如 CUDA/Metax 硬件）上
- kv_cache_dtype 需与 key_cache/value_cache 的实际类型一致，支持 float16、bfloat16、float32
- slot_mapping 的形状需与 key/value、缓存张量的维度匹配，确保映射关系有效
- key、value 的维度需符合 Transformer 注意力机制中 key/value 的标准形状规范
- 计算公式：

$$
  \begin{align*}
  \text{key}_{\text{reshaped}} &= \text{reshape}(\text{key}, [B, H_k, D, L]) \\
  \text{value}_{\text{reshaped}} &= \text{reshape}(\text{value}, [B, H_k, D, L]) \\
  \text{key}_{\text{scaled}} &= \text{key}_{\text{reshaped}} \times \text{kv\\_scale} \\
  \text{value}_{\text{scaled}} &= \text{value}_{\text{reshaped}} \times \text{kv\\_scale} \times \text{v\\_scale} \\
  \text{key\\_cache}[\text{slot\\_mapping}] &= \text{key}_{\text{scaled}} \\
  \text{value\\_cache}[\text{slot\\_mapping}] &= \text{value}_{\text{scaled}}
  \end{align*}
$$

  其中：

- $\text{key} \in \mathbb{R}^{B_{\text{in}} \times L_{\text{in}} \times H_k \times D}$ 是输入键张量（重塑前）
- $\text{value} \in \mathbb{R}^{B_{\text{in}} \times L_{\text{in}} \times H_k \times D}$ 是输入值张量（重塑前）
- $\text{key}_{\text{reshaped}} \in \mathbb{R}^{B \times H_k \times D \times L}$ 是重塑后的键张量
- $\text{value}_{\text{reshaped}} \in \mathbb{R}^{B \times H_k \times D \times L}$ 是重塑后的值张量
- $\text{kv\\_scale} \in \mathbb{R}$ 是 key/value 通用缩放因子（标量）
- $\text{v\\_scale} \in \mathbb{R}$ 是 value 张量的额外精细化缩放因子（标量）
- $\text{key}_{\text{scaled}} \in \mathbb{R}^{B \times H_k \times D \times L}$ 是缩放后的键张量
- $\text{value}_{\text{scaled}} \in \mathbb{R}^{B \times H_k \times D \times L}$ 是缩放后的值张量
- $\text{slot\\_mapping} \in \mathbb{Z}^{B \times H_k \times D \times L}$ 是缓存位置映射张量，元素为缓存张量的索引（整数型）
- $\text{key\\_cache} \in \mathbb{R}^{B_{\text{cache}} \times H_k \times D \times L_{\text{cache}}}$ 是键缓存张量
- $\text{value\\_cache} \in \mathbb{R}^{B_{\text{cache}} \times H_k \times D \times L_{\text{cache}}}$ 是值缓存张量
- $B_{\text{in}}$ 是输入批次维度， $L_{\text{in}}$ 是输入序列长度维度
- $B$ 是重塑后批次维度， $H_k$ 是键值头数（kv_head_num）， $D$ 是头维度（head_size）， $L$ 是重塑后序列长度维度
- $B_{\text{cache}}$ 是缓存批次维度， $L_{\text{cache}}$ 是缓存序列长度维度
	形状重塑的具体操作（Transformer 标准 KV 张量维度转换）：

$$
  \text{reshape}(X, [B, H_k, D, L]) = \text{transpose}(\text{view}(X, [B, L, H_k, D]), 1, 2)
$$

  其中 $X$ 代表 $\text{key}$ 或 $\text{value}$ ， $\text{view}(\cdot)$ 为张量维度重塑操作（不改变数据顺序）， $\text{transpose}(\cdot, 1, 2)$ 为维度转置操作（交换第 1 维和第 2 维，维度索引从 0 开始）。
  对于 GQA（Grouped Query Attention）配置兼容场景：

$$
  H_k = \frac{H}{G}
$$

  其中 $H$ 是查询头数（q_head_num）， $G$ 是 GQA 分组数（MQA 时 $G=H$ ，此时 $H_k=1$ ；Multi-Head Attention 时 $G=1$ ，此时 $H_k=H$ ）。

### 调用示例

```python
import torch
import mcoplib.lmdeploy as lmdeploy
# 设置计算设备
device = "cuda" if torch.cuda.is_available() else "cpu"
# 1. 定义维度参数
num_tokens = 2       # 当前batch的token数量
num_heads = 32       # 注意力头数
head_size = 128      # 每个头的维度
block_size = 16      # PagedAttention的块大小
num_blocks = 1024    # 预分配的显存块数量
x = 16 
assert head_size % x == 0, "head_size must be divisible by x"
# 2. 创建输入张量 (Key 和 Value)
key = torch.randn(
    num_tokens, num_heads, head_size,
    dtype=torch.float16,
    device=device
)
value = torch.randn_like(key)
# 3. 创建KV Cache (输出/更新目标)
# Key Cache 形状: [num_blocks, num_heads, head_size/x, block_size, x]
key_cache_shape = (num_blocks, num_heads, head_size // x, block_size, x)
key_cache = torch.zeros(
    key_cache_shape,
    dtype=torch.float16,
    device=device
)
# Value Cache 形状: [num_blocks, num_heads, head_size, block_size]
value_cache_shape = (num_blocks, num_heads, head_size, block_size)
value_cache = torch.zeros(
    value_cache_shape,
    dtype=torch.float16,
    device=device
)
# 4. 创建 Slot Mapping
slot_mapping = torch.tensor([0, 1], dtype=torch.long, device=device)
# 5. 其他标量参数
kv_cache_dtype = "auto"
kv_scale = 1.0
v_scale = 1.0
# 6. 调用算子
# void reshape_and_cache_new(...)
lmdeploy.reshape_and_cache_new(
    key, 
    value, 
    key_cache, 
    value_cache, 
    slot_mapping, 
    kv_cache_dtype, 
    kv_scale, 
    v_scale
)
print("reshape_and_cache_new computation completed")
print(f"Key Input shape: {key.shape}")
print(f"Key Cache shape: {key_cache.shape}")
print(f"Slot Mapping: {slot_mapping}")
print("Cache updated successfully.")
```

---
## 95. fast_hadamard_transform

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def fast_hadamard_transform(
    input: torch.Tensor,
    scale: float = 1.0
) -> torch.Tensor:
    pass
```

### 功能描述

fast_hadamard_transform 算子用于对输入张量执行快速沃尔什-阿达玛变换（Fast Walsh-Hadamard Transform, FWHT）。这是一种正交、对称且对合的线性变换，通常用于深度学习中的特征混合、随机投影或压缩传感等场景。
此算子利用分治算法将计算复杂度从 $O (N^2)$ 降低到 $O (N \log N)$ 。

- 操作逻辑：
	算子接收输入张量 input 和缩放因子 scale。
	对于输入向量 $x$ ，阿达玛变换 $H_n$ 定义为递归结构：

$$
    H_n = \begin{pmatrix} H_{n-1} & H_{n-1} \\ H_{n-1} & -H_{n-1} \end{pmatrix}, \quad H_0 = 1
$$

    计算过程实际上执行了蝴蝶运算（Butterfly Operations）。

**主要功能包括**：

- 对输入张量的最后一个维度进行阿达玛变换。
- 支持通过 `scale` 参数对输出结果进行缩放。
- 针对不同维度的输入（ $N=2^k$ ）使用了特定的 CUDA 模板优化，以利用共享内存和 Warp 级并行加速。
- 支持 FP32、FP16 和 BF16 数据类型。

### 参数说明

- **input** (torch.Tensor, 入参): 输入张量，形状通常为 `[batch_size, dim]` 或 `[..., dim]`。数据类型支持 float32, float16, bfloat16。其中 `dim` 必须是 2 的幂次。
- **scale** (float, 入参, 可选): 输出结果的缩放因子，默认值为 1.0。通常用于归一化操作。

### 返回值

返回变换后的张量，形状和数据类型与 `input` 相同。

### 约束与调用

- `input` 的最后一个维度（dim）必须是 2 的幂次，且指数范围限制在 $3 \le \log_2 (dim) \le 15$ 之间（即 dim 取值范围为 8 到 32768）。
- `input` 必须在 GPU 设备上。
- `input` 的内存布局建议是连续的，以获得最佳性能。

### 调用示例

```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
DIM = 1024  # 必须是 2 的幂次，范围 [8, 32768]
BATCH = 4
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入 Tensor
input_tensor = torch.randn((BATCH, DIM), dtype=DTYPE)
# 2. 算子执行
# 执行 FHT，scale=1.0
print(f"Running fast_hadamard_transform...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
output = torch.ops.sgl_kernel.fast_hadamard_transform(
    input_tensor,
    1.0
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
# 阿达玛变换的性质：H(H(x)) = N * x
# 因此再次变换并除以 N 应该还原输入
output_inverse = torch.ops.sgl_kernel.fast_hadamard_transform(
    output,
    1.0 / DIM
)
diff = (input_tensor - output_inverse).abs().max()
print("执行成功。")
print(f"Input shape: {input_tensor.shape}")
print(f"Reconstruction Max Diff: {diff.item()}")
```
## 96. fast_hadamard_transform_12N

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def fast_hadamard_transform_12N(
    input: torch.Tensor,
    scale: float = 1.0
) -> torch.Tensor:
    pass
```

### 功能描述

fast_hadamard_transform_12N 算子是快速沃尔什-阿达玛变换（Fast Walsh-Hadamard Transform, FWHT）的一个特定变体，专门针对维度为 $12 \times 2^k$ 的输入张量进行了优化。
该算子利用分治算法和专用 CUDA 内核，将计算复杂度从 $O (N^2)$ 降低到 $O (N \log N)$ 。与标准的 FHT 不同，此算子专门处理非 2 的纯幂次维度，将其分解为 12 的倍数与 2 的幂次的组合，适用于某些特定的模型架构（如 Hyena Hierarchy 或特定的注意力机制），这些架构的隐藏层维度通常是 12 的倍数（例如 768, 3072 等）。

- 操作逻辑：
	算子接收输入张量 input 和缩放因子 scale。
	它将输入向量视为 $12$ 个大小为 $2^k$ 的块的组合，结合了针对 12 路混合的特定逻辑和针对 $2^k$ 的标准蝴蝶运算。
	主要功能包括：
- 对输入张量的最后一个维度执行 specialized 12N 阿达玛变换。
- 支持通过 `scale` 参数对输出结果进行缩放（通常用于归一化，例如乘以 $1/N$ ）。
- 利用共享内存交换（Smem Exchange）和 Warp Shuffle 原语最大化内存带宽利用率。
- 支持 FP32、FP16 和 BF16 数据类型。

### 参数说明

- **input** (torch.Tensor, 入参): 输入张量，形状通常为 `[batch_size, dim]` 或 `[..., dim]`。数据类型支持 float32, float16, bfloat16。其中 `dim` 必须满足 $12 \times 2^k$ 的形式。
- **scale** (float, 入参, 可选): 输出结果的缩放因子，默认值为 1.0。

### 返回值

返回变换后的张量，形状和数据类型与 `input` 相同。

### 约束与调用

- `input` 的最后一个维度（dim）必须满足公式 $dim = 12 \times 2^k$ ，其中 $k$ 的取值范围为 $[2, 10]$ 。
- 支持的具体维度包括：48, 96, 192, 384, 768, 1536, 3072, 6144, 12288。
- 不支持超过 12288 的维度。
- `input` 必须位于 GPU 设备上。
- 内存布局要求：建议输入张量是连续存储的。

### 调用示例

```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
# 维度设置: 必须满足 12 * 2^k
# 例如 768 = 12 * 64 (k=6)
DIM = 768 
BATCH = 4
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入 Tensor
# 形状 [BATCH, DIM]
input_tensor = torch.randn((BATCH, DIM), dtype=DTYPE)
# 2. 算子执行
print(f"Running fast_hadamard_transform_12N...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 执行正向变换
output = torch.ops.sgl_kernel.fast_hadamard_transform_12N(
    input_tensor,
    1.0
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
# 阿达玛变换性质: H(H(x)) = N * x
# 因此再次变换并乘以 1/N 应该还原输入
output_inverse = torch.ops.sgl_kernel.fast_hadamard_transform_12N(
    output,
    1.0 / DIM
)
# 计算重构误差
diff = (input_tensor - output_inverse).abs().max()
print("执行成功。")
print(f"Input shape: {input_tensor.shape}")
print(f"Reconstruction Max Diff: {diff.item()}")
```
## 97. fast_hadamard_transform_20N

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def fast_hadamard_transform_20N(
    input: torch.Tensor,
    scale: float = 1.0
) -> torch.Tensor:
    pass
```

### 功能描述

fast_hadamard_transform_20N 算子是快速沃尔什-阿达玛变换（Fast Walsh-Hadamard Transform, FWHT）的一个特定变体，专门针对维度为 $20 \times 2^k$ 的输入张量进行了优化。
该算子利用分治算法和专用 CUDA 内核，将计算复杂度从 $O (N^2)$ 降低到 $O (N \log N)$ 。此算子是为了处理特定模型架构中出现的非 2 的纯幂次维度（例如 1280, 5120 等），通过将维度分解为 20 的倍数与 2 的幂次的组合来执行高效变换。

- 操作逻辑：
	算子接收输入张量 input 和缩放因子 scale。
	它将输入向量视为 $20$ 个大小为 $2^k$ 的块的组合，结合了针对 20 路混合的特定逻辑和针对 $2^k$ 的标准蝴蝶运算。
	主要功能包括：
- 对输入张量的最后一个维度执行 specialized 20N 阿达玛变换。
- 支持通过 `scale` 参数对输出结果进行缩放（通常用于归一化，例如乘以 $1/N$ ）。
- 利用共享内存交换（Smem Exchange）和 Warp Shuffle 原语最大化内存带宽利用率。
- 支持 FP32、FP16 和 BF16 数据类型。

### 参数说明

- **input** (torch.Tensor, 入参): 输入张量，形状通常为 `[batch_size, dim]` 或 `[..., dim]`。数据类型支持 float32, float16, bfloat16。其中 `dim` 必须满足 $20 \times 2^k$ 的形式。
- **scale** (float, 入参, 可选): 输出结果的缩放因子，默认值为 1.0。

### 返回值

返回变换后的张量，形状和数据类型与 `input` 相同。

### 约束与调用

- `input` 的最后一个维度（dim）必须满足公式 $dim = 20 \times 2^k$ ，其中 $k$ 的取值范围为 $[2, 10]$ 。
- 支持的维度范围为 80 到 20480。
- 具体支持的维度包括：80, 160, 320, 640, 1280, 2560, 5120, 10240, 20480。
- 不支持超过 20480 的维度。
- `input` 必须位于 GPU 设备上。
- 内存布局要求：建议输入张量是连续存储的。

### 调用示例

```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
# 维度设置: 必须满足 20 * 2^k
# 例如 1280 = 20 * 64 (k=6)
DIM = 1280
BATCH = 4
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入 Tensor
# 形状 [BATCH, DIM]
input_tensor = torch.randn((BATCH, DIM), dtype=DTYPE)
# 2. 算子执行
print(f"Running fast_hadamard_transform_20N...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 执行正向变换
output = torch.ops.sgl_kernel.fast_hadamard_transform_20N(
    input_tensor,
    1.0
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
# 阿达玛变换性质: H(H(x)) = N * x
# 因此再次变换并乘以 1/N 应该还原输入
output_inverse = torch.ops.sgl_kernel.fast_hadamard_transform_20N(
    output,
    1.0 / DIM
)
# 计算重构误差
diff = (input_tensor - output_inverse).abs().max()
print("执行成功。")
print(f"Input shape: {input_tensor.shape}")
print(f"Reconstruction Max Diff: {diff.item()}")
```
## 98. fast_hadamard_transform_28N

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def fast_hadamard_transform_28N(
    input: torch.Tensor,
    scale: float = 1.0
) -> torch.Tensor:
    pass
```

### 功能描述

fast_hadamard_transform_28N 算子是快速沃尔什-阿达玛变换（Fast Walsh-Hadamard Transform, FWHT）的一个特定变体，专门针对维度为 $28 \times 2^k$ 的输入张量进行了优化。
该算子利用分治算法和专用 CUDA 内核，将计算复杂度从 $O (N^2)$ 降低到 $O (N \log N)$ 。此算子是为了处理特定模型架构中出现的非 2 的纯幂次维度（例如 1792, 3584, 7168 等），通过将维度分解为 28 的倍数与 2 的幂次的组合来执行高效变换。

- 操作逻辑：
	算子接收输入张量 input 和缩放因子 scale。
	它将输入向量视为 $28$ 个大小为 $2^k$ 的块的组合，结合了针对 28 路混合的特定逻辑和针对 $2^k$ 的标准蝴蝶运算。
	**主要功能包括**：
- 对输入张量的最后一个维度执行 specialized 28N 阿达玛变换。
- 支持通过 `scale` 参数对输出结果进行缩放（通常用于归一化，例如乘以 $1/N$ ）。
- 利用共享内存交换（Smem Exchange）和 Warp Shuffle 原语最大化内存带宽利用率。
- 支持 FP32、FP16 和 BF16 数据类型。

### 参数说明

- **input** (torch.Tensor, 入参): 输入张量，形状通常为 `[batch_size, dim]` 或 `[..., dim]`。数据类型支持 float32, float16, bfloat16。其中 `dim` 必须满足 $28 \times 2^k$ 的形式。
- **scale** (float, 入参, 可选): 输出结果的缩放因子，默认值为 1.0。

### 返回值

返回变换后的张量，形状和数据类型与 `input` 相同。

### 约束与调用

- `input` 的最后一个维度（dim）必须满足公式 $dim = 28 \times 2^k$ ，其中 $k$ 的取值范围为 $[2, 10]$ 。
- 支持的维度范围为 112 到 28672。
- 具体支持的维度包括：112, 224, 448, 896, 1792, 3584, 7168, 14336, 28672。
- 不支持超过 28672 的维度。
- `input` 必须位于 GPU 设备上。
- 内存布局要求：建议输入张量是连续存储的。

### 调用示例

```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
# 维度设置: 必须满足 28 * 2^k
# 例如 1792 = 28 * 64 (k=6)
DIM = 1792
BATCH = 4
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入 Tensor
# 形状 [BATCH, DIM]
input_tensor = torch.randn((BATCH, DIM), dtype=DTYPE)
# 2. 算子执行
print(f"Running fast_hadamard_transform_28N...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 执行正向变换
output = torch.ops.sgl_kernel.fast_hadamard_transform_28N(
    input_tensor,
    1.0
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
# 阿达玛变换性质: H(H(x)) = N * x
# 因此再次变换并乘以 1/N 应该还原输入
output_inverse = torch.ops.sgl_kernel.fast_hadamard_transform_28N(
    output,
    1.0 / DIM
)
# 计算重构误差
diff = (input_tensor - output_inverse).abs().max()
print("执行成功。")
print(f"Input shape: {input_tensor.shape}")
print(f"Reconstruction Max Diff: {diff.item()}")
```
## 99. fast_hadamard_transform_40N

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def fast_hadamard_transform_40N(
    input: torch.Tensor,
    scale: float = 1.0
) -> torch.Tensor:
    pass
```

### 功能描述

fast_hadamard_transform_40N 算子用于对最后一个维度大小为 $40 \times 2^k$ 的输入张量执行快速 Hadamard 变换（Fast Hadamard Transform, FHT）。该算子是针对非 2 的幂次维度的优化实现，专门处理基础块大小为 40 的情况。
此功能主要应用于以下场景：

1. 随机投影：在大模型或机器学习算法中进行降维或特征混合。
2. FlashAttention 变体：某些 Attention 机制使用 Hadamard 变换来近似 Hessian 或旋转特征空间。

- 操作逻辑：
	算子接收输入张量 input，对最后一个维度进行 Hadamard 变换，并应用缩放因子 scale。
	数学上，Hadamard 变换 $H_N$ 定义为递归结构，该算子特别处理 $N = 40 \times 2^k$ 的情况，利用共享内存交换和特定步幅的各种 Kernel Traits 进行加速。
	**主要功能包括**：
- 针对维度 $D \in \{160, 320, \dots, 40960\}$ 的高效 FHT 计算。
- 支持 float16, bfloat16 和 float32 数据类型。
- 利用 GPU 共享内存（Shared Memory）进行高效的数据交换和蝶形运算。

### 参数说明

- **input** (torch.Tensor, 入参): 输入张量，形状为 `[..., dim]`。其中最后一个维度 `dim` 必须满足 $dim = 40 \times 2^k$ ，且 $2 \le k \le 10$ （即 dim 范围为 160 到 40960），数据类型为 float16, bfloat16 或 float32
- **scale** (float, 入参): 输出结果的缩放因子，默认为 1.0

### 返回值

返回变换后的张量，形状和数据类型与 `input` 相同

### 约束与调用

- `input` 的最后一个维度大小必须在支持的列表中：160, 320, 640, 1280, 2560, 5120, 10240, 20480, 40960
- `input` 必须位于 GPU 设备上
- 算子针对特定维度进行了模板特化优化，性能远高于通用的矩阵乘法实现

### 调用示例

```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
# 维度设置 (必须是 40 * 2^k, 这里取 40 * 2^2 = 160)
BATCH = 8
SEQ_LEN = 128
DIM = 160 
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入 Tensor
input_tensor = torch.randn(BATCH, SEQ_LEN, DIM, dtype=DTYPE)
scale = 1.0 / (DIM ** 0.5)
# 算子执行
print(f"Running fast_hadamard_transform_40N...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
output = torch.ops.sgl_kernel.fast_hadamard_transform_40N(
    input_tensor,
    scale
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Input shape: {input_tensor.shape}")
print(f"Output shape: {output.shape}")
print(f"Output sample (first 5 elements): {output[0, 0, :5]}")
```
## 100. mctlass_moe_w4a16_gemm_kernel_mnk

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```python
def mctlass_moe_w4a16_gemm_kernel_mnk(
    num_valid_tokens: int,
    N: int,
    K: int,
    group: int
) -> int
```

### 功能描述

该算子用于计算 **W4A16**（权重 4bit，激活值 16bit）混合精度 MoE GEMM 操作所需的 Kernel M 维度大小（`kernel_size.m`）。它并不执行实际的矩阵乘法运算，而是根据输入的问题规模（Token 数、矩阵维度、专家组数），在 `mctlass` 库中查找匹配的 GEMM Kernel 配置，并返回该配置对应的 M 维度大小，用于后续的资源分配或 Grid 设置。

- 计算公式：
	先对 4bit 量化权重执行反量化，再执行矩阵乘法（仅计算有效 token）：

$$
  \begin{align*}
  &b_{\text{dequant}}[k, m] = \left( b[k, m] - \text{zp}_b[k, m] \right) \times \text{scale}_b[k, m] \\
  &\text{dst}[i, m] = \sum_{k=0}^{K-1} \text{a}[i, k] \times b_{\text{dequant}}[k, m] \quad (0 \leq i < \text{num\\_valid\\_tokens})
  \end{align*}
$$

  若 $i \geq \text{num\\_valid\\_tokens}$ （填充行），则 $\text{dst}[i, :] = 0$ 。
  其中各张量的线性索引与二维位置的映射关系为：

- 激活张量 $\text{a}$ ：

$$
    n_a = i \times K + k
$$

- 权重张量 $b$ ：

$$
    n_b = k \times M + m
$$

- 输出张量 $\text{dst}$ ：

$$
    n_{\text{dst}} = i \times M + m
$$

    各变量的维度与含义：

- $\text{a} \in \mathbb{T}^{N \times K}$ ：16bit 激活输入张量，数据类型为 $\mathbb{T}$ （如 fp16），有效行范围 $0 \leq i < \text{num\\_valid\\_tokens}$
- $b \in \mathbb{U}^{K \times M}$ ：4bit 量化的权重张量，数据类型为 $\mathbb{U}$ （如 uint4）
- $\text{zp}_b \in \mathbb{U}^{K \times M}$ ：权重量化的零点张量，数据类型与 $b$ 一致
- $\text{scale}_b \in \mathbb{R}^{K \times M}$ ：权重量化的缩放因子张量
- $\text{dst} \in \mathbb{D}^{N \times M}$ ：输出张量，存储矩阵乘结果，数据类型与 $\text{a}$ 一致
- $\text{num\\_valid\\_tokens}$ ：实际参与计算的有效激活行数（ $0 \leq \text{num\\_valid\\_tokens} \leq N$ ）
- $N$ ：激活张量的行数（含填充，用于内存对齐）
- $K$ ：激活与权重的输入特征维度
- $M$ ：权重与输出的输出特征维度（由业务场景或 group 参数推导）
- $\text{group}$ ：权重的分组维度（用于分组 GEMM 并行优化，将 $K$ 划分为 $\text{group}$ 个子维度）
- $i$ ：激活/输出的行索引，范围 $0 \leq i < N$
- $k$ ：输入特征维度的索引，范围 $0 \leq k < K$
- $m$ ：输出特征维度的索引，范围 $0 \leq m < M$

### 参数说明

- **num_valid_tokens** (int, 入参): 有效 Token 的数量（对应 GEMM 中的 M 维度）
- **N** (int, 入参): 权重矩阵的输出维度 N
- **K** (int, 入参): 权重矩阵的输入维度 K
- **group** (int, 入参): 组数量（对应 BatchedGemm 中的 Batch 维度，通常指 Expert 数量）

### 返回值

- **kernel_m** (int): 返回计算得到的 Kernel M 维度大小。如果未找到支持的 Kernel，代码会在 C++ 层打印错误信息，但返回值依赖于 `kernel_size.m()` 的默认状态

### 约束与调用

- 数据类型配置：底层固定配置为 `ElementA=maca_bfloat16` (BF16), `ElementB=uint8_t` (4-bit 权重打包), `ElementC=maca_bfloat16` (BF16)
- 布局约束：固定配置为 LayoutA=RowMajor, LayoutB=ColumnMajor, LayoutC=RowMajor
- 内部参数：算子内部硬编码了 `pack_factor = 2` 和 `group_size = 64`
- 错误处理：输入的参数组合需要在 `mctlass` 中找到对应的 Kernel 实现

### 调用示例

```python
import torch
import mcoplib.sgl_moe_fused_w4a16
# 1. 核心参数设置 (对应 C++ 签名中的四个 int64_t 参数)
# int64_t num_valid_tokens, int64_t N, int64_t K, int64_t group
num_valid_tokens = 1024   # 有效 token 数量
N = 4096                  # 输出维度 N
K = 2048                  # 输入维度 K
group = 64                # 组大小 (Group Size)
# 2. 调用算子
result = mcoplib.sgl_moe_fused_w4a16.mctlass_moe_w4a16_gemm_kernel_mnk(
    num_valid_tokens,
    N,
    K,
    group
)
# 3. 输出结果
print("mctlass_moe_w4a16_gemm_kernel_mnk called successfully")
print(f"Input Params -> Tokens: {num_valid_tokens}, N: {N}, K: {K}, Group: {group}")
print(f"Output Result (Kernel m size): {result}")
```
