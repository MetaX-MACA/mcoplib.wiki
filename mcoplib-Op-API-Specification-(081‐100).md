## 81. cp_gather_cache
### 支持的产品型号
- Metax C500/C550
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
## 82. indexer_k_cache
### 支持的产品型号
- Metax C500/C550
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
## 83. topk_softmax
### 支持的产品型号
- Metax C500/C550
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
## 84. moe_sum
### 支持的产品型号
- Metax C500/C550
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
## 85. moe_align_block_size
### 支持的产品型号
- Metax C500/C550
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
## 86. fused_moe_kernel
### 支持的产品型号
- Metax C500/C550
### 接口原型
```Python
def fused_moe_kernel(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    tileConfig: int
) -> None:
    pass
```
### 功能描述
fused_moe_kernel 算子实现融合的混合专家模型（MoE）矩阵乘法运算。该算子通过调用底层的 mcblasFusedMoe 接口，高效地执行 MoE 层中的核心计算任务。它利用预先排序的 Token 索引（sorted_token_ids）将输入数据动态分发到对应的专家进行计算，并支持将路由权重融合到计算过程中。
此实现专为 GPU 优化，能够处理专家负载不均衡的情况。它不显式地进行数据的物理重排（Permute），而是通过间接索引访问输入 A，计算后直接将结果写入输出 C。根据代码逻辑，该算子支持计算每个 Token 对应各个选中专家的独立输出（非规约结果）。
- 计算公式：
    对于输入 Token $i$ 和其选中的第 $k$ 个专家（ $0 \le k < \text{top\\_k}$ ），假设该专家的全局索引为 $E_{i, k}$ ，权重为 $w_{i, k}$ ：

$$
    C[i, k, :] = \left ( A[i, :] \cdot B[E_{i, k}, :, :]^T \right) \cdot \alpha
$$

    其中：
- $A$ 是输入张量 (`A`)
- $B$ 是所有专家的权重库 (`B`)
- $C$ 是输出张量 (`C`)
- $\alpha = w_{i, k}$ 如果 `mul_routed_weight` 为 True，否则 $\alpha = 1$
- 核心逻辑：
- 间接访问与分组 GEMM： 利用 `sorted_token_ids`（通常由 `topk_ids` 展平后排序得到）将归属于同一专家的计算任务聚集，通过底层库执行高效的批量矩阵乘法。
- 权重融合： 如果启用 `mul_routed_weight`，则在 GEMM 计算后立即应用 Softmax 归一化后的路由权重 `topk_weights`，减少内存读写开销。
**主要功能包括：**
- 融合 MoE GEMM： 执行 $A \times B \rightarrow C$ 的矩阵乘法，专门针对 MoE 的稀疏访问模式优化。
- 权重应用： 可选地将路由权重乘法融合在核函数中。
- 动态调度： 通过 `expert_ids` 和 `num_tokens_post_padded` 处理不同专家的处理长度。
- 混合精度支持： 根据输入张量 `A` 的数据类型（BFloat16 或 Float16）自动选择计算精度。
### 参数说明
- **A** (torch.Tensor, 入参): 输入隐藏状态张量，形状为 `[num_tokens, hidden_size]`
- **B** (torch.Tensor, 入参): 专家权重张量，形状为 `[num_experts, intermediate_size, hidden_size]`
- **C** (torch.Tensor, 出参): 输出张量，形状通常为 `[num_tokens, top_k, intermediate_size]`。注意算子内部会访问其第 3 维 stride，因此必须至少为 3 维张量
- **topk_weights** (torch.Tensor, 入参): 路由权重，形状为 `[num_tokens, top_k]`
- **topk_ids** (torch.Tensor, 入参): 路由索引，形状为 `[num_tokens, top_k]`
- **sorted_token_ids** (torch.Tensor, 入参): 展平并排序后的 Token 索引，形状为 `[num_tokens * top_k]`
- **expert_ids** (torch.Tensor, 入参): 排序后的专家 ID 列表，用于内核调度
- **num_tokens_post_padded** (torch.Tensor, 入参): 每个专家处理的 Token 数量（包含填充），用于分块
- **mul_routed_weight** (bool, 入参): 是否在结果中乘以路由权重
- **top_k** (int, 入参): 每个 Token 选择的专家数量
- **tileConfig** (int, 入参): 硬件分块配置参数
### 返回值
无返回值，计算结果直接写入输出张量 `C` 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- `topk_weights` 的 stride (1) 必须为 1
- `sorted_token_ids` 的 stride (0) 必须为 1
- `C` 张量必须是 3 维的，因为底层实现会访问 `C.stride (2)`，否则会触发 "Dimension out of range" 错误
- `B` 张量的布局应为 `[num_experts, intermediate_size, hidden_size]`，且 `hidden_size` 对应 dim 2
- 支持的数据类型：`torch.bfloat16`, `torch.float16`（通过 `A.dtype` 判定）
### 调用示例
```Python
import torch
import mcoplib._moe_C
# 配置参数
DEVICE = "cuda"
DTYPE = torch.bfloat16
NUM_TOKENS = 128
HIDDEN_SIZE = 1024
INTERMEDIATE_SIZE = 4096
NUM_EXPERTS = 8
TOP_K = 2
# 初始化环境
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 输入数据
A = torch.randn(NUM_TOKENS, HIDDEN_SIZE, dtype=DTYPE)
# B: [Experts, Intermediate, Hidden]
B = torch.randn(NUM_EXPERTS, INTERMEDIATE_SIZE, HIDDEN_SIZE, dtype=DTYPE)
# C: [Tokens, TopK, Intermediate] - 必须是 3D
C = torch.empty(NUM_TOKENS, TOP_K, INTERMEDIATE_SIZE, dtype=DTYPE)
# 2. 路由信息
topk_weights = torch.rand(NUM_TOKENS, TOP_K, dtype=torch.float32)
topk_ids = torch.randint(0, NUM_EXPERTS, (NUM_TOKENS, TOP_K), dtype=torch.int32)
# 3. 辅助索引构造 (通常由 argsort 生成)
# 将 topk_ids 展平并获取排序索引
flatten_ids = topk_ids.view(-1)
sorted_token_ids = torch.argsort(flatten_ids).to(torch.int32)
# 专家 ID 列表 (排序后)
expert_ids = torch.argsort(flatten_ids[sorted_token_ids]).unique_consecutive()[0].to(torch.int32)
# 如果 expert_ids 长度不足 NUM_EXPERTS，需根据实际情况填充，此处简化演示
# 模拟每个专家的 Token 计数
num_tokens_post_padded = torch.zeros(NUM_EXPERTS, dtype=torch.int32)
unique, counts = torch.unique(flatten_ids, return_counts=True)
num_tokens_post_padded[unique.long()] = counts.int()
# 其他参数
mul_routed_weight = True
tile_config = 0
# ================= 算子执行 =================
print(f"Running fused_moe_kernel...")
print(f"A: {A.shape}, B: {B.shape}, C: {C.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._moe_C.fused_moe_kernel(
    A,
    B,
    C,
    topk_weights,
    topk_ids,
    sorted_token_ids,
    expert_ids,
    num_tokens_post_padded,
    mul_routed_weight,
    TOP_K,
    tile_config
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Mean: {C.mean().item():.4f}")
```
## 87. fast_hadamard_transform
### 支持的产品型号
- Metax C500/C550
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
## 88. fast_hadamard_transform_12N
### 支持的产品型号
- Metax C500/C550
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
## 89. fast_hadamard_transform_20N
### 支持的产品型号
- Metax C500/C550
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
## 90. fast_hadamard_transform_28N
### 支持的产品型号
- Metax C500/C550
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
## 91. fast_hadamard_transform_40N
### 支持的产品型号
- Metax C500/C550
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
## 92. mctlass_moe_w4a16_gemm_kernel_mnk
### 支持的产品型号
- Metax C500/C550/C588/C600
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
## 93. lightning_attention_decode
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
def lightning_attention_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    past_kv: torch.Tensor,
    output: torch.Tensor,
    slope_h: float
) -> None
```
### 功能描述
实现 Transformer 解码阶段的 Lightning Attention 计算，通过共享内存优化内存访问效率：
1. 将查询（q）、键（k）、值（v）及历史键值缓存（past_kv）加载到共享内存；
2. 计算注意力权重的缩放因子（ratio）；
3. 更新历史键值缓存（past_kv）；
4. 完成注意力加权求和并将结果写入 output 张量。
该算子通过内存访问融合与共享内存复用，提升了解码阶段注意力计算的性能。
- 计算公式：

$$
  \begin{align*}
  &\text{K}_{\text{total}} = \text{concat}([\text{past\\_kv}_k, K], 2) \\
  &\text{V}_{\text{total}} = \text{concat}([\text{past\\_kv}_v, V], 2) \\
  &\text{score} = \frac{Q \cdot \text{K}_{\text{total}}^T}{\sqrt{d_k}} \cdot \frac{1}{1 + \exp(-\text{slope\\_h} \cdot \text{len}(\text{K}_{\text{total}}))} \\
  &\text{attn\\_weight} = \text{softmax}(\text{score}) \\
  &\text{output} = \text{attn\\_weight} \cdot \text{V}_{\text{total}} \\
  &\text{past\\_kv} = \text{concat}([\text{past\\_kv}, \text{concat}([K, V], 3)], 2)
  \end{align*}
$$

  其中：
- $Q \in \mathbb{R}^{\text{bs} \times H \times 1 \times d_k}$ 是解码阶段单步查询张量，dtype∈{float16, bfloat16, float32}
- $K \in \mathbb{R}^{\text{bs} \times H_k \times 1 \times d_k}$ 是解码阶段单步键张量，dtype∈{float16, bfloat16, float32}
- $V \in \mathbb{R}^{\text{bs} \times H_k \times 1 \times d_v}$ 是解码阶段单步值张量，dtype∈{float16, bfloat16, float32}，通常 $d_v = d_k$
- $\text{past\\_kv} = (\text{past\\_kv}_k, \text{past\\_kv}_v) \in \mathbb{R}^{\text{bs} \times H_k \times L_{\text{past}} \times (d_k + d_v)}$ 是历史键值缓存张量，dtype∈{float16, bfloat16, float32}，入参/出参
- $\text{output} \in \mathbb{R}^{\text{bs} \times H \times 1 \times d_v}$ 是注意力计算输出张量，dtype∈{float16, bfloat16, float32}
- $\text{slope\\_h} \in \mathbb{R}$ 是注意力权重缩放斜率参数
- $\text{concat}([T_1,T_2], dim)$ 表示沿 $dim$ 维度拼接张量 $T_1$ 和 $T_2$
- $\text{softmax}(\cdot)$ 表示沿序列维度（第 2 维）的 softmax 归一化操作
- $\text{len}(\cdot)$ 表示张量沿序列维度的长度计算， $\text{len}(\text{K}_{\text{total}}) = L_{\text{past}} + 1$
- $\text{bs}$ 是 batch 大小， $H$ 是查询注意力头数， $H_k$ 是键值注意力头数（GQA/MQA 配置下 $H_k \leq H$ ）
- $d_k$ 是键/查询头维度（head size）， $d_v$ 是值头维度， $L_{\text{past}}$ 是历史序列长度
- $\cdot^T$ 表示张量在最后两个维度的转置操作， $\cdot$ 表示矩阵乘法（最后两个维度）
- $\exp(\cdot)$ 表示逐元素指数运算， $\sqrt{\cdot}$ 表示开平方运算
- $+$ 表示逐元素加法， $\cdot$ （缩放因子与分数的相乘）表示逐元素乘法
- $[:,a:b]$ 表示张量沿指定维度取 $a$ 到 $b$ 的切片（CUDA 内核中共享内存加载/存储时的索引操作）
### 参数说明
- **q** (torch.Tensor, 入参): 注意力查询张量，需位于 CUDA 设备且为连续张量
- **k** (torch.Tensor, 入参): 注意力键张量，需位于 CUDA 设备且为连续张量
- **v** (torch.Tensor, 入参): 注意力值张量，需位于 CUDA 设备且为连续张量
- **past_kv** (torch.Tensor, 入参/出参): 历史键值对缓存，计算中会更新该缓存，需位于 CUDA 设备且为连续张量
- **output** (torch.Tensor, 出参): 注意力计算输出张量，结果直接写入此处，需位于 CUDA 设备且为连续张量
- **slope_h** (float, 入参): 用于计算注意力权重缩放因子的参数
### 返回值
无返回值，变换结果直接写入输出张量中
### 约束与调用
- 所有张量必须部署在 CUDA 设备上
- 所有张量需为连续（contiguous）张量，否则会触发合法性检查失败
- 支持的数据类型：float16、bfloat16、float32
- 线程块大小固定为`THREADS_PER_BLOCK`（代码中定义为 128），网格大小需根据张量的 batch_size、维度动态计算
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
# 设置计算设备
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "lightning_attention_decode仅支持CUDA设备"
# 核心参数
bs = 2               
H = 16               
Hk = 8               
dk = 64              
dv = 64              
L_past = 10         
# 1. 构造输入张量
q = torch.randn(
    bs, H, 1, dk,
    dtype=torch.float32, device=device, requires_grad=False
)
k = torch.randn(
    bs, Hk, 1, dk,
    dtype=torch.float32, device=device, requires_grad=False
)
v = torch.randn(
    bs, Hk, 1, dv,
    dtype=torch.float32, device=device, requires_grad=False
)
past_kv = torch.randn(
    bs, Hk, L_past, dk + dv,
    dtype=torch.float32, device=device, requires_grad=False
)
output = torch.empty(
    bs, H, 1, dv,
    dtype=torch.float32, device=device, requires_grad=False
)
slope = torch.tensor(0.1, dtype=torch.float32, device=device)
new_kv = torch.empty(
    bs, Hk, L_past + 1, dk + dv,
    dtype=torch.float32, device=device, requires_grad=False
)
# 调用算子
torch.ops.sgl_kernel.lightning_attention_decode(
    q=q,
    k=k,
    v=v,
    past_kv=past_kv,
    slope=slope,
    output=output,
    new_kv=new_kv
)
# 输出结果
print("lightning_attention_decode computation completed")
print(f"Output shape: {output.shape}")
print(f"Updated new_kv shape: {new_kv.shape}")
```
## 94. meta_size
### 支持的产品型号
- Metax C500/C550
### 接口原型
```Python
def meta_size() -> int:
    pass
```
### 功能描述
meta_size 算子用于获取 Custom Allreduce 机制所需的元数据（Metadata）缓冲区的大小（以字节为单位）。在分布式推理场景中，自定义 All-Reduce 内核需要一块共享内存区域来进行秩（Rank）之间的同步信号交换和状态管理。
此功能主要应用于以下场景：
1. 显存分配：在初始化通信器之前，计算需要分配的 IPC 共享内存的总大小（通常为 `meta_size () + max_buffer_size`）。
2. 偏移量计算：确定数据缓冲区在共享内存块中的起始偏移量。
- 操作逻辑：
    算子调用底层 C++ 接口，返回预定义的元数据结构体所占用的字节数。
    该数值是一个固定常量，取决于底层通信协议的设计。
**主要功能包括**：
- 返回用于同步和元数据的显存大小要求。
- 辅助上层应用进行正确的显存切分和管理。
### 参数说明
无参数
### 返回值
返回一个整数（int），表示元数据缓冲区所需的字节大小
### 约束与调用
- 该算子返回的是静态配置值，不依赖于当前的输入数据
- 通常在 `CustomAllreduce` 初始化阶段调用
### 调用示例
```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
# 无需特定配置，直接调用
# 算子执行
print(f"Running meta_size...")
size_in_bytes = torch.ops.sgl_kernel.meta_size()
# 验证结果
print("执行成功。")
print(f"Meta Size required: {size_in_bytes} bytes")
```
## 95. init_custom_ar
### 支持的产品型号
- Metax C500/C550
### 接口原型
```Python
def init_custom_ar(
    meta_ptrs: List[int],
    rank_data: torch.Tensor,
    rank: int,
    full_nvlink: bool
) -> int:
    pass
```
### 功能描述
init_custom_ar 算子用于初始化自定义 All-Reduce（Custom Allreduce）通信器的底层 C++ 状态对象。
在分布式推理初始化阶段，该算子负责构建用于同步和通信的上下文环境。它接收所有 Rank 的元数据（Meta）缓冲区地址，从而允许内核通过 P2P（Peer-to-Peer）机制在不同 GPU 之间直接读写同步信号，实现低延迟的协同工作。
**主要功能包括**：
- 创建并初始化 `CustomAllReduce` C++ 对象。
- 注册用于跨设备同步的共享内存地址（Meta Pointers）。
- 配置拓扑信息（如 Rank ID 和 NVLink 状态）。
- 返回状态对象的指针（Handle），供后续的注册和通信操作使用。
### 参数说明
- **meta_ptrs** (List[int], 入参): 包含通信组中所有 Rank 的元数据缓冲区（Meta Buffer）物理地址的列表。
- 列表长度必须等于 `world_size`。
- 第 `i` 个元素必须是 Rank `i` 的 Meta Buffer 在当前设备上可见的内存地址（通常通过 IPC 打开句柄获得）。
- **rank_data** (torch.Tensor, 入参): 用于存储 Rank 相关辅助数据的张量，通常作为临时缓冲区或用于存储拓扑信息。
- **rank** (int, 入参): 当前进程在通信组中的 Rank ID。
- **full_nvlink** (bool, 入参): 标志位，指示当前环境是否支持全互联的 NVLink/高速互联拓扑。内核可能会根据此标志选择不同的通信策略。
### 返回值
返回一个整数（int），代表底层 C++ `CustomAllReduce` 状态对象的内存地址（指针）。该值需被妥善保存，并在调用 `register_buffer`、`all_reduce` 和 `dispose` 时传入。
### 约束与调用
- `meta_ptrs` 中的地址必须是有效的，且当前设备必须具有访问这些地址的权限（P2P Access Enabled）。
- 必须在分布式环境初始化（如 `init_process_group`）之后调用。
- 返回的指针必须在结束时通过 `dispose` 释放，否则会导致内存泄漏。
### 调用示例
```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
rank = 0
world_size = 2
full_nvlink = True
device = "cuda"
# 1. 准备 rank_data 缓冲区
rank_data = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=device)
# 2. 准备 meta_ptrs
# 在实际场景中，这通常涉及以下步骤：
# a. 各 Rank 分配 meta buffer (torch.empty)
# b. 获取 IPC Handle (cudaIpcGetMemHandle)
# c. 通过 all_gather 交换 Handle
# d. 通过 cudaIpcOpenMemHandle 打开 Handle 获取地址
# 这里为了演示，假设我们已经获取了两个有效的设备指针地址
fake_meta_ptr_rank0 = 140737488355328
fake_meta_ptr_rank1 = 140737488355400
meta_ptrs = [fake_meta_ptr_rank0, fake_meta_ptr_rank1]
# 算子执行
print(f"Running init_custom_ar...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 初始化并获取状态指针
state_ptr = torch.ops.sgl_kernel.init_custom_ar(
    meta_ptrs,
    rank_data,
    rank,
    full_nvlink
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
print(f"初始化完成，State Pointer: {state_ptr}")
# 后续需调用 dispose(state_ptr) 释放资源
```
## 96. all_reduce
### 支持的产品型号
- Metax C500/C550
### 接口原型
```Python
def all_reduce(
    fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    buffer_ptr: int,
    buffer_size: int
) -> None:
    pass
```
### 功能描述
all_reduce 算子用于在 Custom Allreduce 上下文中执行 out-of-place 的规约操作。该算子通常在 Eager 模式下或缓冲区尚未注册时使用。它利用初始化好的 Custom Allreduce 状态，将本地输入 inp 规约到输出 out，并在此过程中使用临时缓冲区 buffer 进行数据中转。
此功能主要应用于以下场景：
1. 未注册张量的规约：当输入张量的内存地址未在初始化阶段通过 `init_custom_ar` 或 `register_buffer` 注册时，需要显式传递一个已注册的临时缓冲区 `buffer` 来协助通信。
2. Eager 模式下的动态规约：在动态图执行模式下，随时对任意张量进行 All-Reduce 操作。
- 操作逻辑：
    算子首先将输入数据 inp 拷贝到已注册的共享缓冲区 buffer 中。
    内核利用 P2P 机制直接访问其他 Rank 的 buffer，执行规约计算（如 Sum）。
    最终结果写回到本地输出 out。
**主要功能包括**：
- 支持未注册张量的高效 All-Reduce。
- 自动处理数据搬运和同步。
- 规约操作默认为 Sum。
### 参数说明
- **fa** (int, 入参): Custom Allreduce 的状态指针（Flat Address），由 `init_custom_ar` 返回
- **inp** (torch.Tensor, 入参): 需要进行规约的本地输入张量
- **out** (torch.Tensor, 出参): 存储规约结果的输出张量，形状和数据类型需与 `inp` 一致
- **buffer_ptr** (int, 入参): 当前 Rank 上已注册的临时缓冲区的内存地址指针。该缓冲区的容量必须能够容纳 `inp` 的数据
- **buffer_size** (int, 入参): 临时缓冲区的大小（以字节为单位），用于边界检查
### 返回值
无返回值，规约结果直接写入 `out` 张量中
### 约束与调用
- `fa` 必须是有效的状态指针
- `inp` 和 `out` 必须在同一设备上，且数据类型一致
- `buffer_ptr` 指向的内存区域必须足够大（`>= inp.numel () * inp.element_size ()`），且必须已经通过 `register_buffer` 注册到 `fa` 关联的通信器中
- 参与通信的所有 Rank 必须同时调用该算子，且输入张量形状一致
### 调用示例
```Python
import torch
import mcoplib.sgl_kernel
rank_state_ptr = 123456789
device = "cuda"
inp = torch.randn(1024, 1024, dtype=torch.float16, device=device)
out = torch.empty_like(inp)
required_size = inp.numel() * inp.element_size()
temp_buffer = torch.empty(required_size, dtype=torch.uint8, device=device)
real_buffer_ptr = temp_buffer.data_ptr()
real_buffer_size = temp_buffer.numel()
print(f"输入形状: {inp.shape}")
print(f"缓冲区真实地址 (buffer_ptr): {real_buffer_ptr}")
print(f"缓冲区大小 (buffer_size): {real_buffer_size}")
print("Running all_reduce...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops.sgl_kernel.all_reduce(
    rank_state_ptr,
    inp,
    out,
    real_buffer_ptr,
    real_buffer_size
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("All-Reduce 完成。")
```
## 97. lightning_attention_decode
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
def lightning_attention_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    past_kv: torch.Tensor,
    output: torch.Tensor,
    slope_h: float
) -> None
```
### 功能描述
实现 Transformer 解码阶段的 Lightning Attention 计算，通过共享内存优化内存访问效率：
1. 将查询（q）、键（k）、值（v）及历史键值缓存（past_kv）加载到共享内存；
2. 计算注意力权重的缩放因子（ratio）；
3. 更新历史键值缓存（past_kv）；
4. 完成注意力加权求和并将结果写入 output 张量。
该算子通过内存访问融合与共享内存复用，提升了解码阶段注意力计算的性能。
- 计算公式：

$$
  \begin{align*}
  &\text{K}_{\text{total}} = \text{concat}([\text{past\\_kv}_k, K], 2) \\
  &\text{V}_{\text{total}} = \text{concat}([\text{past\\_kv}_v, V], 2) \\
  &\text{score} = \frac{Q \cdot \text{K}_{\text{total}}^T}{\sqrt{d_k}} \cdot \frac{1}{1 + \exp(-\text{slope\\_h} \cdot \text{len}(\text{K}_{\text{total}}))} \\
  &\text{attn\\_weight} = \text{softmax}(\text{score}) \\
  &\text{output} = \text{attn\\_weight} \cdot \text{V}_{\text{total}} \\
  &\text{past\\_kv} = \text{concat}([\text{past\\_kv}, \text{concat}([K, V], 3)], 2)
  \end{align*}
$$

  其中：
- $Q \in \mathbb{R}^{\text{bs} \times H \times 1 \times d_k}$ 是解码阶段单步查询张量，dtype∈{float16, bfloat16, float32}
- $K \in \mathbb{R}^{\text{bs} \times H_k \times 1 \times d_k}$ 是解码阶段单步键张量，dtype∈{float16, bfloat16, float32}
- $V \in \mathbb{R}^{\text{bs} \times H_k \times 1 \times d_v}$ 是解码阶段单步值张量，dtype∈{float16, bfloat16, float32}，通常 $d_v = d_k$
- $\text{past\\_kv} = (\text{past\\_kv}_k, \text{past\\_kv}_v) \in \mathbb{R}^{\text{bs} \times H_k \times L_{\text{past}} \times (d_k + d_v)}$ 是历史键值缓存张量，dtype∈{float16, bfloat16, float32}，入参/出参
- $\text{output} \in \mathbb{R}^{\text{bs} \times H \times 1 \times d_v}$ 是注意力计算输出张量，dtype∈{float16, bfloat16, float32}
- $\text{slope\\_h} \in \mathbb{R}$ 是注意力权重缩放斜率参数
- $\text{concat}([T_1,T_2], dim)$ 表示沿 $dim$ 维度拼接张量 $T_1$ 和 $T_2$
- $\text{softmax}(\cdot)$ 表示沿序列维度（第 2 维）的 softmax 归一化操作
- $\text{len}(\cdot)$ 表示张量沿序列维度的长度计算， $\text{len}(\text{K}_{\text{total}}) = L_{\text{past}} + 1$
- $\text{bs}$ 是 batch 大小， $H$ 是查询注意力头数， $H_k$ 是键值注意力头数（GQA/MQA 配置下 $H_k \leq H$ ）
- $d_k$ 是键/查询头维度（head size）， $d_v$ 是值头维度， $L_{\text{past}}$ 是历史序列长度
- $\cdot^T$ 表示张量在最后两个维度的转置操作， $\cdot$ 表示矩阵乘法（最后两个维度）
- $\exp(\cdot)$ 表示逐元素指数运算， $\sqrt{\cdot}$ 表示开平方运算
- $+$ 表示逐元素加法， $\cdot$ （缩放因子与分数的相乘）表示逐元素乘法
- $[:,a:b]$ 表示张量沿指定维度取 $a$ 到 $b$ 的切片（CUDA 内核中共享内存加载/存储时的索引操作）
### 参数说明
- **q** (torch.Tensor, 入参): 注意力查询张量，需位于 CUDA 设备且为连续张量
- **k** (torch.Tensor, 入参): 注意力键张量，需位于 CUDA 设备且为连续张量
- **v** (torch.Tensor, 入参): 注意力值张量，需位于 CUDA 设备且为连续张量
- **past_kv** (torch.Tensor, 入参/出参): 历史键值对缓存，计算中会更新该缓存，需位于 CUDA 设备且为连续张量
- **output** (torch.Tensor, 出参): 注意力计算输出张量，结果直接写入此处，需位于 CUDA 设备且为连续张量
- **slope_h** (float, 入参): 用于计算注意力权重缩放因子的参数
### 返回值
无返回值，变换结果直接写入输出张量中
### 约束与调用
- 所有张量必须部署在 CUDA 设备上
- 所有张量需为连续（contiguous）张量，否则会触发合法性检查失败
- 支持的数据类型：float16、bfloat16、float32
- 线程块大小固定为`THREADS_PER_BLOCK`（代码中定义为 128），网格大小需根据张量的 batch_size、维度动态计算
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
# 设置计算设备
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "lightning_attention_decode仅支持CUDA设备"
# 核心参数
bs = 2               
H = 16               
Hk = 8               
dk = 64              
dv = 64              
L_past = 10         
# 1. 构造输入张量
q = torch.randn(
    bs, H, 1, dk,
    dtype=torch.float32, device=device, requires_grad=False
)
k = torch.randn(
    bs, Hk, 1, dk,
    dtype=torch.float32, device=device, requires_grad=False
)
v = torch.randn(
    bs, Hk, 1, dv,
    dtype=torch.float32, device=device, requires_grad=False
)
past_kv = torch.randn(
    bs, Hk, L_past, dk + dv,
    dtype=torch.float32, device=device, requires_grad=False
)
output = torch.empty(
    bs, H, 1, dv,
    dtype=torch.float32, device=device, requires_grad=False
)
slope = torch.tensor(0.1, dtype=torch.float32, device=device)
new_kv = torch.empty(
    bs, Hk, L_past + 1, dk + dv,
    dtype=torch.float32, device=device, requires_grad=False
)
# 调用算子
torch.ops.sgl_kernel.lightning_attention_decode(
    q=q,
    k=k,
    v=v,
    past_kv=past_kv,
    slope=slope,
    output=output,
    new_kv=new_kv
)
# 输出结果
print("lightning_attention_decode computation completed")
print(f"Output shape: {output.shape}")
print(f"Updated new_kv shape: {new_kv.shape}")
```
## 98. merge_state
### 支持的产品型号
- Metax C500/C550
### 接口原型
```Python
def merge_state(
    prefix_output: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix_output: torch.Tensor,
    suffix_lse: torch.Tensor,
    output: Optional[torch.Tensor] = None,
    output_lse: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    pass
```
### 功能描述
merge_state 算子用于合并两个注意力计算阶段的中间状态（State），通常用于 FlashAttention 机制中的分块并行计算或解码阶段的状态更新。算子接收两组部分计算得到的 Output (Values) 和 LogSumExp (LSE) 数据，基于 LSE 进行加权归一化合并，生成最终的 Output 和更新后的 LSE。
操作逻辑：
算子接收前缀状态（Prefix）和后缀状态（Suffix），对每个 token 的每个 head 执行以下计算：
1. 计算全局最大 LSE： $max\_lse = \max (p\_lse, s\_lse)$
2. 计算归一化分母： $out\_se = \exp (p\_lse - max\_lse) + \exp (s\_lse - max\_lse)$
3. 更新 LSE： $out\_lse = \log (out\_se) + max\_lse$
4. 计算加权系数并合并 Output：

$$
    out = p\_out \cdot \frac{\exp(p\_lse - max\_lse)}{out\_se} + s\_out \cdot \frac{\exp(s\_lse - max\_lse)}{out\_se}
$$

**主要功能包括：**
- 基于 LogSumExp 的数值稳定性加权合并。
- 支持 In-place 操作（通过传入 output 张量）。
- 自动处理 padding 和 head 维度的对齐。
### 参数说明
- **prefix_output** (torch.Tensor, 入参): 前缀部分的 Output 张量，形状为 `[num_tokens, num_heads, head_size]`，数据类型推荐使用 bfloat16（根据报错信息推断，Float/Half 可能未注册）。
- **prefix_lse** (torch.Tensor, 入参): 前缀部分的 LogSumExp 张量，形状为 `[num_tokens, num_heads]`，数据类型通常为 float32。
- **suffix_output** (torch.Tensor, 入参): 后缀部分的 Output 张量，形状和数据类型与 `prefix_output` 相同。
- **suffix_lse** (torch.Tensor, 入参): 后缀部分的 LogSumExp 张量，形状和数据类型与 `prefix_lse` 相同。
- **output** (Optional[torch.Tensor], 出参): 用于存储合并结果的 Output 张量。如果为 None，则自动创建。
- **output_lse** (Optional[torch.Tensor], 出参): 用于存储合并结果的 LogSumExp 张量。如果为 None，则自动创建。
### 返回值
返回一个元组 `(output, output_lse)`：
- **output**: 合并后的 Output 张量。
- **output_lse**: 合并后的 LogSumExp 张量。
### 约束与调用
- 输入张量 `prefix_output` 和 `suffix_output` 的形状必须完全一致。
- `prefix_lse` 和 `suffix_lse` 的形状必须匹配 `[num_tokens, num_heads]`。
- 建议 Value 张量使用 `bfloat16`，LSE 张量使用 `float32`。
- 算子支持 CUDA 设备。
### 调用示例
```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
# 修复：Half 和 Float 均 dispatch 失败，切换为 bfloat16
DTYPE_VAL = torch.bfloat16
DTYPE_LSE = torch.float32
# 维度设置
NUM_TOKENS = 4
NUM_HEADS = 8
HEAD_SIZE = 128
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入 Tensors
# 模拟前缀状态
prefix_out = torch.randn(NUM_TOKENS, NUM_HEADS, HEAD_SIZE, dtype=DTYPE_VAL)
prefix_lse = torch.randn(NUM_TOKENS, NUM_HEADS, dtype=DTYPE_LSE)
# 模拟后缀状态
suffix_out = torch.randn(NUM_TOKENS, NUM_HEADS, HEAD_SIZE, dtype=DTYPE_VAL)
suffix_lse = torch.randn(NUM_TOKENS, NUM_HEADS, dtype=DTYPE_LSE)
# 2. 准备输出 Tensors (可选)
output = torch.empty_like(prefix_out)
output_lse = torch.empty_like(prefix_lse)
# 算子执行
print(f"Running merge_state with {DTYPE_VAL}...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 调用 ops
torch.ops.sgl_kernel.merge_state(
    prefix_out,
    prefix_lse,
    suffix_out,
    suffix_lse,
    output,
    output_lse
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
print("执行成功。")
print(f"Output Shape: {output.shape}")
print(f"Output LSE Shape: {output_lse.shape}")
print(f"Output Mean: {output.float().mean().item()}")
```
## 99. merge_state_v2
### 支持的产品型号
- Metax C500/C550
### 接口原型
```Python
def merge_state_v2(
    prefix_output: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix_output: torch.Tensor,
    suffix_lse: torch.Tensor,
    output: Optional[torch.Tensor] = None,
    output_lse: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    pass
```
### 功能描述
merge_state_v2 算子用于合并两个独立注意力计算阶段产生的中间状态（Value 和 LogSumExp）。该算子通常应用于 FlashAttention 的分块解码（Split-K Decoding）、投机采样（Speculative Decoding）中的 Cascade Attention 验证阶段，或者 chunked prefill 场景。它根据两组 LogSumExp (LSE) 的值计算归一化权重，将两组部分的 Output 合并为最终的 Output，并更新全局 LSE。
操作逻辑：
算子接收两组状态 $(V_a, S_a)$ 和 $(V_b, S_b)$ ，其中 $V$ 代表 Output， $S$ 代表 LSE。对每个 Head 的每个 Token 执行以下计算：
1. 计算最大 LSE： $m = \max (S_a, S_b)$
2. 计算归一化因子： $l = \exp (S_a - m) + \exp (S_b - m)$
3. 计算新的 LSE： $S_{new} = m + \log (l)$
4. 合并 Output：

$$
    V_{new} = \frac{V_a \cdot \exp(S_a - m) + V_b \cdot \exp(S_b - m)}{l}
$$

**主要功能包括**：
- 高效合并 FlashAttention 的中间结果。
- 保证数值稳定性的 LogSumExp 更新。
- 支持 In-place 操作以减少显存分配。
### 参数说明
- **prefix_output** (torch.Tensor, 入参): 第一部分（前缀）的 Output 张量，形状为 `[num_tokens, num_heads, head_size]`，数据类型支持 float16 或 bfloat16
- **prefix_lse** (torch.Tensor, 入参): 第一部分（前缀）的 LogSumExp 张量，形状为 `[num_tokens, num_heads]`，数据类型必须为 float32
- **suffix_output** (torch.Tensor, 入参): 第二部分（后缀）的 Output 张量，形状和数据类型与 `prefix_output` 相同
- **suffix_lse** (torch.Tensor, 入参): 第二部分（后缀）的 LogSumExp 张量，形状和数据类型与 `prefix_lse` 相同
- **output** (Optional[torch.Tensor], 出参): 用于存储合并结果的 Output 张量。如果为 None，算子将创建新张量或复用输入（取决于具体实现逻辑，通常建议显式传入或使用返回值）
- **output_lse** (Optional[torch.Tensor], 出参): 用于存储合并结果的 LSE 张量。如果为 None，算子将创建新张量
### 返回值
返回一个元组 `(output, output_lse)`，包含合并后的 Output 张量和 LogSumExp 张量
### 约束与调用
- 所有输入张量必须在 CUDA 设备上
- `prefix_output` 和 `suffix_output` 的形状必须完全一致
- `prefix_lse` 和 `suffix_lse` 的形状必须完全一致，且匹配 Output 的前两维
- LSE 张量必须连续（Contiguous）
- 推荐使用 `bfloat16` 作为 Value 的数据类型以获得最佳性能和精度平衡
### 调用示例
```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE_VAL = torch.bfloat16
DTYPE_LSE = torch.float32
# 维度设置
NUM_TOKENS = 64
NUM_HEADS = 8
HEAD_SIZE = 128
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入 Tensors
# 模拟前缀 Attention 结果
prefix_out = torch.randn(NUM_TOKENS, NUM_HEADS, HEAD_SIZE, dtype=DTYPE_VAL)
prefix_lse = torch.randn(NUM_TOKENS, NUM_HEADS, dtype=DTYPE_LSE)
# 模拟后缀 Attention 结果
suffix_out = torch.randn(NUM_TOKENS, NUM_HEADS, HEAD_SIZE, dtype=DTYPE_VAL)
suffix_lse = torch.randn(NUM_TOKENS, NUM_HEADS, dtype=DTYPE_LSE)
# 2. 准备输出 Tensors
output = torch.empty_like(prefix_out)
output_lse = torch.empty_like(prefix_lse)
# 算子执行
print(f"Running merge_state_v2...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops.sgl_kernel.merge_state_v2(
    prefix_out,
    prefix_lse,
    suffix_out,
    suffix_lse,
    output,
    output_lse
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
print("执行成功。")
print(f"Output Mean: {output.float().mean().item()}")
print(f"Output LSE Mean: {output_lse.mean().item()}")
```
## 100. fused_add_rmsnorm
### 支持的产品型号
- Metax C500/C550
### 接口原型
```Python
def fused_add_rmsnorm(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    enable_pdl: bool = False
) -> None:
    pass
```
### 功能描述
fused_add_rmsnorm 算子将残差连接（Residual Add）与 RMSNorm（Root Mean Square Normalization）操作融合为一个高效的内核。该操作通常用于 Transformer 架构的层级结构中，在每个子层（如 Attention 或 Feed Forward）之后应用。
操作逻辑：
1. 残差更新：首先将输入 input 与 residual 相加，结果直接原位更新到 residual 张量中。

$$
    residual \leftarrow input + residual
$$

2. RMSNorm：然后对更新后的 `residual` 进行 RMSNorm 操作。
- 计算均方根：

$$
        RMS(x) = \sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}
$$

- 归一化并缩放：

$$
        y = \frac{x}{RMS(x)} \cdot weight
$$

- 最终结果原位更新到 `input` 张量中。
**主要功能包括：**
- 融合 Add 和 RMSNorm 以减少显存访问次数。
- 支持 In-place 更新 residual，节省显存。
- 支持通过 `enable_pdl` 参数开启特定硬件优化。
### 参数说明
- **input** (torch.Tensor, 入参/出参): 输入张量，形状通常为 `[batch_size, seq_len, hidden_size]`。操作后存储 RMSNorm 的结果。数据类型推荐使用 bfloat16。
- **residual** (torch.Tensor, 入参/出参): 残差张量，形状与 `input` 相同。操作后存储 `input + residual` 的结果。数据类型与 `input` 一致。
- **weight** (torch.Tensor, 入参): RMSNorm 的权重参数，形状为 `[hidden_size]`。数据类型通常与 `input` 一致。
- **epsilon** (float, 入参): 数值稳定性常数，通常为 1e-6。
- **enable_pdl** (bool, 入参): 是否开启 PDL 优化，默认为 False。
### 返回值
无返回值（None）。结果直接写入 `input` 和 `residual` 张量。
### 约束与调用
- `input` 和 `residual` 的形状必须完全一致。
- `weight` 的大小必须匹配 `input` 的最后一维。
- 所有输入张量必须在 CUDA 设备上。
- 数据类型通常要求一致（如均为 bf16）。
- 建议输入张量是连续存储的。
### 调用示例
```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.bfloat16  # 使用 bfloat16 避免 Half dispatch 错误
HIDDEN_SIZE = 4096
NUM_TOKENS = 128
EPS = 1e-6
ENABLE_PDL = False
# 初始化
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 创建 Tensor
input_tensor = torch.randn(NUM_TOKENS, HIDDEN_SIZE, dtype=DTYPE)
residual_tensor = torch.randn(NUM_TOKENS, HIDDEN_SIZE, dtype=DTYPE)
weight = torch.ones(HIDDEN_SIZE, dtype=DTYPE)
# 备份
input_ref = input_tensor.clone()
residual_ref = residual_tensor.clone()
# 执行算子
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops.sgl_kernel.fused_add_rmsnorm(
    input_tensor,
    residual_tensor,
    weight,
    EPS,
    ENABLE_PDL
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
expected_residual = input_ref + residual_ref
diff_residual = (residual_tensor - expected_residual).abs().max()
# 手动计算 RMSNorm (转 float32 计算)
input_f32 = input_ref.to(torch.float32)
residual_f32 = residual_ref.to(torch.float32)
weight_f32 = weight.to(torch.float32)
expected_residual_f32 = input_f32 + residual_f32
rstd = torch.rsqrt(expected_residual_f32.pow(2).mean(-1, keepdim=True) + EPS)
expected_output = (expected_residual_f32 * rstd * weight_f32).to(DTYPE)
diff_output = (input_tensor - expected_output).abs().max()
print("执行成功。")
print(f"Residual Max Diff: {diff_residual.item()}")
print(f"Output Max Diff: {diff_output.item()}")
```