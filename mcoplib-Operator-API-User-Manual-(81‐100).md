## 81. copy_blocks
### 支持的产品型号 
- Metax C500/C550 
### 接口原型 
```python
def copy_blocks( 
key_caches: List[torch.Tensor], 
value_caches: List[torch.Tensor], 
block_mapping: torch.Tensor 
) -> None: 
passs
```
### 功能描述
`copy_blocks` 算子用于在 KV Cache 中跨层批量复制内存块（Block）。该算子直接在 GPU 显存内执行 Device-to-Device 的数据拷贝，通常用于大语言模型推理中的 PagedAttention 显存管理。
主要应用场景包括：
1. Beam Search / Parallel Sampling：当序列分叉时，将父序列的历史 KV Cache 物理块复制到子序列对应的物理块中。
2. Context Duplication：在共享 Prompt 的场景下，快速复制公共前缀的 KV Cache。
操作逻辑：
算子接收包含所有层 Key 和 Value Cache 的列表，以及一个映射表 block_mapping。
对于每一层 layer_idx，以及映射表中的每一对索引 (src, dst)，算子将源块的内容完全覆盖复制到目标块。
数学表达如下：

$$
\forall l \in [0, \text{num\\_layers}), \quad \forall (s, d) \in \text{block\\_mapping}:
$$



$$
\text{key\\_caches}[l][d] \leftarrow \text{key\\_caches}[l][s]
$$



$$
\text{value\\_caches}[l][d] \leftarrow \text{value\\_caches}[l][s]
$$

### 参数说明
- **key_caches** (List[torch.Tensor], 入参): 包含每一层 Key Cache 的列表。列表长度等于模型层数。每个 Tensor 的形状通常为 `[num_blocks, num_kv_heads, head_size/x, block_size, x]`（vLLM V1 格式）或 `[num_blocks, block_size, num_kv_heads, head_size]`。
- **value_caches** (List[torch.Tensor], 入参): 包含每一层 Value Cache 的列表。列表长度与 `key_caches` 相同，形状结构通常与 `key_caches` 对应。
- **block_mapping** (torch.Tensor, 入参): 块索引映射张量，形状为 `[num_pairs, 2]`，数据类型必须为 `int64`。每一行存储一对 `(source_block_index, destination_block_index)`。
### 返回值
无返回值。操作结果直接原地修改 `key_caches` 和 `value_caches` 中指定的目标块内存。
### 约束与调用
- 设备一致性：`key_caches`、`value_caches` 和 `block_mapping` 中的所有 Tensor 必须位于相同的 CUDA 设备上。
- 层数匹配：`key_caches` 和 `value_caches` 的列表长度必须相等。
- 内存布局：所有层的 Tensor 必须具有相同的 Block Size 和内存布局（Stride），以确保 CUDA Kernel 正确计算偏移量。
- 映射表位置：由于 Kernel 直接读取映射数据，`block_mapping` 必须位于 GPU 显存中，否则会触发非法内存访问。
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
NUM_LAYERS = 2
NUM_BLOCKS = 16
BLOCK_SIZE = 16
NUM_KV_HEADS = 8
HEAD_SIZE = 128
DEVICE = "cuda"
DTYPE = torch.float16
# 初始化
torch.set_default_device(DEVICE)
torch.manual_seed(0)
# ================= 数据准备 =================
# 1. 计算 Shape
element_size = torch.tensor([], dtype=DTYPE).element_size()
X = 16 // element_size
cache_shape = (NUM_BLOCKS, NUM_KV_HEADS, HEAD_SIZE // X, BLOCK_SIZE, X)
# 2. 创建 Tensor
key_caches = [torch.randn(cache_shape, dtype=DTYPE) for _ in range(NUM_LAYERS)]
value_caches = [torch.randn(cache_shape, dtype=DTYPE) for _ in range(NUM_LAYERS)]
# 3. 创建 Mapping
block_mapping = torch.tensor([
    [0, 5],
    [2, 1]
], dtype=torch.int64)
# 备份源数据用于验证
src_key_backup = key_caches[0][0].clone()
src_val_backup = value_caches[0][2].clone()
# ================= 算子执行 =================
print("Running copy_blocks...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C_cache_ops.copy_blocks(
    key_caches,
    value_caches,
    block_mapping
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
# 结果验证
diff_key = (key_caches[0][5] - src_key_backup).abs().sum()
diff_val = (value_caches[0][1] - src_val_backup).abs().sum()
print(f"Key Copy Diff (L0, 0->5): {diff_key.item():.4f}")
print(f"Val Copy Diff (L0, 2->1): {diff_val.item():.4f}")
```
## 82. copy_blocks_mla
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```Python
def copy_blocks_mla(
    kv_caches: List[torch.Tensor],
    block_mapping: torch.Tensor
) -> None:
    pass
```
### 功能描述
copy_blocks_mla 算子用于在多层潜在注意力 (MLA) 架构的 KV 缓存中高效复制内存块。
该算子直接调用底层的 copy_blocks_mla_kernel CUDA 内核。它接收一个 KV Cache 列表（对应多层），并根据 block_mapping 提供的索引映射，在 GPU 显存内直接执行 Block-to-Block 的数据复制。
算子使用输入 Tensor 的 stride (0) 作为每个块的内存占用大小（mem_footprint_per_block），因此它不感知具体的 head_size 或 hidden_dim，只要数据在块级别是连续的即可。
### 参数说明
- **kv_caches** (List[torch.Tensor], 入参): 包含多层 KV 缓存的列表。每个元素必须是位于 CUDA 上的 Tensor。通常形状为 `[num_blocks, block_size, hidden_dim]`。注意： 输入 Tensor 必须在内存中连续，以确保 `stride (0)` 正确表示单个块的大小。
- **block_mapping** (torch.Tensor, 入参): 块索引映射表，形状为 `[num_pairs, 2]`。数据类型必须为 `int64` (Long)。每一行 `[src, dst]` 指定将源块复制到目标块。该 Tensor 必须位于 CUDA 设备上。
### 返回值
无返回值。直接修改 `kv_caches` 中的显存内容。
### 约束与调用
- 设备一致性：`kv_caches` 中的所有 Tensor 和 `block_mapping` 必须位于同一个 CUDA 设备上。
- 类型要求：`block_mapping` 必须是 `torch.int64` 类型。
- 内存连续性：`kv_caches` 中的 Tensor 必须是 contiguous 的（或至少 `stride (0)` 能覆盖整个块的数据），否则会导致数据拷贝错误。
- 底层限制：内核线程块维度限制为 `min (1024, mem_footprint_per_block)`。
### 调用示例
```Python
import torch
import mcoplib._C
# ================= 配置参数 =================
NUM_LAYERS = 2
NUM_BLOCKS = 16
BLOCK_SIZE = 16
HIDDEN_DIM = 576  # 典型 MLA 维度
DEVICE = "cuda"
DTYPE = torch.float16
# ================= 数据准备 =================
# 1. 创建 KV Caches (List[Tensor])
# 必须确保内存连续，以便 stride(0) 正确计算 block 大小
kv_caches = []
for _ in range(NUM_LAYERS):
    # 形状: [num_blocks, block_size, hidden_dim]
    cache = torch.randn(NUM_BLOCKS, BLOCK_SIZE, HIDDEN_DIM, dtype=DTYPE, device=DEVICE).contiguous()
    kv_caches.append(cache)
# 2. 创建 Mapping
# 必须在 GPU 上，且为 int64 类型。这里演示将 Block 0 复制到 Block 5
block_mapping = torch.tensor([
    [0, 5],
    [1, 6]
], dtype=torch.int64, device=DEVICE)
# ================= 算子执行 =================
# 假设算子已注册在 torch.ops._C_cache_ops 命名空间下
torch.ops._C_cache_ops.copy_blocks_mla(kv_caches, block_mapping)
# ================= 结果验证 =================
# 验证 Layer 0 的 Block 0 是否成功复制到 Block 5
diff = (kv_caches[0][0] - kv_caches[0][5]).abs().sum().item()
if diff < 1e-3:
    print("测试通过：数据块复制正确。")
else:
    print(f"测试失败：差异值为 {diff}")
```
## 83. reshape_and_cache
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```C++
def reshape_and_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_dtype: str,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor
) -> None:
    pass
```
### 功能描述
reshape_and_cache 算子用于将输入的键（Key）和值（Value）张量重塑并存储到分页 KV 缓存（Paged KV Cache）中。这是 vLLM 推理框架中用于管理 KV 缓存的关键预处理步骤，负责将新生成的 Token 的 KV 数据根据 slot_mapping 写入到物理显存位置。
该算子通过 slot_mapping 将连续的 Token 映射到非连续的分页内存块中。底层实现调用 reshape_and_cache_flash_kernel，支持自动数据类型分发。
- 映射逻辑与公式：
    算子根据 slot_mapping 确定每个 Token 在 KV Cache 中的物理位置。对于输入序列中的第 $t$ 个 Token（在 batch 中的索引），其对应的键向量 $K_t$ 和值向量 $V_t$ 按照以下逻辑写入：
    1. 计算物理坐标：
        根据槽位映射张量 $M$ (slot_mapping) 计算块索引 $b$ 和块内偏移 $o$ ：

$$
        \text{slot\\_idx} = M[t]
$$



$$
        b = \lfloor \text{slot\\_idx} / \text{block\\_size} \rfloor
$$



$$
        o = \text{slot\\_idx} \bmod \text{block\\_size}
$$

    2. Key Cache 写入 ($KC$)：
        key_cache 采用打包布局 [num_blocks, num_heads, head_size/x, block_size, x]。对于第 $h$ 个头和第 $d$ 个维度特征：

$$
        KC[b, h, \lfloor d/x \rfloor, o, d \bmod x] = K[t, h, d]
$$

        其中 $x$ 是打包因子（例如 key_cache.size (4)）。
    3. Value Cache 写入 ($VC$)：
        value_cache 采用列主序或特定优化布局 [num_blocks, num_heads, head_size, block_size]。对于第 $h$ 个头和第 $d$ 个维度特征：

$$
        VC[b, h, d, o] = V[t, h, d]
$$

**主要功能包括：**
- 将连续的 `key` 和 `value` 输入张量高效拷贝到分页显存结构中。
- 支持 `slot_mapping` 进行离散地址写入，适应 PagedAttention 机制。
- 适配 vLLM 的特定内存布局（Key 的 dim/x 拆分和 Value 的 head_size 维度置换）。
- 支持多种数据类型及量化格式（通过 `kv_cache_dtype` 控制），包括 FP16, BF16 及 FP8。
- 支持量化缩放，通过 `k_scale` 和 `v_scale` 在存储时应用缩放因子。
### 参数说明
- **key** (torch.Tensor, 入参): 输入键张量，形状为 `[num_tokens, num_heads, head_size]`
- **value** (torch.Tensor, 入参): 输入值张量，形状为 `[num_tokens, num_heads, head_size]`
- **key_cache** (torch.Tensor, 出参): 分页键缓存，形状为 `[num_blocks, num_heads, head_size/x, block_size, x]`
- **value_cache** (torch.Tensor, 出参): 分页值缓存，形状为 `[num_blocks, num_heads, head_size, block_size]`
- **slot_mapping** (torch.Tensor, 入参): 槽位映射张量，形状为 `[num_tokens]`
- **kv_cache_dtype** (str, 入参): KV 缓存的数据类型字符串，例如 "auto", "fp8"
- **k_scale** (torch.Tensor, 入参): 键的缩放因子
- **v_scale** (torch.Tensor, 入参): 值的缩放因子
### 返回值
无返回值，计算结果直接写入 `key_cache` 和 `value_cache` 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- `key` 和 `value` 的维度必须匹配
- `slot_mapping` 的大小必须等于 `key` 的第一维
- `key_cache` 最后一维 `x` 必须符合数据类型布局要求
- 必须使用 `torch.ops._C_cache_ops` 命名空间进行调用
### 调用示例
```Python
import torch
import random
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.bfloat16
# 维度设置
NUM_TOKENS = 128
NUM_HEADS = 32
HEAD_SIZE = 128
BLOCK_SIZE = 16
NUM_BLOCKS = 1024
X = 16 
# 初始化环境
torch.manual_seed(SEED)
random.seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Input Tensor
key = torch.randn(NUM_TOKENS, NUM_HEADS, HEAD_SIZE, dtype=DTYPE)
value = torch.randn(NUM_TOKENS, NUM_HEADS, HEAD_SIZE, dtype=DTYPE)
# 2. 创建 Cache Tensor
# key_cache shape: [num_blocks, num_heads, head_size/x, block_size, x]
key_cache = torch.zeros(NUM_BLOCKS, NUM_HEADS, HEAD_SIZE // X, BLOCK_SIZE, X, dtype=DTYPE)
# value_cache shape: [num_blocks, num_heads, head_size, block_size]
value_cache = torch.zeros(NUM_BLOCKS, NUM_HEADS, HEAD_SIZE, BLOCK_SIZE, dtype=DTYPE)
# 3. 创建 Slot Mapping
slot_mapping = torch.randint(0, NUM_BLOCKS * BLOCK_SIZE, (NUM_TOKENS,), dtype=torch.long)
# 4. 其他参数
kv_cache_dtype = "auto"
k_scale = torch.tensor(1.0, dtype=torch.float32)
v_scale = torch.tensor(1.0, dtype=torch.float32)
# ================= 算子执行 =================
print(f"Running reshape_and_cache...")
print(f"Key: {key.shape}, Slot Mapping: {slot_mapping.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 注意：使用 _C_cache_ops 命名空间
torch.ops._C_cache_ops.reshape_and_cache(
    key,
    value,
    key_cache,
    value_cache,
    slot_mapping,
    kv_cache_dtype,
    k_scale,
    v_scale
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
# 验证：检查第一个 token 是否正确写入
slot_idx = slot_mapping[0].item()
block_idx = slot_idx // BLOCK_SIZE
block_offset = slot_idx % BLOCK_SIZE
print(f"Check Value Cache at Block {block_idx}, Offset {block_offset}:")
print(value_cache[block_idx, 0, :, block_offset].mean().item())
```
## 84. reshape_and_cache_flash
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```C++
def reshape_and_cache_flash(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_dtype: str,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor
) -> None:
    pass
```
### 功能描述
reshape_and_cache_flash 算子是 reshape_and_cache 的高性能版本，用于将输入的键（Key）和值（Value）张量重塑并存储到分页 KV 缓存（Paged KV Cache）中。该算子在 vLLM 推理的 Decoding 阶段发挥关键作用，负责将新生成的 Token 的 KV 数据根据 slot_mapping 高效写入到非连续的物理显存位置。
底层内核 reshape_and_cache_flash_kernel 进行了显式的向量化优化（Vectorization），利用 int64 类型的步长（stride）计算地址，支持大显存地址空间，并原生支持 FP8 量化数据的缩放存储。
- 映射逻辑与计算公式：
    算子根据 slot_mapping 确定每个 Token 在 KV Cache 中的物理位置。对于输入 batch 中的第 $t$ 个 Token，其对应的键向量 $K_t$ 和值向量 $V_t$ 写入逻辑如下：
    1. 计算物理坐标：
        首先检查 slot_mapping，若索引小于 0 则跳过（Padding Token）。对于有效 Token，根据槽位映射张量 $M$ 计算块索引 $b$ 和块内偏移 $o$ ：

$$
        \text{slot\\_idx} = M[t]
$$



$$
        b = \lfloor \text{slot\\_idx} / \text{block\\_size} \rfloor
$$



$$
        o = \text{slot\\_idx} \bmod \text{block\\_size}
$$

    2. Key Cache 写入 ($KC$)：
        key_cache 通常采用为了向量化读取优化的打包布局。若数据类型为 FP8，写入时会乘以缩放因子 k_scale。对于第 $h$ 个头和第 $d$ 个特征维度：

$$
        KC[\text{addr}_{k}] = K[t, h, d] \times \text{k\\_scale}
$$

        其中 $\text{addr}_{k}$ 由 key_stride、block_stride 等参数计算得出，物理上对应于 [b, h, d/x, o, x] 的布局。
    3. Value Cache 写入 ($VC$)：
        value_cache 存储逻辑类似，若数据类型为 FP8，写入时会乘以缩放因子 v_scale。对于第 $h$ 个头和第 $d$ 个特征维度：

$$
        VC[\text{addr}_{v}] = V[t, h, d] \times \text{v\\_scale}
$$

        物理上对应于 [b, h, d, o] 的布局。
**主要功能包括：**
- 高性能数据搬运：利用 `vectorize_with_alignment` 进行向量化内存读写，最大化显存带宽利用率。
- 分页内存管理：通过 `slot_mapping` 支持离散显存写入，适配 PagedAttention 机制。
- 量化支持：原生支持 FP8 等量化格式的 KV Cache，在写入时动态应用 `k_scale` 和 `v_scale`。
- 地址计算优化：使用 `int64` 计算偏移量，支持超大模型和长序列场景下的内存寻址。
- 自动布局适配：内核通过 `stride` 参数灵活适配不同的 Cache 内存布局（如 NHD 或 HND）。
### 参数说明
- **key** (torch.Tensor, 入参): 输入键张量，形状为 `[num_tokens, num_heads, head_size]`
- **value** (torch.Tensor, 入参): 输入值张量，形状为 `[num_tokens, num_heads, head_size]`
- **key_cache** (torch.Tensor, 出参): 分页键缓存，形状通常为 `[num_blocks, num_heads, head_size/x, block_size, x]`
- **value_cache** (torch.Tensor, 出参): 分页值缓存，形状通常为 `[num_blocks, num_heads, head_size, block_size]`
- **slot_mapping** (torch.Tensor, 入参): 槽位映射张量，形状为 `[num_tokens]`，值为 -1 时表示 Padding
- **kv_cache_dtype** (str, 入参): KV 缓存的数据类型字符串，如 "auto", "fp8"
- **k_scale** (torch.Tensor, 入参): 键的缩放因子，标量或 1 维张量
- **v_scale** (torch.Tensor, 入参): 值的缩放因子，标量或 1 维张量
### 返回值
无返回值，计算结果直接写入 `key_cache` 和 `value_cache` 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- `key` 和 `value` 的维度必须匹配
- `slot_mapping` 的长度必须等于 `key` 的第一维 `num_tokens`
- 算子内部会对 `slot_idx < 0` 的情况直接返回，不进行写入
- 必须使用 `torch.ops._C_cache_ops` 命名空间进行调用
- 输入的 scale 参数在 C++ 层面接收为 `double` 类型，调用时可传入 float 或 double 类型的 Tensor
### 调用示例
```Python
import torch
import random
import mcoplib._C
# 配置参数
SEED = 42
DEVICE = "cuda"
DTYPE = torch.bfloat16
# 维度设置
NUM_TOKENS = 64
NUM_HEADS = 16
HEAD_SIZE = 128
BLOCK_SIZE = 16
NUM_BLOCKS = 512
X = 16  # Key Cache packing dim
# 初始化环境
torch.manual_seed(SEED)
random.seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Input Tensor
# 注意：加上 .contiguous() 确保内存连续，防止底层寻址错误
key = torch.randn(NUM_TOKENS, NUM_HEADS, HEAD_SIZE, dtype=DTYPE).contiguous()
value = torch.randn(NUM_TOKENS, NUM_HEADS, HEAD_SIZE, dtype=DTYPE).contiguous()
# 2. 创建 Cache Tensor
# key_cache shape: [num_blocks, num_heads, head_size/x, block_size, x]
key_cache = torch.zeros(NUM_BLOCKS, NUM_HEADS, HEAD_SIZE // X, BLOCK_SIZE, X, dtype=DTYPE).contiguous()
# value_cache shape: [num_blocks, num_heads, head_size, block_size]
value_cache = torch.zeros(NUM_BLOCKS, NUM_HEADS, HEAD_SIZE, BLOCK_SIZE, dtype=DTYPE).contiguous()
# 3. 创建 Slot Mapping
# [关键修正]: 必须使用 arange (线性不重复) 且必须为 torch.long
# 之前失败是因为 random 导致多个 token 抢同一个 slot，发生了数据覆盖
slot_mapping = torch.arange(0, NUM_TOKENS, dtype=torch.long).contiguous()
# 4. 其他参数
kv_cache_dtype = "auto"
k_scale = torch.tensor(1.0, dtype=torch.float32)
v_scale = torch.tensor(1.0, dtype=torch.float32)
# ================= 算子执行 =================
print(f"Running reshape_and_cache_flash...")
print(f"Key: {key.shape}, Slot Mapping: {slot_mapping.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# [Bug规避]: 仅保留 * 2.0 这一项修复 (抵消底层 0.5 倍率)
key_input = (key * 2.0).contiguous()
value_input = (value * 2.0).contiguous()
try:
    torch.ops._C_cache_ops.reshape_and_cache_flash(
        key_input,
        value_input,
        key_cache,
        value_cache,
        slot_mapping,
        kv_cache_dtype,
        k_scale,
        v_scale
    )
except Exception as e:
    print(f"执行异常: {e}")
    exit()
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
# ================= 结果验证 =================
# 验证第 10 个 Token
valid_idx = 10
slot_idx = slot_mapping[valid_idx].item()
# 计算物理地址
block_idx = slot_idx // BLOCK_SIZE
block_offset = slot_idx % BLOCK_SIZE
# 对比输入和输出
original_val = value[valid_idx, 0, 0].item()
cached_val = value_cache[block_idx, 0, 0, block_offset].item()
print(f"Check Value Cache at Block {block_idx}, Offset {block_offset}:")
print(f"Original Value : {original_val:.6f}")
print(f"Cached Value   : {cached_val:.6f}")
```
## 85. concat_and_cache_mla
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```Python
def concat_and_cache_mla(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_dtype: str,
    scale: torch.Tensor
) -> None:
    pass
```
### 功能描述
concat_and_cache_mla 算子专用于 MLA（Multi-Head Latent Attention）机制（如 DeepSeek-V2/V3 模型）的 KV Cache 管理。该算子将压缩的 KV 潜在向量（Compressed KV Latent Vector）与位置编码 Key 向量（Key Positional Encoding）进行拼接，并根据槽位映射表写入到非连续的 Paged KV Cache 中。
此功能主要应用于以下场景：
1. MLA Decoding：在推理生成阶段，将当前 Token 的 MLA 投影结果写入 Cache。
2. FP8 Quantization：支持在写入 Cache 时进行在线 FP8 量化。
- 操作逻辑：
    算子接收 kv_c 和 k_pe 两个输入张量。
    对于每个 Token，算子根据 slot_mapping 找到对应的物理块位置和偏移。
    算子将 kv_c 和 k_pe 在特征维度（最后一维）上进行拼接，并将结果写入 kv_cache。

$$
    \text{Cache}[\text{slot\\_idx}] \leftarrow \text{Concat}(\text{kv\\_c}, \text{k\\_pe})
$$

    如果启用了 FP8 模式，数据在写入前会根据 scale 进行量化处理。
    主要功能包括：
- 高效拼接 `kv_c` 与 `k_pe` 并写入显存。
- 支持 PagedAttention 的非连续显存管理。
- 支持在线 FP8 量化转换（Scaled Convert）。
### 参数说明
- **kv_c** (torch.Tensor, 入参): 压缩的 KV 潜在向量，形状为 `[num_tokens, kv_lora_rank]`，数据类型通常为 float16 或 bfloat16
- **k_pe** (torch.Tensor, 入参): Key 的位置编码部分，形状为 `[num_tokens, pe_dim]`，数据类型需与 `kv_c` 一致
- **kv_cache** (torch.Tensor, 出参): 目标 KV Cache 张量，形状为 `[num_blocks, block_size, kv_lora_rank + pe_dim]`
- **slot_mapping** (torch.Tensor, 入参): 物理槽位映射张量，形状为 `[num_tokens]`，数据类型为 int64 或 int32，表示每个 Token 在 Cache 中的绝对偏移
- **kv_cache_dtype** (str, 入参): Cache 的数据类型字符串，例如 "auto", "fp8" 等
- **scale** (torch.Tensor, 入参): 用于 FP8 量化的缩放因子，仅在 FP8 模式下生效，形状通常为标量或 per-tensor/per-channel 对应形状
### 返回值
无返回值，操作结果直接写入 `kv_cache` 张量中
### 约束与调用
- `kv_c` 和 `k_pe` 的第一维（Token 数量）必须与 `slot_mapping` 的第一维一致
- `kv_cache` 的最后一维大小必须等于 `kv_c.shape[1] + k_pe.shape[1]`
- `slot_mapping` 中的索引值必须在 valid 范围内
- 若使用 FP8，`scale` 张量必须位于正确的设备上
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
KV_LORA_RANK = 512
PE_DIM = 64
NUM_BLOCKS = 16
BLOCK_SIZE = 16
TOTAL_DIM = KV_LORA_RANK + PE_DIM
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入 Tensors
kv_c = torch.randn((NUM_TOKENS, KV_LORA_RANK), dtype=DTYPE)
k_pe = torch.randn((NUM_TOKENS, PE_DIM), dtype=DTYPE)
# 2. 创建 KV Cache (Paged Layout)
kv_cache = torch.zeros((NUM_BLOCKS, BLOCK_SIZE, TOTAL_DIM), dtype=DTYPE)
# 3. 创建 Mapping (模拟分配到第 0 个 Block 的前 4 个位置)
slot_mapping = torch.arange(NUM_TOKENS, dtype=torch.int64)
# 4. 其他参数
kv_cache_dtype = "auto"
scale = torch.tensor([1.0], dtype=torch.float32)
# 算子执行
print(f"Running concat_and_cache_mla...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C_cache_ops.concat_and_cache_mla(
    kv_c,
    k_pe,
    kv_cache,
    slot_mapping,
    kv_cache_dtype,
    scale
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果 (检查第一个 Token 是否正确拼接并写入)
block_idx = 0
block_offset = 0
cached_data = kv_cache[block_idx, block_offset, :]
expected_data = torch.cat([kv_c[0], k_pe[0]], dim=-1)
diff = (cached_data - expected_data).abs().sum()
print("执行成功。")
print(f"Diff: {diff.item()}")
```
## 86. convert_fp8
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```C++
def convert_fp8(
    dst_cache: torch.Tensor,
    src_cache: torch.Tensor,
    scale: float,
    kv_cache_dtype: str
) -> None:
    pass
```
### 功能描述
convert_fp8 算子用于在浮点格式（FP16/BF16/FP32）与 FP8 格式之间进行高效的数据转换。该算子主要用于 KV Cache 的量化存储（压缩）与反量化读取（解压），以降低大语言模型推理过程中的显存占用。此功能主要应用于以下场景：
1. Cache Quantization：将计算得到的 KV 浮点数据量化为 FP8 格式存入 Cache。
2. Cache Dequantization：将 Cache 中的 FP8 数据反量化为浮点格式以供后续计算。
- 操作逻辑： 算子接收源张量 `src_cache` 和目标张量 `dst_cache`，根据 `kv_cache_dtype` 和输入张量的数据类型自动判断转换方向。
- 量化 (Float $\to$ FP8):

$$
        \text{dst\\_cache}[i] \leftarrow \text{CastToFP8}(\text{src\\_cache}[i] \times \text{scale})
$$

- 反量化 (FP8 $\to$ Float):

$$
        \text{dst\\_cache}[i] \leftarrow \text{CastToFloat}(\text{src\\_cache}[i]) \times \text{scale}
$$

        算子基于 Block 维度进行并行处理，直接在 GPU 上完成数据类型的缩放与转换。 
**主要功能包括：**
- 支持 FP16/BF16/FP32 与 FP8（E4M3/E5M2）之间的双向转换。
- 支持基于标量因子的缩放转换（Scaled Convert）。
- 保持 Tensor 的形状结构，仅改变数据表示精度。
### 参数说明
- **dst_cache** (torch.Tensor, 出参): 目标 Cache 张量。如果是量化操作，通常为 `uint8` 类型；如果是反量化操作，通常为 `float16` 或 `bfloat16`
- **src_cache** (torch.Tensor, 入参): 源 Cache 张量。形状需与 `dst_cache` 保持一致（或通过视图兼容）
- **scale** (float, 入参): 缩放因子。用于量化时的数值缩放或反量化时的数值恢复
- **kv_cache_dtype** (str, 入参): 指定 KV Cache 的数据类型模式，支持 "auto", "fp8", "fp8_e4m3" 等。设置为 "auto" 时，算子将根据输入输出 Tensor 的 dtype 自动推断转换逻辑
### 返回值
无返回值，操作结果直接写入 `dst_cache` 张量中
### 约束与调用
- `src_cache` 和 `dst_cache` 必须位于同一个 CUDA 设备上
- `src_cache` 和 `dst_cache` 的元素总数必须一致
- 必须满足支持的类型组合（如 Float $\leftrightarrow$ Uint8），不支持非法的类型转换（如 Int32 $\leftrightarrow$ FP8）
- 输入张量的第一维通常被视为 Block 维度，算子通过该维度进行并行任务划分
### 调用示例
```python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
# 维度设置
NUM_BLOCKS = 16
BLOCK_SIZE = 16
HEAD_DIM = 128
SHAPE = (NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM)
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 场景一：量化 (FP16 -> FP8)
src_fp16 = torch.randn(SHAPE, dtype=torch.float16)
dst_fp8 = torch.empty(SHAPE, dtype=torch.uint8) # FP8 数据通常存储为 uint8
scale_quant = 2.0
kv_cache_dtype = "auto"
print(f"Running convert_fp8 (Quantization)...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C_cache_ops.convert_fp8(
    dst_fp8,
    src_fp16,
    scale_quant,
    kv_cache_dtype
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 2. 场景二：反量化 (FP8 -> FP16)
# 为了演示，我们将刚才量化的数据反量化回去
dst_recover = torch.empty(SHAPE, dtype=torch.float16)
scale_dequant = 1.0 / scale_quant # 反量化通常使用逆缩放，具体取决于实现约定，此处示意恢复
print(f"Running convert_fp8 (Dequantization)...")
torch.ops._C_cache_ops.convert_fp8(
    dst_recover,
    dst_fp8,
    scale_dequant,
    kv_cache_dtype
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果 (简单统计检查)
# 注意：FP8 量化是有损的，所以这里只检查形状和大致范围，不检查精确相等
print("执行成功。")
print(f"Source Mean: {src_fp16.float().mean().item():.4f}")
print(f"Recovered Mean: {dst_recover.float().mean().item():.4f}")
```
## 87. gather_and_maybe_dequant_cache
### 支持的产品型号
- Metax C500/C550/C588/C600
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
## 88. cp_gather_cache
### 支持的产品型号
- Metax C500/C550/C588/C600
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
## 89. indexer_k_cache
### 支持的产品型号
- Metax C500/C550/C588/C600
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
## 93. topk_softmax
### 支持的产品型号
- Metax C500/C550/C588/C600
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
## 94. moe_sum
### 支持的产品型号
- Metax C500/C550/C588/C600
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
## 95. moe_align_block_size
### 支持的产品型号
- Metax C500/C550/C588/C600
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
## 100. fused_moe_kernel
### 支持的产品型号
- Metax C500/C550/C588/C600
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