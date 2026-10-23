## 141. transfer_kv_all_layer_direct_lf_pf

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```cpp
def transfer_kv_all_layer_direct_lf_pf(
    src_ptrs: List[torch.Tensor],
    dst_ptrs: List[torch.Tensor],
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    page_size: int
) -> None
```

### 功能描述

该算子是 `transfer_kv_page_first_direct_impl` 的特化封装版本，专门用于执行 **Layer First 到 Page First (LF to PF)** 的数据布局转换与传输。
具体逻辑如下：

1. **调用路径**：内部直接调用了 `transfer_kv_page_first_direct_impl<true>(..., 0, page_size)`，其中模板参数 `true` 激活了 `IsLf2Pf`（Layer First to Page First）的代码分支。
2. **核心逻辑**：

 - **MLA 判断**：通过检查 `dst_ptrs.size () == 1` 来判断是否为 MLA（Multi-Head Latent Attention）模式。
 - **层数计算**：如果是 MLA，层数等于 `src_ptrs.size ()`；否则等于 `src_ptrs.size () / 2`（暗示非 MLA 模式下 src 包含 K 和 V 两部分层数据）。
 - **遍历与传输**：
 - 算子遍历所有页（Pages）和层（Layers）。
 - 从 CPU 端的索引张量中获取源索引和目标索引。
 - **K Cache 传输**：将 `src_ptrs[j]`（Layer First）的数据传输到 `dst_ptrs[0]`（Page First，通过 `. select` 选定层）中。
 - **V Cache 传输**（非 MLA 模式）：将 `src_ptrs[j + num_layers]` 的数据传输到 `dst_ptrs[1]` 中。
- 计算公式：

$$
  \text{dst\\_ptrs}[j][\text{d\\_index} + t] = \text{src\\_ptrs}[j][\text{s\\_index} + t], \quad t \in [0, \text{page\\_size})
$$

  其中页批次的索引计算规则：

$$
  \begin{cases}
  \text{s\\_index} = \frac{\text{src\\_indices}[i \times \text{page\\_size}]}{\text{page\\_size}} \\
  \text{d\\_index} = \frac{\text{dst\\_indices}[i \times \text{page\\_size} + \text{num\\_layers} \times \text{page\\_size}]}{\text{page\\_size}} \\
  \text{num\\_pages} = \frac{\text{src\\_indices.numel()}}{\text{page\\_size}}
  \end{cases}
$$

  算子执行前的合法性约束：

$$
  \begin{cases}
  \text{src\\_indices.numel()} = \text{dst\\_indices.numel()} \\
  \text{page\\_size} > 0 \\
  \text{src\\_indices.numel()} \% \text{page\\_size} = 0
  \end{cases}
$$

  各变量的维度与含义：

- $\text{src\\_ptrs} \in \mathbb{List}[\mathbb{T}^{*}]$ ：所有层的源 KV 缓存张量列表，每个张量为对应层的 KV 数据，数据类型为 $\mathbb{T}$
- $\text{dst\\_ptrs} \in \mathbb{List}[\mathbb{T}^{*}]$ ：所有层的目标 KV 缓存张量列表，维度、数据类型与 $\text{src\\_ptrs}$ 一致，用于接收传输后的数据
- $\text{src\\_indices} \in \mathbb{Z}^{\text{src\\_indices.numel ()}}$ ：源 KV 缓存的位置索引张量，元素为整数类型，用于定位源数据位置
- $\text{dst\\_indices} \in \mathbb{Z}^{\text{dst\\_indices.numel ()}}$ ：目标 KV 缓存的位置索引张量，元素为整数类型，用于定位目标存储位置
- $\text{page\\_size} \in \mathbb{Z}^+$ ：批量处理的页大小，为正整数
- $\text{num\\_pages} \in \mathbb{Z}^+$ ：页批次的总数量，满足 $\text{num\\_pages} = \frac{\text{src\\_indices.numel ()}}{\text{page\\_size}}$
- $\text{num\\_layers} \in \mathbb{Z}^+$ ：KV 缓存的层数，满足 $\text{num\\_layers} = \frac{\text{src\\_ptrs.size ()}}{2}$ （由代码中`src_ptrs.size () / 2`推导）
- $i$ ：页批次的遍历索引，范围为 $0 \leq i < \text{num\\_pages}$
- $j$ ：KV 层的遍历索引，范围为 $0 \leq j < \text{num\\_layers}$
- $\text{s\\_index} \in \mathbb{Z}$ ：当前页批次在源 KV 缓存中的起始位置（按页划分后的索引）
- $\text{d\\_index} \in \mathbb{Z}$ ：当前页批次在目标 KV 缓存中的起始位置（按页划分后的索引）
- $t$ ：当前页批次内的 token 偏移量，范围为 $0 \leq t < \text{page\\_size}$

### 参数说明

- **src_ptrs** (const std::vector<at::Tensor>&, 入参): 源 KV Cache 张量列表（Layer First 布局，通常每个元素代表一层）
- **dst_ptrs** (std::vector<at::Tensor>, 入参/出参): 目标 KV Cache 张量列表（Page First 布局，通常包含 K 和 V 的张量）
- **src_indices** (const at::Tensor&, 入参): 源数据的页索引张量
- **dst_indices** (const at::Tensor&, 入参): 目标数据的页索引张量
- **page_size** (int64_t, 入参): 页大小，用于计算页数和校验索引

### 返回值

- 无返回值 (void)。计算结果直接写入 `dst_ptrs` 指向的内存中

### 约束与调用

- 底层校验（继承自实现函数）：
- `src_indices` 和 `dst_indices` 的元素数量必须相等
- `page_size` 必须大于 0
- `src_indices` 的元素总数必须能被 `page_size` 整除
- 输入输出布局假设：
- 源数据 (`src_ptrs`) 被假定为按层分开的 Vector 结构（Layer First）
- 目标数据 (`dst_ptrs`) 被假定为紧凑的 Tensor 结构，通过 `select` 操作访问特定层（Page First）
- 参数传递：调用底层实现时，`layer_id` 被硬编码为 `0`

### 调用示例

```python
import torch
import mcoplib.sgl_kernel
# 设置计算设备
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "此算子仅支持CUDA设备"
# 核心参数
num_layers = 2
page_size = 16
head_dim = 64
num_heads = 8
total_pages = 100
# total_tokens = total_pages * page_size (这个变量在定义dst时暂时用不到)
# 1. 构造 KV Cache
# === Source: Layer First (LF) ===
# 保持之前的扁平化处理，因为读取时是按 Token 索引读取的
src_layers = []
for _ in range(num_layers):
    s = torch.randn(total_pages, num_heads, page_size, head_dim, dtype=torch.float16, device=device)
    src_layers.append(s)
# [Total_Tokens, Num_Heads, Head_Dim]
src_layers_flat = [t.view(-1, num_heads, head_dim) for t in src_layers]
# === Destination: Page First (PF) / Fused ===
# 【关键修改】必须定义为 5D 张量，显式包含 Page_Size 维度
# 结构: [Total_Pages, Num_Layers, Page_Size, Num_Heads, Head_Dim]
dst_fused = torch.zeros(
    total_pages, num_layers, page_size, num_heads, head_dim,
    dtype=torch.float16, device=device
)
# 算子要求 dst_ptrs 是 vector<Tensor>
dst_ptrs = [dst_fused]
# 2. 构造索引 (Indices)
# 示例：Source Page 5 -> Dest Page 10
src_page_ids = [5, 6]
dst_page_ids = [10, 11]
src_indices_list = []
dst_indices_list = []
for s_id, d_id in zip(src_page_ids, dst_page_ids):
    # 生成 Token 级索引
    src_indices_list.append(torch.arange(s_id * page_size, (s_id + 1) * page_size, device=device))
    dst_indices_list.append(torch.arange(d_id * page_size, (d_id + 1) * page_size, device=device))
src_indices = torch.cat(src_indices_list).to(dtype=torch.int64)
dst_indices = torch.cat(dst_indices_list).to(dtype=torch.int64)
# 3. 调用算子
# C++签名: transfer_kv_all_layer_direct_lf_pf(src_ptrs, dst_ptrs, src_indices, dst_indices, page_size)
torch.ops.sgl_kernel.transfer_kv_all_layer_direct_lf_pf(
    src_layers_flat,
    dst_ptrs,
    src_indices,
    dst_indices,
    page_size
)
print("transfer_kv_all_layer_direct_lf_pf computation completed")
#  打印维度信息 
print("\n=== Tensor Dimensions Info ===")
print(f"Source Layer 0 Shape (Flat):   {src_layers_flat[0].shape}")
# 这里的 shape 应该是 5 维的
print(f"Dest Fused Tensor Shape:       {dst_fused.shape}") 
print(f"Source Indices Shape:          {src_indices.shape}")
```
## 142. store_kv_cache

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```python
def store_kv_cache(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out_loc: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor
) -> None
```

### 功能描述

store_kv_cache 算子用于将输入的 Key (k) 和 Value (v) 张量根据给定的索引位置 (out_loc) 存储到预分配的 KV 缓存（k_cache 和 v_cache）中。该算子通过 CUDA kernel 并行处理内存拷贝，支持高效的非连续缓存更新，是 LLM 推理框架中处理 KV Cache 动态存储的核心操作。

- 计算公式：
	对于键缓存与输入键张量的元素，满足：

$$
  \text{k\\_cache}[b, \text{out\\_loc}[b] + s, h, c] = \text{k}[b, s, h, c]
$$

  对于值缓存与输入值张量的元素，满足：

$$
  \text{v\\_cache}[b, \text{out\\_loc}[b] + s, h, c] = \text{v}[b, s, h, c]
$$

  各变量的维度与含义：

- $\text{k\\_cache} \in \mathbb{T}^{M \times L \times H \times C}$ ：键缓存张量，数据类型为 $\mathbb{T}$ ，维度为[batch 数, 缓存最大序列长度, 注意力头数, 单头维度]
- $\text{v\\_cache} \in \mathbb{T}^{M \times L \times H \times C}$ ：值缓存张量，数据类型与 $\text{k\\_cache}$ 一致，维度与 $\text{k\\_cache}$ 相同
- $\text{out\\_loc} \in \mathbb{Z}^M$ ：每个 batch 在缓存中的起始序列位置张量，维度为[batch 数]
- $\text{k} \in \mathbb{T}^{M \times S \times H \times C}$ ：输入键张量，数据类型与 $\text{k\\_cache}$ 一致，维度为[batch 数, 当前序列长度, 注意力头数, 单头维度]
- $\text{v} \in \mathbb{T}^{M \times S \times H \times C}$ ：输入值张量，数据类型与 $\text{v\\_cache}$ 一致，维度与 $\text{k}$ 相同
- $b$ ：batch 索引，范围为 $0 \leq b < M$
- $s$ ：当前序列的步索引，范围为 $0 \leq s < S$
- $h$ ：注意力头索引，范围为 $0 \leq h < H$
- $c$ ：单头维度索引，范围为 $0 \leq c < C$
- $M$ ：batch 的数量（ $\text{k\\_cache.size (0)} = \text{k.size (0)} = M$ ）
- $L$ ：缓存的最大序列长度（ $\text{k\\_cache.size (1)} = L$ ）
- $S$ ：当前输入序列的长度（ $\text{k.size (1)} = S$ ）
- $H$ ：注意力头的数量（ $\text{k\\_cache.size (2)} = \text{k.size (2)} = H$ ）
- $C$ ：每个注意力头的维度（ $\text{k\\_cache.size (3)} = \text{k.size (3)} = C$ ）

### 参数说明

- **k_cache** (torch.Tensor, 入参/出参): 全局 Key 缓存张量，形状通常为 [max_tokens, num_heads, head_size]
- **v_cache** (torch.Tensor, 入参/出参): 全局 Value 缓存张量，形状与 k_cache 一致
- **out_loc** (torch.Tensor, 入参): 一维整数张量（int32 或 int64），包含了当前输入 token 在缓存中对应的存储索引位置
- **k** (torch.Tensor, 入参): 待存储的新 Key 张量
- **v** (torch.Tensor, 入参): 待存储的新 Value 张量

### 返回值

无返回值，计算结果直接写入 k_cache 和 v_cache 张量对应的内存地址中

### 约束与调用

- 所有输入张量（k_cache, v_cache, out_loc, k, v）必须位于 CUDA 设备上
- out_loc 必须是 1D 连续张量，且数据类型必须为 int32 或 int64
- k 和 v 的最后一维字节数（size_bytes）必须至少能被 128 整除，以满足算子的内存访问粒度要求
- k 和 v 必须具有相同的形状和步长（strides）
- k_cache 和 v_cache 必须具有相同的形状和步长
- k 的 head size 必须与 k_cache 的 head size 一致
- 支持的数据类型：float16, bfloat16, float32

### 调用示例

```python
import torch
# 1. 基础配置
device = "cuda"
dtype = torch.bfloat16
max_tokens, num_tokens, head_dim = 128, 4, 128
# 2. 准备张量
# Cache 模拟预分配的大显存
k_cache = torch.zeros(max_tokens, head_dim, dtype=dtype, device=device)
v_cache = torch.zeros(max_tokens, head_dim, dtype=dtype, device=device)
# 输入数据 (待存储的 K 和 V)
k = torch.randn(num_tokens, head_dim, dtype=dtype, device=device)
v = torch.randn(num_tokens, head_dim, dtype=dtype, device=device)
# 存储位置索引 (int32)，例如存储到索引 0, 5, 10, 15
out_loc = torch.tensor([0, 5, 10, 15], dtype=torch.int32, device=device)
# 3. 调用算子
import mcoplib.sgl_kernel 
torch.ops.sgl_kernel.store_kv_cache(k_cache, v_cache, out_loc, k, v)
# 4. 打印结果
print("="*40)
print(f"k_cache shape: {k_cache.shape}")
print(f"v_cache shape: {v_cache.shape}")
print(f"Input k shape: {k.shape}")
print(f"Indices used:  {out_loc.tolist()}")
print("-" * 40)
# 验证第一个位置的数据 (索引 out_loc[0])
target_idx = out_loc[0].item()
is_match = torch.allclose(k_cache[target_idx], k[0], atol=1e-3)
print(f"Verification at index {target_idx}: {'PASS' if is_match else 'FAIL'}")
print(f"K_cache snippet: {k_cache[target_idx, :4].tolist()}")
print(f"Original K snippet: {k[0, :4].tolist()}")
print("="*40)
```
## 143. apply_token_bitmask_inplace_cuda

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```python
def apply_token_bitmask_inplace_cuda(
    logits: torch.Tensor,
    bitmask: torch.Tensor,
    indices: Optional[torch.Tensor] = None
) -> None
```

### 功能描述

apply_token_bitmask_inplace_cuda 算子实现了基于位掩码（bitmask）的 Logits 原地屏蔽操作。该算子根据 bitmask 中对应位的状态（0 或 1），将 logits 张量中非法 token 的分值原地修改为负无穷（-INFINITY）。这种操作通过位运算（Bitwise operations）高效地实现了对词表（Vocabulary）的大规模并行过滤，常用于大语言模型推理中的受限解码（Grammar-guided decoding）或结构化输出约束。

- 计算公式：
	对于 logits 张量中位置为 $(b, t, v)$ 的元素，依据 bitmask 张量对应位的取值做 inplace 修改：

$$
  \text{logits}[b, t, v] = 
  \begin{cases} 
  \text{NegInf}(\mathbb{T}), & \text{当 } \text{bitmask}[b, t, \lfloor v / K \rfloor] \text{ 的第 } (v \mod K) \text{ 位为 } 0 \\
  \text{logits}[b, t, v], & \text{当 } \text{bitmask}[b, t, \lfloor v / K \rfloor] \text{ 的第 } (v \mod K) \text{ 位为 } 1
  \end{cases}
$$

  其中元素的线性索引与三维位置的映射关系为：

$$
  n = b \times S_{BT} + t \times S_{TV} + v
$$

  各变量的维度与含义：

- $\text{logits} \in \mathbb{T}^{B \times T \times V}$ ：待掩码处理的 logits 张量（inplace 修改），数据类型为 $\mathbb{T}$ （float/half 等），维度为[批量数, 序列长度, 词表大小]
- $\text{bitmask} \in \mathbb{U}^{B \times T \times \lceil V / K \rceil}$ ：掩码张量，数据类型为无符号整数 $\mathbb{U}$ ，每个元素存储 $K$ 位掩码，维度为[批量数, 序列长度, $\lceil V / K \rceil$]
- $\text{indices}$ （可选） $\in \mathbb{Z}^{B \times T}$ ：指定待处理位置的索引张量，维度与 $\text{logits}$ 前两维匹配
- $K$ ：每个 bitmask 元素对应的位数（即代码中 $\text{BITS\\_PER\\_BLOCK}$ ，如 75、256）
- $\text{NegInf}(\mathbb{T})$ ：数据类型 $\mathbb{T}$ 对应的负无穷值（如 float 的极小值）
- $n$ ： $\text{logits}$ 元素的线性索引，范围为 $0 \leq n < B \times S_{BT}$
- $b$ ：批量索引，范围为 $0 \leq b < B$
- $t$ ：序列位置索引，范围为 $0 \leq t < T$
- $v$ ：词表索引，范围为 $0 \leq v < V$
- $S_{BT}$ ： $\text{logits}$ 在批量维度的步长，即 $S_{BT} = T \times S_{TV}$
- $S_{TV}$ ： $\text{logits}$ 在序列维度的步长（词表维度的内存步长，满足 $S_{TV} \geq V$ ）

### 参数说明

- **logits** (torch.Tensor, 入参/出参): 输入的原始得分张量（通常为 2D），计算完成后，被屏蔽位置的值会被原地替换为负无穷
- **bitmask** (torch.Tensor, 入参): 位掩码张量，数据类型必须为 int32。每个 int32 元素包含 32 个 token 的掩码位
- **indices** (torch.Tensor, 可选入参): 索引张量，数据类型为 int32。若提供，算子将仅根据索引对指定的行应用掩码；若为 None，则顺序处理所有行

### 返回值

无返回值，计算结果直接写入 logits 张量中

### 约束与调用

- 所有张量必须位于 CUDA 设备上
- logits 和 bitmask 必须是连续张量（contiguous）
- bitmask 的数据类型必须为 int32
- logits 的词表维度（vocab_size）应与 bitmask 提供的总位数匹配
- 支持的数据类型：float16, bfloat16, float32

### 调用示例

```python
import torch
# 1. 基础配置
device = "cuda"
batch_size = 2
vocab_size = 64
dtype = torch.float32  # 源码支持 float32, float16, bfloat16
# 2. 准备张量
# logits 必须是 CUDA 且连续的张量
logits = torch.randn(batch_size, vocab_size, dtype=dtype, device=device)
# bitmask 必须是 int32 类型
# 使用 -1 修复 0xFFFFFFFF 导致的溢出报错
# 每行 bitmask 的长度应为 (vocab_size + 31) // 32
bitmask = torch.tensor([
    [-1,  0], # Batch 0: 前 32 个 token 保留 (1)，后 32 个屏蔽 (0)
    [ 0, -1]  # Batch 1: 前 32 个 token 屏蔽 (0)，后 32 个保留 (1)
], dtype=torch.int32, device=device)
# 3. 调用算子
import mcoplib.sgl_kernel
print("="*40)
print(f"Input Logits Shape:  {logits.shape}")
print(f"Input Bitmask Shape: {bitmask.shape}")
print("-" * 40)
try:
    # 算子签名: (logits, bitmask, indices=None)
    torch.ops.sgl_kernel.apply_token_bitmask_inplace_cuda(logits, bitmask)
    # 4. 打印输出信息 (原地操作，logits 已被修改)
    print("Execution Status: SUCCESS")
    print(f"Logits shape after call: {logits.shape}")
    # 验证 Batch 0 的后半部分是否变为负无穷
    print(f"Batch 0 (index 31-32): {logits[0, 31:33].tolist()}")
    print(f"Logits Min Value: {logits.min().item()}")
except RuntimeError as e:
    print(f"Execution Status: FAILED")
    print(f"Error Detail: {e}")
    # 根据您的图片 05721ec6...png，如果 CUDA < 12.4，这里必然报错
    if "CUDA version must be >= 12.4" in str(e):
        print("\n[提示] 您的源码强制要求 CUDA 12.4+ 环境才能运行此特定内核。")
print("="*40)
```
## 144. causal_conv1d_update

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```cpp
def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias_: Optional[torch.Tensor] = None,
    silu_activation: bool = False,
    cache_seqlen_: Optional[torch.Tensor] = None,
    conv_state_indices_: Optional[torch.Tensor] = None,
    pad_slot_id: int = 0
) -> None
```

### 功能描述

causal_conv1d_update 实现了因果一维卷积的状态更新操作，主要用于序列模型中因果卷积的状态维护：结合输入、卷积状态、权重（及可选偏置）完成计算，支持 SiLU 激活（可选），同时处理缓存序列长度、卷积状态索引与填充槽位，实现因果卷积过程中状态的高效更新。

- 计算公式：

$$ \text{ConvOut}[x] = \text{Conv1dcausal}[x, \text{convstateprev}, W] + b \quad (\text{若 bias 存在}) $$

$$ \text{ConvOutact}[x] = \text{SiLU}[\text{ConvOut}[x]] \quad (\text{若 siluactivation}=True) $$

$$ \text{ConvOutact}[x] = \text{ConvOut}[x] \quad (\text{否则}) $$

$$ \text{convstatecurr} = \text{UpdateState}[\text{convstateprev}, \text{ConvOutact}[x], \text{convstateindices}, \text{cacheseqlen}, \text{padslotid}] $$

其中各变量的维度与含义：

- `x` ：输入张量，形状为 `[B, C, L]`，其中 `B` 为批量大小，`C` 为通道数，`L` 为输入序列长度
- `convstateprev` ：更新前的卷积状态张量，形状为 `[B, C, K]`，其中 `K` 为因果卷积核大小
- `convstatecurr` ：更新后的卷积状态张量（覆盖原 conv_state），形状为 `[B, C, K]`
- `W` ：因果一维卷积权重张量，形状为 `[Cout, C, K]`，其中 `Cout` 为输出通道数（通常 `Cout = C`）
- `b` ：可选偏置张量（仅当 `bias_` 存在时参与计算），形状为 `[Cout]`
- `SiLU[z] = z * sigma[z]` ：Sigmoid Linear Unit 激活函数，`sigma[·]` 为 Sigmoid 函数
- `siluactivation` ：是否启用 SiLU 激活函数的布尔标识，取值为 True 或 False
- `cacheseqlen` （可选）：批量中每个样本的缓存序列长度张量，形状为 `[B]`
- `convstateindices` （可选）：卷积状态更新的索引张量，用于定位状态更新位置，形状为 `[B, K]`
- `padslotid` ：填充槽位标识，用于修正填充位置的缓存序列长度和状态索引取值
- `Conv1dcausal[·]` ：因果一维卷积操作，输出仅依赖当前及之前的输入和卷积状态
- `UpdateState[·]` ：卷积状态更新函数，根据激活后输出、索引、缓存长度和填充槽位更新卷积状态

补充单样本维度的状态更新细节公式：

$$ \text{convstate}[i, c, k] = \text{ConvOutact}[i, c, l] \quad (\text{若} \; k = (\text{cacheseqlen}[i] + l) \bmod K) $$

$$ \text{convstate}[i, c, k] = \text{convstate}[i, c, k] \quad (\text{否则}) $$

其中：

- `i` ：批量索引，范围为 `0 <= i < B`
- `c` ：通道索引，范围为 `0 <= c < C`
- `k` ：卷积核维度索引，范围为 `0 <= k < K`
- `l` ：输入序列维度索引，范围为 `0 <= l < L`

### 参数说明

- **x** (at::Tensor, 入参): 参与因果一维卷积计算的输入张量
- **conv_state** (at::Tensor, 入参/出参): 卷积状态张量，存储因果卷积的状态信息，计算后会被更新
- **weight** (at::Tensor, 入参): 因果一维卷积的计算权重张量
- **bias_** (std::optional<at::Tensor>, 入参): 可选偏置张量，若提供则参与因果卷积的偏置计算
- **silu_activation** (bool, 入参): 是否启用 SiLU 激活函数，控制计算中是否添加 SiLU 操作
- **cache_seqlen_** (std::optional<at::Tensor>, 入参): 可选缓存序列长度张量，记录缓存对应的序列长度信息
- **conv_state_indices_** (std::optional<at::Tensor>, 入参): 可选卷积状态索引张量，用于定位卷积状态的目标位置
- **pad_slot_id** (int64_t, 入参): 填充槽位标识，用于处理缓存/状态中的填充位置

### 返回值

无返回值，变换结果直接写入输出张量中

### 约束与调用

- 所有张量必须部署在 CUDA 设备上
- 若提供 `bias_` / `cache_seqlen_` / `conv_state_indices_`，其维度、数据类型需与其他张量匹配
- 支持的数据类型：兼容 float16、bfloat16、float32（需与实际计算场景适配）

### 调用示例

```python
import torch
import mcoplib.sgl_kernel
device = "cuda" if torch.cuda.is_available() else "cpu"
# 核心参数
bs = 2 
C = 256  # dim
K = 4    # width (卷积核大小)
pad_slot_id = -1
silu_activation = True 
x = torch.randn(bs, C, 1, dtype=torch.float32, device=device)
weight = torch.randn(C, K, dtype=torch.float32, device=device)
conv_state = torch.randn(bs, C, K, dtype=torch.float32, device=device)
bias = torch.randn(C, dtype=torch.float32, device=device)
cache_seqlens = torch.zeros(bs, dtype=torch.int32, device=device) 
conv_state_indices = torch.arange(bs, dtype=torch.int32, device=device)
# 调用算子
torch.ops.sgl_kernel.causal_conv1d_update(
    x,
    conv_state,
    weight,
    bias,
    silu_activation,
    cache_seqlens,        
    conv_state_indices,   
    pad_slot_id
)
print("Computation completed successfully!")
```

## 145. causal_conv1d_fwd

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```cpp
def causal_conv1d_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias_: Optional[torch.Tensor] = None,
    conv_states: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    silu_activation: bool = False,
    pad_slot_id: int = 0
) -> None
```

### 功能描述

causal_conv1d_fwd 算子实现因果一维卷积的前向计算，适用于时序类任务（如 Transformer 模型）。它在卷积过程中保证因果性（不利用未来时序的信息），同时集成了卷积状态缓存（conv_states）、初始状态标识（has_initial_state）、可选 SiLU 激活等逻辑，还支持缓存索引管理与填充槽位处理，减少时序任务中卷积计算的冗余操作，提升效率。

- 计算公式：

$$ d\text{ConvOut} = d\text{ConvOutact} \cdot (\text{sigma}[z] + z \cdot \text{sigma}[z] \cdot (1 - \text{sigma}[z])) \quad (\text{若 siluactivation}=True) $$

$$ d\text{ConvOut} = d\text{ConvOutact} \quad (\text{否则}) $$

其中 `z = ConvOut[x]`，`sigma[·]` 为 Sigmoid 函数，`dConvOutact` 为激活后输出的上游梯度。

$$ dW = \sum_{b=0}^{B-1} \sum_{t=0}^{L-1} d\text{ConvOut}[b, t, :] \otimes x[b, t-K+1:t+1, :] $$

$$ db = \sum_{b=0}^{B-1} \sum_{t=0}^{L-1} d\text{ConvOut}[b, t, :] \quad (\text{若 bias 存在}) $$

$$ dx[b, t, :] = \sum_{k=0}^{K-1} \sum_{cout=0}^{Cout-1} d\text{ConvOut}[b, t+k, cout] \cdot W[cout, k, :] $$

$$ d\text{convstates}[b, k, :] = \sum_{cout=0}^{Cout-1} d\text{ConvOut}[b, 0, cout] \cdot W[cout, K-1-k, :] \quad (\text{若} \; t-k < 0) $$

其中各变量的维度与含义：

- `dx` ：输入张量 `x` 的梯度，与 `x` 维度一致，形状为 `[B, Cin, L]`，其中 `B` 为批量大小，`Cin` 为输入通道数，`L` 为输入序列长度
- `dW` ：权重张量 `W` 的梯度，与 `W` 维度一致，形状为 `[Cout, Cin, K]`，其中 `Cout` 为输出通道数，`K` 为因果卷积核大小
- `db` ：偏置张量 `b` 的梯度（仅当 `bias_` 存在时计算），形状为 `[Cout]`
- `dConvOut` ：卷积输出（未激活）的梯度，形状为 `[B, L, Cout]`
- `dConvOutact` ：激活后卷积输出的梯度，为反向传播的上游梯度，形状为 `[B, L, Cout]`
- `dconvstates` ：卷积状态张量的梯度，与 `conv_states` 维度一致，形状为 `[B, Cin, K]`
- `x` ：前向传播的输入张量，形状为 `[B, Cin, L]`
- `W` ：前向传播的卷积权重张量，形状为 `[Cout, Cin, K]`
- `b` ：前向传播的可选偏置张量，形状为 `[Cout]`
- `siluactivation` ：前向传播是否启用 SiLU 激活的布尔标识
- `sigma[z] = 1 / (1 + e^{-z})` ：Sigmoid 激活函数，`z` 为实数
- `⊗` ：互相关运算（卷积反向传播的核心运算）
- `B` ：批量大小，取值范围 `B >= 1`
- `Cin` ：输入通道数，取值范围 `Cin >= 1`
- `Cout` ：输出通道数，通常 `Cout = Cin`
- `K` ：因果卷积核大小，取值范围 `K >= 1`
- `L` ：输入序列长度，取值范围 `L >= 1`
- `b` ：批量索引，范围为 `0 <= b < B`
- `t` ：序列长度索引，范围为 `0 <= t < L`
- `k` ：卷积核维度索引，范围为 `0 <= k < K`
- `cin` ：输入通道索引，范围为 `0 <= cin < Cin`
- `cout` ：输出通道索引，范围为 `0 <= cout < Cout`

### 参数说明

- **x** (at::Tensor, 入参): 因果卷积的输入数据张量
- **weight** (at::Tensor, 入参): 卷积核对应的权重张量
- **bias_** (std::optional<at::Tensor>, 入参): 可选的卷积偏置张量
- **conv_states** (std::optional<at::Tensor>, 入参): 可选的卷积状态缓存张量，用于存储/读取历史时序的卷积状态
- **query_start_loc** (std::optional<at::Tensor>, 入参): 可选的查询起始位置张量，定位时序数据中当前查询的起始点
- **cache_indices** (std::optional<at::Tensor>, 入参): 可选的缓存索引张量，用于管理卷积状态缓存的索引映射
- **has_initial_state** (std::optional<at::Tensor>, 入参): 可选的标识张量，指示是否存在初始卷积状态
- **silu_activation** (bool, 入参): 是否在卷积后启用 SiLU 激活函数
- **pad_slot_id** (int64_t, 入参): 填充槽位的 ID，用于处理缓存中的填充区域

### 返回值

无返回值，变换结果直接写入输出张量中

### 约束与调用

- 所有参与计算的张量（若存在）必须部署在 CUDA 设备上
- conv_states（若使用）需满足因果卷积的状态缓存形状要求（与输入、卷积核维度匹配）
- query_start_loc（若使用）的取值需处于合法的时序范围之内
- 支持的数据类型：float16、bfloat16、float32

### 调用示例

```python
import torch
import mcoplib.sgl_kernel
# 设置计算设备
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "causal_conv1d_fwd only supports CUDA devices"
# 核心参数
batch_size = 1      
C_in = 128          
L = 64             
K = 16            
C_out = 128         
pad_slot_id = 0      
silu_activation = True 
# 1. 构造符合算子要求的张量
x = torch.randn(
    batch_size, C_in, L, 
    dtype=torch.float32, device=device, requires_grad=False
)
weight = torch.randn(
    C_out, K,
    dtype=torch.float32, device=device, requires_grad=False
)
bias = torch.randn(
    C_out,
    dtype=torch.float32, device=device, requires_grad=False
)
conv_states = torch.randn(
    batch_size, C_in, K,
    dtype=torch.float32, device=device, requires_grad=False
)
query_start_loc = None
cache_indices = None
has_initial_state = None
# 调用算子
torch.ops.sgl_kernel.causal_conv1d_fwd(
    x=x,
    weight=weight,
    bias_=bias,
    conv_states=conv_states,
    query_start_loc=query_start_loc,
    cache_indices=cache_indices,
    has_initial_state=has_initial_state,
    silu_activation=silu_activation,
    pad_slot_id=pad_slot_id
)
print("causal_conv1d_fwd computation completed successfully!")
print(f"Input tensor x shape: {x.shape}")
print(f"Conv weight tensor shape: {weight.shape}")
print(f"Conv states tensor shape: {conv_states.shape}")
```

## 146. fused_mla_RMS_rotary_emb

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```cpp
def fused_mla_RMS_rotary_emb(
    q: torch.Tensor,
    latent_cache: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    norm_weight: torch.Tensor,
    kv_a: torch.Tensor,
    q_len: int,
    num_local_heads: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    qk_nope_head_dim: int
) -> int
```

### 功能描述

融合多项操作：对输入张量 `q` 执行旋转位置编码（rotary_emb），对 `latent_cache` 执行 RMS 归一化，更新 `latent_cache` 与 `kv_a`，最后再对 `latent_cache` 执行旋转位置编码。

- 计算公式：

$$ \text{latentcachenorm} = \text{normweight} \odot \frac{\text{latentcache}[:, 0:\text{kvlorarank}]}{\sqrt{\frac{1}{\text{kvlorarank}} \sum_{i=0}^{\text{kvlorarank}-1} \text{latentcache}[:, i]^{2} + \epsilon}} $$

$$ \text{qrope} = \text{RoPE}[\text{q}[:, :, \text{qknopeheaddim}:], \text{cossincache}, \text{positions}] $$

$$ \text{latentcacheupdate} = [\text{latentcachenorm} + \text{kva}, \text{latentcache}[:, \text{kvlorarank}:]] $$

$$ \text{latentcachefinal} = \text{RoPE}[\text{latentcacheupdate}, \text{cossincache}, \text{positions}] $$

其中：

- `latentcache` ：缓存张量，形状为 $[qlen, \text{kvlorarank} + \text{qkropeheaddim}]$，dtype=bf16
- `normweight` ：RMS 归一化权重，形状为 $[\text{kvlorarank}]$，dtype=bf16
- `q` ：查询张量，形状为 $[qlen, \text{numlocalheads}, \text{qknopeheaddim} + \text{qkropeheaddim}]$，dtype=bf16
- `kva` ：待更新张量，形状为 $[qlen, \text{kvlorarank}]$，dtype=bf16
- `cossincache` ：RoPE 的 cos/sin 缓存，形状为 $[\text{max}, \text{qkropeheaddim}]$，dtype=float
- `positions` ：位置索引张量，形状为 $[bs]$，dtype=int64
- $\text{RoPE}[\cdot]$ ：旋转位置编码函数，定义为：

$$ x_{rot,i} = x_i \cdot \cos[\theta_{pos,i}] - x_{i+d/2} \cdot \sin[\theta_{pos,i}] $$

$$ x_{rot,i+d/2} = x_i \cdot \sin[\theta_{pos,i}] + x_{i+d/2} \cdot \cos[\theta_{pos,i}] $$

其中 $d = \text{qkropeheaddim}$，$\theta_{pos, i} = \text{cossincache}[\text{positions}[b], i]$（$b$ 为 batch 索引）

- $\epsilon$ ：RMS 归一化的数值稳定性参数（默认极小正值）
- $qlen$ ：序列长度；$\text{numlocalheads}$ ：本地注意力头数；$\text{kvlorarank}$ ：LoRA 秩；$\text{qkropeheaddim}$ ：启用 RoPE 的头维度；$\text{qknopeheaddim}$ ：不启用 RoPE 的头维度
- $\odot$ ：逐元素乘法；$[:, a:b]$ ：张量沿第二维度取 $a$ 到 $b$ 的切片；$+$ ：逐元素加法

### 参数说明

- **q** (torch.Tensor, 入参): 输入张量，用于旋转位置编码计算，维度需匹配 `q_len`、`num_local_heads` 等参数
- **latent_cache** (torch.Tensor, 入参/出参): 缓存张量，会被 RMS 归一化更新，后续需执行旋转位置编码
- **cos_sin_cache** (torch.Tensor, 入参): 旋转位置编码的 cos/sin 预缓存张量，数据类型为 float
- **positions** (torch.Tensor, 入参): 位置索引张量，用于匹配 `cos_sin_cache` 的对应位置
- **norm_weight** (torch.Tensor, 入参): RMS 归一化的权重张量，维度为 `kv_lora_rank`
- **kv_a** (torch.Tensor, 入参/出参): 需更新的张量，维度为 `[q_len, kv_lora_rank]`
- **q_len** (int64_t, 入参): `q`、`latent_cache`、`kv_a` 的第 0 维度长度
- **num_local_heads** (int64_t, 入参): `q` 的第 1 维度长度（本地头数）
- **kv_lora_rank** (int64_t, 入参): LoRA 秩，对应 `latent_cache` 第 1 维度的部分长度
- **qk_rope_head_dim** (int64_t, 入参): 启用旋转编码的头维度，对应 `q` 第 2 维度的部分长度
- **qk_nope_head_dim** (int64_t, 入参): 不启用旋转编码的头维度，对应 `q` 第 2 维度的部分长度

### 返回值

返回值为 int64_t 类型

### 约束与调用

- 所有张量必须位于 CUDA 设备上
- 各张量形状需满足代码中 `TORCH_CHECK` 的校验规则（如 `q.size(0) == q_len`、`latent_cache.size(1) == kv_lora_rank + qk_rope_head_dim` 等）
- 支持的数据类型：bf16（`q`/`latent_cache`/`norm_weight`/`kv_a`）、float（`cos_sin_cache`）、int64（`positions`）

### 调用示例

```python
import torch
import mcoplib.sgl_kernel
# 设置设备
device = "cuda"
# 定义核心参数
q_len = 16             
num_local_heads = 128  
kv_lora_rank = 512     
qk_rope_head_dim = 64   
qk_nope_head_dim = 128   
bs = 8                   
max_cos_sin_len = 2048   
# 构造输入张量
q = torch.randn(
    q_len, num_local_heads, qk_nope_head_dim + qk_rope_head_dim,
    dtype=torch.bfloat16, device=device
)
latent_cache = torch.randn(
    q_len, kv_lora_rank + qk_rope_head_dim,
    dtype=torch.bfloat16, device=device
)
cos_sin_cache = torch.randn(
    max_cos_sin_len, qk_rope_head_dim,
    dtype=torch.float32, device=device 
)
positions = torch.randint(0, max_cos_sin_len, (q_len,), dtype=torch.int64, device=device)
norm_weight = torch.randn(kv_lora_rank, dtype=torch.bfloat16, device=device)
kv_a = torch.randn(q_len, kv_lora_rank, dtype=torch.bfloat16, device=device)
# 调用 fused_mla_RMS_rotary_emb 算子
ret_code = torch.ops.sgl_kernel.fused_mla_RMS_rotary_emb(
    q=q,
    latent_cache=latent_cache,
    cos_sin_cache=cos_sin_cache,
    positions=positions,
    norm_weight=norm_weight,
    kv_a=kv_a,
    q_len=q_len,
    num_local_heads=num_local_heads,
    kv_lora_rank=kv_lora_rank,
    qk_rope_head_dim=qk_rope_head_dim,
    qk_nope_head_dim=qk_nope_head_dim
)
# 输出调用结果
print("fused_mla_RMS_rotary_emb computation completed")
print(f"Return code: {ret_code}")
print(f"Updated latent_cache shape: {latent_cache.shape}")
print(f"Updated kv_a shape: {kv_a.shape}")
```
## 147. fused_mla_normal_kv_element_wise

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- Common

### 接口原型

```cpp
def fused_mla_normal_kv_element_wise(
    kv: torch.Tensor,
    latent_cache: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_len: int,
    num_local_heads: int,
    kv_lora_rank: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int
) -> int
```

### 功能描述

在 prefill 阶段完成融合操作：包含数据拷贝、张量维度变换及逐元素运算，用于处理`kv`、`latent_cache`、`k`、`v`之间的数值交互逻辑。

- 计算公式：

$$
  \begin{align*}
  &\text{kv}_{reshape} = \text{reshape}(\text{kv}, [\text{bs}, \text{num\\_local\\_heads}, \text{qk\\_nope\\_head\\_dim} + \text{v\\_head\\_dim}]) \\
  &\text{kv}_{k\_part} = \text{kv}_{reshape}[:,:,0:\text{qk\\_nope\\_head\\_dim}] \\
  &\text{kv}_{v\_part} = \text{kv}_{reshape}[:,:,\text{qk\\_nope\\_head\\_dim}:] \\
  &\text{kv}_{final} = \text{concat}([\text{kv}_{k\_part} + \text{latent\\_cache}_{:,\text{kv\\_lora\\_rank}:}, \text{kv}_{v\_part} \odot \text{k}_{:,:,\text{qk\\_rope\\_head\\_dim}:}], 2) \\
  &\text{kv} = \text{reshape}(\text{kv}_{final}, [\text{bs}, \text{num\\_local\\_heads} \times (\text{qk\\_nope\\_head\\_dim} + \text{v\\_head\\_dim})])
  \end{align*}
$$

  其中：

- $\text{kv} \in \mathbb{R}^{\text{bs} \times (\text{num\\_local\\_heads} \times (\text{qk\\_nope\\_head\\_dim} + \text{v\\_head\\_dim}))}$ 是输出张量，dtype=bf16
- $\text{latent\\_cache} \in \mathbb{R}^{q\_len \times (\text{kv\\_lora\\_rank} + \text{qk\\_rope\\_head\\_dim})}$ 是缓存张量，dtype=bf16
- $\text{k} \in \mathbb{R}^{\text{bs} \times \text{num\\_local\\_heads} \times (\text{qk\\_nope\\_head\\_dim} + \text{qk\\_rope\\_head\\_dim})}$ 是键张量，dtype=bf16
- $\text{v} \in \mathbb{R}^{\text{bs} \times \text{num\\_local\\_heads} \times \text{v\\_head\\_dim}}$ 是值张量，dtype=bf16
- $\text{reshape}(\cdot, [d_1, d_2,...])$ 表示张量维度重塑操作
- $\text{concat}([T_1, T_2], dim)$ 表示沿 $dim$ 维度拼接张量 $T_1$ 和 $T_2$
- $\text{bs}$ 是 batch 大小， $\text{num\\_local\\_heads}$ 是本地注意力头数， $\text{kv\\_lora\\_rank}$ 是 LoRA 秩， $\text{qk\\_rope\\_head\\_dim}$ 是启用 RoPE 的头维度， $\text{qk\\_nope\\_head\\_dim}$ 是不启用 RoPE 的头维度， $\text{v\\_head\\_dim}$ 是值头维度
- $\odot$ 表示逐元素乘法， $+$ 表示逐元素加法， $[:, a: b]$ 表示张量沿指定维度取 $a$ 到 $b$ 的切片
- $q\_len$ 是 latent_cache 的序列长度维度，与 prefill 阶段的序列长度匹配

### 参数说明

- **kv** (torch.Tensor, 入参/出参): 输出张量，存储处理后的结果，维度为`[bs, num_local_heads * (qk_nope_head_dim + v_head_dim)]`
- **latent_cache** (torch.Tensor, 入参): 缓存张量，提供运算所需的输入数据
- **k** (torch.Tensor, 入参): 输入张量，维度为`[bs, num_local_heads, qk_nope_head_dim + qk_rope_head_dim]`
- **v** (torch.Tensor, 入参): 输入张量，维度为`[bs, num_local_heads, v_head_dim]`
- **q_len** (int64_t, 入参): `latent_cache`的第 0 维度长度
- **num_local_heads** (int64_t, 入参): 本地头数（`k`、`v`的第 1 维度长度）
- **kv_lora_rank** (int64_t, 入参): LoRA 秩（`latent_cache`第 1 维度的部分长度）
- **qk_nope_head_dim** (int64_t, 入参): 不启用旋转编码的头维度（`k`第 2 维度的部分长度）
- **qk_rope_head_dim** (int64_t, 入参): 启用旋转编码的头维度（`k`第 2 维度的部分长度）
- **v_head_dim** (int64_t, 入参): `v`的第 2 维度长度

### 返回值

返回值为 int64_t 类型

### 约束与调用

- 所有张量必须位于 CUDA 设备上
- 各张量形状需匹配参数维度要求（如`k.size (2) == qk_nope_head_dim + qk_rope_head_dim`、`v.size (2) == v_head_dim`等）
- 支持的数据类型：bf16（`kv`/`latent_cache`/`k`/`v`）

### 调用示例

```python
import torch
import mcoplib.sgl_kernel
# 设置设备
device = "cuda"
# 定义核心参数
bs = 8             
q_len = 16             
num_local_heads = 128    
kv_lora_rank = 512      
qk_rope_head_dim = 64    
qk_nope_head_dim = 128   
v_head_dim = 128         
# 构造输入张量（符合参数维度&类型要求）
kv = torch.empty(
    q_len, num_local_heads * (qk_nope_head_dim + v_head_dim),
    dtype=torch.bfloat16, device=device
)
latent_cache = torch.randn(
    q_len, kv_lora_rank + qk_rope_head_dim,
    dtype=torch.bfloat16, device=device
)
k = torch.randn(
    q_len, num_local_heads, qk_nope_head_dim + qk_rope_head_dim,
    dtype=torch.bfloat16, device=device
)
v = torch.randn(
    q_len, num_local_heads, v_head_dim,
    dtype=torch.bfloat16, device=device
)
# 调用fused_mla_normal_kv_element_wise算子
ret_code = torch.ops.sgl_kernel.fused_mla_normal_kv_element_wise(
    kv=kv,
    latent_cache=latent_cache,
    k=k,
    v=v,
    q_len=q_len,
    num_local_heads=num_local_heads,
    kv_lora_rank=kv_lora_rank,
    qk_nope_head_dim=qk_nope_head_dim,
    qk_rope_head_dim=qk_rope_head_dim,
    v_head_dim=v_head_dim
)
# 输出调用结果
print("fused_mla_normal_kv_element_wise computation completed")
print(f"Return code: {ret_code}")
print(f"Updated kv shape: {kv.shape}")
```
## 148. per_token_cast_to_fp8

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- Common

### 接口原型

```python
def per_token_cast_to_fp8(
    out: torch.Tensor,
    scale: torch.Tensor,
    input: torch.Tensor
) -> None
```

### 功能描述

per_token_cast_to_fp8 算子实现了按 Token（行）进行的动态 FP8 量化转换。该算子首先计算输入张量每一行（Token 维度）元素的绝对最大值（abs_max），根据 FP8 (E4M3) 的表示范围计算出对应的缩放因子（scale），然后将输入数据缩放并原地或异地转换为 FP8 格式。这种逐 Token 量化的方式能有效保留异常值信息，减少量化误差，提高 FP8 推理时的精度。

- 计算公式：
	首先逐 token 计算缩放因子（将输入缩放到 FP8 动态范围内）：

$$
  \text{scale}[i] = \frac{\max_{j \in [0, \text{dim}-1]} \left| \text{input}[i, j] \right|}{\text{max\\_fp8}}
$$

  （注： $\text{max\\_fp8}$ 为目标 FP8 格式的最大可表示正值，如 E4M3 格式对应 $65504.0$ ，E5M2 格式对应 $57344.0$ ）
  再逐元素执行缩放与 FP8 量化：

$$
  \text{out}[i, j] = \text{quantize}_{\text{fp8}} \left( \frac{\text{input}[i, j]}{\text{scale}[i]} \right)
$$

  其中 $\text{quantize}_{\text{fp8}}(\cdot)$ 是将浮点值映射为目标 FP8 格式（E4M3/E5M2）的量化操作。
  其中元素的线性索引与二维位置的映射关系为：

$$
  n = i \times \text{stride} + j
$$

  各变量的维度与含义：

- $\text{input} \in \mathbb{T}^{\text{num\\_tokens} \times \text{dim}}$ ：输入张量，数据类型为 $\mathbb{T}$ （如 fp16/fp32），每行对应一个 token 的特征
- $\text{out} \in \text{FP8}^{\text{num\\_tokens} \times \text{dim}}$ ：输出张量，数据类型为 FP8（E4M3/E5M2），维度与 $\text{input}$ 一致
- $\text{scale} \in \mathbb{R}^{\text{num\\_tokens}}$ ：逐 token 的缩放因子张量，每个元素对应一个 token 的缩放系数
- $\text{num\\_tokens}$ ：输入张量的 token 数量（行数）
- $\text{dim}$ ：每个 token 的特征维度（列数）
- $\text{max\\_fp8}$ ：目标 FP8 格式的最大可表示正值（由 FP8 子类型决定）
- $\text{stride}$ ：输入/输出张量的内存步长（每行元素的实际内存间隔，满足 $\text{stride} \geq \text{dim}$ 以保证内存对齐）
- $i$ ：token 的行索引，范围为 $0 \leq i < \text{num\\_tokens}$
- $j$ ：token 的特征列索引，范围为 $0 \leq j < \text{dim}$
- $n$ ：张量元素的线性索引，范围为 $0 \leq n < \text{num\\_elems}$ （ $\text{num\\_elems} = \text{num\\_tokens} \times \text{stride}$ ）

### 参数说明

- **out** (torch.Tensor, 出参): 转换后的 FP8 张量，类型为 torch.float8_e4m3fn
- **scale** (torch.Tensor, 出参): 存储每一行计算得出的缩放因子张量，通常为 torch.float32 类型
- **input** (torch.Tensor, 入参): 待转换的输入张量，通常为 bfloat16 类型

### 返回值

无返回值，计算结果直接写入 out 和 scale 张量中

### 约束与调用

- 所有张量必须位于 CUDA 设备上
- input、scale 和 out 张量必须是内存连续的（contiguous）
- 输入张量的最后一维（hidden_size）必须是 128 的整数倍
- 算子内部采用 FP8 E4M3 标准，缩放因子计算逻辑中包含针对 448.0（E4M3 最大可表示值）的归一化处理
- 支持的数据类型：输入目前仅支持 bfloat16，输出支持 float8_e4m3fn

### 调用示例

```python
import torch
# 1. 基础配置
device = "cuda"  # 环境中可能是 MACA 设备，但 PyTorch 接口通常映射为 cuda
num_tokens = 8
hidden_size = 512  # 必须是 128 的倍数
dtype_in = torch.bfloat16
dtype_out = torch.float8_e4m3fn  # 对应源码中的 maca_fp8_e4m3
# 2. 准备张量
# 输入张量 (BF16)
input_tensor = torch.randn(num_tokens, hidden_size, dtype=dtype_in, device=device)
# 输出张量 (FP8) - 必须是连续的 (contiguous)
out_tensor = torch.empty(num_tokens, hidden_size, dtype=dtype_out, device=device)
# Scale 张量 (FP32) 
# 源码逻辑：每 128 个元素计算一个 scale
# 因此 scale 长度为 总元素量 / 128
scale_size = (num_tokens * hidden_size) // 128
scale_tensor = torch.empty(scale_size, dtype=torch.float32, device=device)
# 3. 调用算子
import mcoplib.sgl_kernel
print("="*40)
print(f"Input shape:  {input_tensor.shape} ({input_tensor.dtype})")
print(f"Output shape: {out_tensor.shape} ({out_tensor.dtype})")
print(f"Scale shape:  {scale_tensor.shape} ({scale_tensor.dtype})")
print("-" * 40)
try:
    # 算子注册签名: (out, scale, input)
    torch.ops.sgl_kernel.per_token_cast_to_fp8(out_tensor, scale_tensor, input_tensor)
    print("Execution Status: SUCCESS")
    # 打印部分结果
    print(f"Scale snippet: {scale_tensor[:4].tolist()}")
except Exception as e:
    print(f"Execution Status: FAILED")
    print(f"Error Detail: {e}")
print("="*40)
```
## 149. topk_sigmoid

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- Common

### 接口原型

```python
def topk_sigmoid(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool,
    correction_bias: Optional[torch.Tensor] = None
) -> None
```

### 功能描述

topk_sigmoid 是混合专家（MoE）模型门控阶段的融合算子，集成了门控输出校正、TopK 专家选择、Sigmoid 权重计算及重归一化功能。该算子先对门控输出（可选叠加校正偏置）执行 TopK 筛选，再对选中专家对应的门控值计算 Sigmoid 激活权重，同时支持对权重进行重归一化，通过融合多步操作减少内存交互开销，提升 MoE 门控阶段的计算效率。

### 参数说明

- **topk_weights** (torch.Tensor, 出参): 选中 TopK 专家对应的 Sigmoid 权重张量，形状为（B, topk）（B 为批大小，topk 为单样本选中的专家数），支持数据类型为 float16/bfloat16
- **topk_indices** (torch.Tensor, 出参): 选中 TopK 专家的索引张量，形状为（B, topk），数据类型为 int32
- **gating_output** (torch.Tensor, 入参): 门控网络的输出张量，形状为（B, num_experts）（num_experts 为专家总数），支持数据类型为 float16/bfloat16
- **renormalize** (bool, 入参): 是否对 TopK 后的 Sigmoid 权重执行重归一化的标志位
- **correction_bias** (Optional[torch.Tensor], 入参): 门控输出的校正偏置张量，形状为（num_experts），支持数据类型为 float16/bfloat16；若为 None，则不执行门控输出校正

### 返回值

该算子无返回值，所有输出（TopK 专家权重、TopK 专家索引）均通过指定的出参张量（topk_weights、topk_indices）返回。

### 约束与调用

- 所有输入/出参张量必须部署在 CUDA 设备上
- gating_output 的最后一维维度需与 correction_bias 的形状（num_experts）匹配；若 correction_bias 为 None，则无此约束
- topk_weights、topk_indices 的形状需为（B, topk），其中 topk 为实际筛选的专家数量（由门控逻辑确定）
- 数据类型约束：gating_output、correction_bias、topk_weights 支持 float16/bfloat16；topk_indices 必须为 int32 类型
- 若开启 renormalize，需保证 TopK 后的 Sigmoid 权重之和不为零，否则会导致重归一化计算数值不稳定

### 调用示例

```python
import torch
import mcoplib.sgl_kernel
# --- 配置参数 ---
DEVICE = "cuda"
NUM_TOKENS = 64      
NUM_EXPERTS = 8    
TOP_K = 2           
RENORMALIZE = True   
DTYPE_IDX = torch.int32 
DTYPE_VAL = torch.float32
torch.set_default_device(DEVICE)
print(f"Config: Tokens={NUM_TOKENS}, Experts={NUM_EXPERTS}, K={TOP_K}")
# 1. 准备输入数据
gating_output = torch.randn(NUM_TOKENS, NUM_EXPERTS, dtype=DTYPE_VAL)
# correction_bias: 可选的偏置项 [Experts] (可以传 None)
# 如果不需要 bias，可以将此变量设为 None
correction_bias = torch.randn(NUM_EXPERTS, dtype=DTYPE_VAL) 
# 2. 准备输出数据
# 输出形状由 [Tokens, TOP_K] 决定，算子内部会根据这个形状确定 K 值
topk_weights = torch.empty(NUM_TOKENS, TOP_K, dtype=DTYPE_VAL)
topk_indices = torch.empty(NUM_TOKENS, TOP_K, dtype=DTYPE_IDX)
# 3. 执行算子
print("Running topk_sigmoid...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops.sgl_kernel.topk_sigmoid(
    topk_weights,       # Output Tensor!
    topk_indices,       # Output Tensor!
    gating_output,      # Input Tensor
    RENORMALIZE,        # bool
    correction_bias     # Input Tensor? (Optional)
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功")
print("-" * 30)
# 4. 结果验证
print("Sample Results (First Token):")
print(f"Raw Logits:    {gating_output[0].tolist()}")
print(f"Selected Idxs: {topk_indices[0].tolist()}")
print(f"Selected Wgts: {topk_weights[0].tolist()}")
```
## 150. kimi_k2_moe_fused_gate

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- Common

### 接口原型

```python
def kimi_k2_moe_fused_gate(
    gate_weights: torch.Tensor,
    expert_indices: torch.Tensor,
    input_logits: torch.Tensor,
    gate_bias: torch.Tensor,
    topk: int,
    renormalize: bool = True,
    scaling_factor: float = 1.0
) -> None
```

### 功能描述

kimi_k2_moe_fused_gate 算子是面向 MoE（混合专家）大模型的融合式门控核心算子，整合了 MoE 门控的全量核心逻辑。该算子先对输入的门控预测值张量叠加偏置项完成基础打分，再执行 topk 筛选得到每个 token 对应的最优 k 个专家索引及对应权重，支持对筛选后的专家权重做归一化处理，同时支持权重缩放系数的融合应用，所有计算逻辑一步融合完成，大幅减少显存的读写交互与中间张量的创建开销，显著提升 MoE 架构大模型的推理计算效率。

- 计算公式：
	输入张量与超参定义, 算子输入及超参说明：

$$
    \begin{cases}
    \text{input} \in \mathbb{R}^{T \times E}, & T = B \times S \text{（}B\text{为batch size，}S\text{为序列长度，}T\text{为Token总数），}E\text{为专家总数} \\
    \text{bias} \in \mathbb{R}^E, & \text{每个专家对应的偏置张量} \\
    \text{topk} = K, & \text{激活专家数（正整数，}K \ll E\text{）} \\
    \text{renormalize} \in \{\text{True}, \text{False}\}, & \text{是否对Top-K得分做归一化的布尔标识} \\
    \text{routed\\_scaling\\_factor} \in \mathbb{R}, & \text{路由结果的缩放因子} \\
    \text{apply\\_routed\\_scaling\\_factor\\_on\\_output} \in \{\text{True}, \text{False}\}, & \text{是否在输出上应用缩放因子的布尔标识}
    \end{cases}
$$

    其中： $t \in [0, T-1]$ （Token 维度索引）， $e \in [0, E-1]$ （专家维度索引）， $k \in [0, K-1]$ （Top-K 维度索引）。
    输入加偏置并计算 Sigmoid 原始得分, 对每个 Token 的每个专家，将输入与对应专家偏置相加后，通过 Sigmoid 激活得到原始门控得分：

$$
    \text{raw\\_score}_{t,e} = \sigma\left(\text{input}_{t,e} + \text{bias}_e\right) = \frac{1}{1 + \exp\left(-(\text{input}_{t,e} + \text{bias}_e)\right)}
$$

    其中： $\text{raw\\_score} \in \mathbb{R}^{T \times E}$ ， $\sigma (\cdot)$ 为 Sigmoid 函数， $\exp (\cdot)$ 为自然指数函数。
    逐 Token 筛选 Top-K 得分与专家索引, 对每个 Token，在专家维度上筛选出原始得分中最大的 $K$ 个值，同时记录对应的专家索引：

$$
    \begin{cases}
    \text{topk\\_score}_{t,k} = \text{TopK}(\text{raw\\_score}_{t,:}, K) \\
    \text{topk\\_index}_{t,k} = \text{ArgTopK}(\text{raw\\_score}_{t,:}, K)
    \end{cases}
$$

    其中： $\text{topk\\_score} \in \mathbb{R}^{T \times K}$ （Top-K 得分张量）， $\text{topk\\_index} \in \mathbb{Z}^{T \times K}$ （Top-K 对应的专家索引张量）， $\text{TopK}(\cdot)$ 为取前 K 大值函数， $\text{ArgTopK}(\cdot)$ 为取前 K 大值对应索引的函数。
    Top-K 得分的可选归一化, 若 $\text{renormalize}$ 为 True，对每个 Token 的 Top-K 得分做求和归一化（加入稳定小量避免除零）；否则直接沿用 Top-K 得分：

$$
    \text{normed\\_score}_{t,k} = 
    \begin{cases} 
    \frac{\text{topk\\_score}_{t,k}}{\sum_{k'=0}^{K-1}\text{topk\\_score}_{t,k'} + \epsilon}, & \text{renormalize} = \text{True} \\
    \text{topk\\_score}_{t,k}, & \text{renormalize} = \text{False}
    \end{cases}
$$

    其中： $\text{normed\\_score} \in \mathbb{R}^{T \times K}$ ， $\epsilon > 0$ 为数值稳定小量（通常取 $10^{-6}$ ）。
    输出的可选缩放因子应用, 若 $\text{apply\\_routed\\_scaling\\_factor\\_on\\_output}$ 为 True，将归一化后的得分乘以路由缩放因子；否则直接沿用归一化得分：

$$
    \text{final\\_weight}_{t,k} = 
    \begin{cases} 
    \text{normed\\_score}_{t,k} \times \text{routed\\_scaling\\_factor}, & \text{apply\\_routed\\_scaling\\_factor\\_on\\_output} = \text{True} \\
    \text{normed\\_score}_{t,k}, & \text{apply\\_routed\\_scaling\\_factor\\_on\\_output} = \text{False}
    \end{cases}
$$

    其中： $\text{final\\_weight} \in \mathbb{R}^{T \times K}$ ，为最终的专家门控权重张量。
    算子最终双输出, 该融合算子输出两个张量，无额外中间张量：

$$
    \text{outputs} = (\text{final\\_weight}, \text{topk\\_index})
$$

    其中：主输出 $\text{final\\_weight}$ 为浮点型专家门控权重，用于后续专家输出的加权融合；辅输出 $\text{topk\\_index}$ 为整型专家索引，用于筛选激活的专家计算结果。

### 参数说明

- **gate_weights** (torch.Tensor, 出参): 每个 token 选中的 topk 个专家对应的归一化门控权重张量，形状为 B×S×K，数据类型为 float16/bfloat16
- **expert_indices** (torch.Tensor, 出参): 每个 token 选中的 topk 个专家的索引张量，形状为 B×S×K，数据类型为 int32
- **input_logits** (torch.Tensor, 入参): MoE 门控网络的原始输入预测张量，形状为 B×S×E，支持数据类型为 float16/bfloat16；其中 E 为专家总数，B 为批次维度，S 为序列长度维度
- **gate_bias** (torch.Tensor, 入参): MoE 门控网络的偏置张量，形状为 E，与输入的专家维度严格匹配，支持数据类型为 float16/bfloat16
- **topk** (int, 入参): 每个 token 需要选择的最优专家数量，为正整数，取值范围为 1 ≤ topk ≤ E
- **renormalize** (bool, 入参): 布尔型开关，是否对选中的 topk 个专家的权重做归一化处理，使单 token 下选中专家的权重之和为 1，默认值为 True
- **scaling_factor** (float, 入参): 门控权重的全局缩放系数，用于权重幅值的精细化调控，默认值为 1.0，无缩放效果

### 返回值

该算子无返回值，所有输出（选中专家的权重、专家索引）均通过指定的出参张量（gate_weights、expert_indices）返回。

### 约束与调用

- 所有输入/出参张量必须位于 CUDA 设备上
- input_logits 的形状必须为 B×S×E，gate_bias 的形状必须为 E，二者的专家维度 E 必须完全一致
- gate_weights、expert_indices 的形状必须为 B×S×K，与 input_logits 的批次维度 B、序列维度 S 保持一致，K 为入参 topk 的取值
- input_logits、gate_bias、gate_weights 支持的数据类型为 float16/bfloat16，expert_indices 必须为 int32 类型
- topk 必须为正整数，且数值不能超过专家总数 E，否则会触发索引越界错误
- 若 renormalize 设置为 True，单 token 下输出的 gate_weights 对应维度的权重求和结果恒等于 1.0，保证专家路由的权重分配合理性

### 调用示例

```python
import torch
import mcoplib.sgl_kernel
# --- 配置参数 ---
DEVICE = "cuda"
NUM_TOKENS = 64       
NUM_EXPERTS = 384     
TOP_K = 2           
RENORMALIZE = True    
ROUTED_SCALING_FACTOR = 1.0
APPLY_SCALING = False
DTYPE_VAL = torch.float32 
DTYPE_IDX = torch.int32   
torch.set_default_device(DEVICE)
print(f"Config: Tokens={NUM_TOKENS}, Experts={NUM_EXPERTS}, K={TOP_K}")
# 1. 准备输入数据
# gating_output 形状变为 [64, 384]
gating_output = torch.randn(NUM_TOKENS, NUM_EXPERTS, dtype=DTYPE_VAL)
# bias 形状变为 [384]
correction_bias = torch.randn(NUM_EXPERTS, dtype=DTYPE_VAL)
# 2. 执行算子
print(f"Running kimi_k2_moe_fused_gate (Op: {torch.ops.sgl_kernel.kimi_k2_moe_fused_gate})...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
results = torch.ops.sgl_kernel.kimi_k2_moe_fused_gate(
    gating_output,    
    correction_bias,  
    TOP_K,            
    RENORMALIZE,      
    ROUTED_SCALING_FACTOR, 
    APPLY_SCALING     
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功")
print("-" * 30)
# 3. 结果验证与解包
topk_weights = results[0]
topk_indices = results[1]
print("Sample Results (First Token):")
# 打印前 10 个 logits 示例
print(f"Raw Logits (first 10): {gating_output[0][:10].tolist()} ...")
print(f"Selected Idxs: {topk_indices[0].tolist()}")
print(f"Selected Wgts: {topk_weights[0].tolist()}")
# 验证形状
print(f"\nShape Verification:")
print(f"Weights Shape: {topk_weights.shape} (Expected: [{NUM_TOKENS}, {TOP_K}])")
print(f"Indices Shape: {topk_indices.shape} (Expected: [{NUM_TOKENS}, {TOP_K}])")
```
## 151. fused_qk_norm_rope

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```python
def fused_qk_norm_rope(
    gkv: torch.Tensor,
    num_heads_q: int,
    num_heads_k: int,
    num_heads_v: int,
    head_dim: int,
    eps: float,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    base: float,
    is_neox: bool,
    position_ids: torch.Tensor,
    factor: float,
    low: float,
    high: float,
    attention_factor: float
) -> None
```

### 功能描述

fused_qk_norm_rope 算子是面向 GPU 优化的融合计算算子，将 Query/Key 的权重映射、归一化操作与 RoPE（旋转位置编码）计算合并执行，减少 GPU 显存的读写开销，常用于大语言模型注意力机制模块的训练与推理流程。

- 计算公式：
	当前版本中，fused_qk_norm_rope 算子仅支持输入张量位于 CUDA 设备上

$$
\text{output}[b, s, idx] = 
\begin{cases} 
\text{RoPE}\left( \frac{\text{qkv}[b, s, idx] \cdot w_q}{\sqrt{\text{mean}(\text{qkv}[b, s, \text{q\\_range}]^2) + \text{eps}}}, \text{pos}_s \right) & idx \in \text{q\\_range} \\
\text{RoPE}\left( \frac{\text{qkv}[b, s, idx] \cdot w_k}{\sqrt{\text{mean}(\text{qkv}[b, s, \text{k\\_range}]^2) + \text{eps}}}, \text{pos}_s \right) & idx \in \text{k\\_range} \\
\text{qkv}[b, s, idx] & idx \in \text{v\\_range}
\end{cases}
$$

其中：

- $\text{qkv}$ ：输入张量，需位于 CUDA 设备上，形状记为 $S = (\text{batch\\_size}, \text{seq\\_len}, D)$ ， $D = (\text{num\\_heads\\_q}+\text{num\\_heads\\_k}+\text{num\\_heads\\_v}) \cdot \text{head\\_dim}$ ，为包含查询、键、值的融合张量
- $\text{num\\_heads\\_q}$ ：查询注意力头的数量，非负整数
- $\text{num\\_heads\\_k}$ ：键注意力头的数量，非负整数
- $\text{num\\_heads\\_v}$ ：值注意力头的数量，非负整数
- $\text{head\\_dim}$ ：单个注意力头的维度，正整数
- $\text{q\\_range}$ ： $\text{qkv}$ 中查询部分的索引范围，即 $[0, \text{num\\_heads\\_q} \cdot \text{head\\_dim})$
- $\text{k\\_range}$ ： $\text{qkv}$ 中键部分的索引范围，即 $[\text{num\\_heads\\_q} \cdot \text{head\\_dim}, (\text{num\\_heads\\_q}+\text{num\\_heads\\_k}) \cdot \text{head\\_dim})$
- $\text{v\\_range}$ ： $\text{qkv}$ 中值部分的索引范围，即 $[(\text{num\\_heads\\_q}+\text{num\\_heads\\_k}) \cdot \text{head\\_dim}, D)$
- $w_q$ ：查询头对应的权重张量，形状与 $\text{q\\_range}$ 维度匹配
- $w_k$ ：键头对应的权重张量，形状与 $\text{k\\_range}$ 维度匹配
- $\text{eps}$ ：防止除零的小常数，正浮点数
- $\text{pos}_s$ ：序列位置 $s$ 对应的位置索引，来自 $\text{position\\_ids}$ 张量
- $\text{Norm}(x) = \frac{x}{\sqrt{\text{mean}(x^2) + \text{eps}}}$ ：归一化操作，对张量对应部分的元素计算均值平方后做标准化
- $\text{RoPE}(\cdot, \text{pos}_s)$ ：旋转位置编码操作，基于位置索引 $\text{pos}_s$ 对张量进行旋转编码
- $\text{output}$ ：输出张量，形状与 $\text{qkv}$ 完全一致（即 $S = (\text{batch\\_size}, \text{seq\\_len}, D)$ ），存储融合处理后的结果
- $[b, s, idx]$ ：张量的多维索引， $b$ 为批次索引（ $0 \leq b < \text{batch\\_size}$ ）、 $s$ 为序列位置索引（ $0 \leq s < \text{seq\\_len}$ ）、 $idx$ 为维度索引（ $0 \leq idx < D$ ）
- $\cdot$ ：张量与权重的逐元素（或匹配维度）乘法运算

### 参数说明

- **gkv** (torch.Tensor, 入参/出参): 输入输出张量，用于承载融合计算后的 Q/K/V 相关结果，需部署在 CUDA 设备上
- **num_heads_q** (int, 入参): Query 对应的注意力头数量
- **num_heads_k** (int, 入参): Key 对应的注意力头数量
- **num_heads_v** (int, 入参): Value 对应的注意力头数量
- **head_dim** (int, 入参): 单个注意力头的特征维度，需满足算子内部的对齐约束（如特定数值的倍数）
- **eps** (float, 入参): 归一化操作中用于避免除零的微小平滑值
- **q_weight** (torch.Tensor, 入参): Query 对应的权重张量，形状需与 num_heads_q、head_dim 匹配，需部署在 CUDA 设备上
- **k_weight** (torch.Tensor, 入参): Key 对应的权重张量，形状需与 num_heads_k、head_dim 匹配，需部署在 CUDA 设备上
- **base** (float, 入参): RoPE 编码中的基数值，用于计算位置编码的缩放因子
- **is_neox** (bool, 入参): 是否采用 GPT-NeoX 风格的 RoPE 编码实现逻辑
- **position_ids** (torch.Tensor, 入参): 序列的位置索引张量，用于提供 RoPE 编码的位置信息，需部署在 CUDA 设备上
- **factor** (float, 入参): 融合计算流程中的缩放因子参数
- **low** (float, 入参): 计算过程中的数值下界参数
- **high** (float, 入参): 计算过程中的数值上界参数
- **attention_factor** (float, 入参): 注意力计算环节的缩放因子参数

### 返回值

计算结果通过入参`gkv`（引用传递）输出，无独立返回张量

### 约束与调用

- 所有输入张量必须部署在 CUDA 设备上
- 各张量的形状需满足注意力头数、头维度的匹配关系（如 q_weight 的形状需与 num_heads_q×head_dim 对齐）
- head_dim 需满足算子内部静态断言的对齐要求（如为特定数值的整数倍）
- 支持的数据类型：float16（torch.float16）、bfloat16（torch.bfloat16）
- position_ids 的形状需与输入序列的长度维度匹配

### 调用示例

```python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 42
DEVICE = "cuda"
# 维度设置
BATCH_SIZE = 2
SEQ_LEN = 128
HEAD_DIM = 128
NUM_HEADS_Q = 32
NUM_HEADS_K = 32
NUM_HEADS_V = 32
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
TOTAL_TOKENS = BATCH_SIZE * SEQ_LEN
HIDDEN_SIZE_QKV = (NUM_HEADS_Q + NUM_HEADS_K + NUM_HEADS_V) * HEAD_DIM
# 1. 准备数据
qkv = torch.randn((TOTAL_TOKENS, HIDDEN_SIZE_QKV), dtype=torch.bfloat16, device=DEVICE)
# 准备权重 (Weight)
q_weight = torch.randn((HEAD_DIM,), dtype=torch.bfloat16, device=DEVICE)
k_weight = torch.randn((HEAD_DIM,), dtype=torch.bfloat16, device=DEVICE)
position_ids = torch.arange(SEQ_LEN, device=DEVICE).unsqueeze(0).expand(BATCH_SIZE, -1).reshape(-1).to(torch.int)
# 其他标量参数
eps = 1e-5
base = 10000.0
is_neox = True
factor = 1.0
low = 0.0
high = 0.0
attention_factor = 1.0
# 2. 调用算子
print(f"Running fused_qk_norm_rope...")
print(f"Input shape: {qkv.shape}")
print(f"Position_ids dtype: {position_ids.dtype}") 
torch.ops.sgl_kernel.fused_qk_norm_rope(
    qkv,                
    NUM_HEADS_Q,
    NUM_HEADS_K,
    NUM_HEADS_V,
    HEAD_DIM,
    eps,
    q_weight,           
    k_weight,         
    base,
    is_neox,
    position_ids,       
    factor,
    low,
    high,
    attention_factor
)
print("执行成功 (Execution Success).")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 3. 验证结果
print(f"Output Mean: {qkv.float().mean().item():.4f}")
print(f"Output Std:  {qkv.float().std().item():.4f}")
```
## 152. weak_ref_tensor

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```python
def weak_ref_tensor(
    input: at::Tensor
) -> at::Tensor
```

### 功能描述

weak_ref_tensor 算子是面向 CUDA 张量的内存复用工具算子：基于输入 CUDA 张量的原始数据指针，复用其形状、步幅、数据类型等属性，创建一个共享原张量内存的新张量视图（不拷贝数据），用于避免不必要的显存数据拷贝，提升 CUDA 张量的内存复用效率，常用于大语言模型等显存敏感场景的张量内存管理。

- 计算公式：
	当前版本中，weak_ref_tensor 算子仅支持输入张量位于 CUDA 设备上

$$
\text{output}[i_1, i_2, ..., i_n] = \text{input}[i_1, i_2, ..., i_n]
$$

其中：

- $\text{input}$ ：输入张量，需位于 CUDA 设备上，形状记为 $S = (s_1, s_2, ..., s_n)$ ， $n$ 为张量维度数
- $\text{output}$ ：输出张量，形状与 $\text{input}$ 完全一致（即 $S = (s_1, s_2, ..., s_n)$ ），与 $\text{input}$ 共享数据存储
- $[i_1, i_2, ..., i_n]$ ：张量任意位置的多维索引，满足 $0 \leq i_k < s_k$ （ $k = 1, 2, ..., n$ ），覆盖张量所有元素
- $=$ ：表示输出张量对应位置元素与输入张量对应位置元素取值相同

### 参数说明

- **input** (at::Tensor, 入参): 输入的 CUDA 张量，算子会基于其数据指针、形状、步幅等属性创建新张量视图，必须是位于 CUDA 设备上的合法张量。

### 返回值

at::Tensor: 输出的新张量，与输入张量共享数据内存，形状、步幅、数据类型、设备等属性均与输入张量完全一致。

### 约束与调用

- 输入张量**必须位于 CUDA 设备上**，非 CUDA 张量会触发错误
- 新张量与输入张量共享内存，输入张量的生命周期需覆盖新张量的使用周期，否则会出现悬空指针风险
- 支持的张量数据类型与输入张量一致（如 float16（at::ScalarType::Half）、bfloat16（at::ScalarType::BFloat16）、float32 等）
- 输入张量需保持数据指针有效，非法或已释放的张量会导致新张量访问异常

### 调用示例

```python
import torch
import mcoplib.sgl_kernel
# 1. 准备数据 (必须在 CUDA 上)
torch.set_default_device("cuda")
input_tensor = torch.randn(4, 4096)
# 2. 算子执行
# 这里的 weak_ref_tensor 返回一个新的 Tensor，指向相同的显存
output_tensor = torch.ops.sgl_kernel.weak_ref_tensor(input_tensor)
# 3. 打印结果
print(f"Input Shape:  {input_tensor.shape}")
print(f"Output Shape: {output_tensor.shape}")
```
## 153. CalSumOp

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```cpp
template<typename T, typename D>
void CalSumOp(
    const T* __restrict input,
    const unsigned char* __restrict mask,
    D* __restrict dst,
    int width,
    int height,
    int stride,
    cudaStream_t stream
);
```

### 功能描述

CalSumOp 是基于 CUDA 并行实现的**带掩码筛选的张量求和算子**。该算子先通过`unsigned char`类型的 mask 筛选输入张量中的有效元素，再对有效元素进行求和计算，最终将结果写入输出张量。同时利用`cudaStream_t`管理异步执行，减少内存访问开销，提升计算效率，适用于需要按掩码过滤后求和的张量处理场景（如特征筛选后的聚合计算）。

- 计算公式：

$$
  \text{dst}[0] = \sum_{i=0}^{\text{height}-1} \sum_{j=0}^{\text{width}-1} \left( \text{input}[i \times \text{stride} + j] \times \mathbb{I}\{\text{mask}[i \times \text{stride} + j] \neq 0\} \right)
$$

  其中：

- $\text{input} \in \mathbb{R}^{\text{height} \times \text{width}}$ 是二维输入张量（实际内存布局由 stride 决定，支持非连续存储）
- $\text{mask} \in \{0, 1\}^{\text{height} \times \text{width}}$ 是二进制掩码张量，与 input 的维度和内存布局完全对齐
- $\text{dst} \in \mathbb{R}^1$ 是标量输出张量，唯一元素存储掩码筛选后的求和结果
- $\text{width} \in \mathbb{N}^+$ 是输入张量的宽度维度（列数），表示每行的元素数量
- $\text{height} \in \mathbb{N}^+$ 是输入张量的高度维度（行数），表示张量的总行数
- $\text{stride} \in \mathbb{N}^+$ 是输入/掩码张量的内存步长，即相邻行首元素的内存偏移量（以元素个数为单位）
- $\mathbb{I}\{\cdot\}$ 是指示函数，满足 $\mathbb{I}\{P\}=1$ （当条件 $P$ 为真）， $\mathbb{I}\{P\}=0$ （当条件 $P$ 为假）
- $i \times \text{stride} + j$ 是张量中位置 $(i, j)$ 对应的一维内存偏移索引（ $i$ 为行索引， $j$ 为列索引）
	CUDA 并行计算的线程映射规则：

$$
  \text{global\\_tid} = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}
$$



$$
  i = \lfloor \text{global\\_tid} / \text{width} \rfloor, \quad j = \text{global\\_tid} \bmod \text{width}
$$



$$
  \text{partial\\_sum}[\text{global\\_tid}] = \text{input}[i \times \text{stride} + j] \times \mathbb{I}\{\text{mask}[i \times \text{stride} + j] \neq 0\}
$$



$$
  \text{dst}[0] = \text{blockReduceSum}(\text{partial\\_sum}, \text{stream})
$$

  其中：

- $\text{global\\_tid} \in \mathbb{N}$ 是 CUDA 线程的全局唯一索引
- $\text{blockIdx.x} \in \mathbb{N}$ 是 CUDA 线程块的一维索引
- $\text{blockDim.x} \in \mathbb{N}^+$ 是每个 CUDA 线程块的线程数量
- $\text{threadIdx.x} \in \mathbb{N}$ 是线程块内的线程索引
- $\text{partial\\_sum}$ 是线程级局部求和缓存张量
- $\text{blockReduceSum}(\cdot, \cdot)$ 是 CUDA 块级归约求和函数，基于指定的`stream`异步执行全局求和

### 参数说明

- **input** (const T* __restrict, 入参): 输入张量（模板类型 T），存储待求和的原始数据。
- **mask** (const unsigned char* __restrict, 入参): 掩码张量，通过元素值标记`input`中参与求和的有效元素（通常非 0 为有效）。
- **dst** (D* __restrict, 出参): 输出张量（模板类型 D），存储掩码筛选后的求和结果。
- **width** (int, 入参): 输入张量的宽度维度，用于确定维度范围。
- **height** (int, 入参): 输入张量的高度维度，用于确定维度范围。
- **stride** (int, 入参): 输入张量的步长，用于计算元素的内存偏移地址。
- **stream** (cudaStream_t, 入参): CUDA 流，用于管理算子的异步执行流程。

### 约束与调用

- 所有张量（`input`/`mask`/`dst`）必须存储在 CUDA 设备内存中。
- 支持的模板类型：`T`（输入类型）包括`char`、`short`、`float`等；`D`（输出类型）包括`double`等（以实际模板实例化为准）。
- `mask`的元素类型固定为`unsigned char`，有效元素的标记规则需与业务逻辑一致。
- `width`/`height`/`stride`的取值需匹配输入张量的实际维度布局，避免内存越界。
- 需依赖 CUDA 运行时环境，支持 CUDA 流操作及并行核函数执行。

### 调用示例

```C++
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"
#include "calsum.h"  
// 封装CUDA错误检查宏（避免隐藏bug）
#define CHECK_CUDA_ERR(err) \
    do { \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                      << " at line " << __LINE__ << std::endl; \
            exit(1); \
        } \
    } while (0)
int main() {
    // 1. 定义输入参数（示例：3x2的矩阵，连续存储，stride=宽度）
    const int width = 2;     // 每行元素个数
    const int height = 3;    // 总行数
    const int stride = width;// 行步长（连续存储时等于width）
    const int num_elems = stride * height; // 总元素数（内存维度）
    // 2. 构造Host端输入数据
    // input: [1,2, 3,4, 5,6] → 3行2列的矩阵
    std::vector<float> input_h = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    // mask: [1,0, 1,1, 0,1] → 仅标记部分元素参与求和
    std::vector<unsigned char> mask_h = {1, 0, 1, 1, 0, 1};
    std::vector<double> dst_h(1, 0.0); // 输出为标量（仅1个元素）
    // 3. 分配Device端内存（带错误检查）
    float* input_d = nullptr;
    unsigned char* mask_d = nullptr;
    double* dst_d = nullptr;
    CHECK_CUDA_ERR(cudaMalloc(&input_d, num_elems * sizeof(float)));
    CHECK_CUDA_ERR(cudaMalloc(&mask_d, num_elems * sizeof(unsigned char)));
    CHECK_CUDA_ERR(cudaMalloc(&dst_d, dst_h.size() * sizeof(double)));
    // 4. Host → Device 拷贝数据（带错误检查）
    CHECK_CUDA_ERR(cudaMemcpy(input_d, input_h.data(), num_elems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERR(cudaMemcpy(mask_d, mask_h.data(), num_elems * sizeof(unsigned char), cudaMemcpyHostToDevice));
    // 初始化输出显存为0（可选，确保初始值干净）
    CHECK_CUDA_ERR(cudaMemset(dst_d, 0, dst_h.size() * sizeof(double)));
    // 5. 调用CalSumOp<float, double>算子（指定输入float，输出double，使用默认流）
    CalSumOp<float, double>(
        input_d,
        mask_d,
        dst_d,
        width,
        height,
        stride,
        (cudaStream_t)0  // 使用CUDA默认流
    );
    // 等待CUDA核函数执行完成（必须加，避免结果未计算完成就读取）
    CHECK_CUDA_ERR(cudaDeviceSynchronize());
    // 6. Device → Host 拷贝结果（带错误检查）
    CHECK_CUDA_ERR(cudaMemcpy(dst_h.data(), dst_d, dst_h.size() * sizeof(double), cudaMemcpyDeviceToHost));
    // 7. 验证结果（预期求和：1 + 3 + 4 + 6 = 14）
    std::cout << "CalSumOp<float, double> 运算结果：" << std::endl;
    std::cout << "掩码筛选后的求和值 = " << dst_h[0] << std::endl;
    // 8. 释放Device内存
    cudaFree(input_d);
    cudaFree(mask_d);
    cudaFree(dst_d);
    return 0;
}
```
## 154. CountNoZeroOp

### 支持的产品型号

- - Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```cpp
template<typename T, typename D>
void CountNoZeroOp(
    const T* __restrict input,
    const unsigned char* __restrict mask,
    D* __restrict dst,
    int width,
    int height,
    int stride,
    cudaStream_t stream
);
```

### 功能描述

CountNoZeroOp 算子实现了输入张量中非零元素的并行统计功能，支持结合掩码（mask）筛选特定位置后统计对应区域的非零元素数量。算子通过双版本 CUDA 核函数（带 mask/不带 mask）、共享内存缓存、线程同步与归约等优化手段，减少全局内存访问开销，提升并行计算效率，适用于张量有效元素计数的场景。

- 计算公式：

$$
  \text{count}_{\text{non-zero}} = \sum_{i=0}^{\text{height}-1} \sum_{j=0}^{\text{width}-1} \mathbb{I}\left( \text{input}[i \times \text{stride} + j] \neq 0 \right)
$$

  若启用掩码（mask）筛选统计区域，计算公式为：

$$
  \text{count}_{\text{non-zero}}^{\text{masked}} = \sum_{i=0}^{\text{height}-1} \sum_{j=0}^{\text{width}-1} \mathbb{I}\left( \text{mask}[i \times \text{stride} + j] = 1 \land \text{input}[i \times \text{stride} + j] \neq 0 \right)
$$

  其中：

- $\mathbb{I}(\cdot)$ 是指示函数，满足条件时取值为 $1$ ，否则为 $0$
- $\text{input}[i \times \text{stride} + j] \in \mathbb{T}$ 是输入张量在 $(i, j)$ 位置的元素， $\mathbb{T}$ 为支持的数值类型（int、short、float、double、unsigned char 等）
- $\text{mask}[i \times \text{stride} + j] \in \{0,1\}$ 是掩码张量在 $(i, j)$ 位置的元素， $1$ 表示统计该位置， $0$ 表示跳过
- $\text{count}_{\text{non-zero}} \in \mathbb{D}$ 是无掩码时的非零元素总数， $\mathbb{D}$ 为整数类型（如 int32、int64）
- $\text{count}_{\text{non-zero}}^{\text{masked}} \in \mathbb{D}$ 是带掩码时的非零元素总数
- $\text{height} \in \mathbb{N}^+$ 是输入张量的高度维度大小
- $\text{width} \in \mathbb{N}^+$ 是输入张量的宽度维度大小
- $\text{stride} \in \mathbb{N}^+$ 是输入张量的内存步长（单行列数对应的内存偏移量，满足 $\text{stride} \geq \text{width}$ ）
	并行计算时，算子将二维统计任务拆分到线程块/线程中，单线程负责的子区域计数归约公式为：

$$
  \text{count}_{\text{thread}} = \sum_{(i,j) \in \Omega_{\text{thread}}} \mathbb{I}\left( \text{cond}(i,j) \right)
$$



$$
  \text{count}_{\text{non-zero}} = \sum_{\text{thread} \in \text{all\\_threads}} \text{count}_{\text{thread}}
$$

  其中：

- $\Omega_{\text{thread}}$ 是单个线程负责统计的 $(i, j)$ 位置集合
- $\text{cond}(i, j)$ 是统计条件（无掩码时为 $\text{input}[i \times \text{stride} + j] \neq 0$ ，带掩码时为 $\text{mask}[i \times \text{stride} + j] = 1 \land \text{input}[i \times \text{stride} + j] \neq 0$ ）
- $\text{count}_{\text{thread}} \in \mathbb{D}$ 是单个线程统计得到的子区域非零元素数

### 参数说明

- **input** (const T* __restrict, 入参): 待统计的输入张量设备指针，存储原始数据
- **mask** (const unsigned char* __restrict, 入参): 掩码张量设备指针，用于指定需统计的元素位置（可选，未启用时执行全量非零统计）
- **dst** (D* __restrict, 出参): 输出张量设备指针，存储最终统计得到的非零元素总数
- **width** (int, 入参): 输入张量的宽度维度大小
- **height** (int, 入参): 输入张量的高度维度大小
- **stride** (int, 入参): 输入张量的内存步长（单行列数对应的内存偏移量）
- **stream** (cudaStream_t, 入参): CUDA 异步流，用于控制算子的执行流

### 返回值

无返回值，统计结果直接写入`dst`指针指向的设备存储区域

### 约束与调用

- 所有张量（input、mask、dst）必须分配在 CUDA 设备内存上
- 模板参数`T`支持的数据类型：int、short、float、double、unsigned char 等（需与输入数据类型匹配）
- 模板参数`D`需为整数类型（用于存储计数结果）
- 若使用 mask，mask 的元素数量需与 input 的统计区域维度匹配
- stride 需大于等于 width，确保张量内存布局的有效性
- 核函数线程配置需符合模板参数（如 NM_THREADS）的约束

### 调用示例

```C++
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"
#include "count_nozero.h"  
// 封装CUDA错误检查宏
#define CHECK_CUDA_ERR(err) \
    do { \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                      << " at line " << __LINE__ << std::endl; \
            exit(1); \
        } \
    } while (0)
int main() {
    // 1. 定义输入参数
    const int width = 3;    // 每行3个元素
    const int height = 2;   // 共2行
    const int stride = width;
    const int num_elems = stride * height;
    // 2. 构造Host端输入数据
    // Input: [ 0.0, 1.5, 0.0, 
    // -2.0, 0.0, 3.0 ]
    std::vector<float> input_h = {0.0f, 1.5f, 0.0f, -2.0f, 0.0f, 3.0f};
    // Mask: [ 1, 1, 1,
    //         1, 1, 0 ]-> 最后一个元素(3.0)被mask掉，应该不参与计数
    std::vector<unsigned char> mask_h = {1, 1, 1, 1, 1, 0};
    // Output: 注意这里改为 int，因为截图显示 CountNoZeroOp<float, int>
    std::vector<int> dst_h(1, 0); 
    // 3. 分配Device端内存
    float* input_d = nullptr;
    unsigned char* mask_d = nullptr;
    int* dst_d = nullptr;
    CHECK_CUDA_ERR(cudaMalloc(&input_d, num_elems * sizeof(float)));
    CHECK_CUDA_ERR(cudaMalloc(&mask_d, num_elems * sizeof(unsigned char)));
    CHECK_CUDA_ERR(cudaMalloc(&dst_d, dst_h.size() * sizeof(int)));
    // 4. Host → Device 拷贝数据
    CHECK_CUDA_ERR(cudaMemcpy(input_d, input_h.data(), num_elems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERR(cudaMemcpy(mask_d, mask_h.data(), num_elems * sizeof(unsigned char), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERR(cudaMemset(dst_d, 0, dst_h.size() * sizeof(int))); // 初始化输出为0
    // 5. 调用 CountNoZeroOp<float, int> 算子
    // 根据截图第157行：template void CountNoZeroOp<float, int>(...)
    CountNoZeroOp<float, int>(
        input_d,
        mask_d,     // 如果传 nullptr，则对应截图代码里的 else 分支（无mask模式）
        dst_d,
        width,
        height,
        stride,
        (cudaStream_t)0
    );
    // 等待核函数完成
    CHECK_CUDA_ERR(cudaDeviceSynchronize());
    // 6. Device → Host 拷贝结果
    CHECK_CUDA_ERR(cudaMemcpy(dst_h.data(), dst_d, dst_h.size() * sizeof(int), cudaMemcpyDeviceToHost));
    // 预期结果: 2
    std::cout << "CountNoZeroOp<float, int> 运算结果：" << std::endl;
    std::cout << "非零元素个数 (经过Mask筛选) = " << dst_h[0] << std::endl;
    // 8. 释放内存
    cudaFree(input_d);
    cudaFree(mask_d);
    cudaFree(dst_d);
    return 0;
}
```
## 155. MeanStdevOp

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```cpp
template<typename T, typename D>
void MeanStdevOp(
    const T* __restrict input,
    D* __restrict mean,
    D* __restrict std,
    int width,
    int height,
    int stride,
    cudaStream_t stream
);
```

### 功能描述

MeanStdevOp 算子实现了输入张量的**均值与标准差**的 CUDA 并行计算。该算子分两步完成：

1. 对输入数据做并行求和，计算出张量的均值；
2. 基于均值计算每个元素与均值差的平方和，进一步得到标准差。
	这种并行化实现减少了计算耗时，常用于数据预处理、模型特征归一化等需要统计量的场景。

- 计算公式：

$$
  \mu = \frac{1}{W \times H} \sum_{i=0}^{H-1} \sum_{j=0}^{W-1} x_{i,j}
$$



$$
  \sigma = \sqrt{\frac{1}{W \times H} \sum_{i=0}^{H-1} \sum_{j=0}^{W-1} (x_{i,j} - \mu)^2}
$$

  其中：

- $x_{i, j} \in \mathbb{R}$ 是输入张量 $\text{input}$ 中第 $i$ 行第 $j$ 列的有效元素，实际存储位置为 $\text{input}[i \times \text{stride} + j]$
- $\mu \in \mathbb{R}$ 是输入张量所有有效元素的均值，计算结果写入 $\text{mean}$ 指针指向的 CUDA 设备内存
- $\sigma \in \mathbb{R}$ 是输入张量所有有效元素的总体标准差，计算结果写入 $\text{std}$ 指针指向的 CUDA 设备内存
- $W \in \mathbb{N}^+$ 是输入张量的有效宽度（对应算子参数 $\text{width}$ ）
- $H \in \mathbb{N}^+$ 是输入张量的高度（对应算子参数 $\text{height}$ ）
- $\text{stride} \in \mathbb{N}^+$ 是输入张量的存储步长（每行实际存储的元素数，需满足 $\text{stride} \geq W$ ）
- $\mathbb{N}^+$ 表示正整数集合
	若需计算样本标准差（除以 $W \times H - 1$ ），算子可扩展为：

$$
  \sigma_{\text{sample}} = \sqrt{\frac{1}{W \times H - 1} \sum_{i=0}^{H-1} \sum_{j=0}^{W-1} (x_{i,j} - \mu)^2}
$$

  其中 $\sigma_{\text{sample}} \in \mathbb{R}$ 为样本标准差，适用于小批量数据统计场景。

### 参数说明

- **input** (const T* __restrict, 入参): 待计算统计量的设备端输入张量指针
- **mean** (D* __restrict, 出参): 存储计算结果的设备端均值指针
- **std** (D* __restrict, 出参): 存储计算结果的设备端标准差指针
- **width** (int, 入参): 输入张量的有效宽度（每行有效元素数）
- **height** (int, 入参): 输入张量的高度（行数）
- **stride** (int, 入参): 输入张量的存储步长（每行实际存储的元素数，含填充）
- **stream** (cudaStream_t, 入参): 执行计算的 CUDA 流（管理异步任务队列）

### 约束与调用

- 所有张量（input、mean、std）必须位于 CUDA 设备内存中
- 支持的数据类型：模板参数 T/D 兼容 float 等数值类型（代码包含 float 的特化实现）
- 需满足`stride ≥ width`（步长需不小于有效宽度，匹配存储布局）
- **stream**需为有效的 CUDA 流对象（可传`cudaStreamDefault`使用默认流）

### 调用示例

```C++
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"
#include "meanstdev.h"  
// 封装CUDA错误检查宏（避免隐藏bug）
#define CHECK_CUDA_ERR(err) \
    do { \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                      << " at line " << __LINE__ << std::endl; \
            exit(1); \
        } \
    } while (0)
int main() {
    // 1. 定义输入参数（2x2矩阵，连续存储无填充）
    const int width = 2;     // 有效宽度
    const int height = 2;    // 高度
    const int stride = width;// 存储步长（无填充，等于有效宽度）
    const int num_elems = stride * height; // 总存储元素数
    // 2. 构造Host端输入数据（2x2矩阵：[[1.0, 2.0], [3.0, 4.0]]）
    // 预期均值：(1+2+3+4)/4 = 2.5；预期总体标准差：sqrt(5/4) ≈ 1.11803
    std::vector<float> input_h = {1.0f, 2.0f, 3.0f, 4.0f};
    // Host端存储均值/标准差的变量
    float mean_h = 0.0f;
    float std_h = 0.0f;
    // 3. 分配Device端内存（带错误检查）
    float* input_d = nullptr;  // 输入张量设备内存
    float* mean_d = nullptr;   // 均值结果设备内存（单个值）
    float* std_d = nullptr;    // 标准差结果设备内存（单个值）
    CHECK_CUDA_ERR(cudaMalloc(&input_d, num_elems * sizeof(float)));
    CHECK_CUDA_ERR(cudaMalloc(&mean_d, sizeof(float)));
    CHECK_CUDA_ERR(cudaMalloc(&std_d, sizeof(float)));
    // 4. Host → Device 拷贝输入数据（带错误检查）
    CHECK_CUDA_ERR(cudaMemcpy(input_d, input_h.data(), num_elems * sizeof(float), cudaMemcpyHostToDevice));
    // 5. 调用MeanStdevOp算子（模板参数T=float, D=float；使用默认CUDA流）
    MeanStdevOp<float, float>(
        input_d, 
        mean_d, 
        std_d, 
        width, 
        height, 
        stride, 
        cudaStreamDefault  // 显式使用默认流，替代(0)更规范
    );
    // 等待CUDA核函数执行完成（必须加，确保结果就绪）
    CHECK_CUDA_ERR(cudaDeviceSynchronize());
    // 6. Device → Host 拷贝结果（均值+标准差）
    CHECK_CUDA_ERR(cudaMemcpy(&mean_h, mean_d, sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA_ERR(cudaMemcpy(&std_h, std_d, sizeof(float), cudaMemcpyDeviceToHost));
    // 7. 验证/打印结果
    std::cout << "MeanStdevOp<float, float> 运算结果：" << std::endl;
    std::cout << "输入矩阵：" << std::endl;
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            std::cout << input_h[i * stride + j] << " ";
        }
        std::cout << std::endl;
    }
    std::cout << "计算得到的均值：" << mean_h << "（预期：2.5）" << std::endl;
    std::cout << "计算得到的总体标准差：" << std_h << "（预期≈1.11803）" << std::endl;
    // 8. 释放Device内存
    CHECK_CUDA_ERR(cudaFree(input_d));
    CHECK_CUDA_ERR(cudaFree(mean_d));
    CHECK_CUDA_ERR(cudaFree(std_d));
    return 0;
}
```
## 156. fused_postprocess_yuv420

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```c
void fused_postprocess_yuv420(
    const float* __restrict inputData,
    uint8_t* __restrict yuv420Data,
    int width,
    int height,
    float scale,
    cudaStream_t stream
);
```

### 功能描述

fused_postprocess_yuv420 是融合式后处理算子，负责将输入的 float 类型数据转换为 YUV420 格式的图像数据。过程集成了颜色空间转换、数据缩放等步骤，通过融合操作减少内存访问次数，提升计算效率；基于 CUDA 执行，支持通过 CUDA 流实现异步计算。

- 计算公式：
	该算子实现 $float$ 类型 RGB 数据到 $uint8_t$ 类型 YUV420 格式的转换，包含数据缩放、颜色空间转换与格式排布：

$$
  R' = \text{round}(inputData_{(y,x,0)} \times scale),\ G' = \text{round}(inputData_{(y,x,1)} \times scale),\ B' = \text{round}(inputData_{(y,x,2)} \times scale)
$$



$$
  R' = \max(0, \min(255, R')),\ G' = \max(0, \min(255, G')),\ B' = \max(0, \min(255, B'))
$$



$$
  Y(x,y) = 0.299 \times R' + 0.587 \times G' + 0.114 \times B'
$$



$$
  U(x,y) = -0.147 \times R' - 0.289 \times G' + 0.436 \times B' + 128
$$



$$
  V(x,y) = 0.615 \times R' - 0.515 \times G' - 0.100 \times B' + 128
$$



$$
  \text{yuv420Data}[y \times width + x] = \text{round}(Y(x,y))
$$



$$
  \text{yuv420Data}[height \times width + (y//2) \times (width//2) + (x//2)] = \text{round}(\text{avg}_{2×2}U(x,y))
$$



$$
  \text{yuv420Data}[height \times width + \frac{height \times width}{4} + (y//2) \times (width//2) + (x//2)] = \text{round}(\text{avg}_{2×2}V(x,y))
$$

  其中：

- $inputData \in \mathbb{R}^{height \times width \times 3}$ ： $float$ 类型输入张量，存储每个像素的 $R、G、B$ 通道值（对应索引 $0、1、2$ ）
- $yuv420Data \in \mathbb{U}^{height \times width + \frac{height \times width}{2}}$ ： $uint8_t$ 类型输出张量，存储 YUV420 格式数据
- $width, height \in \mathbb{N}^+$ ：目标图像的宽度与高度
- $scale \in \mathbb{R}^+$ ：输入数据的缩放因子
- $R', G', B' \in \mathbb{N}$ ：缩放并裁剪后的 RGB 通道值，范围 $[0,255]$
- $Y (x, y), U (x, y), V (x, y) \in \mathbb{R}$ ：转换后的 YUV 分量值
- $\text{avg}_{2×2}U (x, y)$ ： $2×2$ 像素块内 $U$ 分量的均值
- $\text{avg}_{2×2}V (x, y)$ ： $2×2$ 像素块内 $V$ 分量的均值

### 参数说明

- **inputData** (const float* __restrict, 入参): 待处理的 float 类型输入张量，存储原始数据
- **yuv420Data** (uint8_t* __restrict, 出参): 输出缓冲区，存储转换后的 YUV420 格式图像数据（uint8_t 类型）
- **width** (int, 入参): 目标图像的宽度
- **height** (int, 入参): 目标图像的高度
- **scale** (float, 入参): 数据缩放因子，用于调整输入数据的数值范围
- **stream** (cudaStream_t, 入参): CUDA 流对象，指定算子异步执行的流

### 约束与调用

- 所有指针对应的内存必须位于 CUDA 设备上
- inputData 的维度需与 width、height 对应的图像数据量匹配
- 支持的输入类型：float；输出类型：uint8_t

### 调用示例

```cpp
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"
#include "process_interface.h"  
int main() {
    // 1. 定义输入参数（2x2 RGB图像，简化验证）
    const int width = 2;                 // 图像宽度
    const int height = 2;                // 图像高度
    const float scale = 255.0f;          // 缩放因子（将float[0,1]映射到uint8[0,255]）
    const int input_elems = height * width * 3;  // RGB输入元素数（2*2*3=12）
    // YUV420输出大小：Y(2*2) + U(1*1) + V(1*1) = 6字节
    const int yuv420_elems = height * width + (height/2)*(width/2) + (height/2)*(width/2);
    // 2. 构造Host端输入数据（RGB全1.0f，缩放后为255）
    std::vector<float> inputData_h(input_elems, 1.0f);  
    // 存储YUV420结果的Host数组
    std::vector<uint8_t> yuv420Data_h(yuv420_elems, 0);  
    // 3. 分配Device端内存（带错误检查）
    float* inputData_d = nullptr;
    uint8_t* yuv420Data_d = nullptr;
    CHECK_CUDA_ERR(cudaMalloc(&inputData_d, input_elems * sizeof(float)));
    CHECK_CUDA_ERR(cudaMalloc(&yuv420Data_d, yuv420_elems * sizeof(uint8_t)));
    // 4. Host → Device 拷贝数据
    CHECK_CUDA_ERR(cudaMemcpy(inputData_d, inputData_h.data(), input_elems * sizeof(float), cudaMemcpyHostToDevice));
    // 5. 创建CUDA流并调用算子
    cudaStream_t stream = nullptr;
    CHECK_CUDA_ERR(cudaStreamCreate(&stream));
    fused_postprocess_yuv420(inputData_d, yuv420Data_d, width, height, scale, stream);
    // 等待CUDA流执行完成
    CHECK_CUDA_ERR(cudaStreamSynchronize(stream));
    // 6. Device → Host 拷贝结果
    CHECK_CUDA_ERR(cudaMemcpy(yuv420Data_h.data(), yuv420Data_d, yuv420_elems * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    // 7. 验证结果（预期：Y全255，U/V均为128）
    std::cout << "fused_postprocess_yuv420 运算结果：" << std::endl;
    std::cout << "Y分量：";
    for (int i = 0; i < height*width; ++i) {
        std::cout << (int)yuv420Data_h[i] << " ";
    }
    std::cout << "\nU分量：" << (int)yuv420Data_h[height*width] << std::endl;
    std::cout << "V分量：" << (int)yuv420Data_h[height*width + 1] << std::endl;
    // 8. 释放资源
    cudaStreamDestroy(stream);
    cudaFree(inputData_d);
    cudaFree(yuv420Data_d);
    return 0;
}
```
## 157. fused_postprocess_nv12

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```cpp
void fused_postprocess_nv12(
    const float* __restrict inputData,
    uint8_t* __restrict nv12Data,
    int width,
    int height,
    float scale,
    cudaStream_t stream
);
```

### 功能描述

fused_postprocess_nv12 是融合式后处理算子，负责将输入的 float 类型数据转换为 NV12 格式的图像数据。集成了颜色空间转换、数据缩放等步骤，通过融合操作优化性能；基于 CUDA 执行，支持通过 CUDA 流实现异步计算。

- 计算公式：
	该算子实现 $float$ 类型 RGB 数据到 $uint8_t$ 类型 NV12 格式的转换，包含数据缩放、颜色空间转换与格式排布：

$$
  R' = \text{round}(inputData_{(y,x,0)} \times scale),\ G' = \text{round}(inputData_{(y,x,1)} \times scale),\ B' = \text{round}(inputData_{(y,x,2)} \times scale)
$$



$$
  R' = \max(0, \min(255, R')),\ G' = \max(0, \min(255, G')),\ B' = \max(0, \min(255, B'))
$$



$$
  Y(x,y) = 0.299 \times R' + 0.587 \times G' + 0.114 \times B'
$$



$$
  U(x,y) = -0.147 \times R' - 0.289 \times G' + 0.436 \times B' + 128
$$



$$
  V(x,y) = 0.615 \times R' - 0.515 \times G' - 0.100 \times B' + 128
$$



$$
  \text{nv12Data}[y \times width + x] = \text{round}(Y(x,y))
$$



$$
  \text{nv12Data}[height \times width + 2 \times [(y//2) \times (width//2) + (x//2)]] = \text{round}(\text{avg}_{2×2}U(x,y))
$$



$$
  \text{nv12Data}[height \times width + 2 \times [(y//2) \times (width//2) + (x//2)] + 1] = \text{round}(\text{avg}_{2×2}V(x,y))
$$

  其中：

- $inputData \in \mathbb{R}^{height \times width \times 3}$ ： $float$ 类型输入张量，存储每个像素的 $R、G、B$ 通道值（对应索引 $0、1、2$ ）
- $nv12Data \in \mathbb{U}^{height \times width + \frac{height \times width}{2}}$ ： $uint8_t$ 类型输出张量，存储 NV12 格式数据
- $width, height \in \mathbb{N}^+$ ：目标图像的宽度与高度
- $scale \in \mathbb{R}^+$ ：输入数据的缩放因子
- $R', G', B' \in \mathbb{N}$ ：缩放并裁剪后的 RGB 通道值，范围 $[0,255]$
- $Y (x, y), U (x, y), V (x, y) \in \mathbb{R}$ ：转换后的 YUV 分量值
- $\text{avg}_{2×2}U (x, y)$ ： $2×2$ 像素块内 $U$ 分量的均值
- $\text{avg}_{2×2}V (x, y)$ ： $2×2$ 像素块内 $V$ 分量的均值

### 参数说明

- **inputData** (const float* __restrict, 入参): 待处理的 float 类型输入张量，存储原始数据
- **nv12Data** (uint8_t* __restrict, 出参): 输出缓冲区，存储转换后的 NV12 格式图像数据（uint8_t 类型）
- **width** (int, 入参): 目标图像的宽度
- **height** (int, 入参): 目标图像的高度
- **scale** (float, 入参): 数据缩放因子，用于调整输入数据的数值范围
- **stream** (cudaStream_t, 入参): CUDA 流对象，指定算子异步执行的流

### 约束与调用

- 所有指针对应的内存必须位于 CUDA 设备上
- inputData 的维度需与 width、height 对应的图像数据量匹配
- 支持的输入类型：float；输出类型：uint8_t

### 调用示例

```cpp
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"
#include "process_interface.h"  
int main() {
    // 1. 定义输入参数（2x2 RGB图像，简化验证）
    const int width = 2;                 // 图像宽度
    const int height = 2;                // 图像高度
    const float scale = 255.0f;          // 缩放因子（将float[0,1]映射到uint8[0,255]）
    const int input_elems = height * width * 3;  // RGB输入元素数（2*2*3=12）
    // NV12输出大小：Y(2*2) + UV(1*1*2) = 6字节
    const int nv12_elems = height * width + (height/2)*(width/2)*2;
    // 2. 构造Host端输入数据（RGB全1.0f，缩放后为255）
    std::vector<float> inputData_h(input_elems, 1.0f);  
    // 存储NV12结果的Host数组
    std::vector<uint8_t> nv12Data_h(nv12_elems, 0);  
    // 3. 分配Device端内存（带错误检查）
    float* inputData_d = nullptr;
    uint8_t* nv12Data_d = nullptr;
    CHECK_CUDA_ERR(cudaMalloc(&inputData_d, input_elems * sizeof(float)));
    CHECK_CUDA_ERR(cudaMalloc(&nv12Data_d, nv12_elems * sizeof(uint8_t)));
    // 4. Host → Device 拷贝数据
    CHECK_CUDA_ERR(cudaMemcpy(inputData_d, inputData_h.data(), input_elems * sizeof(float), cudaMemcpyHostToDevice));
    // 5. 创建CUDA流并调用算子
    cudaStream_t stream = nullptr;
    CHECK_CUDA_ERR(cudaStreamCreate(&stream));
    fused_postprocess_nv12(inputData_d, nv12Data_d, width, height, scale, stream);
    // 等待CUDA流执行完成
    CHECK_CUDA_ERR(cudaStreamSynchronize(stream));
    // 6. Device → Host 拷贝结果
    CHECK_CUDA_ERR(cudaMemcpy(nv12Data_h.data(), nv12Data_d, nv12_elems * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    // 7. 验证结果（预期：Y全255，U=128、V=128）
    std::cout << "fused_postprocess_nv12 运算结果：" << std::endl;
    std::cout << "Y分量：";
    for (int i = 0; i < height*width; ++i) {
        std::cout << (int)nv12Data_h[i] << " ";
    }
    std::cout << "\nU分量：" << (int)nv12Data_h[height*width] << std::endl;
    std::cout << "V分量：" << (int)nv12Data_h[height*width + 1] << std::endl;
    // 8. 释放资源
    cudaStreamDestroy(stream);
    cudaFree(inputData_d);
    cudaFree(nv12Data_d);
    return 0;
}
```
## 158. fused_preprocess_yuv420

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```cpp
void fused_preprocess_yuv420(
    const uint8_t* __restrict yuv420Data,
    float* __restrict outputData,
    int width,
    int height,
    float scale,
    cudaStream_t stream
);
```

### 功能描述

fused_preprocess_yuv420 算子实现了 YUV420 格式图像数据的融合预处理操作，包含 YUV 颜色空间转换、数值归一化（偏移、范围裁剪）及缩放等步骤。通过融合多步操作降低内存访问开销，提升了图像预处理效率，适用于图像/视频类 AI 模型的输入预处理环节。

- 计算公式：

$$
  \begin{align*}
  &\text{Step 1: 提取YUV420格式Y/U/V分量} \\
  &Y(i,j) = \text{yuv420Data}[i \times \text{width} + j] \\
  &U(i,j) = \text{yuv420Data}\left[\text{width} \times \text{height} + \left\lfloor \frac{i}{2} \right\rfloor \times \frac{\text{width}}{2} + \left\lfloor \frac{j}{2} \right\rfloor\right] \\
  &V(i,j) = \text{yuv420Data}\left[\text{width} \times \text{height} \times 5/4 + \left\lfloor \frac{i}{2} \right\rfloor \times \frac{\text{width}}{2} + \left\lfloor \frac{j}{2} \right\rfloor\right] \\
  &\text{Step 2: YUV420转RGB（BT.601标准）} \\
  &R(i,j) = 1.164 \times (Y(i,j)-16) + 1.596 \times (V(i,j)-128) \\
  &G(i,j) = 1.164 \times (Y(i,j)-16) - 0.813 \times (V(i,j)-128) - 0.391 \times (U(i,j)-128) \\
  &B(i,j) = 1.164 \times (Y(i,j)-16) + 2.018 \times (U(i,j)-128) \\
  &\text{Step 3: 数值裁剪与缩放} \\
  &R_{\text{norm}}(i,j) = \text{clip}\left(R(i,j), 0, 255\right) \times \frac{\text{scale}}{255} \\
  &G_{\text{norm}}(i,j) = \text{clip}\left(G(i,j), 0, 255\right) \times \frac{\text{scale}}{255} \\
  &B_{\text{norm}}(i,j) = \text{clip}\left(B(i,j), 0, 255\right) \times \frac{\text{scale}}{255} \\
  &\text{Step 4: 输出赋值} \\
  &\text{outputData}[i \times \text{width} \times 3 + j \times 3 + c] = 
  \begin{cases}
  R_{\text{norm}}(i,j) & c=0 \\
  G_{\text{norm}}(i,j) & c=1 \\
  B_{\text{norm}}(i,j) & c=2
  \end{cases}
  \end{align*}
$$

  其中：

- $Y (i, j) \in \mathbb{Z}_{[0,255]}$ 是 YUV420 格式中位置 $(i, j)$ 的亮度分量
- $U (i, j) \in \mathbb{Z}_{[0,255]}$ 是 YUV420 格式中位置 $(i, j)$ 的蓝色色度分量（色度 U）
- $V (i, j) \in \mathbb{Z}_{[0,255]}$ 是 YUV420 格式中位置 $(i, j)$ 的红色色度分量（色度 V）
- $i \in [0, \text{height}-1]$ 是图像行索引， $j \in [0, \text{width}-1]$ 是图像列索引
- $\text{clip}(x, a, b) = \max\left (\min (x, b), a\right)$ 是数值裁剪函数，限制 $x$ 在 $[a, b]$ 范围内
- $c \in \{0,1,2\}$ 是输出通道索引（0=R、1=G、2=B）
- $\text{width} \in \mathbb{Z}_{>0}$ 是输入图像宽度， $\text{height} \in \mathbb{Z}_{>0}$ 是输入图像高度
- $\text{scale} \in \mathbb{R}$ 是输出数据的缩放系数
- $\text{yuv420Data} \in \mathbb{U8}^{(\text{width} \times \text{height} \times 3/2)}$ 是 YUV420 格式输入数据（CUDA 设备内存）
- $\text{outputData} \in \mathbb{R}^{(\text{width} \times \text{height} \times 3)}$ 是预处理后输出数据（CUDA 设备内存）

### 参数说明

- **yuv420Data** (const uint8_t* __restrict, 入参): YUV420 格式的输入图像数据指针，需位于 CUDA 设备内存
- **outputData** (float* __restrict, 出参): 预处理后的输出数据指针，结果写入该 CUDA 设备内存地址
- **width** (int, 入参): 输入图像的宽度
- **height** (int, 入参): 输入图像的高度
- **scale** (float, 入参): 预处理后数据的缩放系数
- **stream** (cudaStream_t, 入参): CUDA 流，用于指定算子的异步执行流

### 返回值

无返回值，预处理结果直接写入`outputData`指针指向的内存。

### 约束与调用

- 所有数据指针（`yuv420Data`、`outputData`）必须位于 CUDA 设备内存
- 输入数据需严格符合 YUV420 格式（Y 分量占`width×height`字节，U、V 分量各占`width×height/4`字节）
- `width`、`height`需为正偶数（符合 YUV420 分辨率要求）
- `stream`需为有效的`cudaStream_t`对象
- 支持输入类型：`uint8_t`；输出类型：`float`

### 调用示例

```cpp
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"
#include "process_interface.h"  
int main() {
    // 1. 定义输入参数（选偶数分辨率，符合YUV420格式要求）
    const int width = 32;          // 图像宽度（偶数）
    const int height = 32;         // 图像高度（偶数）
    const float scale = 1.0f / 255.0f;  // 归一化缩放系数
    // YUV420数据大小：Y(width*height) + U(width*height/4) + V(width*height/4)
    const size_t yuv420_data_size = width * height * 3 / 2;
    // 输出数据大小：RGB三通道，float类型
    const size_t output_data_size = width * height * 3 * sizeof(float);
    // 2. 构造Host端输入数据（简单初始化YUV420数据）
    std::vector<uint8_t> yuv420_data_h(yuv420_data_size, 128);  // 初始化为灰度值128
    // 输出Host数组（存储RGB结果）
    std::vector<float> output_data_h(width * height * 3, 0.0f);
    // 3. 分配Device端内存
    uint8_t* yuv420_data_d = nullptr;
    float* output_data_d = nullptr;
    CHECK_CUDA_ERR(cudaMalloc(&yuv420_data_d, yuv420_data_size));
    CHECK_CUDA_ERR(cudaMalloc(&output_data_d, output_data_size));
    // 4. Host → Device 拷贝数据
    CHECK_CUDA_ERR(cudaMemcpy(yuv420_data_d, yuv420_data_h.data(), yuv420_data_size, 
                              cudaMemcpyHostToDevice));
    // 5. 创建CUDA流（可选，也可传0使用默认流）
    cudaStream_t stream;
    CHECK_CUDA_ERR(cudaStreamCreate(&stream));
    // 6. 调用fused_preprocess_yuv420算子
    fused_preprocess_yuv420(yuv420_data_d, output_data_d, width, height, scale, stream);
    // 7. 等待CUDA流执行完成
    CHECK_CUDA_ERR(cudaStreamSynchronize(stream));
    // 8. Device → Host 拷贝结果
    CHECK_CUDA_ERR(cudaMemcpy(output_data_h.data(), output_data_d, output_data_size, 
                              cudaMemcpyDeviceToHost));
    // 9. 验证结果（打印前10个输出值）
    std::cout << "fused_preprocess_yuv420 运算结果（前10个RGB值）：" << std::endl;
    for (int i = 0; i < 10; ++i) {
        std::cout << output_data_h[i] << " ";
    }
    std::cout << std::endl;
    // 10. 释放资源
    CHECK_CUDA_ERR(cudaStreamDestroy(stream));
    cudaFree(yuv420_data_d);
    cudaFree(output_data_d);
    return 0;
}
```
## 159. fused_preprocess_nv12

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```cpp
void fused_preprocess_nv12(
    const uint8_t* __restrict nv12Data,
    float* __restrict outputData,
    int width,
    int height,
    float scale,
    cudaStream_t stream
);
```

### 功能描述

fused_preprocess_nv12 算子实现了 NV12 格式图像数据的融合预处理操作，包含 YUV 颜色空间转换、数值归一化（偏移、范围裁剪）及缩放等步骤。通过融合多步操作减少内存访问次数，提升了图像预处理的计算效率，常用于图像/视频类 AI 模型的输入预处理阶段。

- 计算公式：

$$
  \begin{align*}
  &\text{Step 1: 提取NV12格式Y/U/V分量} \\
  &Y(i,j) = \text{nv12Data}[i \times \text{width} + j] \\
  &\text{uv\\_idx} = \text{width} \times \text{height} + \left\lfloor \frac{i}{2} \right\rfloor \times \text{width} + \left\lfloor \frac{j}{2} \right\rfloor \times 2 \\
  &U(i,j) = \text{nv12Data}[\text{uv\\_idx}] \\
  &V(i,j) = \text{nv12Data}[\text{uv\\_idx}+1] \\
  &\text{Step 2: YUV420(NV12)转RGB（BT.601标准）} \\
  &R(i,j) = 1.164 \times (Y(i,j)-16) + 1.596 \times (V(i,j)-128) \\
  &G(i,j) = 1.164 \times (Y(i,j)-16) - 0.813 \times (V(i,j)-128) - 0.391 \times (U(i,j)-128) \\
  &B(i,j) = 1.164 \times (Y(i,j)-16) + 2.018 \times (U(i,j)-128) \\
  &\text{Step 3: 数值裁剪与缩放} \\
  &R_{\text{norm}}(i,j) = \text{clip}\left(R(i,j), 0, 255\right) \times \frac{\text{scale}}{255} \\
  &G_{\text{norm}}(i,j) = \text{clip}\left(G(i,j), 0, 255\right) \times \frac{\text{scale}}{255} \\
  &B_{\text{norm}}(i,j) = \text{clip}\left(B(i,j), 0, 255\right) \times \frac{\text{scale}}{255} \\
  &\text{Step 4: 输出赋值} \\
  &\text{outputData}[i \times \text{width} \times 3 + j \times 3 + c] = 
  \begin{cases}
  R_{\text{norm}}(i,j) & c=0 \\
  G_{\text{norm}}(i,j) & c=1 \\
  B_{\text{norm}}(i,j) & c=2
  \end{cases}
  \end{align*}
$$

  其中：

- $Y (i, j) \in \mathbb{Z}_{[0,255]}$ 是 NV12 格式中位置 $(i, j)$ 的亮度分量
- $U (i, j) \in \mathbb{Z}_{[0,255]}$ 是 NV12 格式中位置 $(i, j)$ 的蓝色色度分量（色度 U）
- $V (i, j) \in \mathbb{Z}_{[0,255]}$ 是 NV12 格式中位置 $(i, j)$ 的红色色度分量（色度 V）
- $i \in [0, \text{height}-1]$ 是图像行索引， $j \in [0, \text{width}-1]$ 是图像列索引
- $\text{clip}(x, a, b) = \max\left (\min (x, b), a\right)$ 是数值裁剪函数，限制 $x$ 在 $[a, b]$ 范围内
- $c \in \{0,1,2\}$ 是输出通道索引（0=R、1=G、2=B）
- $\text{width} \in \mathbb{Z}_{>0}$ 是输入图像宽度， $\text{height} \in \mathbb{Z}_{>0}$ 是输入图像高度
- $\text{scale} \in \mathbb{R}$ 是输出数据的缩放系数
- $\text{nv12Data} \in \mathbb{U8}^{(\text{width} \times \text{height} \times 3/2)}$ 是 NV12 格式输入数据（CUDA 设备内存）
- $\text{outputData} \in \mathbb{R}^{(\text{width} \times \text{height} \times 3)}$ 是预处理后输出数据（CUDA 设备内存）

### 参数说明

- **nv12Data** (const uint8_t* __restrict, 入参): NV12 格式的输入图像数据指针，需位于 CUDA 设备内存
- **outputData** (float* __restrict, 出参): 预处理后的输出数据指针，结果写入该 CUDA 设备内存地址
- **width** (int, 入参): 输入图像的宽度
- **height** (int, 入参): 输入图像的高度
- **scale** (float, 入参): 预处理后数据的缩放系数
- **stream** (cudaStream_t, 入参): CUDA 流，用于指定算子的异步执行流

### 返回值

无返回值，预处理结果直接写入`outputData`指针指向的内存。

### 约束与调用

- 所有数据指针（`nv12Data`、`outputData`）必须位于 CUDA 设备内存
- 输入数据需严格符合 NV12 格式（Y 分量占`width×height`字节，UV 分量交替存储占`width×height/2`字节）
- `width`、`height`需为正偶数（符合 NV12 分辨率要求）
- `stream`需为有效的`cudaStream_t`对象
- 支持输入类型：`uint8_t`；输出类型：`float`

### 调用示例

```cpp
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"
#include "process_interface.h"  
int main() {
    // 1. 定义输入参数（选偶数分辨率，符合NV12格式要求）
    const int width = 32;          // 图像宽度（偶数）
    const int height = 32;         // 图像高度（偶数）
    const float scale = 1.0f / 255.0f;  // 归一化缩放系数
    // NV12数据大小：Y分量(width*height) + UV分量(width*height/2)
    const size_t nv12_data_size = width * height * 3 / 2;
    // 输出数据大小：RGB三通道，float类型
    const size_t output_data_size = width * height * 3 * sizeof(float);
    // 2. 构造Host端输入数据（简单初始化NV12数据）
    std::vector<uint8_t> nv12_data_h(nv12_data_size, 128);  // 初始化为灰度值128
    // 输出Host数组（存储RGB结果）
    std::vector<float> output_data_h(width * height * 3, 0.0f);
    // 3. 分配Device端内存
    uint8_t* nv12_data_d = nullptr;
    float* output_data_d = nullptr;
    CHECK_CUDA_ERR(cudaMalloc(&nv12_data_d, nv12_data_size));
    CHECK_CUDA_ERR(cudaMalloc(&output_data_d, output_data_size));
    // 4. Host → Device 拷贝数据
    CHECK_CUDA_ERR(cudaMemcpy(nv12_data_d, nv12_data_h.data(), nv12_data_size, 
                              cudaMemcpyHostToDevice));
    // 5. 创建CUDA流（可选，也可传0使用默认流）
    cudaStream_t stream;
    CHECK_CUDA_ERR(cudaStreamCreate(&stream));
    // 6. 调用fused_preprocess_nv12算子
    fused_preprocess_nv12(nv12_data_d, output_data_d, width, height, scale, stream);
    // 7. 等待CUDA流执行完成
    CHECK_CUDA_ERR(cudaStreamSynchronize(stream));
    // 8. Device → Host 拷贝结果
    CHECK_CUDA_ERR(cudaMemcpy(output_data_h.data(), output_data_d, output_data_size, 
                              cudaMemcpyDeviceToHost));
    // 9. 验证结果（打印前10个输出值）
    std::cout << "fused_preprocess_nv12 运算结果（前10个RGB值）：" << std::endl;
    for (int i = 0; i < 10; ++i) {
        std::cout << output_data_h[i] << " ";
    }
    std::cout << std::endl;
    // 10. 释放资源
    CHECK_CUDA_ERR(cudaStreamDestroy(stream));
    cudaFree(nv12_data_d);
    cudaFree(output_data_d);
    return 0;
}
```
## 160. fused_kimi_k3_mla_decode_q_concat_kv_cache_fp8_insert

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```python
def fused_kimi_k3_mla_decode_q_concat_kv_cache_fp8_insert(
    ql_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    mqa_q: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    q_scale_inv: torch.Tensor,
    cache_scale_inv: torch.Tensor,
    cache_block_size: int,
    position_ids: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None
) -> None
```

### 功能描述

fused_kimi_k3_mla_decode_q_concat_kv_cache_fp8_insert 算子是面向 Kimi K3 MLA（Multi-head Latent Attention）解码阶段的 FP8 量化融合算子，将查询（Query）张量的拼接重组、FP8 动态量化与键值（KV）缓存插入操作合并执行。该算子接收拆分后的 Q 分量（ql_nope 与 q_pe）以及 KV 分量（kv_c_normed 与 k_pe），通过单步 CUDA 核函数完成多头查询张量的拼接量化写入与分页 FP8 KV 缓存的定向插入，减少解码阶段的内存读写开销与 kernel 启动次数，同时利用 FP8 精度降低缓存占用，提升大模型推理效率。

- 计算公式：

查询张量拼接重组，将 ql_nope 与 q_pe 沿特征维度拼接，生成完整的 MQA 查询张量：

$$ \text{mqaq}[b, h, :] = \text{concat}[\text{qlnope}[b, h, :], \text{qpe}[b, h, :]] $$

其中拼接后特征维度满足：

$$ d[\text{mqaq}] = d[\text{nope}] + d[\text{pe}] = 512 + 64 = 576 $$

FP8 动态量化（查询），使用 `q_scale_inv`（量化缩放因子的倒数）对拼接后的查询张量进行 FP8 量化：

$$ \text{mqaqfp8}[b, h, d] = \text{quantize}[\text{fp8}][\text{mqaq}[b, h, d] \times \text{qscaleinv}[0]] $$

KV 缓存插入与 FP8 量化，根据 slot_mapping 提供的缓存槽位索引，将 kv_c_normed 与 k_pe 拼接后使用 `cache_scale_inv` 进行 FP8 量化，写入分页 KV 缓存：

$$ \text{kcache}\left[\left\lfloor \frac{\text{slotmapping}[b]}{\text{cacheblocksize}} \right\rfloor, \text{slotmapping}[b] \bmod \text{cacheblocksize}, :\right] = \text{quantize}[\text{fp8}][\text{concat}[\text{kvcnormed}[b, :], \text{kpe}[b, :]] \times \text{cachescaleinv}[0]] $$

其中：

- $b$ ：batch 内 token 索引，范围为 $0 \leq b < B$，其中 $B$ 为 batch size（num_tokens）
- $h$ ：注意力头索引，范围为 $0 \leq h < H$，其中 $H$ 为查询头数（num_heads）
- $d$ ：拼接后的特征维度索引，范围为 $0 \leq d < 576$
- `qlnope` ：查询张量的 nope（非位置编码）分量，形状为 $[B, H, 512]$，bfloat16
- `qpe` ：查询张量的 pe（位置编码）分量，形状为 $[B, H, 64]$，bfloat16
- `kvcnormed` ：KV 缓存的压缩表示（已归一化），形状为 $[B, 512]$，bfloat16
- `kpe` ：键张量的 pe 分量，形状为 $[B, 64]$，bfloat16
- `mqaq` ：拼接重组并 FP8 量化后的 MQA 查询张量（出参），形状为 $[B, H, 576]$，float8_e4m3fn
- `kcache` ：分页 FP8 KV 缓存张量（出参），形状为 $[\text{nblk}, \text{cacheblocksize}, 576]$，float8_e4m3fn，$\text{nblk}$ 为缓存块数量
- `slotmapping` ：缓存槽位映射张量，形状为 $[B]$，int64，指定每个 token 写入缓存的线性槽位索引
- `qscaleinv` ：查询量化缩放因子的倒数（标量），形状为 $[1]$，float32
- `cachescaleinv` ：KV 缓存量化缩放因子的倒数（标量），形状为 $[1]$，float32
- `cacheblocksize` ：单个缓存块的槽位数量（分页大小）
- $\text{quantize}[\text{fp8}][\cdot]$ ：FP8（float8_e4m3fn）量化操作，将浮点值映射到 FP8 表示范围

可选 RoPE 旋转位置编码，若传入 position_ids 与 cos_sin_cache，则对 q_pe 与 k_pe 分量先执行旋转位置编码变换，再执行上述拼接、量化与缓存插入：

$$ \text{qpe}'[b, h, 2i] = \text{qpe}[b, h, 2i] \cdot \cos[\theta_i] - \text{qpe}[b, h, 2i+1] \cdot \sin[\theta_i] $$

$$ \text{qpe}'[b, h, 2i+1] = \text{qpe}[b, h, 2i] \cdot \sin[\theta_i] + \text{qpe}[b, h, 2i+1] \cdot \cos[\theta_i] $$

$$ \text{kpe}'[b, 2i] = \text{kpe}[b, 2i] \cdot \cos[\theta_i] - \text{kpe}[b, 2i+1] \cdot \sin[\theta_i] $$

$$ \text{kpe}'[b, 2i+1] = \text{kpe}[b, 2i] \cdot \sin[\theta_i] + \text{kpe}[b, 2i+1] \cdot \cos[\theta_i] $$

其中 $\theta_i$ 为旋转角度，由 position_ids 索引 cos_sin_cache 获取。

### 参数说明

- **ql_nope** (torch.Tensor, 入参): 查询张量的 nope 分量，形状为 [B, H, 512]，数据类型为 bfloat16，存储待拼接的查询特征
- **q_pe** (torch.Tensor, 入参): 查询张量的 pe 分量，形状为 [B, H, 64]，数据类型为 bfloat16，存储待拼接（或待旋转编码）的查询位置特征
- **kv_c_normed** (torch.Tensor, 入参): KV 缓存的压缩表示（已归一化），形状为 [B, 512]，数据类型为 bfloat16，存储待写入缓存的键值特征
- **k_pe** (torch.Tensor, 入参): 键张量的 pe 分量，形状为 [B, 64]，数据类型为 bfloat16，存储待拼接（或待旋转编码）的键位置特征
- **mqa_q** (torch.Tensor, 出参): 拼接重组并 FP8 量化后的 MQA 查询张量，形状为 [B, H, 576]，数据类型为 float8_e4m3fn，存储 ql_nope 与 q_pe 拼接后经 q_scale_inv 量化的结果
- **k_cache** (torch.Tensor, 出参): 分页 FP8 KV 缓存张量，形状为 [nblk, cache_block_size, 576]，数据类型为 float8_e4m3fn，存储按 slot_mapping 插入并经 cache_scale_inv 量化的 KV 数据
- **slot_mapping** (torch.Tensor, 入参): 缓存槽位映射张量，形状为 [B]，数据类型为 int64，指定每个 token 在分页缓存中的线性槽位索引
- **q_scale_inv** (torch.Tensor, 入参): 查询量化缩放因子的倒数，形状为 [1]（标量张量），数据类型为 float32，用于对拼接后的查询张量进行 FP8 量化
- **cache_scale_inv** (torch.Tensor, 入参): KV 缓存量化缩放因子的倒数，形状为 [1]（标量张量），数据类型为 float32，用于对拼接后的 KV 数据进行 FP8 量化
- **cache_block_size** (int, 入参): 单个缓存块的槽位数量（分页大小），用于将线性槽位索引映射为块索引与块内偏移
- **position_ids** (Optional[torch.Tensor], 入参): 可选的序列位置索引张量，形状为 [B]，数据类型为 int64，若传入且 cos_sin_cache 同时传入，则对 q_pe/k_pe 执行 RoPE 旋转编码
- **cos_sin_cache** (Optional[torch.Tensor], 入参): 可选的旋转位置编码缓存张量，数据类型为 float32，存储预计算的余弦/正弦值，若传入且 position_ids 同时传入，则启用 RoPE 计算

### 返回值

无返回值，计算结果直接写入出参张量 mqa_q 与 k_cache 中。

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 输入张量（ql_nope、q_pe、kv_c_normed、k_pe）支持的数据类型：bfloat16
- 输出张量（mqa_q、k_cache）的数据类型必须为 float8_e4m3fn
- q_scale_inv 与 cache_scale_inv 必须为 CUDA 设备上的标量张量（size(0) == 1），数据类型必须为 float32
- ql_nope 形状必须为 [B, H, 512]，q_pe 形状必须为 [B, H, 64]，kv_c_normed 形状必须为 [B, 512]，k_pe 形状必须为 [B, 64]
- mqa_q 形状必须为 [B, H, 576]，且第一维（B）与第二维（H）需与 ql_nope 完全匹配
- k_cache 必须为 3 维连续张量，形状为 [nblk, cache_block_size, 576]，且最后一维 stride 必须为 1（内存连续），第二维（cache_block_size）需与传入参数一致
- slot_mapping 形状必须为 [B]，数据类型必须为 int64，其元素值需满足 $0 \leq \text{slotmapping}[b] < \text{nblk} \times \text{cacheblocksize}$
- 若传入 position_ids，其形状必须为 [B]，数据类型必须为 int64；若传入 cos_sin_cache，其数据类型必须为 float32
- position_ids 与 cos_sin_cache 需同时传入或同时不传，单独传入其中一个将触发检查错误
- 当 num_tokens（B）为 0 时，算子直接返回，不执行任何计算
- 算子内部通过 PDL（Programmatic Dependent Launch）机制优化 kernel 启动延迟

### 调用示例

```python
import torch
import mcoplib.op as op

# 定义运行设备
device = "cuda"

# 定义算子所需的参数
batch_size = 4          # B
num_heads = 64          # H
cache_block_size = 16   # 分页缓存块大小
num_blocks = 128        # 缓存块数量

# 创建输入张量：查询分量（bfloat16）
ql_nope = torch.randn(batch_size, num_heads, 512, dtype=torch.bfloat16, device=device)
q_pe = torch.randn(batch_size, num_heads, 64, dtype=torch.bfloat16, device=device)

# 创建输入张量：KV 分量（bfloat16）
kv_c_normed = torch.randn(batch_size, 512, dtype=torch.bfloat16, device=device)
k_pe = torch.randn(batch_size, 64, dtype=torch.bfloat16, device=device)

# 创建输出张量（FP8）
mqa_q = torch.empty(batch_size, num_heads, 576, dtype=torch.float8_e4m3fn, device=device)
k_cache = torch.empty(num_blocks, cache_block_size, 576, dtype=torch.float8_e4m3fn, device=device)

# 创建量化缩放因子倒数（标量 float32）
q_scale_inv = torch.tensor([0.5], dtype=torch.float32, device=device)
cache_scale_inv = torch.tensor([0.25], dtype=torch.float32, device=device)

# 创建槽位映射张量（线性槽位索引）
slot_mapping = torch.randint(0, num_blocks * cache_block_size, (batch_size,), dtype=torch.int64, device=device)

# 可选：创建 RoPE 相关张量
position_ids = torch.arange(batch_size, dtype=torch.int64, device=device)
max_position = 2048
cos_sin_cache = torch.randn(max_position, 64, dtype=torch.float32, device=device)

# 调用算子
op.fused_kimi_k3_mla_decode_q_concat_kv_cache_fp8_insert(
    ql_nope,
    q_pe,
    kv_c_normed,
    k_pe,
    mqa_q,
    k_cache,
    slot_mapping,
    q_scale_inv,
    cache_scale_inv,
    cache_block_size,
    position_ids,      # 若不需要 RoPE，可设为 None
    cos_sin_cache      # 若不需要 RoPE，可设为 None
)

print("fused_kimi_k3_mla_decode_q_concat_kv_cache_fp8_insert computation completed")
print(f"ql_nope shape: {ql_nope.shape}, dtype: {ql_nope.dtype}")
print(f"q_pe shape: {q_pe.shape}, dtype: {q_pe.dtype}")
print(f"mqa_q shape: {mqa_q.shape}, dtype: {mqa_q.dtype}")
print(f"k_cache shape: {k_cache.shape}, dtype: {k_cache.dtype}")
print(f"q_scale_inv shape: {q_scale_inv.shape}, dtype: {q_scale_inv.dtype}")
print(f"cache_scale_inv shape: {cache_scale_inv.shape}, dtype: {cache_scale_inv.dtype}")
print(f"slot_mapping shape: {slot_mapping.shape}, dtype: {slot_mapping.dtype}")
```
