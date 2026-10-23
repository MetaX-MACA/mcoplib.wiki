## 101. lightning_attention_decode

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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
- $\text{concat}([T_1, T_2], dim)$ 表示沿 $dim$ 维度拼接张量 $T_1$ 和 $T_2$
- $\text{softmax}(\cdot)$ 表示沿序列维度（第 2 维）的 softmax 归一化操作
- $\text{len}(\cdot)$ 表示张量沿序列维度的长度计算， $\text{len}(\text{K}_{\text{total}}) = L_{\text{past}} + 1$
- $\text{bs}$ 是 batch 大小， $H$ 是查询注意力头数， $H_k$ 是键值注意力头数（GQA/MQA 配置下 $H_k \leq H$ ）
- $d_k$ 是键/查询头维度（head size）， $d_v$ 是值头维度， $L_{\text{past}}$ 是历史序列长度
- $\cdot^T$ 表示张量在最后两个维度的转置操作， $\cdot$ 表示矩阵乘法（最后两个维度）
- $\exp (\cdot)$ 表示逐元素指数运算， $\sqrt{\cdot}$ 表示开平方运算
- $+$ 表示逐元素加法， $\cdot$ （缩放因子与分数的相乘）表示逐元素乘法
- $[:, a: b]$ 表示张量沿指定维度取 $a$ 到 $b$ 的切片（CUDA 内核中共享内存加载/存储时的索引操作）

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
## 102. meta_size

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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
## 103. init_custom_ar

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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
## 104. all_reduce

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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
# 简单测试，设置GPU数量为2
world_size = 2 
rank = 0       # 当前进程依然作为 0 号 rank
full_nvlink = True 
# C++ 会检查 fake_ipc_ptrs.size()，现在它等于 2，满足 % 2 == 0
fake_ipc_ptrs = [0] * world_size 
device = "cuda"
rank_data = torch.zeros(1024, dtype=torch.int64, device=device) 
print("Initializing CustomAllReduce object...")
try:
    rank_state_ptr = torch.ops.sgl_kernel.init_custom_ar(
        fake_ipc_ptrs, 
        rank_data, 
        rank, 
        full_nvlink
    )
    print(f"Got valid object pointer: {rank_state_ptr}")
except Exception as e:
    print(f"Initialization failed: {e}")
    exit(1)
inp = torch.randn(1024, 1024, dtype=torch.float16, device=device)
out = torch.empty_like(inp)
required_size = inp.numel() * inp.element_size()
temp_buffer = torch.empty(required_size, dtype=torch.uint8, device=device)
print("Running all_reduce...")
try:
    torch.ops.sgl_kernel.all_reduce(
        rank_state_ptr,
        inp,
        out,
        temp_buffer.data_ptr(),
        temp_buffer.numel()
    )
    print("All-Reduce computation completed。")
except Exception as e:
    # 单卡无法验证完整功能，等不到 rank 1 的信号
    print(f"All-Reduce called but no more GPU")
# 清理
if hasattr(torch.ops.sgl_kernel, "dispose"):
    torch.ops.sgl_kernel.dispose(rank_state_ptr)
```
## 105. lightning_attention_decode

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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
- $\text{concat}([T_1, T_2], dim)$ 表示沿 $dim$ 维度拼接张量 $T_1$ 和 $T_2$
- $\text{softmax}(\cdot)$ 表示沿序列维度（第 2 维）的 softmax 归一化操作
- $\text{len}(\cdot)$ 表示张量沿序列维度的长度计算， $\text{len}(\text{K}_{\text{total}}) = L_{\text{past}} + 1$
- $\text{bs}$ 是 batch 大小， $H$ 是查询注意力头数， $H_k$ 是键值注意力头数（GQA/MQA 配置下 $H_k \leq H$ ）
- $d_k$ 是键/查询头维度（head size）， $d_v$ 是值头维度， $L_{\text{past}}$ 是历史序列长度
- $\cdot^T$ 表示张量在最后两个维度的转置操作， $\cdot$ 表示矩阵乘法（最后两个维度）
- $\exp (\cdot)$ 表示逐元素指数运算， $\sqrt{\cdot}$ 表示开平方运算
- $+$ 表示逐元素加法， $\cdot$ （缩放因子与分数的相乘）表示逐元素乘法
- $[:, a: b]$ 表示张量沿指定维度取 $a$ 到 $b$ 的切片（CUDA 内核中共享内存加载/存储时的索引操作）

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
## 106. merge_state

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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
## 107. merge_state_v2

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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
## 108. fused_add_rmsnorm

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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
## 109. apply_rope_pos_ids_cos_sin_cache

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def apply_rope_pos_ids_cos_sin_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    q_rope: torch.Tensor,
    k_rope: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    pos_ids: torch.Tensor,
    interleave: bool = False,
    enable_pdl: bool = False,
    cuda_stream: int = 0,
    v: Optional[torch.Tensor] = None,
    k_buffer: Optional[torch.Tensor] = None,
    v_buffer: Optional[torch.Tensor] = None,
    kv_cache_loc: Optional[torch.Tensor] = None
) -> None:
    pass
```

### 功能描述

apply_rope_pos_ids_cos_sin_cache 算子用于对查询（Query）和键（Key）张量应用旋转位置编码（Rotary Positional Embeddings, RoPE）。该算子利用预计算的 Cosine 和 Sine 缓存表，根据输入的位置 ID 对向量进行旋转。
此外，该算子支持融合操作：如果提供了 Value 张量以及 KV Cache 的缓冲区（buffer 和 location），它可以在执行 RoPE 的同时，将 Key 和 Value 保存到非连续的 KV Cache 内存中（类似 PagedAttention 的写入过程），从而减少显存读写次数。
**主要功能包括：**

- RoPE 计算：根据 `pos_ids` 从 `cos_sin_cache` 获取旋转系数，应用到 `q` 和 `k`。
- KV Cache 写入（可选）：如果提供了 `v`、`k_buffer`、`v_buffer` 和 `kv_cache_loc`，则将 RoPE 后的 Key 和原始 Value 写入指定的 Cache 显存位置。
- 模式支持：支持交错（Interleaved）模式和普通模式的 RoPE 计算。

### 参数说明

- **q** (torch.Tensor, 入参): 输入的 Query 张量，形状为 `[nnz, num_heads, head_dim]`，数据类型通常为 float16 或 bfloat16。`nnz` 为总 Token 数（Batch x SeqLen）。
- **k** (torch.Tensor, 入参): 输入的 Key 张量，形状为 `[nnz, num_kv_heads, head_dim]`，数据类型与 `q` 一致。
- **q_rope** (torch.Tensor, 出参): 输出的经过 RoPE 处理的 Query 张量，形状与 `q` 相同。
- **k_rope** (torch.Tensor, 出参): 输出的经过 RoPE 处理的 Key 张量，形状与 `k` 相同。
- **cos_sin_cache** (torch.Tensor, 入参): 预计算的 Cos/Sin 缓存表，形状为 `[max_seq_len, rotary_dim]`。通常前一半为 Cos，后一半为 Sin，或者根据具体实现布局。
- **pos_ids** (torch.Tensor, 入参): 每个 Token 对应的位置索引，形状为 `[nnz]`，数据类型为 int64。
- **interleave** (bool, 入参): 是否使用交错模式计算 RoPE。默认为 False。
- **enable_pdl** (bool, 入参): 是否开启 PDL (Parallel Data Layout) 优化。默认为 False。
- **cuda_stream** (int, 入参): CUDA 流的整数句柄。通常使用 `torch.cuda.current_stream (). cuda_stream` 获取。
- **v** (Optional[torch.Tensor], 入参): 输入的 Value 张量（可选），形状为 `[nnz, num_kv_heads, head_dim]`。仅在需要同时保存 KV Cache 时提供。
- **k_buffer** (Optional[torch.Tensor], 出参): KV Cache 中的 Key 缓冲区（可选），形状通常为 `[num_blocks, block_size, num_kv_heads, head_dim]` 或类似结构。
- **v_buffer** (Optional[torch.Tensor], 出参): KV Cache 中的 Value 缓冲区（可选）。
- **kv_cache_loc** (Optional[torch.Tensor], 入参): KV Cache 的写入位置索引（可选），形状为 `[nnz]`。

### 返回值

无返回值。结果直接写入 `q_rope`、`k_rope` 以及可选的 `k_buffer` 和 `v_buffer` 中。

### 约束与调用

- 输入张量 `q` 和 `k` 的最后一维必须是连续的（Contiguous）。
- 所有 Tensor 必须位于相同的 CUDA 设备上。
- `q` 和 `k` 的第一维（Token 数）和最后一维（Head Dim）必须相等。
- 如果启用 KV Cache 保存功能，必须同时提供 `v`、`k_buffer`、`v_buffer` 和 `kv_cache_loc`，且它们的维度必须匹配。

### 调用示例

```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
# 预防 float16 dispatch 错误，使用 bfloat16
DTYPE = torch.bfloat16
NNZ = 10              # 总 Token 数
NUM_Q_HEADS = 4
NUM_KV_HEADS = 2
HEAD_DIM = 128
ROTARY_DIM = 128      # 旋转维度
MAX_SEQ_LEN = 1024
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入 Tensors
q = torch.randn(NNZ, NUM_Q_HEADS, HEAD_DIM, dtype=DTYPE)
k = torch.randn(NNZ, NUM_KV_HEADS, HEAD_DIM, dtype=DTYPE)
# 模拟 Cos/Sin Cache (假设简单布局)
cos_sin_cache = torch.randn(MAX_SEQ_LEN, ROTARY_DIM, dtype=DTYPE)
# 生成随机位置 ID
pos_ids = torch.randint(0, MAX_SEQ_LEN, (NNZ,), dtype=torch.int64)
# 2. 准备输出 Tensors
q_rope = torch.empty_like(q)
k_rope = torch.empty_like(k)
# 3. 获取 CUDA Stream
current_stream = torch.cuda.current_stream().cuda_stream
# 算子执行 (仅 RoPE，不保存 Cache)
print(f"Running apply_rope_pos_ids_cos_sin_cache with {DTYPE}...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 修复：传入 cuda_stream 参数
torch.ops.sgl_kernel.apply_rope_pos_ids_cos_sin_cache(
    q,
    k,
    q_rope,
    k_rope,
    cos_sin_cache,
    pos_ids,
    False,           # interleave
    False,           # enable_pdl
    current_stream,  # cuda_stream (Fix: 补充此参数)
    None,   # v
    None,   # k_buffer
    None,   # v_buffer
    None    # kv_cache_loc
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
print("执行成功。")
print(f"Q_RoPE Shape: {q_rope.shape}")
print(f"K_RoPE Shape: {k_rope.shape}")
```
## 110. fused_mla_absorb_rotary_emb

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def fused_mla_absorb_rotary_emb(
    q: torch.Tensor,
    w_kc: torch.Tensor,
    latent_cache: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    norm_weight: torch.Tensor,
    q_input: torch.Tensor,
    k_input: torch.Tensor,
    v_input: torch.Tensor,
    q_len: int,
    num_local_heads: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    qk_nope_head_dim: int
) -> int:
    pass
```

### 功能描述

fused_mla_absorb_rotary_emb 算子用于 MLA（Multi-Head Latent Attention）机制中的融合计算。该算子将旋转位置编码（RoPE）的应用、权重吸收（Absorb）以及相关的层归一化（LayerNorm）操作融合，用于高效生成用于后续计算的 Query、Key 和 Value 张量。
此功能主要应用于以下场景：

1. DeepSeek-V2/V3 推理：针对 MLA 架构的特有优化，处理 Latent Cache 到投影后 Q/K/V 的转换。
2. 显存与计算优化：通过融合多个 element-wise 和 GEMV 操作，减少显存读写次数，提升推理性能。

- 操作逻辑：
	算子接收原始查询 q、键内容权重 w_kc、潜在缓存 latent_cache 以及位置编码表 cos_sin_cache。
	算子结合 positions 索引应用 RoPE，并结合 norm_weight 进行归一化处理。
	最终将计算结果写入输出张量 q_input、k_input 和 v_input。
	**主要功能包括**：
- 对 Latent Cache 进行归一化和权重计算。
- 融合 RoPE 位置编码应用。
- 按照 MLA 结构输出投影后的 Q、K、V 数据。

### 参数说明

- **q** (torch.Tensor, 入参): 查询张量，形状为 `[q_len, num_local_heads, qk_nope_head_dim + qk_rope_head_dim]`，数据类型为 bfloat16。其中 `q_len` 对应 Batch Size 或当前批次的 Token 总数。
- **w_kc** (torch.Tensor, 入参): Key-Content 权重张量，形状为 `[num_local_heads, qk_nope_head_dim, kv_lora_rank]`，数据类型为 float32。
- **latent_cache** (torch.Tensor, 入参): 潜在缓存张量，形状为 `[bs, kv_lora_rank + qk_rope_head_dim]`，数据类型为 bfloat16。
- **cos_sin_cache** (torch.Tensor, 入参): RoPE 正余弦缓存表，形状为 `[max_position_embeddings, qk_rope_head_dim]`，数据类型为 bfloat16。
- **positions** (torch.Tensor, 入参): 位置索引张量，形状为 `[bs]`，数据类型为 int64。
- **norm_weight** (torch.Tensor, 入参): 归一化权重张量，形状为 `[kv_lora_rank]`，数据类型为 float32。
- **q_input** (torch.Tensor, 出参): Query 输出张量，形状为 `[bs, qk_nope_head_dim, kv_lora_rank + qk_rope_head_dim]`，数据类型为 bfloat16。
- **k_input** (torch.Tensor, 出参): Key 输出张量，形状为 `[bs, 1, kv_lora_rank + qk_rope_head_dim]`，数据类型为 bfloat16。
- **v_input** (torch.Tensor, 出参): Value 输出张量，形状为 `[bs, 1, kv_lora_rank]`，数据类型为 bfloat16。
- **q_len** (int, 入参): 查询长度，必须等于 `q` 张量的第 0 维大小 (`q.size (0)`)。
- **num_local_heads** (int, 入参): 本地注意力头数。
- **kv_lora_rank** (int, 入参): KV LoRA 的秩（Rank）大小。
- **qk_rope_head_dim** (int, 入参): Query/Key 的 RoPE 维度大小。
- **qk_nope_head_dim** (int, 入参): Query/Key 的非 RoPE 维度大小。

### 返回值

返回 int 类型状态码（通常为 0 表示成功），计算结果直接写入 `q_input`、`k_input` 和 `v_input` 张量中。

### 约束与调用

- 输入 Tensor 必须在 GPU 上。
- **严格的混合精度要求**：
- 数据流张量 (`q`, `latent_cache`, `cos_sin_cache`) 必须为 **bfloat16**。
- 权重参数张量 (`w_kc`, `norm_weight`) 必须为 **float32**。
- `q.size (0)` 必须严格等于传入的 `q_len` 参数。
- `positions` 的值不能超出 `cos_sin_cache` 的最大长度。

### 调用示例

```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
BS = 4
Q_LEN = 4
NUM_LOCAL_HEADS = 128
KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
QK_NOPE_HEAD_DIM = 128
MAX_POS = 4096
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建数据流张量 (BFloat16)
q = torch.randn((BS, NUM_LOCAL_HEADS, QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM), dtype=torch.bfloat16)
latent_cache = torch.randn((BS, KV_LORA_RANK + QK_ROPE_HEAD_DIM), dtype=torch.bfloat16)
cos_sin_cache = torch.randn((MAX_POS, QK_ROPE_HEAD_DIM), dtype=torch.float32)
# 2. 创建权重张量 
w_kc = torch.randn(
    (NUM_LOCAL_HEADS, QK_NOPE_HEAD_DIM, KV_LORA_RANK), 
    dtype=torch.bfloat16
)
norm_weight = torch.randn(
    (KV_LORA_RANK,), 
    dtype=torch.bfloat16
)
# 3. 创建索引张量 (Int64)
positions = torch.randint(0, MAX_POS, (BS,), dtype=torch.int64)
# 4. 创建输出张量 (BFloat16)
q_input = torch.empty((BS, QK_NOPE_HEAD_DIM, KV_LORA_RANK + QK_ROPE_HEAD_DIM), dtype=torch.bfloat16)
k_input = torch.empty((BS, 1, KV_LORA_RANK + QK_ROPE_HEAD_DIM), dtype=torch.bfloat16)
v_input = torch.empty((BS, 1, KV_LORA_RANK), dtype=torch.bfloat16)
print(f"Running fused_mla_absorb_rotary_emb...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops.sgl_kernel.fused_mla_absorb_rotary_emb(
    q,
    w_kc,
    latent_cache,
    cos_sin_cache,
    positions,
    norm_weight,
    q_input,
    k_input,
    v_input,
    Q_LEN,
    NUM_LOCAL_HEADS,
    KV_LORA_RANK,
    QK_ROPE_HEAD_DIM,
    QK_NOPE_HEAD_DIM
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
```
## 111. copy_to_gpu_no_ce

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def copy_to_gpu_no_ce(
    input: torch.Tensor,
    output: torch.Tensor
) -> None:
    pass
```

### 功能描述

copy_to_gpu_no_ce 算子用于将小型整型数组从 CPU 内存高效复制到 GPU 显存。该算子不使用标准的 DMA 拷贝引擎（Copy Engine），而是通过将数据作为内核参数直接传递给 GPU 内核来实现数据传输。
此功能主要应用于以下场景：

1. 元数据传输：传输少量的控制信息或形状信息（如 tensor shapes, flags）。
2. 低延迟同步：避免启动 DMA 引擎带来的额外开销，适用于极小数据量的快速传输。

- 操作逻辑：
	算子接收源张量 input 和目标张量 output。
	算子将 input 中的所有元素逐一复制到 output 对应的位置。

$$
    \forall i, \quad \text{output}[i] \leftarrow \text{input}[i]
$$

    其中 $i$ 为元素索引。

**主要功能包括**：

- 将 Int32 数据从 CPU 快速复制到 CUDA 设备。
- 利用内核参数传递机制绕过传统内存拷贝路径。
- 严格校验数据长度（仅支持特定的固定长度，如 64 或 72）。

### 参数说明

- **input** (torch.Tensor, 入参): 源张量，必须位于 CPU 上。形状为 1D，数据类型必须为 int32，且内存连续。元素数量必须严格等于 64 或 72。
- **output** (torch.Tensor, 出参): 目标张量，必须位于 CUDA 设备上。形状为 1D，数据类型必须为 int32，且内存连续。元素数量必须与 `input` 一致。

### 返回值

无返回值，操作结果直接写入 `output` 张量中

### 约束与调用

- `input` 必须是 CPU 张量，`output` 必须是 CUDA 张量
- `input` 和 `output` 的数据类型必须严格为 `torch.int32`
- `input` 和 `output` 必须是连续的（Contiguous）且为 1 维张量
- 张量的元素个数（numel）必须严格等于 64 或 72，否则会抛出异常

### 调用示例

```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
N = 64  # 支持 64 或 72
DEVICE_CPU = "cpu"
DEVICE_GPU = "cuda"
DTYPE = torch.int32
# 初始化环境
torch.manual_seed(SEED)
# 1. 创建 CPU 输入 Tensor
# 数据必须是 int32 类型，长度必须符合约束
src_data = [i for i in range(N)]
input_cpu = torch.tensor(src_data, dtype=DTYPE, device=DEVICE_CPU)
# 2. 创建 GPU 输出 Tensor
output_gpu = torch.empty_like(input_cpu, device=DEVICE_GPU)
# 算子执行
print(f"Running copy_to_gpu_no_ce with N={N}...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops.sgl_kernel.copy_to_gpu_no_ce(
    input_cpu,
    output_gpu
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
# 将结果拷回 CPU 进行比对
output_cpu = output_gpu.cpu()
diff = (input_cpu - output_cpu).abs().sum()
print("执行成功。")
print(f"Diff: {diff.item()}")
```
## 112. concat_mla_k

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def concat_mla_k(
    k: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor
) -> None:
    pass
```

### 功能描述

concat_mla_k 算子用于在多头潜在注意力（MLA）机制中组合生成最终的 Key 张量。该算子将非旋转位置编码部分（Nope）和旋转位置编码部分（RoPE）拼接并存储到目标内存中。
此功能主要应用于以下场景：

1. MLA 推理：在 DeepSeek 等采用 MLA 架构的模型中，将压缩后的 latent 向量投影出的两部分（pe 和 nope）合并。
2. 显存布局优化：将分散存储的 Key 组件合并为连续的张量，以便后续 Attention 计算。

- 操作逻辑：
	算子接收目标张量 k 以及两个源张量 k_nope 和 k_rope。
	对于每一个 Token 和 Head，算子将 k_nope 复制到 k 的前 128 维，将 k_rope 复制到 k 的后 64 维。其中 k_rope 会在 Head 维度上进行广播。

$$
    \text{k}[t, h, 0:128] \leftarrow \text{k\\_nope}[t, h, 0:128]
$$



$$
    \text{k}[t, h, 128:192] \leftarrow \text{k\\_rope}[t, 0, 0:64]
$$

**主要功能包括**：

- 高效拼接 MLA 的 Key 组件。
- 支持 RoPE 部分的广播机制（所有 Head 共享同一个 RoPE 向量）。
- 利用向量化加载和存储（int2/int4）优化显存带宽利用率。
- 自动处理 L2 预取以隐藏访存延迟。

### 参数说明

- **k** (torch.Tensor, 出参): 目标 Key 张量，形状为 `[num_tokens, 128, 192]`，数据类型必须为 `bfloat16`。其中 192 = 128 (Nope) + 64 (RoPE)。
- **k_nope** (torch.Tensor, 入参): 非 RoPE 部分的 Key 张量，形状为 `[num_tokens, 128, 128]`，数据类型必须为 `bfloat16`。
- **k_rope** (torch.Tensor, 入参): RoPE 部分的 Key 张量，形状为 `[num_tokens, 1, 64]`，数据类型必须为 `bfloat16`。

### 返回值

无返回值，操作结果直接写入 `k` 张量中

### 约束与调用

- 所有输入输出张量必须在 CUDA 设备上
- 数据类型严格限制为 `torch.bfloat16`
- 张量的最后一维必须是连续的（Stride 为 1）
- 内存地址必须 16 字节对齐
- 维度约束：Head 数量固定为 128，Nope 维度固定为 128，RoPE 维度固定为 64

### 调用示例

```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.bfloat16
# 固定维度参数
NUM_TOKENS = 16
NUM_HEADS = 128
NOPE_DIM = 128
ROPE_DIM = 64
TOTAL_DIM = NOPE_DIM + ROPE_DIM
# 初始化环境
torch.manual_seed(SEED)
# 1. 创建输入 Tensor
# k_nope: [num_tokens, num_heads, nope_dim]
k_nope = torch.randn((NUM_TOKENS, NUM_HEADS, NOPE_DIM), dtype=DTYPE, device=DEVICE)
# k_rope: [num_tokens, 1, rope_dim] -> 会被广播
k_rope = torch.randn((NUM_TOKENS, 1, ROPE_DIM), dtype=DTYPE, device=DEVICE)
# 2. 创建输出 Tensor
k_out = torch.empty((NUM_TOKENS, NUM_HEADS, TOTAL_DIM), dtype=DTYPE, device=DEVICE)
# 算子执行
print(f"Running concat_mla_k...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops.sgl_kernel.concat_mla_k(
    k_out,
    k_nope,
    k_rope
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
# 验证 Nope 部分
diff_nope = (k_out[..., :NOPE_DIM] - k_nope).abs().sum()
# 验证 RoPE 部分 (需要手动广播对比)
k_rope_expanded = k_rope.expand(NUM_TOKENS, NUM_HEADS, ROPE_DIM)
diff_rope = (k_out[..., NOPE_DIM:] - k_rope_expanded).abs().sum()
print("执行成功。")
print(f"Diff Nope: {diff_nope.item()}")
print(f"Diff RoPE: {diff_rope.item()}")
```
## 113. concat_mla_absorb_q

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def concat_mla_absorb_q(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    out: torch.Tensor
) -> None:
    pass
```

### 功能描述

concat_mla_absorb_q 算子用于 Multi-Head Latent Attention (MLA) 的 Query 向量生成阶段。该算子将非旋转位置编码的 Query 部分（Nope）和旋转位置编码的 Query 部分（RoPE）在最后一个维度上进行拼接，生成完整的 Query 张量。
此功能主要应用于以下场景：

1. MLA Decode/Prefill：在 DeepSeek-V3 等模型架构中，将经过不同投影层得到的 Query 分量合并，以便进行后续的 Attention 计算或矩阵乘法。
2. 显存拼接优化：替代通用的 `torch.cat`，利用针对特定维度（512+64）优化的 CUDA Kernel 减少显存带宽开销。

- 操作逻辑：
	算子接收两个源张量 q_nope 和 q_rope，以及目标张量 out。
	算子将 q_nope 的内容复制到 out 的低位部分，将 q_rope 的内容复制到 out 的高位部分。

$$
    \text{out}[..., 0:512] \leftarrow \text{q\\_nope}[...]
$$



$$
    \text{out}[..., 512:576] \leftarrow \text{q\\_rope}[...]
$$

    主要功能包括：

- 针对固定维度（Nope=512, RoPE=64）的高效拼接。
- 使用向量化加载（int4/int）优化读写性能。
- 自动展开循环以提高指令级并行度。

### 参数说明

- **q_nope** (torch.Tensor, 入参): Query 的非位置编码部分，形状为 `[Batch, Head, 512]`，数据类型必须为 `bfloat16`。
- **q_rope** (torch.Tensor, 入参): Query 的旋转位置编码部分，形状为 `[Batch, Head, 64]`，数据类型必须为 `bfloat16`。
- **out** (torch.Tensor, 出参): 输出张量，形状为 `[Batch, Head, 576]`，数据类型必须为 `bfloat16`。其中 576 = 512 + 64。

### 返回值

无返回值，拼接结果直接写入 `out` 张量中

### 约束与调用

- 所有输入输出张量必须在 CUDA 设备上
- 数据类型严格限制为 `torch.bfloat16`
- 张量的维度必须为 3 维
- `q_nope` 最后一维必须为 512，`q_rope` 最后一维必须为 64，`out` 最后一维必须为 576
- 内存地址必须 16 字节对齐
- 最后一维必须是连续的（Stride 为 1）

### 调用示例

```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.bfloat16
# 固定维度参数
BATCH_SIZE = 16
NUM_HEADS = 128
DIM_NOPE = 512
DIM_ROPE = 64
DIM_OUT = DIM_NOPE + DIM_ROPE
# 初始化环境
torch.manual_seed(SEED)
# 1. 创建输入 Tensor
q_nope = torch.randn((BATCH_SIZE, NUM_HEADS, DIM_NOPE), dtype=DTYPE, device=DEVICE)
q_rope = torch.randn((BATCH_SIZE, NUM_HEADS, DIM_ROPE), dtype=DTYPE, device=DEVICE)
# 2. 创建输出 Tensor
out = torch.empty((BATCH_SIZE, NUM_HEADS, DIM_OUT), dtype=DTYPE, device=DEVICE)
# 算子执行
print(f"Running concat_mla_absorb_q...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops.sgl_kernel.concat_mla_absorb_q(
    q_nope,
    q_rope,
    out
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果 
expected = torch.cat([q_nope, q_rope], dim=-1)
diff = (out - expected).abs().sum()
print("执行成功。")
print(f"Diff: {diff.item()}")
```
## 114. fast_topk

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def fast_topk(
    values: torch.Tensor,
    topk: int,
    dim: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    pass
```

### 功能描述

fast_topk 算子用于高效地从输入张量中选取数值最大的 K 个元素及其索引。该算子针对推理场景中的采样阶段（Sampling）进行了特定优化，能够根据 K 值的不同自动选择最优的计算策略。
此功能主要应用于以下场景：

1. Greedy Sampling：当 K=1 时（即贪婪解码），算子退化为 Max 规约操作，避免全排序开销，显著降低计算量和显存访问。
2. Top-K Sampling：当 K>1 时，算子执行标准的 Top-K 筛选。

- 操作逻辑：
	算子接收输入张量 values、目标数量 topk 和操作维度 dim。
	当 topk == 1 时，执行最大值查找：

$$
    \text{output}, \text{indices} = \max(\text{values}, \text{dim})
$$

    当 topk > 1 时，执行 Top-K 排序：

$$
    \text{output}, \text{indices} = \text{TopK}(\text{values}, k, \text{dim})
$$

**主要功能包括**：

- 针对 K=1 的特化路径优化。
- 支持多维张量的指定维度操作。
- 返回值包含排序后的数值（Values）和原始位置索引（Indices）。

### 参数说明

- **values** (torch.Tensor, 入参): 输入的分数或概率张量（通常为 Logits），数据类型支持 float16, bfloat16 或 float32。
- **topk** (int, 入参): 需要保留的最大元素个数。必须大于 0。
- **dim** (int, 入参): 进行筛选的维度索引。

### 返回值

返回一个包含两个张量的元组 `(output_values, output_indices)`：

- **output_values**: 包含前 K 个最大数值的张量，形状与输入张量在 `dim` 维度上变为 `topk`。
- **output_indices**: 对应数值在原始张量中的索引，数据类型为 int64。

### 约束与调用

- `values` 必须位于 CUDA 设备上
- `topk` 必须小于或等于 `values` 在 `dim` 维度的大小
- 返回的 `output_values` 数据类型与输入一致，`output_indices` 为 int64
- 建议 `dim` 为最后一维（-1）以获得最佳内存访问性能

### 调用示例

```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float32  
# 维度设置
BATCH_SIZE = 4
VOCAB_SIZE = 64000  # 需大于 K
K = 2048
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建分数 Tensor
score = torch.randn(BATCH_SIZE, VOCAB_SIZE, dtype=DTYPE, device=DEVICE).contiguous()
# 2. 创建输出 Indices Tensor (测试文件要求为 Int32)
indices = torch.zeros(BATCH_SIZE, K, dtype=torch.int32, device=DEVICE).contiguous()
# 3. 创建 Lengths Tensor (长度必须为 Batch Size)
lengths = torch.full((BATCH_SIZE,), K, dtype=torch.int32, device=DEVICE).contiguous()
# 算子执行
print(f"Running fast_topk with K={K}...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 注意：C++接口需要4个参数，第4个为 row_starts (optional)，需显式传 None
torch.ops.sgl_kernel.fast_topk(
    score,
    indices,
    lengths,
    None
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
print("执行成功。")
# 验证前将结果转为 int64 以便与 PyTorch 原生算子比较
# 由于 K=2048 较大，这里只比较前 5 个元素以验证正确性
ref_values, ref_indices = torch.topk(score, K, dim=1)
print(f"Output Indices (Batch 0, Top 5): {indices[0, :5].tolist()}")
print(f"Reference Indices (Batch 0, Top 5): {ref_indices[0, :5].tolist()}")
```
## 115. fast_topk_transform_fused

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def fast_topk_transform_fused(
    score: torch.Tensor,
    lengths: torch.Tensor,
    dst_page_table: torch.Tensor,
    src_page_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    row_starts: Optional[torch.Tensor] = None
) -> None:
    pass
```

### 功能描述

fast_topk_transform_fused 算子是 DeepSeek Native Sparse Attention (NSA) 机制中的关键组件，用于根据注意力评分（Gating Score）快速筛选出 Top-K 个最相关的 KV 块，并将这些块的物理索引写入到目标页表中。
此功能主要应用于以下场景：

1. 稀疏注意力选择：在解码或预填充阶段，根据预测的 block 分数，筛选出每一行（或每个 token）需要关注的 KV block。
2. 索引转换：将筛选出的逻辑块索引直接映射为物理显存中的 Block ID，供后续的 FlashMLA 或其他注意力算子使用。

- 操作逻辑：
	算子接收评分张量 score，针对每个查询单元计算分值最高的 K 个块的索引。
	根据计算出的 Top-K 索引，从源页表 src_page_table 中提取对应的物理块 ID。
	将提取出的物理块 ID 存入 dst_page_table 中，供后续稀疏计算使用。
	主要功能包括：
- 融合了 Top-K 排序与 Gather 操作，减少显存访问开销。
- 支持变长序列（通过 `cu_seqlens_q` 控制）。
- 专为稀疏注意力模式下的动态页表构建优化。

### 参数说明

- **score** (torch.Tensor, 入参): 块评分张量，通常包含 Gating 网络输出的 Logits，形状为 `[num_tokens, num_blocks]` 或类似结构，数据类型通常为 float16 或 bfloat16。
- **lengths** (torch.Tensor, 入参): 指定每个查询需要选择的块数量（即 Top-K 中的 K 值，或者扩展后的序列长度），数据类型为 int32。
- **dst_page_table** (torch.Tensor, 出参): 目标页表张量，用于存储筛选后的物理块索引，数据类型为 int32。
- **src_page_table** (torch.Tensor, 入参): 源页表张量，包含所有可用的物理块索引，数据类型为 int32。
- **cu_seqlens_q** (torch.Tensor, 入参): 查询序列的累积长度数组，用于界定 Batch 中每个请求的边界，数据类型为 int32。
- **row_starts** (torch.Tensor, 可选入参): 用于 Ragged 布局下的行偏移量指示，如果为 None 则不使用，数据类型为 int32。

### 返回值

无返回值，计算结果直接写入 `dst_page_table` 张量中。

### 约束与调用

- 输入张量必须在 CUDA 设备上。
- `dst_page_table` 的内存必须预先分配，且大小足以容纳 Top-K 选择后的结果。
- `lengths`、`src_page_table`、`dst_page_table` 和 `cu_seqlens_q` 的数据类型必须为 int32。
- 算子假设 `src_page_table` 包含了完整的块映射关系。

### 调用示例

```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
NUM_TOKENS = 4
TOPK = 2048
NUM_ALL_BLOCKS = 4096 
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 准备输入数据
score = torch.randn(NUM_TOKENS, NUM_ALL_BLOCKS, dtype=torch.float32)
src_page_table = torch.arange(NUM_TOKENS * NUM_ALL_BLOCKS, dtype=torch.int32).reshape(NUM_TOKENS, NUM_ALL_BLOCKS)
dst_page_table = torch.zeros(NUM_TOKENS, TOPK, dtype=torch.int32)
lengths = torch.full((NUM_TOKENS,), TOPK, dtype=torch.int32)
cu_seqlens_q = torch.arange(NUM_TOKENS + 1, dtype=torch.int32)
# 2. 算子执行
print(f"Running fast_topk_transform_fused with TOPK={TOPK}...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops.sgl_kernel.fast_topk_transform_fused(
    score,
    lengths,
    dst_page_table,
    src_page_table,
    cu_seqlens_q,
    None 
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
print("执行成功。")
print(f"DST Page Table Shape: {dst_page_table.shape}")
print(f"Output Sample (Batch 0, Top 5): {dst_page_table[0, :5].tolist()}")
```
## 116. fast_topk_transform_ragged_fused

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def fast_topk_transform_ragged_fused(
    score: torch.Tensor,
    lengths: torch.Tensor,
    output_indices: torch.Tensor,
    topk_indices_offset: torch.Tensor,
    row_starts: Optional[torch.Tensor] = None
) -> None:
    pass
```

### 功能描述

fast_topk_transform_ragged_fused 算子是 DeepSeek Native Sparse Attention (NSA) 机制在 Ragged（非分页）模式下的核心组件。它用于根据注意力评分（Gating Score）筛选出 Top-K 个最相关的 KV 块，并将这些逻辑块索引转换为用于 Ragged Attention 计算的平坦化（Flattened）物理索引。
注意： 该算子为 In-place 操作，需要调用方预先分配用于存储结果的输出张量。
此功能主要应用于以下场景：

1. 稀疏注意力预填充/解码：在不使用 PagedAttention 而使用 Ragged Buffer 的场景下，根据 Block 分数筛选需要关注的区域。
2. 索引平坦化：将批次中不同请求选出的 Top-K 块索引，结合偏移量 `topk_indices_offset`，压缩为一维或紧凑的索引张量。

- 操作逻辑：
	算子接收评分张量 score，针对每个查询单元计算分值最高的 K 个块的逻辑索引。
	将逻辑索引与 topk_indices_offset 相加，计算出在全局 Ragged KV 存储中的绝对偏移位置。
	结果直接写入预分配的 output_indices 张量中。
	**主要功能包括：**
- 高效的 Top-K 筛选与索引计算融合。
- 支持 Ragged 内存布局下的动态索引生成。
- 减少 Python 层面的显存操作开销，加速稀疏注意力计算准备阶段。

### 参数说明

- **score** (torch.Tensor, 入参): 块评分张量，通常包含 Gating 网络输出的 Logits，形状为 `[num_tokens, num_blocks]`，数据类型必须为 float32。
- **lengths** (torch.Tensor, 入参): 指定每个查询需要选择的块数量（通常对应扩展后的序列长度），数据类型为 int32。
- **output_indices** (torch.Tensor, 出参): 预分配的输出张量，用于存储计算出的物理索引。形状通常为 `[total_selected_blocks]` (即所有 lengths 之和)，数据类型为 int32。
- **topk_indices_offset** (torch.Tensor, 入参): Top-K 索引在全局 Ragged 存储中的起始偏移量，通常由累积序列长度计算得出，数据类型为 int32。
- **row_starts** (torch.Tensor, 可选入参): 指示 Batch 中每个请求的起始行位置。对于稠密 `score` 输入，建议传入 `None` 以避免 Shape 检查错误；仅在 `score` 为平坦化 Ragged 输入时需要传入，数据类型为 int32。

### 返回值

无返回值（None）。计算结果直接写入传入的 `output_indices` 张量中。

### 约束与调用

- 输入张量必须在 CUDA 设备上。
- `score` 必须是 float32 类型。
- `lengths`、`output_indices`、`topk_indices_offset` 的数据类型必须为 int32。
- 调用前必须确保 `output_indices` 已分配足够的显存空间。
- 不再需要传入 `int topk` 参数，TopK 值由 `lengths` 张量隐式确定。

### 调用示例

```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
NUM_TOKENS = 4
TOPK = 2048
NUM_BLOCKS = 4096
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 准备输入数据
score = torch.randn(NUM_TOKENS, NUM_BLOCKS, dtype=torch.float32)
lengths = torch.full((NUM_TOKENS,), TOPK, dtype=torch.int32)
topk_indices_offset = torch.arange(0, NUM_TOKENS * TOPK, TOPK, dtype=torch.int32).contiguous()
output_indices = torch.empty((NUM_TOKENS, TOPK), dtype=torch.int32).contiguous()
# 2. 算子执行
print(f"Running fast_topk_transform_ragged_fused with TOPK={TOPK}...")
print(f"Arg 3 (Output) Shape: {output_indices.shape}      (Expect: [B, TopK])")
print(f"Arg 4 (Offset) Shape: {topk_indices_offset.shape} (Expect: [B])")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops.sgl_kernel.fast_topk_transform_ragged_fused(
    score,
    lengths,
    output_indices,      
    topk_indices_offset,  
    None
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
print("执行成功。")
# 打印展平后的前5个结果
print(f"Sample Indices (First 5): {output_indices.flatten()[:5].tolist()}")
```
## 117. moe_sum_reduce

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def moe_sum_reduce(
    input: torch.Tensor,
    output: torch.Tensor,
    scaling_factor: float
) -> None:
    pass
```

### 功能描述

`moe_sum_reduce` 算子用于 Mixture of Experts (MoE) 模型的输出阶段。它将来自不同专家的加权输出（通常已经按 Top-K 维度堆叠）进行归约求和，并应用缩放因子，从而生成最终的 token 嵌入。该操作通常是 `fused_marlin_moe` 等融合 MoE 计算流程的最后一步。
此功能主要应用于以下场景：

1. MoE 输出聚合：将形状为 `[num_tokens, top_k, hidden_size]` 的中间结果沿 `top_k` 维度求和，得到 `[num_tokens, hidden_size]` 的输出。
2. 路由缩放 (Routed Scaling)：在聚合的同时，将结果乘以一个全局或路由相关的缩放因子（`scaling_factor`），常用于 DeepSeek 等模型的负载均衡或架构设计中。
3. 结果写回：支持原地 (In-place) 或非原地操作，将最终结果写入 `output` 张量。
	**主要功能包括：**

- 维度归约：对输入的 `top_k` 维度进行求和，将多专家的贡献合并。
- 数值缩放：在归约过程中应用标量乘法。
- 高效内存访问：优化内存读写模式，减少 MoE 后处理阶段的显存带宽占用。

### 参数说明

- **input** (torch.Tensor, 入参): MoE 层的中间计算结果，包含每个 Token 被路由到的 Top-K 个专家的加权输出。形状通常为 `[num_tokens, top_k, hidden_size]`，数据类型通常为 float16 或 bfloat16。
- **output** (torch.Tensor, 出参): 最终的 MoE 层输出张量。形状为 `[num_tokens, hidden_size]`，数据类型需与 `input` 保持一致。
- **scaling_factor** (float, 入参): 应用于归约结果的乘法缩放因子。

### 返回值

无返回值。操作结果直接写入 `output` 张量中。

### 约束与调用

- `input` 必须是 3D 张量，`output` 必须是 2D 张量。
- `input.size (0)` 必须等于 `output.size (0)`（Token 数量一致）。
- `input.size (2)` 必须等于 `output.size (1)`（Hidden Size 一致）。
- `input` 和 `output` 的数据类型必须相同，且必须在 CUDA 设备上。

### 调用示例

```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
# 维度设置
NUM_TOKENS = 128
TOP_K = 2
HIDDEN_SIZE = 4096
SCALING_FACTOR = 1.0
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入输出 Tensors
# input_tensor: [NUM_TOKENS, TOP_K, HIDDEN_SIZE]
input_tensor = torch.randn((NUM_TOKENS, TOP_K, HIDDEN_SIZE), dtype=DTYPE, device=DEVICE)
# output_tensor: [NUM_TOKENS, HIDDEN_SIZE]
output_tensor = torch.empty((NUM_TOKENS, HIDDEN_SIZE), dtype=DTYPE, device=DEVICE)
# 2. 算子执行
print(f"Running moe_sum_reduce...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops.sgl_kernel.moe_sum_reduce(
    input_tensor,
    output_tensor,
    SCALING_FACTOR
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
# 期望计算逻辑：output = sum(input, dim=1) * scaling_factor
expected_output = torch.sum(input_tensor, dim=1) * SCALING_FACTOR
diff = (output_tensor - expected_output).abs().max()
print("执行成功。")
print(f"Max Diff: {diff.item()}")
```
## 118. moe_fused_gate

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def moe_fused_gate(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    num_expert_group: int,
    topk_group: int,
    topk: int,
    num_fused_shared_experts: int = 0,
    routed_scaling_factor: float = 1.0,
    apply_routed_scaling_factor_on_output: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    pass
```

### 功能描述

moe_fused_gate 算子实现了 Mixture-of-Experts (MoE) 模型中专家选择（Gating）的融合计算逻辑，特别是针对类似 DeepSeek V2/V3/R1 系列模型中使用的 Grouped Top-K 路由策略进行了优化。该算子融合了 Softmax、Top-K 选择、分组掩码（Group Masking）和重归一化（Renormalization）等步骤，以提高路由阶段的效率。
此功能主要应用于以下场景：

1. Grouped Top-K Routing：首先在专家组层面进行粗粒度筛选（Top-K Group），然后在选定组内的专家中进行细粒度筛选（Top-K Expert）。
2. Shared Expert Integration：支持将共享专家（Shared Experts）与路由选择的专家合并，通常共享专家会被固定分配给每个 Token。
3. Bias Correction：支持在计算路由分数时应用校正偏置（Correction Bias），用于辅助负载均衡或其他调节目的。
	**主要功能包括：**

- 高效的 Top-K 选择：在一个 Kernel 中完成组级和专家级的 Top-K 选择。
- 灵活的路由配置：支持配置组数量、每组选取的专家数、总 Top-K 数以及共享专家数。
- 数值稳定性：在计算过程中处理 Softmax 和归一化，确保数值稳定。

### 参数说明

- **gating_output** (torch.Tensor, 入参): Gating 网络的原始输出 Logits，形状为 `[num_tokens, num_experts]`，数据类型通常为 float32。
- **correction_bias** (torch.Tensor, 入参): 用于修正路由分数的偏置张量，形状通常为 `[num_experts]` 或 `[num_tokens, num_experts]`（支持广播），数据类型需与 `gating_output` 兼容。
- **num_expert_group** (int, 入参): 专家的分组总数。
- **topk_group** (int, 入参): 每个 Token 选择的专家组数量。
- **topk** (int, 入参): 每个 Token 最终选择的路由专家数量（不包括共享专家）。
- **num_fused_shared_experts** (int, 可选入参): 融合的共享专家数量，默认为 0。
- **routed_scaling_factor** (float, 可选入参): 路由专家的缩放因子，用于调整路由专家的权重，默认为 1.0。
- **apply_routed_scaling_factor_on_output** (bool, 可选入参): 是否将 `routed_scaling_factor` 直接应用到输出的权重上，默认为 False。

### 返回值

返回一个元组 `(topk_weights, topk_ids)`：

- **topk_weights** (torch.Tensor): 选定专家的权重，形状为 `[num_tokens, topk + num_fused_shared_experts]`，数据类型为 float32。
- **topk_ids** (torch.Tensor): 选定专家的索引，形状为 `[num_tokens, topk + num_fused_shared_experts]`，数据类型为 int32。

### 约束与调用

- 输入张量必须在 CUDA 设备上。
- `gating_output` 的最后一维大小（专家总数）必须能被 `num_expert_group` 整除。
- `topk` 必须小于等于专家总数。
- 目前算子实现可能对 `num_expert_group` 和专家数量有特定限制（例如 `num_experts / num_expert_group <= 32`，这取决于具体的 Kernel 实现细节，如源码注释所述）。

### 调用示例

```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
NUM_TOKENS = 128
NUM_EXPERTS = 64
NUM_EXPERT_GROUP = 8
TOPK_GROUP = 2
TOPK = 4
NUM_FUSED_SHARED_EXPERTS = 0
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入 Tensors
# gating_output: [NUM_TOKENS, NUM_EXPERTS]
gating_output = torch.randn((NUM_TOKENS, NUM_EXPERTS), dtype=torch.float32, device=DEVICE)
# correction_bias: [NUM_EXPERTS]
correction_bias = torch.zeros((NUM_EXPERTS,), dtype=torch.float32, device=DEVICE)
# 2. 算子执行
print(f"Running moe_fused_gate...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
topk_weights, topk_ids = torch.ops.sgl_kernel.moe_fused_gate(
    gating_output,
    correction_bias,
    NUM_EXPERT_GROUP,
    TOPK_GROUP,
    TOPK,
    NUM_FUSED_SHARED_EXPERTS,
    1.0,  # routed_scaling_factor
    False # apply_routed_scaling_factor_on_output
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果形状
print("执行成功。")
print(f"TopK Weights Shape: {topk_weights.shape}") # Should be [NUM_TOKENS, TOPK]
print(f"TopK IDs Shape: {topk_ids.shape}")         # Should be [NUM_TOKENS, TOPK]
```
## 119. prepare_moe_input

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```Python
def prepare_moe_input(
    topk_ids: torch.Tensor,
    expert_offsets: torch.Tensor,
    block_scale_offsets: Optional[torch.Tensor],
    problem_sizes1: torch.Tensor,
    problem_sizes2: torch.Tensor,
    src_idx: torch.Tensor,
    dst_idx: torch.Tensor,
    num_experts: int,
    intermediate_size: int,
    hidden_size: int
) -> None:
    pass
```

### 功能描述

`prepare_moe_input` 算子用于为 CUTLASS 基础的 Mixture of Experts (MoE) 计算准备元数据。它负责统计每个专家被分配的 Token 数量，生成用于重排输入数据的索引映射，并设置分组矩阵乘法（Grouped GEMM）所需的维度信息。
此功能主要应用于以下场景：

1. MoE 输入重排：在执行专家计算前，需要将分散在 batch 中的 token 按照其选择的专家进行聚类，以便进行连续内存访问和批量计算。
2. 元数据构建：计算 `expert_offsets`（每个专家处理的 token 起始位置）和 `problem_sizes`（每个专家 GEMM 的 M/N/K 维度），供后续的 CUTLASS Grouped GEMM 内核使用。
3. 结果还原：生成逆向映射索引，以便在专家计算完成后将结果还原回原始的 Token 顺序。

- 操作逻辑：
	1. 统计 `topk_ids` 中每个专家出现的次数，计算前缀和得到 `expert_offsets`。
	2. 生成 `src_idx`（Permutation Index），用于将输入 Tensor (`[batch_size, k]`) 扩展并重排为 `[batch_size * topk, k]`，使得属于同一专家的行在内存中连续。
	3. 生成 `dst_idx`（Inverse Permutation Index），用于后续 `apply_shuffle_mul_sum` 等算子将计算结果写回原始位置。
	4. 填充 `problem_sizes1` 和 `problem_sizes2`，分别定义 Up-Projection 和 Down-Projection 阶段每个专家对应的 GEMM 维度 (M, N, K)。
		**主要功能包括：**
- 基于 Top-K 索引生成排序和还原映射。
- 计算每个专家的负载（Token 数量）。
- 初始化 Grouped GEMM 的问题描述符。

### 参数说明

- **topk_ids** (torch.Tensor, 入参): 每个 Token 选择的专家索引。形状为 `[num_tokens, topk]`，数据类型为 int32。
- **expert_offsets** (torch.Tensor, 出参): 用于存储每个专家的累积 Token 计数。形状通常为 `[num_experts]` 或 `[num_experts + 1]`，数据类型为 int32。
- **block_scale_offsets** (torch.Tensor, 可选入参): 用于 FP4 等量化的块缩放偏移量。若不需要可传入 None。
- **problem_sizes1** (torch.Tensor, 出参): 存储第一个 GEMM（Up-proj）每个专家的问题大小信息。形状通常为 `[num_experts, 3]` 或类似结构，存储 `(m, n, k)`，数据类型为 int64 或 int32。
- **problem_sizes2** (torch.Tensor, 出参): 存储第二个 GEMM（Down-proj）每个专家的问题大小信息。形状同上。
- **src_idx** (torch.Tensor, 出参): 源数据重排索引 (Input Permutation)。形状为 `[num_tokens * topk]`，数据类型为 int32。
- **dst_idx** (torch.Tensor, 出参): 目标数据还原索引 (Output Permutation)。形状为 `[num_tokens * topk]`，数据类型为 int32。
- **num_experts** (int, 入参): 专家总数。
- **intermediate_size** (int, 入参): 中间层维度大小（通常是 FFN 的隐藏层大小），对应 GEMM1 的 N 维或 GEMM2 的 K 维。
- **hidden_size** (int, 入参): 模型隐藏层维度大小，对应 GEMM1 的 K 维或 GEMM2 的 N 维。

### 返回值

无返回值。计算结果直接写入 `expert_offsets`, `problem_sizes`, `src_idx`, `dst_idx` 等输出张量中。

### 约束与调用

- 所有 Tensor 必须位于 CUDA 设备上。
- `topk_ids`、`src_idx`、`dst_idx`、`expert_offsets` 的数据类型必须为 int32。
- 参数顺序严格遵循 C++ 算子声明，特别是 `block_scale_offsets` 位于 `problem_sizes1` 之前。

### 调用示例

```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
NUM_TOKENS = 4
HIDDEN_SIZE = 128
INTERMEDIATE_SIZE = 256
NUM_EXPERTS = 4
TOP_K = 2
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 模拟输入数据
# topk_ids: [NUM_TOKENS, TOP_K]
topk_ids = torch.tensor([
    [0, 1],
    [1, 2],
    [0, 3],
    [2, 3]
], dtype=torch.int32, device=DEVICE)
# 2. 预分配输出张量
total_tokens = NUM_TOKENS * TOP_K
src_idx = torch.empty((total_tokens,), dtype=torch.int32, device=DEVICE)
dst_idx = torch.empty((total_tokens,), dtype=torch.int32, device=DEVICE)
expert_offsets = torch.empty((NUM_EXPERTS,), dtype=torch.int32, device=DEVICE)
# problem_sizes 结构依赖具体实现，假设为 [NUM_EXPERTS, 3]
problem_sizes1 = torch.zeros((NUM_EXPERTS, 3), dtype=torch.int64, device=DEVICE)
problem_sizes2 = torch.zeros((NUM_EXPERTS, 3), dtype=torch.int64, device=DEVICE)
# 3. 算子执行
print(f"Running prepare_moe_input...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 注意参数顺序：block_scale_offsets 在第3个位置
torch.ops.sgl_kernel.prepare_moe_input(
    topk_ids,              # 1. topk_ids
    expert_offsets,        # 2. expert_offsets
    None,                  # 3. blockscale_offsets (Optional Tensor)
    problem_sizes1,        # 4. problem_sizes1
    problem_sizes2,        # 5. problem_sizes2
    src_idx,               # 6. input_permutation
    dst_idx,               # 7. output_permutation
    NUM_EXPERTS,           # 8. num_experts
    INTERMEDIATE_SIZE,     # 9. n
    HIDDEN_SIZE            # 10. k
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
print("执行成功。")
print(f"Expert Offsets: {expert_offsets.tolist()}")
print(f"Source Indices: {src_idx.tolist()}")
```
## 120. apply_shuffle_mul_sum

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```python
def apply_shuffle_mul_sum(
    input: torch.Tensor,
    output: torch.Tensor,
    permutation: torch.Tensor,
    factors: Optional[torch.Tensor] = None
) -> None
```

### 功能描述

apply_shuffle_mul_sum 算子实现了针对张量的重排（Shuffle）、按因子缩放（Mul）以及累加聚合（Sum）的融合操作。该算子根据 permutation 提供的索引映射关系，将 input 张量中的各行数据映射到 output 张量的对应位置，并在累加前乘以 factors 权重因子。这种融合算子通过减少中间显存读写，显著提升了专家混合模型（MoE）中 Token 分发或聚合逻辑的执行效率。

- 计算公式：

$$
  \text{dst}[k \times \text{stride} + j] += 
  \begin{cases} 
  \text{input}[i \times \text{stride} + j], & \text{当 factors 不存在} \\
  \text{input}[i \times \text{stride} + j] \times \text{factors}[i], & \text{当 factors 存在}
  \end{cases}
$$

  其中元素的线性索引与二维位置的映射关系为：

$$
  n = i \times \text{stride} + j
$$

  各变量的维度与含义：

- $\text{input} \in \mathbb{T}^{\text{height} \times \text{stride}}$ ：输入张量，包含待处理的原始数据，数据类型为 $\mathbb{T}$ ，有效列范围为 $0 \leq j < \text{width}$
- $\text{dst} \in \mathbb{T}^{\text{num\\_reduced} \times \text{stride}}$ ：输出张量，用于存储按索引聚合（Sum）后的结果，数据类型与 $\text{input}$ 一致
- $\text{perm} \in \mathbb{I}^{\text{height}}$ ：索引映射张量（permutation），数据类型为 $\mathbb{I}$ （通常为 $\text{int32}$ ），决定 $\text{input}$ 的第 $i$ 行映射到 $\text{dst}$ 的第 $k$ 行
- $\text{factors} \in \mathbb{T}^{\text{height}}$ ：可选的权重因子张量，若存在，则在累加前对输入元素进行缩放，数据类型与 $\text{input}$ 一致
- $i$ ：输入张量的行索引，范围为 $0 \leq i < \text{height}$
- $k$ ：输出张量的行索引， $k = \text{perm}[i]$ ，范围为 $0 \leq k < \text{num\\_reduced}$
- $j$ ：张量的列索引，范围为 $0 \leq j < \text{stride}$ （ $\text{stride} \geq \text{width}$ ，保证内存对齐）
- $\text{height}$ ：输入张量的总行数（如 Token 总数）
- $\text{num\\_reduced}$ ：输出张量的总行数（如聚合后的专家位总数）
- $\text{width}$ ：张量的有效宽度（每行的有效元素数）
- $\text{stride}$ ：张量的内存步长（每行元素的实际内存间隔）

### 参数说明

- **input** (torch.Tensor, 入参): 输入张量，通常为二维特征矩阵（如 [num_tokens, hidden_dim]）
- **output** (torch.Tensor, 出参): 目标输出张量，用于存储累加后的结果。在调用前通常需要初始化为 0
- **permutation** (torch.Tensor, 入参): 索引映射张量，指定输入行映射到输出行的位置
- **factors** (torch.Tensor, 可选, 入参): 权重因子张量（如 MoE 的门控权重）。若提供，则 output[permutation[i]] += input[i] * factors[i]

### 返回值

无返回值，计算结果直接写入 output 张量中

### 约束与调用

- 所有输入输出张量必须位于 CUDA 设备上
- permutation 必须为 torch.int32 (Int) 类型，不支持 int64 (Long)
- input 和 output 的隐藏维度（最后一维）必须保持一致
- factors 若提供，其长度必须与 input 的行数一致
- 支持的数据类型：float16, bfloat16, float32

### 调用示例

```python
import torch
import mcoplib.sgl_kernel
# 设置计算设备
device = "cuda"
# 核心参数
num_elements = 1024      
num_reduced = 512        
hidden_dim = 128         
# 1. 构造输入张量
input_tensor = torch.randn(
    num_elements, hidden_dim,
    dtype=torch.float32, device=device
)
# 2. 构造输出张量 (初始化为0，因为算子通常执行累加操作)
output_tensor = torch.zeros(
    num_reduced, hidden_dim,
    dtype=torch.float32, device=device
)
# 3. 构造索引映射 (关键修改点：使用 torch.int32)
# 报错是因为默认生成的随机整数是 int64 (Long)，需要强制转为 int32 (Int)
permutation = torch.randint(
    0, num_reduced, (num_elements,),
    dtype=torch.int32, # 修改此处：从 int64 改为 int32
    device=device
)
# 4. 构造权重因子
factors = torch.rand(
    num_elements, 
    dtype=torch.float32, device=device
)
# 5. 调用算子
# 注意：如果算子注册时没有指定参数名，建议按顺序传参
torch.ops.sgl_kernel.apply_shuffle_mul_sum(
    input_tensor,
    output_tensor,
    permutation,
    factors
)
# 输出结果
print("apply_shuffle_mul_sum computation completed successfully")
print(f"Output shape: {output_tensor.shape}")
```
