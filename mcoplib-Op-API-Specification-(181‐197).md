## 181. relu_squared

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```python
def relu_squared(
    out: torch.Tensor,
    input: torch.Tensor
) -> None
```

### 功能描述

relu_squared 算子实现 ReLU 激活函数的平方变体（ReLU Squared）逐元素计算。该算子对输入张量的每个元素先应用 ReLU 激活（将负值截断为零），再对结果进行平方运算，输出与输入形状相同的结果张量。ReLU Squared 激活函数在保持非线性表达能力的同时，对负值区域施加更强的梯度抑制，常用于大模型激活层。

- 计算公式：

对输入张量的每个元素 $x$ 执行 ReLU 激活后平方：

$$ \text{out}[i] = (\max(0, \text{input}[i]))^2 $$

其中：

- $i$ ：张量元素的索引，覆盖所有维度
- `input` ：输入张量，任意形状 $[..., d]$
- `out` ：输出张量，形状与输入完全一致 $[..., d]$
- $\max(0, x)$ ：ReLU 激活函数，将负值截断为 0

### 参数说明

- **out** (torch.Tensor, 出参): 输出张量，形状与 input 完全一致，存储 relu_squared 激活后的结果
- **input** (torch.Tensor, 入参): 输入张量，形状为 $[..., d]$，存储待激活的数据

### 返回值

无返回值，计算结果直接写入出参张量 out 中。

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 输入张量 input 支持的数据类型：float16、bfloat16、float32
- 输出张量 out 的数据类型必须与 input 一致
- 输入输出张量形状必须完全一致
- 算子内部通过 PDL 机制优化 kernel 启动延迟

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
batch_size = 8
seq_len = 512
hidden_size = 4096

input_tensor = torch.randn(batch_size, seq_len, hidden_size, dtype=torch.bfloat16, device=device)
out = torch.empty_like(input_tensor)

op.relu_squared(out, input_tensor)
print("relu_squared computation completed")
```

## 182. rms_norm_per_block_quant

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```python
def rms_norm_per_block_quant(
    result: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float,
    scale_ub: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    group_size: int,
    is_scale_transposed: bool
) -> None
```

### 功能描述

rms_norm_per_block_quant 算子是融合分组量化（Block-wise Quantization）的 RMS 归一化算子，支持可选残差连接与动态量化上界约束。

- 计算公式：

残差连接（可选）：

$$ \text{afterres}[t, h] = \text{input}[t, h] + \text{residual}[t, h] \quad (\text{若 residual 不为 None}) $$

$$ \text{afterres}[t, h] = \text{input}[t, h] \quad (\text{否则}) $$

RMS 归一化：

$$ \text{rms}[t] = \sqrt{\frac{1}{H} \sum_{h=0}^{H-1} \text{afterres}[t, h]^2 + \text{varepsilon}} $$

$$ \text{normed}[t, h] = \frac{\text{afterres}[t, h]}{\text{rms}[t]} \cdot \text{weight}[h] $$

分组量化：

$$ \text{scale}[t, g] = \max_{j \in \text{groupg}} |\text{normed}[t, j]| $$

若传入 scale_ub：

$$ \text{scale}[t, g] = \min(\text{scale}[t, g], \text{scaleub}) $$

$$ \text{result}[t, j] = \text{quantize}\left(\frac{\text{normed}[t, j]}{\text{scale}[t, g]}\right) $$

### 参数说明

- **result** (torch.Tensor, 出参): 量化后的输出张量，形状 `[T, H]`，FP8 或 INT8
- **input** (torch.Tensor, 入参): 原始输入张量，形状 `[T, H]`，bfloat16 或 float16
- **weight** (torch.Tensor, 入参): RMS 归一化权重张量，形状 `[H]`
- **scale** (torch.Tensor, 出参): 分组量化缩放因子张量，形状 `[T, G]`，float32
- **epsilon** (float, 入参): 数值稳定小量
- **scale_ub** (Optional[torch.Tensor], 入参): 可选缩放因子上界约束张量
- **residual** (Optional[torch.Tensor], 入参): 可选残差张量
- **group_size** (int, 入参): 分组量化大小，仅支持 64 或 128
- **is_scale_transposed** (bool, 入参): 缩放因子张量是否转置存储

### 返回值

无返回值，计算结果直接写入出参张量 result 与 scale 中。

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- input、weight、residual 支持 bfloat16、float16
- result 支持 FP8 或 INT8
- scale 的数据类型必须为 float32
- hidden_size 必须能被 group_size 整除
- group_size 仅支持 64 或 128

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
num_tokens = 8
hidden_size = 512
group_size = 128
num_groups = hidden_size // group_size

input_tensor = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
weight = torch.randn(hidden_size, dtype=torch.bfloat16, device=device)
residual = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)

result = torch.empty(num_tokens, hidden_size, dtype=torch.float8_e4m3fn, device=device)
scale = torch.empty(num_tokens, num_groups, dtype=torch.float32, device=device)

op.rms_norm_per_block_quant(
    result, input_tensor, weight, scale, 1e-6,
    torch.tensor([10.0], dtype=torch.float32, device=device),
    residual, group_size, False
)
print("computation completed")
```

## 183. shuffle_rows

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```python
def shuffle_rows(
    input_tensor: torch.Tensor,
    dst2src_map: torch.Tensor,
    output_tensor: torch.Tensor
) -> None
```

### 功能描述

shuffle_rows 算子按行对 2 维张量执行**索引重排**（row shuffle / gather rows）：输出张量的每一行 $d$ 从输入张量的第 `dst2src_map[d]` 行拷贝得到，行内数据逐元素原样搬运，不做任何数值计算。

### 计算公式

符号约定：

- $S$ ：输入行数；$D$ ：输出行数；$C$ ：列数
- `map = dst2src_map`

$$ \text{outputtensor}[d, c] = \text{inputtensor}[\text{map}[d], c] $$

### 参数说明

- **input_tensor** (torch.Tensor, 入参): 源数据张量，形状 `[numsrcrows, numcols]`
- **dst2src_map** (torch.Tensor, 入参): 行映射索引张量，形状 `[numdestrows]`，int32
- **output_tensor** (torch.Tensor, 出参): 重排结果张量，形状 `[numdestrows, numcols]`

### 返回值

无返回值

### 约束与调用

- 三个张量必须位于同一 CUDA 设备上
- input_tensor 与 output_tensor 必须为 2 维且数据类型完全一致
- dst2src_map 必须为 int32 类型

### 调用示例

```python
import torch
import torch.ops._C as ops

device = "cuda"
num_src_rows = 8
num_dest_rows = 10
num_cols = 64

input_tensor = torch.randn(num_src_rows, num_cols, dtype=torch.float32, device=device)
dst2src_map = torch.tensor([3, 1, 4, 1, 5, 9, 2, 6, 0, 7], dtype=torch.int32, device=device)
output_tensor = torch.empty(num_dest_rows, num_cols, dtype=torch.float32, device=device)

ops.shuffle_rows(input_tensor, dst2src_map, output_tensor)
print("computation completed")
```

## 184. silu_and_mul_per_block_quant

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```
def silu_and_mul_per_block_quant(
    out: torch.Tensor,
    input: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    scale_ub: Optional[torch.Tensor] = None,
    is_scale_transposed: bool = False
) -> None
```

### 功能描述

`silu_and_mul_per_block_quant` 为逐块分组量化的 SiLU-Mul 融合算子。

### 计算公式

**输入拆分**

$$ \text{xgate}[n, d] = \text{input}[n, d] $$

$$ \text{xup}[n, d] = \text{input}[n, H+d] $$

**SiLU 激活**

$$ \sigma(z) = \frac{1}{1+e^{-z}} $$

$$ \text{xsilu}[n, d] = \text{xgate}[n, d] \cdot \sigma(\text{xgate}[n, d]) $$

**Gate-Up 逐元素相乘**

$$ \text{yfloat}[n, d] = \text{xsilu}[n, d] \odot \text{xup}[n, d] $$

**分组求最大绝对值**

$$ s[n, g] = \max_{d \in [gG, (g+1)G-1]} |\text{yfloat}[n, d]| $$

**可选缩放上界约束**

$$ s[n, g] = \min(s[n, g], \text{scaleub}[n, g]) \quad (\text{若 scaleub 有效}) $$

**FP8 分组量化**

$$ \text{out}[n, d] = \text{clamp}\left(\text{round}\left(\frac{\text{yfloat}[n, d]}{s[n, g]}\right), -128, 127\right) $$

### 参数说明

- **out** (torch.Tensor, 入参 / 出参): FP8 量化输出张量
- **input** (torch.Tensor, 入参): 输入张量，最后一维 2H，bfloat16/float16
- **scales** (torch.Tensor, 入参 / 出参): 分组量化缩放因子输出张量，float32
- **group_size** (int, 入参): 分组大小，必须整除 H
- **scale_ub** (Optional[torch.Tensor], 入参): 可选缩放因子上界
- **is_scale_transposed** (bool, 入参): scales 张量布局开关

### 返回值

无返回值

### 约束与调用

- 全部张量必须分配在 CUDA 设备
- input 仅支持 bfloat16/float16，必须 contiguous
- out 为 FP8 类型；scales、scale_ub 为 float32
- input 最后一维必须为偶数；group_size 必须整除 $H = \text{input.size}(-1) // 2$

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
N = 1024
H_full = 8192
H = H_full // 2
group_size = 128
num_groups = H // group_size

input_tensor = torch.randn(N, H_full, dtype=torch.bfloat16, device=device).contiguous()
out = torch.empty(N, H, dtype=torch.float8_e4m3fn, device=device).contiguous()
scales = torch.empty(N, num_groups, dtype=torch.float32, device=device).contiguous()
scale_ub = torch.full_like(scales, 120.0)

op.silu_and_mul_per_block_quant(
    out=out, input=input_tensor, scales=scales,
    group_size=group_size, scale_ub=scale_ub, is_scale_transposed=False
)
print("computation completed")
```

## 185. silu_and_mul_with_clamp

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```python
def silu_and_mul_with_clamp(
    result: torch.Tensor,
    input: torch.Tensor,
    limit: float,
    alpha: float = 1.0,
    beta: float = 0.0
) -> None
```

### 功能描述

silu_and_mul_with_clamp 算子是 SwiGLU 家族门控激活 `silu_and_mul` 的**限幅（clamp）变体**。

### 计算公式

符号约定：

- $P$ ：前导维度展平后的行数；$d$ ：输出末维长度
- $x1[r, j] = \text{input}[r, j]$ ， $x2[r, j] = \text{input}[r, d + j]$

$$ \text{result}[r, j] = \text{clamp}\left( \alpha \cdot (x1[r, j] \cdot \sigma(x1[r, j]) \odot x2[r, j]) + \beta,\ -\text{limit},\ \text{limit} \right) $$

### 参数说明

- **result** (torch.Tensor, 出参): 输出张量，形状 `[..., d]`
- **input** (torch.Tensor, 入参): 输入张量，形状 `[..., 2*d]`
- **limit** (float, 入参): 限幅界限
- **alpha** (float, 入参): 输出缩放系数，默认 1.0
- **beta** (float, 入参): 输出偏移系数，默认 0.0

### 返回值

无返回值

### 约束与调用

- input 与 result 必须位于同一 CUDA 设备上，数据类型一致
- input 最后一维长度必须为偶数；result 的末维必须等于 $d = \text{input.size}(-1)/2$
- limit 应为正数

### 调用示例

```python
import torch
import torch.ops._C as ops

device = "cuda"
batch_size = 8
seq_len = 512
d = 1024

input = torch.randn(batch_size, seq_len, 2 * d, dtype=torch.bfloat16, device=device)
result = torch.empty(batch_size, seq_len, d, dtype=torch.bfloat16, device=device)

ops.silu_and_mul_with_clamp(result, input, 10.0, 1.0, 0.0)
print("computation completed")
```

## 186. situ_and_mul

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```python
def situ_and_mul(
    out: torch.Tensor,
    input: torch.Tensor,
    beta: float = 1.0,
    linear_beta: float = -1.0
) -> None
```

### 功能描述

situ_and_mul 算子是**门控式逐元素乘**算子：将输入张量最后一维 $2d$ 等分为两部分 $x1$ 与 $x2$，对两部分施加 SiLU 风格的非线性门控运算后逐元素相乘。

### 计算公式

符号约定：

- $P$ ：前导维度展平后的行数；$d$ ：输出末维长度
- $x1[r, j] = \text{input}[r, j]$ ， $x2[r, j] = \text{input}[r, d + j]$

$$ \text{out}[r, j] = G(x1[r, j]; \beta, \text{linearbeta}) \odot x2[r, j] $$

### 参数说明

- **out** (torch.Tensor, 出参): 输出张量，形状 `[..., d]`
- **input** (torch.Tensor, 入参): 输入张量，形状 `[..., 2*d]`
- **beta** (float, 入参): 门控激活形状系数，默认 1.0
- **linear_beta** (float, 入参): 线性项系数/偏置，默认 -1.0

### 返回值

无返回值

### 约束与调用

- input、out 必须位于同一 CUDA 设备上，数据类型一致
- input 最后一维长度必须为偶数；out 的末维必须等于 d

### 调用示例

```python
import torch
import torch.ops._C as ops

device = "cuda"
batch_size = 8
seq_len = 512
d = 4096

input = torch.randn(batch_size, seq_len, 2 * d, dtype=torch.bfloat16, device=device)
out = torch.empty(batch_size, seq_len, d, dtype=torch.bfloat16, device=device)

ops.situ_and_mul(out, input)
print("computation completed")
```

## 187. stable_topk_gathered

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```python
def stable_topk_gathered(
    gathered: torch.Tensor,
    out: torch.Tensor,
    topk: int
) -> None
```

### 功能描述

stable_topk_gathered 算子对按行组织的「（得分, token_id）」候选对执行**逐行稳定 Top-K 筛选**，输出对应的 token 索引。

### 计算公式

符号约定：

- $R$ ：行数；$C$ ：每行候选数；$K$ ：topk

$$ \pi[r] = \text{stableargsort}([s[r, 0], s[r, 1], \dots, s[r, C-1]], \text{descending}) $$

$$ \text{out}[r, j] = \text{id}[r, \pi[r][j]] \quad (0 \leq j < \min(K, C)) $$

$$ \text{out}[r, j] = -1 \quad (\min(K, C) \leq j < K) $$

### 参数说明

- **gathered** (torch.Tensor, 入参): 候选打分张量，形状 `[numrows, numcandidates, 2]`，float32
- **out** (torch.Tensor, 出参): 输出张量，形状 `[numrows, topk]`，int32
- **topk** (int, 入参): 每行筛选的候选个数 K

### 返回值

无返回值

### 约束与调用

- gathered 与 out 必须位于 CUDA 设备上
- gathered 必须为 3 维，最后一维固定为 2
- gathered 必须为 float32，且满足连续内存布局

### 调用示例

```python
import torch
import torch.ops._C as ops

device = "cuda"
num_rows = 4
num_candidates = 32
topk = 5

scores = torch.randn(num_rows, num_candidates, dtype=torch.float32, device=device)
token_ids = torch.randint(0, 32000, (num_rows, num_candidates), dtype=torch.float32, device=device)
gathered = torch.stack([scores, token_ids], dim=-1).contiguous()
out = torch.empty(num_rows, topk, dtype=torch.int32, device=device)

ops.stable_topk_gathered(gathered, out, topk)
print("computation completed")
```

## 188. topk_softplus_sqrt

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```python
def topk_softplus_sqrt(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool,
    routed_scaling_factor: float,
    bias: Optional[torch.Tensor] = None,
    input_ids: Optional[torch.Tensor] = None,
    tid2eid: Optional[torch.Tensor] = None,
    is_padding: Optional[torch.Tensor] = None
) -> None
```

### 功能描述

topk_softplus_sqrt 算子实现混合专家（MoE）架构下 gating 网络输出的 Top-K 专家选择逻辑，融合 Softplus 激活与平方根缩放处理。

### 计算公式

分数校正（可选）：

$$ \text{score}[t, e] = \text{gatingoutput}[t, e] + \text{correctionbias}[e] $$

Top-K 选择：

$$ \text{topkindices}[t, :] = \text{topk}(\text{score}[t, :], K) $$

权重计算：

$$ \text{weight}[t, k] = \sqrt{\text{softplus}(\text{score}[t, \text{topkindices}[t, k]])} $$

其中：

$$ \text{softplus}(x) = \ln(1 + e^x) $$

重归一化（可选）：

$$ \text{topkweights}[t, k] = \frac{\text{weight}[t, k]}{\sum_{j=1}^{K} \text{weight}[t, j]} $$

路由缩放：

$$ \text{topkweights}[t, k] = \text{topkweights}[t, k] \times \text{routedscalingfactor} $$

### 参数说明

- **topk_weights** (torch.Tensor, 出参): 形状 `[numtokens, topk]`
- **topk_indices** (torch.Tensor, 出参): 形状 `[numtokens, topk]`，int32/int64
- **token_expert_indices** (torch.Tensor, 出参): 形状 `[numtokens, topk]`，int32/int64
- **gating_output** (torch.Tensor, 入参): 形状 `[numtokens, numexperts]`
- **renormalize** (bool, 入参): 是否对 Top-K 权重进行重归一化
- **routed_scaling_factor** (float, 入参): 路由缩放因子
- **bias** (Optional[torch.Tensor], 入参): 可选校正偏置，形状 `[numexperts]`
- **input_ids** (Optional[torch.Tensor], 入参): 可选输入 token ID
- **tid2eid** (Optional[torch.Tensor], 入参): 可选 token ID 到专家 ID 映射
- **is_padding** (Optional[torch.Tensor], 入参): 可选填充标记

### 返回值

无返回值

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- gating_output 支持 float32、float16、bfloat16
- topk_weights 的数据类型必须与 gating_output 一致

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
num_tokens = 1000
num_experts = 8
topk = 2

gating_output = torch.randn(num_tokens, num_experts, dtype=torch.float32, device=device)
topk_weights = torch.empty(num_tokens, topk, dtype=torch.float32, device=device)
topk_indices = torch.empty(num_tokens, topk, dtype=torch.int32, device=device)
token_expert_indices = torch.empty(num_tokens, topk, dtype=torch.int32, device=device)

op.topk_softplus_sqrt(
    topk_weights, topk_indices, token_expert_indices, gating_output,
    True, 1.0, None, None, None, None
)
print("computation completed")
```

## 189. get_graph_buffer_ipc_meta

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```python
def get_graph_buffer_ipc_meta(
    fa: int
) -> Tuple[List[int], List[int]]
```

### 功能描述

get_graph_buffer_ipc_meta 算子用于获取 CustomAllreduce 通信上下文中 CUDA Graph 缓冲区的 IPC 元数据。

### 计算公式

$$ (\text{handle}, \text{offsets}) = \text{fa.getgraphbufferipcmeta}() $$

### 参数说明

- **fa** (int, 入参): CustomAllreduce 对象指针

### 返回值

Tuple[List[int], List[int]]: IPC 元数据元组

### 约束与调用

- fa 指针必须有效

### 调用示例

```python
import torch
import mcoplib.op as op

print("get_graph_buffer_ipc_meta: Retrieves IPC metadata for graph buffers")
```

## 190. allocate_shared_buffer_and_handle

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- Common

### 接口原型

```python
def allocate_shared_buffer_and_handle(
    size: int
) -> Tuple[int, torch.Tensor]
```

### 功能描述

allocate_shared_buffer_and_handle 算子用于分配 CUDA 共享内存缓冲区并生成对应的 IPC 句柄。

### 计算公式

$$ (\text{ptr}, \text{handle}) = \text{allocatesharedbuffer}(\text{size}) $$

### 参数说明

- **size** (int, 入参): 缓冲区大小（字节）

### 返回值

Tuple[int, torch.Tensor]: 分配结果元组

### 约束与调用

- 缓冲区在当前 CUDA 设备上分配

### 调用示例

```python
import torch
import mcoplib.op as op

print("allocate_shared_buffer_and_handle: Allocates shared CUDA buffer")
```

## 191. free_shared_buffer

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- Common

### 接口原型

```python
def free_shared_buffer(
    ptr: int
) -> None
```

### 功能描述

free_shared_buffer 算子用于释放通过 allocate_shared_buffer_and_handle 分配的 CUDA 共享内存缓冲区。

### 计算公式

$$ \text{freesharedbuffer}(\text{ptr}) $$

### 参数说明

- **ptr** (int, 入参): 待释放的缓冲区指针地址

### 返回值

无返回值

### 约束与调用

- ptr 必须有效

### 调用示例

```python
import torch
import mcoplib.op as op

print("free_shared_buffer: Releases shared CUDA buffer")
```

## 192. open_mem_handle

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```python
def open_mem_handle(
    mem_handle: torch.Tensor
) -> int
```

### 功能描述

open_mem_handle 算子用于打开 CUDA IPC 内存句柄，获取跨进程共享内存的访问指针。

### 计算公式

$$ \text{ptr} = \text{openmemhandle}(\text{memhandle}) $$

### 参数说明

- **mem_handle** (torch.Tensor, 入参): IPC 内存句柄张量，uint8

### 返回值

int: 共享内存指针地址

### 约束与调用

- mem_handle 必须为有效的 IPC 内存句柄张量

### 调用示例

```python
import torch
import mcoplib.op as op

print("open_mem_handle: Opens CUDA IPC memory handle")
```

## 193. dispose

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```python
def dispose(
    fa: int
) -> None
```

### 功能描述

dispose 算子用于销毁 CustomAllreduce 通信上下文，释放相关资源。

### 计算公式

$$ \text{dispose}(\text{fa}) $$

### 参数说明

- **fa** (int, 入参): CustomAllreduce 对象指针

### 返回值

无返回值

### 约束与调用

- fa 指针必须有效

### 调用示例

```python
import torch
import mcoplib.op as op

print("dispose: Destroys CustomAllreduce context")
```

## 194. ggml_mul_mat_a8

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```python
def ggml_mul_mat_a8(
    W: torch.Tensor,
    X: torch.Tensor,
    type: int,
    row: int
) -> torch.Tensor
```

### 功能描述

ggml_mul_mat_a8 算子实现基于 GGML 量化格式的矩阵乘法运算。

### 计算公式

输入量化：

$$ \text{quantX} = \text{quantizeq81}(X) $$

矩阵乘法：

$$ Y = W \times \text{quantX} $$

### 参数说明

- **W** (torch.Tensor, 入参): 量化权重张量，GGML 量化格式
- **X** (torch.Tensor, 入参): 输入张量，形状 `[batch, col]`
- **type** (int, 入参): 量化类型标识
- **row** (int, 入参): 输出行数

### 返回值

torch.Tensor: 矩阵乘法输出张量，形状 `[batch, row]`

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 输入 X 支持 float16、bfloat16、float32
- 输入 X 的最后一维（col）必须能被 512 整除

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
X = torch.randn(8, 4096, dtype=torch.float16, device=device)
W = torch.randn(1024 * 4096 // 2, dtype=torch.uint8, device=device)

Y = op.ggml_mul_mat_a8(W, X, 12, 1024)
print("computation completed")
```

## 195. ggml_mul_mat_vec_a8

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```python
def ggml_mul_mat_vec_a8(
    W: torch.Tensor,
    X: torch.Tensor,
    type: int,
    row: int
) -> torch.Tensor
```

### 功能描述

ggml_mul_mat_vec_a8 算子实现基于 GGML 量化格式的矩阵-向量乘法运算。

### 计算公式

输入量化：

$$ \text{quantX} = \text{quantizeq81}(X) $$

矩阵-向量乘法：

$$ Y = W \times \text{quantX}^T $$

### 参数说明

- **W** (torch.Tensor, 入参): 量化权重张量，GGML 量化格式
- **X** (torch.Tensor, 入参): 输入张量，形状 `[vecs, col]`
- **type** (int, 入参): 量化类型标识
- **row** (int, 入参): 输出行数

### 返回值

torch.Tensor: 输出张量，形状 `[vecs, row]`

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 输入 X 支持 float16、bfloat16、float32
- 输入 X 的最后一维（col）必须能被 512 整除

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
X = torch.randn(8, 4096, dtype=torch.float16, device=device)
W = torch.randn(1024 * 4096 // 2, dtype=torch.uint8, device=device)

Y = op.ggml_mul_mat_vec_a8(W, X, 12, 1024)
print("computation completed")
```

## 196. ggml_dequantize

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```python
def ggml_dequantize(
    W: torch.Tensor,
    type: int,
    m: int,
    n: int,
    dtype: Optional[torch.dtype] = None
) -> torch.Tensor
```

### 功能描述

ggml_dequantize 算子实现 GGML 量化格式的反量化功能。

### 计算公式

反量化：

$$ DW = \text{dequantize}(W, \text{type}) $$

### 参数说明

- **W** (torch.Tensor, 入参): 量化权重张量，GGML 量化格式
- **type** (int, 入参): 量化类型标识
- **m** (int, 入参): 输出张量行数
- **n** (int, 入参): 输出张量列数
- **dtype** (Optional[torch.dtype], 入参): 输出数据类型，默认 float16

### 返回值

torch.Tensor: 反量化后的浮点张量，形状 `[m, n]`

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 输出张量支持 float16、bfloat16、float32
- 输出张量大小 m * n 必须与量化权重张量的原始大小一致

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
m = 1024
n = 4096
W = torch.randn(m * n // 2, dtype=torch.uint8, device=device)

DW = op.ggml_dequantize(W, 12, m, n, dtype=torch.float16)
print("computation completed")
```

## 197. ngram_compute_n_gram_ids

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```python
def ngram_compute_n_gram_ids(
    ne_n: int,
    ne_k: int,
    ne_weights: torch.Tensor,
    ne_mods: torch.Tensor,
    exclusive_ne_embedder_size_sums: torch.Tensor,
    exclusive_req_len_sums: torch.Tensor,
    ne_token_table: torch.Tensor,
    row_indices: torch.Tensor,
    column_starts: torch.Tensor,
    n_gram_ids: torch.Tensor
) -> None
```

### 功能描述

ngram_compute_n_gram_ids 算子实现 LongCat n-gram 嵌入索引计算功能。

### 计算公式

n-gram 索引计算：

$$ \text{ngramids}[b, c] = \text{computengramid}(\text{neweights}, \text{nemods}, \text{netokentable}[b, :], \text{config}[c]) $$

### 参数说明

- **ne_n** (int, 入参): n-gram 的 n 值
- **ne_k** (int, 入参): n-gram 的 k 值
- **ne_weights** (torch.Tensor, 入参/出参): n-gram 权重表张量，int32
- **ne_mods** (torch.Tensor, 入参/出参): n-gram 模数表张量，int32
- **exclusive_ne_embedder_size_sums** (torch.Tensor, 入参/出参): 嵌入器大小的累积和张量，int32
- **exclusive_req_len_sums** (torch.Tensor, 入参/出参): 请求长度的累积和张量，int32
- **ne_token_table** (torch.Tensor, 入参/出参): token 表张量，形状 `[B, maxcontextlen]`，int32
- **row_indices** (torch.Tensor, 入参): 行索引张量，int64
- **column_starts** (torch.Tensor, 入参/出参): 列起始索引张量，int32
- **n_gram_ids** (torch.Tensor, 出参): n-gram 嵌入索引输出张量，int32

### 返回值

无返回值

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- ne_weights、ne_mods、exclusive_ne_embedder_size_sums、exclusive_req_len_sums、ne_token_table、column_starts、n_gram_ids 的数据类型必须为 int32
- row_indices 的数据类型必须为 int64
- ne_token_table 必须为 2 维张量
- grid_size = (ne_n - 1) * ne_k * batch_size 必须大于 0

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
ne_n = 4
ne_k = 3
batch_size = 2
max_context_len = 128
num_configs = (ne_n - 1) * ne_k

ne_weights = torch.randn(num_configs, dtype=torch.int32, device=device)
ne_mods = torch.randn(num_configs, dtype=torch.int32, device=device)
exclusive_ne_embedder_size_sums = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
exclusive_req_len_sums = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
exclusive_req_len_sums[1:] = torch.cumsum(torch.tensor([64, 128], dtype=torch.int32, device=device), 0)
ne_token_table = torch.randint(0, 10000, (batch_size, max_context_len), dtype=torch.int32, device=device)
row_indices = torch.arange(batch_size, dtype=torch.int64, device=device)
column_starts = torch.zeros(num_configs, dtype=torch.int32, device=device)
n_gram_ids = torch.empty(batch_size, num_configs, dtype=torch.int32, device=device)

op.ngram_compute_n_gram_ids(
    ne_n, ne_k, ne_weights, ne_mods,
    exclusive_ne_embedder_size_sums, exclusive_req_len_sums,
    ne_token_table, row_indices, column_starts, n_gram_ids
)
print("computation completed")
```