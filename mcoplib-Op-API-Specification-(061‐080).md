

## 61. fp32_router_gemm

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

## 算子注册接口

```
ops.def("fp32_router_gemm(Tensor! output, Tensor mat_a, Tensor mat_b) -> ()");
```

## C++ 函数签名

```
void fp32_router_gemm(torch::Tensor& output,
                      torch::Tensor const& mat_a,
                      torch::Tensor const& mat_b);
```

## 功能说明

MoE 路由专用 FP32 矩阵乘 CUDA 算子，用于 token 到专家的路由分数计算。

$$ O = A \cdot B^\top $$

$$ O_{i,j} = \sum_{k} A_{i,k} B_{j,k} $$\

- $A$：`mat_a`，token输入特征，$[N_{token}, H_{dim}]$ 

- $B$：`mat_b`，路由权重，
- $[N_{expert}, H_{dim}]$ - $O$：`output`，路由得分输出，$[N_{token}, N_{expert}]$

## 张量约束

- 维度：`output`、`mat_a`、`mat_b` 全部为 2 维张量
- 形状
	- `mat_a`: 为 $[N_{token}, H_{dim}]$
	- `mat_b`: 为 $[N_{expert}, H_{dim}]$
	- `output`:为 $[N_{token}, N_{expert}]$
- 内存布局：`output`、`mat_a`、`mat_b` 均要求 contiguous 连续内存
- 设备：全部张量必须为 CUDA 张量，且位于同一张 GPU 设备

## 参数表

表格

| 参数   | 方向 | 形状                        | 布局       | dtype | 说明             |
| ------ | ---- | --------------------------- | ---------- | ----- | ---------------- |
| output | OUT  | \([N_{token}, N_{expert}]\) | contiguous | fp32  | MoE 路由分数矩阵 |
| mat_a  | IN   | \([N_{token}, H_{dim}]\)    | contiguous | fp32  | Token 隐藏特征   |
| mat_b  | IN   | \([N_{expert}, H_{dim}]\)   | contiguous | fp32  | 路由权重矩阵     |

## Python 调用示例

```
import torch

num_tokens = 1024
hidden_dim = 7168
num_experts = 256

mat_a = torch.randn((num_tokens, hidden_dim), dtype=torch.float32, device="cuda")
mat_b = torch.randn((num_experts, hidden_dim), dtype=torch.float32, device="cuda")
output = torch.empty((num_tokens, num_experts), dtype=torch.float32, device="cuda")

torch.ops.custom.fp32_router_gemm(output, mat_a, mat_b)
```
## 62. fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```
def fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert(
    q: torch.Tensor,
    kv: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    position_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
    cache_block_size: int
) -> None
```

### 功能描述

`fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert` 为 DeepSeek‑V4 模型专用融合算子，**融合 Q 的 RMS 归一化、Q 侧 RoPE 旋转位置编码、KV 侧 RoPE 旋转、K‑Cache 分页缓存插入写入**整套逻辑。将多步 GPU 运算融合为单个 CUDA Kernel，消除中间张量显存读写开销，面向分页 full‑cache 推理场景，仅支持 bfloat16 精度。

算子执行逻辑：

1. 对输入`q`张量执行 RMS‑Norm 归一化，使用`eps`做数值稳定防除零；**q 为 in‑place 原地修改输出**；
2. 使用`position_ids`与预计算`cos_sin_cache`对归一化后的 Q 做 RoPE 旋转位置编码；
3. 对输入只读`kv`张量执行 KV 分支 RoPE 旋转计算；
4. 根据`slot_mapping`分页槽位索引，将旋转后的 K 数据写入分页式`k_cache`缓存；
5. 仅`num_tokens_insert`数量的 token 执行 cache 插入；`num_tokens_full`为 q 完整 token 行数，满足`num_tokens_insert ≤ num_tokens_full`。

> 说明：`cos_sin_cache`存储 cos/sin 旋转因子，shape 为`[max_pos, 64]`；head_dim=512，RoPE 旋转维度取 64。

### 计算公式

**RMS‑Norm for Q（原地更新 q）**

​	 $$ \text{rms}_{n,h}= \sqrt{\frac{1}{512}\sum_{d=0}^{511} q_{n,h,d}^2 + \epsilon} $$ $$ q'_{n,h,d}= \frac{q_{n,h,d}}{\text{rms}_{n,h}} $$ 

**RoPE旋转（Q分支 & KV分支共用同一套cos/sin）**
	 对位置 $m=\text{position\_ids}[n]$，取 $\cos(\theta),\sin(\theta)$ 来自 $\text{cos\_sin\_cache}[m]$：
	 $$ \begin{cases} x'_{2i}=x_{2i}\cos\theta - x_{2i+1}\sin\theta \\ x'_{2i+1}=x_{2i}\sin\theta + x_{2i+1}\cos\theta \end{cases} $$ 

**分页K‑Cache写入** 
	$$ \text{k\_cache}\big[\text{block\_idx},\text{offset},:\big] = \text{rotated\_k} $$

​	$\text{block\_idx},\text{offset}$由$\text{slot\_mapping}$解析得到；

​	$\text{cache\_block\_size}$为每个 cache 块内可存放 token 数量。

### 参数说明

- **q** (torch.Tensor, 入参 / 出参): Q 输入张量，形状`[N, H, 512]`，bfloat16，CUDA 连续张量；算子内部原地完成 RMS‑Norm + RoPE，输出直接覆盖本张量。`N=num_tokens_full`完整 token 数，`H=num_heads_q`Q 头数，单头维度 512。
- **kv** (torch.Tensor, 入参): KV 输入只读张量，形状`[N, 512]`，bfloat16，CUDA 连续张量；用于 KV 侧 RoPE 计算，数据来源模型 KV 投影输出。
- **k_cache** (torch.Tensor, 入参 / 出参): 分页 K 缓存张量，bfloat16；shape `[num_blocks, cache_block_size, 512]`，要求第三维内存连续 (stride (2)==1)；存储推理分页 KV 缓存。
- **slot_mapping** (torch.Tensor, 入参): cache 槽位映射索引张量，shape `[num_tokens_insert]`，int64 (long)，CUDA；给出待插入 cache 的 token 对应的分页 slot 编号；约束`num_tokens_insert ≤ N`。
- **position_ids** (torch.Tensor, 入参): 序列位置 id 张量，shape `[N]`，int64 (long)，CUDA；每个 token 的序列位置索引，用于 RoPE 查表。
- **cos_sin_cache** (torch.Tensor, 入参): RoPE 预计算 cos/sin 缓存，float32，shape`[max_pos,64]`，CUDA；第二维固定等于 64。
- **eps** (float, 入参): RMS‑norm 数值稳定 epsilon，防止开根号除零，典型取值\(10^{-6}\)。
- **cache_block_size** (int, 入参): K‑Cache 分页块内 token 容量；k_cache 第二维大小必须等于该数值。

### 返回值

无返回值 (`None`)。

- q：原地输出归一化 + RoPE 之后的 Q 结果；
- k_cache：原地写入经过 RoPE 变换后的 K 缓存数据。

### 约束与调用

- 全部张量必须分配在 CUDA 设备；
- q、kv 必须是内存连续 contiguous；k_cache 要求`stride(2)==1`；
- q/kv/k_cache 仅支持 bfloat16；cos_sin_cache 仅支持 float32；
- slot_mapping、position_ids 必须为 int64 (long)；
- shape 强制约束：
	1. q: `[num_tokens_full, num_heads_q, 512]` 3 维；
	2. kv: `[num_tokens_full, 512]` 2 维；
	3. k_cache: `[num_blocks, cache_block_size, 512]` 3 维；
	4. cos_sin_cache: `[max_pos, 64]`；
	5. q.size(0) == kv.size(0) == position_ids.size(0) = num_tokens_full；
	6. slot_mapping.size (0) = num_tokens_insert，且`num_tokens_insert ≤ num_tokens_full`；
- eps 必须大于 0；cache_block_size 为正整数。

### 调用示例

```
import torch
import mcoplib.op as op

device = "cuda"

# 参数配置
num_tokens_full = 1024    # q完整token数量
num_tokens_insert = 512   # 需要插入k‑cache的token数量
num_heads_q = 128
head_dim = 512
cache_block_size = 256
num_blocks = 2048
max_rope_pos = 8192
eps = 1e-6

# 创建输入输出张量
q = torch.randn(
    num_tokens_full, num_heads_q, head_dim,
    dtype=torch.bfloat16, device=device, requires_grad=False
).contiguous()

kv = torch.randn(
    num_tokens_full, head_dim,
    dtype=torch.bfloat16, device=device, requires_grad=False
).contiguous()

# k_cache [num_blocks, cache_block_size, 512], stride(2) must equal 1
k_cache = torch.empty(
    num_blocks, cache_block_size, head_dim,
    dtype=torch.bfloat16, device=device
)

slot_mapping = torch.randint(
    0, num_blocks * cache_block_size,
    size=(num_tokens_insert,), dtype=torch.long, device=device
)

position_ids = torch.randint(
    0, max_rope_pos,
    size=(num_tokens_full,), dtype=torch.long, device=device
)

cos_sin_cache = torch.randn(
    max_rope_pos, 64,
    dtype=torch.float32, device=device
)

# 调用融合算子
op.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert(
    q=q,
    kv=kv,
    k_cache=k_cache,
    slot_mapping=slot_mapping,
    position_ids=position_ids,
    cos_sin_cache=cos_sin_cache,
    eps=eps,
    cache_block_size=cache_block_size
)

torch.cuda.synchronize()
print("fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert computation completed")
print(f"q shape (in‑place output): {q.shape}, dtype: {q.dtype}")
print(f"k_cache shape: {k_cache.shape}, dtype: {k_cache.dtype}")
print(f"num_tokens_full={num_tokens_full}, num_tokens_insert={num_tokens_insert}")
```
## 63. fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```
def fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert(
    q: torch.Tensor,
    kv: torch.Tensor,
    q_fp8: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    position_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    fp8_scale: torch.Tensor,
    q_fp8_scale_inv: torch.Tensor,
    eps: float,
    cache_block_size: int
) -> None
```

### 功能描述

`fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert` 为 DeepSeek‑V4 模型 FP8 推理专用融合算子。融合**Q 的 RMS 归一化、Q 侧 RoPE 旋转位置编码、Q 动态 FP8‑E4M3 量化、KV 侧 RoPE 旋转、K 数据 FP8‑E4M3 量化、分页 FP8 K‑Cache 缓存插入写入**整套计算逻辑。将多步 GPU 运算合并为单个 CUDA Kernel，消除中间张量显存读写开销，面向分页 full‑cache 推理场景。

算子执行逻辑：

1. 对只读输入`q`张量执行 RMS‑Norm 归一化，使用`eps`做数值稳定防除零；
2. 使用`position_ids`与预计算`cos_sin_cache`对归一化后的 Q 做 RoPE 旋转位置编码；
3. 基于`q_fp8_scale_inv`将旋转完成的 Q 量化为 FP8‑E4M3，输出写入`q_fp8`；
4. 对只读输入`kv`张量执行 KV 分支 RoPE 旋转计算；
5. 基于标量`fp8_scale`对旋转后的 K 做 FP8‑E4M3 量化；
6. 根据`slot_mapping`分页槽位索引，将量化后的 K 数据写入分页式 FP8 `k_cache`缓存；
7. 仅`num_tokens_insert`数量的 token 执行 cache 插入；`num_tokens_full`为 q 完整 token 行数，满足`num_tokens_insert ≤ num_tokens_full`。

> 说明：`cos_sin_cache`存储 cos/sin 旋转因子，shape 为`[max_pos, 64]`；head_dim=512，RoPE 旋转维度取 64。
> 区别于 bf16 版本：输入`q`为只读，不再原地修改；新增 FP8 量化输出`q_fp8`；`k_cache`存储格式为 FP8‑E4M3，引入两组 FP8 缩放标量。

### 计算公式

**RMS‑Norm for Q** 

​	$$ \text{rms}_{n,h}= \sqrt{\frac{1}{512}\sum_{d=0}^{511} q_{n,h,d}^2 + \epsilon} $$ $$ q_{\text{norm},n,h,d}= \frac{q_{n,h,d}}{\text{rms}_{n,h}} $$ 

**RoPE 旋转（Q 分支 & KV 分支共用同一套 cos/sin）** 

​	对位置 $m=\text{position\_ids}[n]$，

​	取 $\cos(\theta),\sin(\theta)$ 来自 $\text{cos\_sin\_cache}[m]$： $$ \begin{cases} x'_{2i}=x_{2i}\cos\theta - x_{2i+1}\sin\theta \\ x'_{2i+1}=x_{2i}\sin\theta + x_{2i+1}\cos\theta \end{cases} $$ 

**Q 侧 FP8‑E4M3 量化** 

​	$q'$ 为经过 RMS‑Norm+RoPE 后的 Q 张量，$\text{q\_fp8\_scale\_inv}$ 为 Q 量化逆缩放标量： 	
​	$$ q_{\text{fp8},n,h,d}= \text{clamp}\big(\text{round}\big(q'_{n,h,d} \cdot \text{q\_fp8\_scale\_inv}\big), -128, 127\big) $$ 

**K 侧 FP8‑E4M3 量化** 

​	$\text{rotated\_k}$ 为经过 RoPE 旋转后的 K 张量，$\text{fp8\_scale}$ 为 KV 量化缩放标量： 
​	$$ k_{\text{fp8}}= \text{clamp}\big(\text{round}\big(\text{rotated\_k} \cdot \text{fp8\_scale}\big), -128, 127\big) $$ 

**分页 FP8 K‑Cache 写入**

​	 $$ \text{k\_cache}\big[\text{block\_idx},\text{offset},:\big] = k_{\text{fp8}} $$ $\text{block\_idx},\text{offset}$ 由 $\text{slot\_mapping}$ 解析得到；$\text{cache\_block\_size}$ 为每个 cache 块内可存放 token 数量。

### 参数说明

- **q** (torch.Tensor, 入参): Q 输入张量，只读，形状`[N, H, 512]`，bfloat16，CUDA 连续张量。`N=num_tokens_full`完整 token 数，`H=num_heads_q`Q 头数，单头维度 512。
- **kv** (torch.Tensor, 入参): KV 输入只读张量，形状`[N, 512]`，bfloat16，CUDA 连续张量；用于 KV 侧 RoPE 计算，数据来源模型 KV 投影输出。
- **q_fp8** (torch.Tensor, 入参 / 出参): Q 输出张量，FP8‑E4M3，CUDA 连续张量，shape 与 q 完全一致`[N, H, 512]`；保存归一化 + RoPE+FP8 量化之后的 Q 结果。
- **k_cache** (torch.Tensor, 入参 / 出参): 分页 K 缓存张量，FP8‑E4M3；shape `[num_blocks, cache_block_size, 512]`，要求第三维内存连续 (`stride(2)==1`)；存储推理分页 FP8 KV 缓存。
- **slot_mapping** (torch.Tensor, 入参): cache 槽位映射索引张量，shape `[num_tokens_insert]`，int64 (long)，CUDA；给出待插入 cache 的 token 对应的分页 slot 编号；约束`num_tokens_insert ≤ N`。
- **position_ids** (torch.Tensor, 入参): 序列位置 id 张量，shape `[N]`，int64 (long)，CUDA；每个 token 的序列位置索引，用于 RoPE 查表。
- **cos_sin_cache** (torch.Tensor, 入参): RoPE 预计算 cos/sin 缓存，float32，shape`[max_pos,64]`，CUDA；第二维固定等于 64。
- **fp8_scale** (torch.Tensor, 入参): KV 侧 FP8 量化缩放标量张量，float32，shape`[1]`，CUDA。
- **q_fp8_scale_inv** (torch.Tensor, 入参): Q 侧 FP8 量化逆缩放标量张量，float32，shape`[1]`，CUDA。
- **eps** (float, 入参): RMS‑norm 数值稳定 epsilon，防止开根号除零，典型取值\(10^{-6}\)。
- **cache_block_size** (int, 入参): K‑Cache 分页块内 token 容量；k_cache 第二维大小必须等于该数值。

### 返回值

无返回值 (`None`)。

- q_fp8：输出归一化 + RoPE+FP8 量化之后的 Q 结果；
- k_cache：原地写入经过 RoPE 变换 + FP8 量化后的 K 缓存数据。

### 约束与调用

- 全部张量必须分配在 CUDA 设备；
- q、kv、q_fp8 必须是内存连续`contiguous`；k_cache 要求`stride(2)==1`；
- q/kv 仅支持 bfloat16；q_fp8/k_cache 仅支持`float8_e4m3fn`；cos_sin_cache、fp8_scale、q_fp8_scale_inv 仅支持 float32；
- slot_mapping、position_ids 必须为 int64 (long)；
- shape 强制约束：
	1. q: `[num_tokens_full, num_heads_q, 512]` 3 维；
	2. kv: `[num_tokens_full, 512]` 2 维；
	3. q_fp8 与 q 维度完全一致；
	4. k_cache: `[num_blocks, cache_block_size, 512]` 3 维；
	5. cos_sin_cache: `[max_pos, 64]`；
	6. fp8_scale、q_fp8_scale_inv 为一维标量张量，size (0)=1；
	7. q.size(0) == kv.size(0) == position_ids.size(0) = num_tokens_full；
	8. slot_mapping.size (0) = num_tokens_insert，且`num_tokens_insert ≤ num_tokens_full`；
- eps 必须大于 0；cache_block_size 为正整数。

### 调用示例

```
import torch
import mcoplib.op as op

device = "cuda"

# 参数配置
num_tokens_full = 1024    # q完整token数量
num_tokens_insert = 512   # 需要插入k‑cache的token数量
num_heads_q = 128
head_dim = 512
cache_block_size = 256
num_blocks = 2048
max_rope_pos = 8192
eps = 1e-6

# 创建输入输出张量
q = torch.randn(
    num_tokens_full, num_heads_q, head_dim,
    dtype=torch.bfloat16, device=device, requires_grad=False
).contiguous()

kv = torch.randn(
    num_tokens_full, head_dim,
    dtype=torch.bfloat16, device=device, requires_grad=False
).contiguous()

# q_fp8输出，float8_e4m3fn，与q同shape，连续内存
q_fp8 = torch.empty_like(q, dtype=torch.float8_e4m3fn, device=device).contiguous()

# k_cache [num_blocks, cache_block_size, 512], stride(2) must equal 1, fp8‑e4m3
k_cache = torch.empty(
    num_blocks, cache_block_size, head_dim,
    dtype=torch.float8_e4m3fn, device=device
)

slot_mapping = torch.randint(
    0, num_blocks * cache_block_size,
    size=(num_tokens_insert,), dtype=torch.long, device=device
)

position_ids = torch.randint(
    0, max_rope_pos,
    size=(num_tokens_full,), dtype=torch.long, device=device
)

cos_sin_cache = torch.randn(
    max_rope_pos, 64,
    dtype=torch.float32, device=device
)

# FP8缩放标量张量，shape [1] float32
fp8_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
q_fp8_scale_inv = torch.tensor([0.125], dtype=torch.float32, device=device)

# 调用融合算子
op.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert(
    q=q,
    kv=kv,
    q_fp8=q_fp8,
    k_cache=k_cache,
    slot_mapping=slot_mapping,
    position_ids=position_ids,
    cos_sin_cache=cos_sin_cache,
    fp8_scale=fp8_scale,
    q_fp8_scale_inv=q_fp8_scale_inv,
    eps=eps,
    cache_block_size=cache_block_size
)

torch.cuda.synchronize()
print("fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert computation completed")
print(f"q shape(read‑only): {q.shape}, dtype: {q.dtype}")
print(f"q_fp8 shape(output): {q_fp8.shape}, dtype: {q_fp8.dtype}")
print(f"k_cache shape: {k_cache.shape}, dtype: {k_cache.dtype}")
print(f"num_tokens_full={num_tokens_full}, num_tokens_insert={num_tokens_insert}")
```
## 64. fused_deepseek_v4_qnorm_rope_kv_rope_insert

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```python
def fused_deepseek_v4_qnorm_rope_kv_rope_insert(
    q: torch.Tensor,
    kv: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    position_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
    cache_block_size: int
) -> None
```

> 说明：该算子通过 `TORCH_LIBRARY` 注册到 `torch.ops._C`，CUDA 后端分发
> （`torch::kCUDA`），Python 侧通过 `torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_insert(...)` 调用。

### 功能描述

fused_deepseek_v4_qnorm_rope_kv_rope_insert 算子是面向 DeepSeek V4（SparseMLA 混合注意力）推理场景的融合算子。DeepSeek V4 采用低秩压缩注意力：每个查询头维度 $D = 512$（前 $448$ 维为位置无关的 latent 分量，尾部 $d_r = 64$ 维为解耦 RoPE 分量），所有查询头共享同一份压缩 KV 向量（ $\text{kv\_head\_num} = 1$ ）。该算子将推理前向中原本分散的四个操作合并为单次 CUDA kernel 执行，显著减少显存读写与 kernel 启动开销：

1. **Q-Norm（QK-Norm）**：对 Q 张量的每个注意力头，在完整的 head_dim（ $512$ 维）上执行无权重参数的 RMS 归一化，结果**原地（in-place）写回 q**，用于稳定注意力 logits；
2. **Q-RoPE**：对归一化后的 Q，仅对尾部 RoPE 维度（第 $448 \sim 511$ 维，共 $d_r = 64$ 维）按 `position_ids` 对应的 cos/sin 值执行旋转位置编码，结果原地写回 q（前 $448$ 维 latent 分量保持位置无关，不旋转）；
3. **KV-RoPE**：对压缩 KV 向量 `kv` 的尾部 $d_r = 64$ 维执行同样的旋转位置编码（kv 的归一化由前置的 q/kv RMSNorm 算子完成，本算子仅施加 RoPE）；
4. **KV-Insert**：将旋转后的 kv 向量按照 `slot_mapping` 写入分页（paged）KV 缓存 `k_cache`。实际写入的 token 数为 $\text{num\_tokens\_insert} = \text{slot_mapping.numel}()$，可小于 Q 的 token 总数 $N$（用于 prefix cache 命中的 prefill/decode 混合批场景，仅新产生的 token 需要落盘缓存）。

### 计算公式

符号约定：

- $N$ ：query token 总数（ `q.size(0)` ）；$H$ ：查询头数（ `q.size(1)` ）；$D = 512$ ：单头维度（head_dim）
- $d_r = 64$ ：RoPE 尾部维度（ $\text{qk\_rope\_head\_dim}$ ），旋转作用于第 $L = D - d_r = 448$ 维起的尾部
- $N_{insert}$ ：实际写入 KV 缓存的 token 数（ `slot_mapping.numel()` ）
- $p_i = \text{position\_ids}[i]$ ：第 $i$ 个 token 的位置索引
- $\theta_t$ ：旋转基频率（由模型配置决定，如 $\theta_t = \text{base}^{-2t/d_r}$ ）

**第 1 步：Q-Norm（逐头 RMS 归一化，无权重参数）**

$$
\text{rms}_{i,h} = \sqrt{\frac{1}{D} \sum_{d=0}^{D-1} q_{i,h,d}^{2} + \epsilon}
$$



$$
\hat{q}_{i,h,d} = \frac{q_{i,h,d}}{\text{rms}_{i,h}}
$$

其中： $i \in [0, N)$ 为 token 索引， $h \in [0, H)$ 为查询头索引， $d \in [0, D)$ 为头内维度索引， $\epsilon$ 为数值稳定小量（对应入参 `eps` ）。

**第 2 步：Q-RoPE（尾部 $d_r$ 维旋转位置编码，原地写回 q）**

对尾部维度按下标 $t \in [0, d_r/2)$ 两两配对旋转（cos、sin 值取自 $\text{cos\_sin\_cache}[p_i, :]$ ）：

$$
\begin{cases}
q'_{i,h,L+t} = \hat{q}_{i,h,L+t} \cdot \cos(p_i \theta_t) - \hat{q}_{i,h,L+d_r/2+t} \cdot \sin(p_i \theta_t) \\
q'_{i,h,L+d_r/2+t} = \hat{q}_{i,h,L+t} \cdot \sin(p_i \theta_t) + \hat{q}_{i,h,L+d_r/2+t} \cdot \cos(p_i \theta_t)
\end{cases}
$$



$$
q_{i,h,d} \leftarrow
\begin{cases}
q'_{i,h,d}, & d \in [L, D) \\
\hat{q}_{i,h,d}, & d \in [0, L)
\end{cases}
$$

**第 3 步：KV-RoPE（压缩 KV 尾部 $d_r$ 维旋转）**

$$
\begin{cases}
\widehat{kv}'_{i,L+t} = \text{kv}_{i,L+t} \cdot \cos(p_i \theta_t) - \text{kv}_{i,L+d_r/2+t} \cdot \sin(p_i \theta_t) \\
\widehat{kv}'_{i,L+d_r/2+t} = \text{kv}_{i,L+t} \cdot \sin(p_i \theta_t) + \text{kv}_{i,L+d_r/2+t} \cdot \cos(p_i \theta_t)
\end{cases}
$$

**第 4 步：KV-Insert（分页缓存写入，仅 $N_{insert}$ 个 token）**

对 $i \in [0, N_{insert})$ ，物理槽位 $s_i = \text{slot\_mapping}[i]$ 经块大小 $B_c = \text{cache\_block\_size}$ 分解为块号与块内偏移：

$$
b_i = \left\lfloor \frac{s_i}{B_c} \right\rfloor, \quad o_i = s_i \bmod B_c
$$



$$
\text{k\_cache}\left[b_i,\ o_i D : (o_i + 1) D\right] = \widehat{kv}'_{i,\ :}
$$

其中 $B_c$ 为分页缓存每块容纳的 token 数， $\text{k\_cache}$ 第二维块步长 $\text{block\_stride\_elements} \geq B_c \cdot D$ （允许尾部 padding）。

### 参数说明

- **q** (torch.Tensor, 入参/出参): 查询张量，形状为 [N, H, 512]，bfloat16（或 float16），**连续** CUDA 张量；Q-Norm 与 Q-RoPE 结果原地写回该张量
- **kv** (torch.Tensor, 入参): 压缩 KV 向量张量，形状为 [N, 512]，bfloat16（或 float16），**连续** CUDA 张量，只读；尾部 64 维经 RoPE 后写入 KV 缓存（其归一化由前置 q/kv RMSNorm 算子完成）
- **k_cache** (torch.Tensor, 入参/出参): 分页 KV 缓存张量，形状为 [num_blocks, block_stride_elements]，数据类型需与 q/kv 一致（bfloat16）；结果按 slot_mapping 写入对应块槽位
- **slot_mapping** (torch.Tensor, 入参): 缓存物理槽位映射张量，形状为 [N_insert]，**int64**，CUDA 张量；$s_i$ 满足 $0 \leq s_i < \text{num\_blocks} \cdot B_c$ ，且各 token 的槽位互不冲突
- **position_ids** (torch.Tensor, 入参): 位置索引张量，形状为 [N]，**int64**，CUDA 张量；每个 token 的 RoPE 位置 $p_i$ ，需满足 $0 \leq p_i < \text{max\_pos}$ （cos_sin_cache 第一维）
- **cos_sin_cache** (torch.Tensor, 入参): 预计算的旋转位置编码表，形状为 [max_pos, rope_cache_dim]，**float32**，CUDA 张量；覆盖 cos/sin 两部分，第二维需与 RoPE 尾部维度 $d_r$ 匹配（DeepSeek V4 中 $d_r = 64$ ）
- **eps** (float, 入参): RMS 归一化的数值稳定小量（通常取 1e-6，对应模型配置 rms_norm_eps）
- **cache_block_size** (int, 入参): 分页 KV 缓存的块大小 $B_c$ （每块容纳的 token 数），用于将物理槽位分解为块号与块内偏移

### 返回值

无返回值（None）。Q-Norm/RoPE 结果原地写入入参 `q`，RoPE 后的 KV 向量按 `slot_mapping` 写入 `k_cache`。

### 约束与调用

- 所有张量必须位于 CUDA 设备上；q、kv 必须满足连续内存布局（contiguous），k_cache 需为 2 维张量
- q 的形状固定为 [N, H, 512]（3 维），kv 的形状固定为 [N, 512]（2 维），二者第一维（token 数 N）必须一致，数据类型必须一致
- q/kv/k_cache 数据类型一致：支持 float16、bfloat16（对应 `VLLM_DISPATCH_HALF_TYPES` 分发）；cos_sin_cache 必须为 float32；slot_mapping、position_ids 必须为 int64
- `eps` 必须为正数，否则 RMS 计算将出现数值不稳定或除零错误
- `cache_block_size` 必须为正整数，且 k_cache 的块步长满足 `k_cache.stride(0) >= cache_block_size * 512`（块内可含 padding）
- `slot_mapping.numel()` 决定实际写入缓存的 token 数（ $N_{insert} \leq N$ ），槽位取值需在缓存容量范围内且不越界、不冲突
- `position_ids` 中所有位置必须小于 cos_sin_cache 的第一维长度 max_pos
- 该算子面向 DeepSeek V4 架构的固定 head_dim=512 设计，其他 head_dim 不受支持

### 调用示例

```python
import torch
import torch.ops._C as ops  # vLLM 自定义算子库

device = "cuda"
# ---- DeepSeek V4 典型参数 ----
N = 128                  # query token 总数（q.size(0) / kv.size(0)）
H = 64                   # 查询头数（num_attention_heads）
D = 512                  # head_dim：448 维 latent + 64 维 RoPE 尾部
d_r = 64                 # qk_rope_head_dim
eps = 1e-6               # RMSNorm 数值稳定小量

# ---- 分页 KV 缓存参数 ----
cache_block_size = 16    # 每块 token 数
num_blocks = 32          # 缓存块数
block_stride_elements = cache_block_size * D  # 每块元素数（=8192，可按需 padding）

# ---- 创建输入张量（bf16，连续）----
q = torch.randn(N, H, D, dtype=torch.bfloat16, device=device)
kv = torch.randn(N, D, dtype=torch.bfloat16, device=device)

k_cache = torch.zeros(num_blocks, block_stride_elements,
                      dtype=torch.bfloat16, device=device)

slot_capacity = num_blocks * cache_block_size        # 物理槽位总数
N_insert = N                                          # 本例全部 token 写入缓存
slot_mapping = torch.randperm(slot_capacity, device=device)[:N_insert].to(torch.int64)
position_ids = torch.arange(N, dtype=torch.int64, device=device)

# cos/sin 编码表：[max_pos, 2*d_r]（前 d_r 列 cos，后 d_r 列 sin；实际由 rope 预计算生成）
max_pos = 4096
cos_sin_cache = torch.randn(max_pos, 2 * d_r, dtype=torch.float32, device=device)

# ---- 调用融合算子 ----
ops.fused_deepseek_v4_qnorm_rope_kv_rope_insert(
    q,                    # [N, H, 512]，结果原地写回
    kv,                   # [N, 512]，只读
    k_cache,              # [num_blocks, block_stride_elements]，写入缓存
    slot_mapping,         # [N_insert]，int64
    position_ids,         # [N]，int64
    cos_sin_cache,        # [max_pos, 2*d_r]，float32
    eps,
    cache_block_size
)
torch.cuda.synchronize()

print("fused_deepseek_v4_qnorm_rope_kv_rope_insert computation completed")
print(f"Q shape (in-place updated): {q.shape}, dtype: {q.dtype}")
print(f"KV cache shape: {k_cache.shape}, dtype: {k_cache.dtype}")
print(f"First slot -> block/offset: "
      f"{int(slot_mapping[0]) // cache_block_size}/"
      f"{int(slot_mapping[0]) % cache_block_size}")
```

### 补充说明

- 算子名中各部分语义：`qnorm`（对 q 逐头 RMSNorm）→ `rope`（对 q 尾部 RoPE）→ `kv_rope`（对压缩 kv 尾部 RoPE）→ `insert`（按 slot_mapping 写入分页缓存）；变体 `_quant_insert` / `_full_cache_bf16_insert` / `_full_cache_fp8_insert` 在此基础上叠加量化或全量缓存布局支持
- Q-Norm 覆盖每个头的全部 512 维（含 RoPE 尾部）， RoPE 仅作用于尾部 64 维，两者顺序为先归一化后旋转
- num_tokens_insert < N 的典型场景：chunked prefill 中部分 token 已被 prefix cache 命中，仅新 token 需要写入 KV 缓存
## 65. fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```python
def fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
    q_in: torch.Tensor,
    kv: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    position_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_head_padded: int,
    eps: float,
    cache_block_size: int
) -> torch.Tensor
```

> 说明：该算子通过 `TORCH_LIBRARY` 注册到 `torch.ops._C`，CUDA 后端分发
> （`torch::kCUDA`），Python 侧通过 `torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(...)` 调用。
> 注册签名中 `q_in` 为只读（无 `!` 标记），`k_cache` 为原地写入（`Tensor!`），返回值为新的 Q 输出张量。

### 功能描述

fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert 算子是 `fused_deepseek_v4_qnorm_rope_kv_rope_insert`（见第 26 节）的**量化缓存变体**，面向 DeepSeek V4（SparseMLA 混合注意力）推理场景。与 bf16 版本相比，本算子将 KV 缓存以 **int8 量化字节形式**写入 uint8 分页缓存，并为 Q 输出增加**头维 padding** 支持（Data Parallel 场景下将 Q 头数补齐到 `q_head_padded`，padding 头置零）。算子将五个操作合并为单次 CUDA kernel 执行：

1. **Q-Norm（QK-Norm）**：对 `q_in` 的每个注意力头，在完整的 head_dim（ $512$ 维）上执行无权重参数的 RMS 归一化，用于稳定注意力 logits；
2. **Q-RoPE**：对归一化后的 Q，仅对尾部 RoPE 维度（第 $448 \sim 511$ 维，共 $d_r = 64$ 维）按 `position_ids` 对应的 cos/sin 值执行旋转位置编码（前 $448$ 维 latent 分量保持位置无关，不旋转）；
3. **Q 输出重组（padded）**：将处理后的 Q 写入新分配的输出张量 `q_out`，形状为 [N, q_head_padded, 512]。真实头区域（前 $\text{num\_heads\_q}$ 个头）存放 Norm+RoPE 结果，padding 头区域（ $\text{num\_heads\_q} \sim \text{q\_head\_padded} - 1$ ）全部置零；kernel 会写满输出张量的每个元素，因此可直接使用 `torch::empty` 分配；
4. **KV-RoPE + 动态量化**：对压缩 KV 向量 `kv` 的尾部 $d_r = 64$ 维执行旋转位置编码（kv 的归一化由前置的 q/kv RMSNorm 算子完成），随后将旋转结果**逐 token 动态量化为 int8**；
5. **KV Quant-Insert**：将量化后的 KV 字节按 `slot_mapping` 写入分页缓存 `k_cache`。实际写入的 token 数为 $\text{num\_tokens\_insert} = \text{slot_mapping.numel}()$，**可小于** Q/kv 的行数 $N$（DP padding / prefix cache 命中场景：Q-Norm+RoPE 对全部 $N$ 行执行以满足下游 attention 计算，KV quant+insert 仅对前 $\text{num\_tokens\_insert}$ 行执行）。

### 计算公式

符号约定：

- $N$ ：query token 总数（ `q_in.size(0)` / `kv.size(0)` / `position_ids.size(0)` ）；$H$ ：真实查询头数（ `q_in.size(1)` ）；$H_p$ ：padding 后的 Q 头数（ `q_head_padded` ，满足 $H_p \geq H$ ）
- $D = 512$ ：单头维度（head_dim）；$d_r = 64$ ：RoPE 尾部维度，旋转作用于第 $L = D - d_r = 448$ 维起的尾部
- $N_{insert}$ ：实际写入 KV 缓存的 token 数（ `slot_mapping.numel()` ，满足 $N_{insert} \leq N$ ）
- $p_i = \text{position\_ids}[i]$ ：第 $i$ 个 token 的位置索引
- $\theta_t$ ：旋转基频率（由模型配置决定，如 $\theta_t = \text{base}^{-2t/d_r}$ ）

**第 1 步：Q-Norm（逐头 RMS 归一化，无权重参数）**

$$
\text{rms}_{i,h} = \sqrt{\frac{1}{D} \sum_{d=0}^{D-1} q^{in}_{i,h,d}^{2} + \epsilon}
$$



$$
\hat{q}_{i,h,d} = \frac{q^{in}_{i,h,d}}{\text{rms}_{i,h}}
$$

其中： $i \in [0, N)$ ， $h \in [0, H)$ ， $d \in [0, D)$ ， $\epsilon$ 对应入参 `eps` 。

**第 2 步：Q-RoPE（尾部 $d_r$ 维旋转位置编码）**

对尾部维度按下标 $t \in [0, d_r/2)$ 两两配对旋转（cos、sin 值取自 $\text{cos\_sin\_cache}[p_i, :]$ ）：

$$
\begin{cases}
q'_{i,h,L+t} = \hat{q}_{i,h,L+t} \cdot \cos(p_i \theta_t) - \hat{q}_{i,h,L+d_r/2+t} \cdot \sin(p_i \theta_t) \\
q'_{i,h,L+d_r/2+t} = \hat{q}_{i,h,L+t} \cdot \sin(p_i \theta_t) + \hat{q}_{i,h,L+d_r/2+t} \cdot \cos(p_i \theta_t)
\end{cases}
$$

**第 3 步：Q 输出重组（padded 输出张量）**

$$
q^{out}_{i,h,d} =
\begin{cases}
q'_{i,h,d}, & 0 \leq h < H,\ d \in [L, D) \\
\hat{q}_{i,h,d}, & 0 \leq h < H,\ d \in [0, L) \\
0, & H \leq h < H_p
\end{cases}
$$

即 `q_out` 形状为 $[N, H_p, D]$ ，真实头区域存放 Norm+RoPE 结果，padding 头（ $H \sim H_p - 1$ ）全部置零。

**第 4 步：KV-RoPE（压缩 KV 尾部 $d_r$ 维旋转）**

$$
\begin{cases}
\widehat{kv}'_{i,L+t} = \text{kv}_{i,L+t} \cdot \cos(p_i \theta_t) - \text{kv}_{i,L+d_r/2+t} \cdot \sin(p_i \theta_t) \\
\widehat{kv}'_{i,L+d_r/2+t} = \text{kv}_{i,L+t} \cdot \sin(p_i \theta_t) + \text{kv}_{i,L+d_r/2+t} \cdot \cos(p_i \theta_t)
\end{cases}
$$

**第 5 步：KV 动态量化 + 分页缓存写入（仅 $N_{insert}$ 个 token）**

对 $i \in [0, N_{insert})$ ，旋转后的 KV 向量逐 token 做对称动态量化（int8）：

$$
s_i = \frac{\max_{d} \left| \widehat{kv}'_{i,d} \right|}{127}, \quad
\tilde{kv}_{i,d} = \text{clip}\left( \text{round}\left( \frac{\widehat{kv}'_{i,d}}{s_i} \right), -128, 127 \right)
$$

> 注：上式为 per-token 对称量化的通用示意，实际量化系数（固定 scale / per-token scale 及其存储位置）以 kernel 实现与缓存管理方案为准；本算子签名不输出 scale 张量。

物理槽位 $m_i = \text{slot\_mapping}[i]$ 经块大小 $B_c = \text{cache\_block\_size}$ 分解为块号与块内偏移：

$$
b_i = \left\lfloor \frac{m_i}{B_c} \right\rfloor, \quad o_i = m_i \bmod B_c
$$



$$
\text{k\_cache}\left[b_i,\ o_i D : (o_i + 1) D\right] = \text{int8\_bytes}\left(\tilde{kv}_{i,:}\right)
$$

即每个 token 的量化 KV 占 $D = 512$ 字节，缓存块步长 $\text{block\_bytes} \geq B_c \cdot D$（允许元数据或 padding）。

### 参数说明

- **q_in** (torch.Tensor, 入参): 查询输入张量，形状为 [N, num_heads_q, 512]，bfloat16（或 float16），**连续** CUDA 张量，只读；不修改原张量，处理结果写入返回值 `q_out`
- **kv** (torch.Tensor, 入参): 压缩 KV 向量张量，形状为 [N, 512]，bfloat16（或 float16），**连续** CUDA 张量，只读；行数必须与 q_in、position_ids 一致（其归一化由前置 q/kv RMSNorm 算子完成）
- **k_cache** (torch.Tensor, 入参/出参): 分页量化 KV 缓存张量，形状为 [num_blocks, block_bytes]，**uint8**；量化后的 KV 字节按 slot_mapping 写入对应块槽位
- **slot_mapping** (torch.Tensor, 入参): 缓存物理槽位映射张量，形状为 [N_insert]，**int64**，CUDA 张量；长度可小于 N（仅前 N_insert 个 token 写入缓存），槽位取值需在缓存容量范围内且不冲突
- **position_ids** (torch.Tensor, 入参): 位置索引张量，形状为 [N]，**int64**，CUDA 张量；每个 token 的 RoPE 位置 $p_i$ ，需满足 $0 \leq p_i < \text{max\_pos}$ （cos_sin_cache 第一维）
- **cos_sin_cache** (torch.Tensor, 入参): 预计算的旋转位置编码表，形状固定为 **[max_pos, 64]**，**float32**，CUDA 张量；第二维 64 与 RoPE 尾部维度 $d_r$ 一致
- **q_head_padded** (int, 入参): 输出 Q 的 padding 头数 $H_p$ ，必须满足 $H_p \geq \text{num\_heads\_q}$ ；真实头之外的头全部置零（DP padding 场景）
- **eps** (float, 入参): RMS 归一化的数值稳定小量（通常取 1e-6，对应模型配置 rms_norm_eps）
- **cache_block_size** (int, 入参): 分页缓存的块大小 $B_c$ （每块容纳的 token 数），用于将物理槽位分解为块号与块内偏移

### 返回值

返回 `torch.Tensor`：处理后的 Q 输出张量 `q_out`，形状为 **[N, q_head_padded, 512]**，数据类型与 `q_in` 一致。前 num_heads_q 个头存放 RMSNorm+RoPE 结果，padding 头（num_heads_q ~ q_head_padded-1）全部为零。KV 量化结果不返回，直接写入 `k_cache`。

### 约束与调用

- 所有张量必须位于 CUDA 设备上；q_in、kv 必须满足连续内存布局（contiguous）
- q_in 形状固定为 [N, num_heads_q, 512]（3 维），kv 形状固定为 [N, 512]（2 维），q_in 与 kv 数据类型必须一致：支持 float16、bfloat16（对应 `VLLM_DISPATCH_HALF_TYPES` 分发）
- k_cache 必须为 **uint8** 类型的 2 维张量 [num_blocks, block_bytes]；cos_sin_cache 必须为 **float32**，形状固定为 [max_pos, 64]；slot_mapping、position_ids 必须为 **int64**
- `q_head_padded >= q_in.size(1)`（num_heads_q），否则报错
- `kv.size(0)` 与 `position_ids.size(0)` 必须等于 `q_in.size(0)`（均为 N）；`slot_mapping.size(0) <= N`（KV 写入行数可少于 Q 处理行数）
- `eps` 必须为正数；`cache_block_size` 必须为正整数，且 k_cache 的块步长满足 `k_cache.stride(0) >= cache_block_size * 512`（量化字节布局，可含元数据或 padding）
- slot_mapping 中各槽位取值需在缓存容量范围内、互不冲突；position_ids 中所有位置必须小于 max_pos
- 该算子面向 DeepSeek V4 架构的固定 head_dim=512 / rope_dim=64 设计，其他维度不受支持

### 调用示例

```python
import torch
import torch.ops._C as ops  # vLLM 自定义算子库

device = "cuda"
# ---- DeepSeek V4 典型参数 ----
N = 128                  # query token 总数
H = 64                   # 真实查询头数（num_attention_heads）
H_p = 72                 # padded 头数（DP padding，需 >= H）
D = 512                  # head_dim：448 维 latent + 64 维 RoPE 尾部
d_r = 64                 # qk_rope_head_dim（cos_sin_cache 第二维）
eps = 1e-6               # RMSNorm 数值稳定小量

# ---- 分页量化 KV 缓存参数 ----
cache_block_size = 16                    # 每块 token 数
num_blocks = 32
block_bytes = cache_block_size * D       # 每块字节数（=8192，可按缓存布局 padding）

# ---- 创建输入张量 ----
q_in = torch.randn(N, H, D, dtype=torch.bfloat16, device=device)
kv = torch.randn(N, D, dtype=torch.bfloat16, device=device)
k_cache = torch.zeros(num_blocks, block_bytes, dtype=torch.uint8, device=device)

slot_capacity = num_blocks * cache_block_size
N_insert = N                             # 本例全部 token 写入缓存（可 < N）
slot_mapping = torch.randperm(slot_capacity, device=device)[:N_insert].to(torch.int64)
position_ids = torch.arange(N, dtype=torch.int64, device=device)

max_pos = 4096
cos_sin_cache = torch.randn(max_pos, d_r, dtype=torch.float32, device=device)

# ---- 调用融合算子 ----
q_out = ops.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
    q_in,                 # [N, H, 512]，只读
    kv,                   # [N, 512]，只读
    k_cache,              # [num_blocks, block_bytes]，uint8，写入量化 KV
    slot_mapping,         # [N_insert]，int64
    position_ids,         # [N]，int64
    cos_sin_cache,        # [max_pos, 64]，float32
    H_p,                  # padded Q 头数
    eps,
    cache_block_size
)
torch.cuda.synchronize()

print("fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert computation completed")
print(f"q_out shape: {q_out.shape}, dtype: {q_out.dtype}")   # [N, H_p, 512]
print(f"Padding heads all zero: {bool((q_out[:, H:, :] == 0).all())}")
print(f"KV cache shape: {k_cache.shape}, dtype: {k_cache.dtype}")
```

### 补充说明

- 与第 26 节 bf16 版本的核心差异：

| 对比项        | fused_..._rope_insert（26）     | fused_..._rope_quant_insert（27，本节）                      |
| ------------- | ------------------------------- | ------------------------------------------------------------ |
| q 输出        | 原地写回入参 `q`（[N, H, 512]） | 新张量 `q_out`（[N, q_head_padded, 512]），padding 头置零    |
| KV 缓存       | bf16 写入 `k_cache`（元素布局） | int8 量化字节写入 `k_cache`（uint8，[num_blocks, block_bytes]） |
| cos_sin_cache | [max_pos, rope_dim]（float32）  | 固定 [max_pos, 64]（float32）                                |
| 典型场景      | 标准 bf16 KV cache 推理         | DP padding + 量化 KV cache 推理                              |

- Q-Norm 覆盖每个头的全部 512 维（含 RoPE 尾部），RoPE 仅作用于尾部 64 维，两者顺序为先归一化后旋转
- `slot_mapping` 长度小于 `q_in.size(0)` 的场景（DP padding）：Q-Norm+RoPE 仍对全部 N 行执行（下游 attention 需要完整 Q），KV quant+insert 仅处理前 `slot_mapping.size(0)` 行
- kernel 会写满 `q_out` 的每个元素（真实头写 Norm+RoPE 结果、padding 头写零），因此输出张量使用 `torch::empty` 分配即可，无需预清零
## 66. gptq_gemm

### 支持的产品型号

- Metax C500/C550/C588/C600 系列

### 接口原型

```Python
def gptq_gemm(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_gptq_qzeros: torch.Tensor,
    b_gptq_scales: torch.Tensor,
    b_g_idx: torch.Tensor,
    use_exllama: bool,
    bit: int,
    group_size: int,
    perm_space: torch.Tensor,
    temp_space: torch.Tensor,
    is_bf16: bool
) -> torch.Tensor:
    pass
```

### 功能描述

`gptq_gemm` 算子实现 GPTQ 量化矩阵乘法。该算子利用压缩存储的低比特量化权重与高精度浮点激活值直接进行计算，集成了基于 ExLlama/Marlin 的高性能内核。为了优化显存分配开销，该版本要求调用方预先分配临时显存空间（scratch space）。

- 计算公式：

$$
    C = A \times \text{Dequant}(B_{q}, \text{scales}, \text{zeros}, g_{idx})
$$

    其中：

- $A$ 是输入激活张量 (`a`)
- $B_{q}$ 是压缩存储的量化权重 (`b_q_weight`)
- $\text{Dequant}$ 是基于 `scales`、`zeros`、`bit` 和 `group_size` 的反量化过程
- `perm_space` 和 `temp_space` 用于存储计算过程中的中间状态（如重排索引和部分和），避免内核内部动态分配
	**主要功能包括：**
- 支持 2-bit, 3-bit, 4-bit, 8-bit 量化权重计算。
- 支持 GPTQ 组量化（Groupwise Quantization）及 Act-Order 特性。
- 通过预分配显存接口（`perm_space`, `temp_space`）减少运行时开销。
- 自动处理 FP16/BF16 输入数据类型（需通过 `is_bf16` 标记）。

### 参数说明

- **a** (torch.Tensor, 入参): 输入激活张量，形状为 `[m, k]`，数据类型为 float16 或 bfloat16
- **b_q_weight** (torch.Tensor, 入参): 量化权重张量，形状为 `[k_packed, n]`，数据类型为 int32
- **b_gptq_qzeros** (torch.Tensor, 入参): 量化零点张量，用于反量化
- **b_gptq_scales** (torch.Tensor, 入参): 量化缩放因子张量，数据类型为 float16/bfloat16
- **b_g_idx** (torch.Tensor, 入参): 分组索引张量，形状为 `[k]`，数据类型为 int32
- **use_exllama** (bool, 入参): 是否启用 ExLlama 优化内核
- **bit** (int, 入参): 量化位数，支持 2, 3, 4, 8
- **group_size** (int, 入参): 量化分组大小（如 128）
- **perm_space** (torch.Tensor, 入参): 预分配的重排索引缓冲区，形状至少为 `[n]`，数据类型为 int32
- **temp_space** (torch.Tensor, 入参): 预分配的临时计算缓冲区，形状建议为 `[m, n]`，数据类型为 float16/bfloat16
- **is_bf16** (bool, 入参): 输入张量 `a` 是否为 bfloat16 类型

### 返回值

返回计算结果张量，形状为 `[m, n]`，数据类型与输入 `a` 相同

### 约束与调用

- 所有输入张量必须位于 CUDA 设备上
- `perm_space` 和 `temp_space` 必须预先分配且大小足够，否则会导致非法内存访问（ATU Fault）
- `b_q_weight` 的行数必须符合打包规则 `k * bit / 32`
- 输入 `a` 的最后一维必须与权重逻辑维度 `k` 一致
- 内存布局要求：输入张量必须是连续存储的

### 调用示例

```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
BITS = 4
GROUPSIZE = 128
M = 128
K = 1024
N = 4096
# 初始化
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 维度计算
PACK_FACTOR = 32 // BITS
K_PACKED = K // PACK_FACTOR
NUM_GROUPS = (K + GROUPSIZE - 1) // GROUPSIZE
# 数据准备
a = torch.randn(M, K, dtype=torch.float16)
b_q_weight = torch.randint(-2000000000, 2000000000, (K_PACKED, N), dtype=torch.int32)
b_gptq_scales = torch.ones(NUM_GROUPS, N, dtype=torch.float16)
b_gptq_qzeros = torch.randint(0, 2000000000, (NUM_GROUPS, N // PACK_FACTOR), dtype=torch.int32)
b_g_idx = torch.arange(K, dtype=torch.int32) // GROUPSIZE
# 构造参数
use_exllama = False
is_bf16 = (a.dtype == torch.bfloat16)
perm_space = torch.empty((N,), dtype=torch.int32, device=DEVICE)
temp_space = torch.empty((M, N), dtype=torch.float16, device=DEVICE)
# 算子执行
if torch.cuda.is_available():
    torch.cuda.synchronize()
output = torch.ops._C.gptq_gemm(
    a,
    b_q_weight,
    b_gptq_qzeros,
    b_gptq_scales,
    b_g_idx,
    use_exllama,
    BITS,
    GROUPSIZE,
    perm_space,
    temp_space,
    is_bf16
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print(f"执行成功。Output Shape: {output.shape}")
```
## 67. gptq_shuffle

### 支持的产品型号

- Metax C500/C550/C588/C600 系列

### 接口原型

```Python
def gptq_shuffle(
    q_weight: torch.Tensor,
    q_perm: torch.Tensor,
    bit: int
) -> None:
    pass
```

### 功能描述

gptq_shuffle 算子用于对 GPTQ 量化后的权重张量进行重排（Shuffle），以适配 ExLlama 等高性能推理内核的内存布局要求。在 GPTQ 量化算法中，为了支持激活顺序（act-order）优化，输入通道往往会被重新排序。该算子根据排列索引 q_perm 对打包后的权重 q_weight 进行原地或转换处理，使其符合底层计算内核的访问模式。
此实现调用了 sglang::gptq:: shuffle_exllama_weight，主要用于解决量化权重在不同计算流或硬件上的对齐问题，确保矩阵乘法计算的正确性和效率。

- 处理逻辑：
	算子接收打包的权重矩阵和排列索引，根据指定的量化位数（bit）重新组织数据。
	逻辑上的权重维度计算如下：

$$
    \text{Height} = \text{q\\_weight.size}(0) \times \frac{32}{\text{bit}}
$$



$$
    \text{Width} = \text{q\\_weight.size}(1)
$$

    算子利用 q_perm 映射行索引，调整内部数据块的顺序。如果 q_perm 为空或未定义，算子将按照默认顺序处理或跳过特定重排步骤。

**主要功能包括：**

- 对 FP16/BF16 模型经 GPTQ 量化后的 INT32 打包权重进行预处理。
- 支持指定量化位数（如 4-bit），兼容 ExLlama 内核格式。
- 处理带有 `act-order`（Activation Order）特性的模型权重重排。
- 自动处理 `q_perm` 为空的情况（通过内部指针检查）。

### 参数说明

- **q_weight** (torch.Tensor, 入参/出参): 量化后的权重张量，通常为 `int32` 类型。形状为 `[in_features // (32/bit), out_features]`。该张量会被原地修改或用于生成重排后的内部状态
- **q_perm** (torch.Tensor, 入参): 排列索引张量，通常为 `int16` 或 `int32` 类型。形状为 `[in_features]`，表示输入通道的重排顺序。如果不需要重排，可传入空张量
- **bit** (int, 入参): 量化位数，通常为 4 (对应 4-bit GPTQ)

### 返回值

无返回值，操作直接作用于输入张量或底层状态

### 约束与调用

- 输入张量 `q_weight` 和 `q_perm` 必须位于 CUDA 设备上
- `q_weight` 的数据类型通常应为 `torch.int32`
- `bit` 参数必须与权重打包时的配置一致（如 4）
- `q_perm` 的长度必须匹配模型逻辑上的输入特征维度（in_features）
- 内存布局要求：输入张量建议是连续存储的

### 调用示例

```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
BITS = 4
# 维度设置
IN_FEATURES = 1024
OUT_FEATURES = 4096
# 计算 packed 行数 (每个 int32 存储 32/bits 个权重)
PACK_FACTOR = 32 // BITS
PACKED_ROWS = IN_FEATURES // PACK_FACTOR
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Packed Weight (int32)
# 模拟已量化的权重矩阵
q_weight = torch.randint(
    low=-2147483648, 
    high=2147483647, 
    size=(PACKED_ROWS, OUT_FEATURES), 
    dtype=torch.int32
)
# 2. 创建 Permutation Index
# 模拟 act-order 生成的随机排列
q_perm = torch.randperm(IN_FEATURES, dtype=torch.int32) # ExLlama 通常使用 short
# ================= 算子执行 =================
print(f"Running gptq_shuffle...")
print(f"Q_Weight: {q_weight.shape}, Perm: {q_perm.shape}, Bits: {BITS}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 注意：此操作通常是 In-place 修改或特定格式转换
torch.ops._C.gptq_shuffle(
    q_weight,
    q_perm,
    BITS
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
```
## 68. static_scaled_fp8_quant

### 支持的产品型号

- Metax C500/C550/C588/C600 系列

### 接口原型

```Python
def static_scaled_fp8_quant(
    output: torch.Tensor,
    input: torch.Tensor,
    scale: torch.Tensor
) -> None:
    pass
```

### 功能描述

static_scaled_fp8_quant 算子实现基于静态缩放因子的 FP8 量化功能。该算子将高精度浮点输入张量（如 FP16、BF16 或 FP32）转换为 FP8 格式，并将结果存储在输出张量中。
此实现采用静态量化策略，即量化过程中使用的缩放因子是由用户提供的固定标量（scale），而不是根据输入数据的动态范围实时计算得出。这种方式通常用于推理阶段，其中缩放因子已在校准阶段确定，能够避免动态统计带来的计算开销。

- 计算公式：

$$
    \text{output} = \text{cast}_{\text{fp8}}(\text{input} \cdot \text{scale})
$$

    其中：

- $\text{input}$ 是输入的高精度张量
- $\text{scale}$ 是用户提供的静态标量缩放因子
- $\text{cast}_{\text{fp8}}$ 表示将结果截断并转换为目标 FP8 数据类型（通常为 `e4m3fn` 或 `e5m2`，取决于硬件支持和配置）
	**主要功能包括：**
- 利用预设的静态缩放因子执行高效的 FP8 量化。
- 支持将结果直接写入预分配的 `output` 张量，避免显存重新分配。
- 适用于输入张量维度为 2D 的场景（代码中包含 `assert input.ndim == 2` 约束）。
- 作为 `scaled_fp8_quant` 接口中 `scale` 参数不为空时的底层实现路径。

### 参数说明

- **output** (torch.Tensor, 出参): 输出张量，存储量化后的 FP8 数据，形状需与 `input` 一致，数据类型需为 FP8 类型（如 `torch.float8_e4m3fn`）
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[rows, cols]`，数据类型通常为 float16, bfloat16 或 float32
- **scale** (torch.Tensor, 入参): 静态缩放因子张量，必须包含单个元素（Scalar），数据类型通常为 float32

### 返回值

无返回值，计算结果直接写入输出张量 output 中

### 约束与调用

- 所有输入张量必须位于 CUDA 设备上
- 输入 `input` 必须是 2 维张量 (`ndim == 2`)
- `scale` 张量的元素个数必须为 1 (`scale.numel () == 1`)
- `output` 张量的数据类型必须符合当前平台的 FP8 标准（例如 NVIDIA GPU 上通常为 `torch.float8_e4m3fn`，ROCm MI300 上可能为 `torch.float8_e4m3fnuz`）
- 内存布局要求：建议输入张量是连续存储的

### 调用示例

```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
INPUT_DTYPE = torch.float16
OUTPUT_DTYPE = torch.float8_e4m3fn
# 维度设置
ROWS = 128
COLS = 128
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建输入 Tensor
input_tensor = torch.randn(ROWS, COLS, dtype=INPUT_DTYPE)
# 2. 创建静态 Scale (标量 Tensor)
# 假设 scale 已经过校准，例如 1.0
scale = torch.tensor([1.0], dtype=torch.float32)
# 3. 创建输出 Tensor (FP8)
output_tensor = torch.empty_like(input_tensor, dtype=OUTPUT_DTYPE)
# ================= 算子执行 =================
print(f"Running static_scaled_fp8_quant...")
print(f"Input: {input_tensor.shape}, Scale: {scale.item()}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.static_scaled_fp8_quant(
    output_tensor,
    input_tensor,
    scale
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output type: {output_tensor.dtype}")
```
## 69. dynamic_scaled_fp8_quant

### 支持的产品型号

- Metax C500/C550/C588/C600 系列

### 接口原型

```Python
def dynamic_scaled_fp8_quant(
    out: torch.Tensor,
    input: torch.Tensor,
    scale: torch.Tensor
) -> None:
    pass
```

### 功能描述

dynamic_scaled_fp8_quant 算子实现基于动态缩放因子的张量级（Per-Tensor）FP8 量化。与静态量化不同，该算子在执行时实时计算输入张量的最大绝对值，据此确定缩放因子，并将输入数据量化为 FP8 格式。
此实现包含两个主要步骤：首先通过归约操作（Reduction）计算整个输入张量的最大值从而得到全局缩放因子，并将该因子写入 scale 张量；然后利用该缩放因子将高精度浮点数据转换为 FP8 数据并存储在 out 张量中。

- 计算公式：
	1. 计算全局缩放因子：

$$
        \text{scale} = \frac{\max (|input|)}{\text{FP8\\_MAX}}
$$

    2. 执行量化：

$$
        out = \text{cast}_{\text{fp8}}\left (\frac{input}{\text{scale}}\right)
$$

        其中：

- $input$ 是输入的高精度张量
- $\text{FP8\\_MAX}$ 是目标 FP8 类型（通常为 E4M3 或 E5M2）可表示的最大浮点数值
- $scale$ 是计算得到的标量缩放因子（作为出参回填）
- $out$ 是量化后的 FP8 结果
	**主要功能包括：**
- 动态计算输入张量的全局最大绝对值。
- 计算并输出用于反量化的缩放因子 `scale`。
- 将输入数据量化为 FP8 格式。
- 内部处理 CUDA 内存初始化（自动将 scale 重置为 0 开始归约）。

### 参数说明

- **out** (torch.Tensor, 出参): 输出张量，存储量化后的 FP8 数据，形状需与 `input` 一致，数据类型通常为 `torch.float8_e4m3fn`
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[..., hidden_size]`，数据类型通常为 float16, bfloat16 或 float32
- **scale** (torch.Tensor, 出参): 缩放因子张量，用于存储计算出的全局 Scale 值，形状为 `[1]`（标量），数据类型必须为 float32

### 返回值

无返回值，计算结果直接写入 `out` 和 `scale` 张量中

### 约束与调用

- 所有输入张量必须位于 CUDA 设备上
- 输入 `input` 和输出 `out` 的最后一维（stride (-1)）必须是连续的（contiguous）
- `scale` 张量必须预分配，且大小足以容纳一个 float32 标量
- 算子内部会异步调用 `cudaMemset` 初始化 `scale`，调用方无需手动清零
- 适用于张量级（Per-Tensor）动态量化场景，若需 Token 级动态量化请使用 `dynamic_per_token_scaled_fp8_quant`

### 调用示例

```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
INPUT_DTYPE = torch.float16
OUTPUT_DTYPE = torch.float8_e4m3fn
# 维度设置
BATCH = 16
SEQ_LEN = 128
HIDDEN_SIZE = 1024
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建输入 Tensor
input_tensor = torch.randn(BATCH, SEQ_LEN, HIDDEN_SIZE, dtype=INPUT_DTYPE)
# 2. 创建输出 Tensor (FP8)
output_tensor = torch.empty_like(input_tensor, dtype=OUTPUT_DTYPE)
# 3. 创建 Scale Tensor (Scalar, FP32)
# 动态量化会计算并写入此 Tensor
scale = torch.zeros(1, dtype=torch.float32)
# ================= 算子执行 =================
print(f"Running dynamic_scaled_fp8_quant...")
print(f"Input: {input_tensor.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.dynamic_scaled_fp8_quant(
    output_tensor,
    input_tensor,
    scale
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Calculated Scale: {scale.item()}")
print(f"Output type: {output_tensor.dtype}")
```
## 70. dynamic_per_token_scaled_fp8_quant

### 支持的产品型号

- Metax C500/C550/C588/C600 系列

### 接口原型

```Python
def dynamic_per_token_scaled_fp8_quant(
    out: torch.Tensor,
    input: torch.Tensor,
    scales: torch.Tensor,
    scale_ub: Optional[torch.Tensor]
) -> None:
    pass
```

### 功能描述

`dynamic_per_token_scaled_fp8_quant` 算子实现基于 Token 粒度（Per-Token）的动态 FP8 量化。与全局静态或动态量化不同，该算子为输入张量的每一行（即每个 Token）独立计算一个缩放因子，从而能够更精确地保留不同 Token 之间的数值动态范围差异。
此实现主要用于激活值（Activation）的在线量化。对于输入矩阵的每一行，算子首先计算该行的最大绝对值，结合可选的上限（Upper Bound）计算出缩放因子，然后利用该因子将该行数据量化为 FP8 格式。

- 计算公式：
	对于输入张量 $X$ 的第 $i$ 行（Token）：
	1. 计算行最大绝对值：

$$
        m_i = \max_{j}(|X_{i, j}|)
$$

    2. 应用上限截断（如果提供了 scale_ub）：

$$
        s'_i = \begin{cases} \min (m_i, \text{scale\\_ub}) & \text{if scale\\_ub is provided} \\ m_i & \text{otherwise} \end{cases}
$$

    3. 计算缩放因子（确保数值稳定性）：

$$
        \text{scale}_i = \max\left (\frac{s'_i}{\text{FP8\\_MAX}}, \epsilon\right)
$$

    4. 执行量化：

$$
        \text{out}_{i, j} = \text{cast}_{\text{fp8}}\left (\frac{X_{i, j}}{\text{scale}_i}\right)
$$

        其中：

- $\text{FP8\\_MAX}$ 是目标 FP8 类型（通常为 E4M3）的最大表示值
- $\epsilon$ 是最小缩放因子，防止除零
	**主要功能包括：**
- 逐行归约：利用 BlockReduce 高效并行计算每一行的最大值。
- 动态缩放：为每个 Token 生成独立的 Scale，并写入 `scales` 张量。
- FP8 转换：利用计算出的 Scale 将高精度数据转换为 FP8。
- 边界处理：支持可选的 `scale_ub` 参数以限制异常值的影响。

### 参数说明

- **out** (torch.Tensor, 出参): 输出张量，存储量化后的 FP8 数据，形状需与 `input` 一致，数据类型通常为 `torch.float8_e4m3fn`
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[num_tokens, hidden_size]`，数据类型通常为 float16, bfloat16 或 float32
- **scales** (torch.Tensor, 出参): 缩放因子张量，形状为 `[num_tokens, 1]`，数据类型通常为 float32，用于存储每行的量化 Scale
- **scale_ub** (Optional[torch.Tensor], 入参): 可选的标量张量，指定缩放因子的上限值。如果为 `None`，则不进行上限截断

### 返回值

无返回值，计算结果直接写入 `out` 和 `scales` 张量中

### 约束与调用

- 所有输入张量必须位于 CUDA 设备上
- 输入 `input` 和输出 `out` 的最后一维（stride (-1)）必须是连续的（contiguous）
- `scales` 张量的第一维必须等于 `input` 的 Token 数量（行数）
- `input` 必须至少包含 2 个维度（即视为 flattened tokens 或 batch 形式）
- 内存布局要求：建议输入张量是行优先存储的

### 调用示例

```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
INPUT_DTYPE = torch.float16
OUTPUT_DTYPE = torch.float8_e4m3fn
# 维度设置
NUM_TOKENS = 128
HIDDEN_SIZE = 4096
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建输入 Tensor
input_tensor = torch.randn(NUM_TOKENS, HIDDEN_SIZE, dtype=INPUT_DTYPE)
# 2. 创建输出 Tensor (FP8)
output_tensor = torch.empty_like(input_tensor, dtype=OUTPUT_DTYPE)
# 3. 创建 Scales Tensor (Per-Token: [NUM_TOKENS, 1])
scales = torch.empty((NUM_TOKENS, 1), dtype=torch.float32)
# 4. 可选 Scale Upper Bound
scale_ub = None 
# scale_ub = torch.tensor([10.0], dtype=torch.float32) # 如需限制
# ================= 算子执行 =================
print(f"Running dynamic_per_token_scaled_fp8_quant...")
print(f"Input: {input_tensor.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.dynamic_per_token_scaled_fp8_quant(
    output_tensor,
    input_tensor,
    scales,
    scale_ub
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output type: {output_tensor.dtype}")
print(f"Scales shape: {scales.shape}")
```
## 71. static_scaled_int8_quant

### 支持的产品型号

- Metax C500/C550/C588/C600 系列

### 接口原型

```Python
def static_scaled_int8_quant(
    out: torch.Tensor,
    input: torch.Tensor,
    scale: torch.Tensor,
    azp: Optional[torch.Tensor]
) -> None:
    pass
```

### 功能描述

static_scaled_int8_quant 算子实现静态缩放的 INT8 量化。该算子使用用户提供的静态缩放因子（scale）和可选的零点（azp, Asymmetric Zero Point），将高精度浮点输入张量（如 FP16/BF16/FP32）转换为 INT8 格式。
此实现适用于推理场景，其中量化参数已通过校准提前确定。算子将输入数据除以缩放因子，并应用零点偏移和舍入操作，最终截断到 INT8 范围。

- 计算公式：

$$
    \text{out} = \text{clamp}\left (\text{round}\left (\frac{\text{input}}{\text{scale}}\right) + \text{azp}, -128, 127\right)
$$

    其中：

- $\text{input}$ 是输入张量
- $\text{scale}$ 是静态缩放因子（标量）
- $\text{azp}$ 是非对称零点（可选标量）。如果未提供，默认值为 0（对称量化）
- $\text{clamp}$ 将结果限制在 $[-128, 127]$ 范围内（对于有符号 INT8）
	**主要功能包括：**
- 利用静态参数执行高效的 INT8 量化。
- 支持对称量化（仅 `scale`）和非对称量化（`scale` + `azp`）。
- 自动处理舍入（Round-to-Nearest）和饱和截断（Saturation）。
- 针对连续内存布局进行了优化。

### 参数说明

- **out** (torch.Tensor, 出参): 输出张量，存储量化后的 INT8 数据，形状需与 `input` 一致，数据类型需为 `torch.int8`
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[..., hidden_size]`，数据类型通常为 float16, bfloat16 或 float32
- **scale** (torch.Tensor, 入参): 静态缩放因子张量，必须包含单个元素（Scalar），数据类型通常为 float32
- **azp** (Optional[torch.Tensor], 入参): 可选的零点张量，必须包含单个元素（Scalar），数据类型通常为 int32。如果为 `None`，则执行对称量化

### 返回值

无返回值，计算结果直接写入输出张量 `out` 中

### 约束与调用

- 所有输入张量必须位于 CUDA 设备上
- 输入 `input` 和输出 `out` 必须是连续存储的（contiguous）
- `scale` 和 `azp`（如果提供）必须是标量（numel=1）
- 建议输入张量最后一维为 `hidden_size`，以便利用向量化加载优化

### 调用示例

```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
INPUT_DTYPE = torch.float16
OUTPUT_DTYPE = torch.int8
# 维度设置
BATCH = 16
SEQ_LEN = 128
HIDDEN_SIZE = 1024
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建输入 Tensor
input_tensor = torch.randn(BATCH, SEQ_LEN, HIDDEN_SIZE, dtype=INPUT_DTYPE)
# 2. 创建输出 Tensor (INT8)
output_tensor = torch.empty_like(input_tensor, dtype=OUTPUT_DTYPE)
# 3. 创建静态 Scale (标量)
scale = torch.tensor([0.005], dtype=torch.float32)
# 4. 可选: 创建静态 Zero Point (标量)
# 如果不传 azp，则进行对称量化
azp = torch.tensor([10], dtype=torch.int32) 
# ================= 算子执行 =================
print(f"Running static_scaled_int8_quant...")
print(f"Input: {input_tensor.shape}, Scale: {scale.item()}, AZP: {azp.item()}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.static_scaled_int8_quant(
    output_tensor,
    input_tensor,
    scale,
    azp
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output type: {output_tensor.dtype}")
print(f"Output range: [{output_tensor.min()}, {output_tensor.max()}]")
```
## 72. dynamic_scaled_int8_quant

### 支持的产品型号

- Metax C500/C550/C588/C600 系列

### 接口原型

```Python
def dynamic_scaled_int8_quant(
    out: torch.Tensor,
    input: torch.Tensor,
    scales: torch.Tensor,
    azp: Optional[torch.Tensor]
) -> None:
    pass
```

### 功能描述

dynamic_scaled_int8_quant 算子实现动态缩放的 INT8 量化。与静态量化不同，该算子在运行时实时计算输入张量的缩放因子（和零点），以适应不同 batch 或 token 的数值范围。
此实现主要用于在线量化（On-the-fly Quantization），通常用于 Activation 的量化。算子首先计算输入数据的最大绝对值，据此推导出缩放因子，然后将数据量化为 INT8。支持对称量化（仅 scales）和非对称量化（scales + azp）。

- 计算公式：
	1. 计算缩放因子（对称）：

$$
        \text{scale} = \frac{\max (|input|)}{127.0}
$$

    2. 计算零点（非对称，如果启用）：

$$
        \text{min\\_val} = \min (input), \quad \text{max\\_val} = \max (input)
$$



$$
        \text{scale} = \frac{\text{max\\_val} - \text{min\\_val}}{255.0}
$$



$$
        \text{azp} = \text{round}\left (-128 - \frac{\text{min\\_val}}{\text{scale}}\right)
$$

    3. 执行量化：

$$
        \text{out} = \text{clamp}\left (\text{round}\left (\frac{\text{input}}{\text{scale}}\right) + \text{azp}, -128, 127\right)
$$

**主要功能包括：**

- 动态计算 Scale/AZP：利用高效的并行归约（Reduction）计算输入数据的统计信息。
- 并行量化：基于计算出的参数将数据转换为 INT8。
- 支持 Per-Tensor 或 Per-Token：取决于输入维度和归约逻辑（此实现通常支持按行/Token 动态量化）。

### 参数说明

- **out** (torch.Tensor, 出参): 输出张量，存储量化后的 INT8 数据，形状需与 `input` 一致，数据类型需为 `torch.int8`
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[..., hidden_size]`，数据类型通常为 float16, bfloat16 或 float32
- **scales** (torch.Tensor, 出参): 缩放因子张量，用于存储计算出的 Scale 值。形状取决于量化粒度（如 `[num_tokens, 1]`）
- **azp** (Optional[torch.Tensor], 出参): 可选的零点张量，用于存储计算出的 Zero Point。如果为 `None`，则执行对称量化

### 返回值

无返回值，计算结果直接写入 `out`, `scales` 和 `azp`（如果提供）张量中

### 约束与调用

- 所有输入张量必须位于 CUDA 设备上
- 输入 `input`、输出 `out`、`scales` 和 `azp` 必须是连续存储的（contiguous）
- `scales` 和 `azp` 的形状必须匹配归约后的维度（通常为 Token 数量）
- 建议输入张量最后一维为 `hidden_size` 以优化性能

### 调用示例

```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
INPUT_DTYPE = torch.float16
OUTPUT_DTYPE = torch.int8
# 维度设置
NUM_TOKENS = 128
HIDDEN_SIZE = 1024
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建输入 Tensor
input_tensor = torch.randn(NUM_TOKENS, HIDDEN_SIZE, dtype=INPUT_DTYPE)
# 2. 创建输出 Tensor (INT8)
output_tensor = torch.empty_like(input_tensor, dtype=OUTPUT_DTYPE)
# 3. 创建 Scales Tensor (Per-Token 动态量化)
scales = torch.empty((NUM_TOKENS, 1), dtype=torch.float32)
# 4. 可选: 创建 AZP Tensor
# azp = torch.empty((NUM_TOKENS, 1), dtype=torch.int32)
azp = None # 对称量化
# ================= 算子执行 =================
print(f"Running dynamic_scaled_int8_quant...")
print(f"Input: {input_tensor.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.dynamic_scaled_int8_quant(
    output_tensor,
    input_tensor,
    scales,
    azp
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output type: {output_tensor.dtype}")
print(f"Scales shape: {scales.shape}")
```
## 73. selective_scan_fwd

### 支持的产品型号

- Metax C500/C550/C588/C600 系列

### 接口原型

```Python
def selective_scan_fwd(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D_: Optional[torch.Tensor],
    z_: Optional[torch.Tensor],
    delta_bias_: Optional[torch.Tensor],
    delta_softplus: bool,
    query_start_loc: Optional[torch.Tensor],
    cache_indices: Optional[torch.Tensor],
    has_initial_state: Optional[torch.Tensor],
    ssm_states: torch.Tensor,
    pad_slot_id: int
) -> None:
    pass
```

### 功能描述

selective_scan_fwd 算子实现选择性状态空间模型（Selective State Space Model, SSM）的前向扫描计算。该算子是 Mamba 架构的核心组件，利用 CUDA 内核通过并行关联扫描（Parallel Associative Scan）算法高效地计算序列的状态更新和输出。
该实现支持变长序列（Variable Length）处理以及基于索引的 KV 缓存机制（用于自回归推理加速）。算子通过离散化连续系统参数并执行递归，计算最终的输出张量。

- 计算公式：
	对于序列中的每个时间步 $t$ ：
	1. 参数离散化：

$$
        \Delta_t = \text{softplus}(\text{delta}_t + \text{delta\\_bias}) \quad (\text{若 delta\\_softplus=True})
$$



$$
        \bar{A}_t = \exp (\Delta_t A)
$$



$$
        \bar{B}_t = \Delta_t B_t
$$

    2. 状态更新（扫描）：

$$
        h_t = \bar{A}_t h_{t-1} + \bar{B}_t u_t
$$

    3. 输出计算：

$$
        y_t = C_t h_t + D u_t
$$

    4. 门控输出（若提供 z）：

$$
        \text{out}_t = y_t \cdot \text{SiLU}(z_t) = y_t \cdot (z_t \cdot \sigma (z_t))
$$

**主要功能包括：**

- 高效并行扫描：利用 GPU 寄存器和共享内存优化前缀扫描操作。
- 内存优化（In-place）：为了减少显存占用，计算结果会复用输入张量的存储空间。非门控输出 $y_t$ 写入 `delta` 张量，门控输出 $\text{out}_t$ 写入 `z` 张量（若存在）。
- 变长序列支持：通过 `query_start_loc` 支持在一个批次中处理不同长度的序列（Packed Sequence）。
- 推理缓存支持：结合 `ssm_states` 和 `cache_indices`，支持自回归生成过程中的状态缓存管理，避免重复计算。

### 参数说明

- **u** (torch.Tensor, 入参): 输入信号张量。形状为 `[batch, dim, seqlen]`（定长）或 `[dim, total_seqlen]`（变长）。
- **delta** (torch.Tensor, 入参/出参): 时间步长参数张量。形状需与 `u` 匹配。**注意：** 计算过程中的非门控输出 $y_t$ 将原地写入此张量。
- **A** (torch.Tensor, 入参): 状态转移矩阵参数。形状为 `[dim, dstate]`。
- **B** (torch.Tensor, 入参): 输入投影参数。形状为 `[batch, n_groups, dstate, seqlen]`（定长）或 `[n_groups, dstate, total_seqlen]`（变长）。
- **C** (torch.Tensor, 入参): 输出投影参数。形状同 `B`。
- **D_** (Optional[torch.Tensor], 入参): 输入跳跃连接参数。形状为 `[dim]`。
- **z_** (Optional[torch.Tensor], 入参/出参): 门控分支张量。形状需与 `u` 匹配。**注意：** 若提供此参数，最终的门控输出 $\text{out}_t$ 将原地写入此张量。
- **delta_bias_** (Optional[torch.Tensor], 入参): `delta` 的偏置项。形状为 `[dim]`。
- **delta_softplus** (bool, 入参): 是否对 `delta` 应用 Softplus 激活。
- **query_start_loc** (Optional[torch.Tensor], 入参): 变长序列模式下，存储每个序列起始位置的索引。形状为 `[batch + 1]`。
- **cache_indices** (Optional[torch.Tensor], 入参): 缓存索引，用于指示当前计算在缓存中的位置。
- **has_initial_state** (Optional[torch.Tensor], 入参): 指示每个样本是否有初始状态。
- **ssm_states** (torch.Tensor, 入参/出参): SSM 递归状态张量。形状为 `[batch, dim, dstate]`。计算过程中会原地更新此张量以存储最新的状态 $h_t$ 。
- **pad_slot_id** (int, 入参): 填充槽位 ID，若缓存索引为此值则跳过计算。

### 返回值

无返回值。计算结果原地更新到 `delta`（存储 $y_t$ ）和 `z`（存储 $\text{out}_t$ ，若存在）中，状态更新到 `ssm_states` 中。

### 约束与调用

- 所有输入张量必须位于 CUDA 设备上。
- `dstate` (状态维度) 必须小于等于 256。
- `u` 和 `delta` 的最后一维 Stride 必须为 1。
- 支持的数据类型：`u`, `delta`, `z`, `B`, `C` 支持 `float`, `half`, `bfloat16`；`A` 必须为 `float`。
- 若 `query_start_loc` 存在，则启用变长模式，输入张量的维度解释为扁平化的序列。
- `is_variable_B` 和 `is_variable_C` 必须为 True（即 B/C 包含时间维度）。

### 调用示例

```Python
import torch
import mcoplib._C
# 配置参数
BATCH = 2
DIM = 64
SEQLEN = 128
DSTATE = 16
N_GROUPS = 1
DEVICE = "cuda"
DTYPE = torch.bfloat16
# 初始化
torch.set_default_device(DEVICE)
torch.manual_seed(0)
# ================= 数据准备 =================
# 1. 创建 Tensor
u = torch.randn(BATCH, DIM, SEQLEN, dtype=DTYPE)
delta = torch.randn(BATCH, DIM, SEQLEN, dtype=DTYPE) # 结果将写入此处 (如果 z 为 None)
A = -torch.rand(DIM, DSTATE, dtype=torch.float32)
B = torch.randn(BATCH, N_GROUPS, DSTATE, SEQLEN, dtype=DTYPE)
C = torch.randn(BATCH, N_GROUPS, DSTATE, SEQLEN, dtype=DTYPE)
ssm_states = torch.zeros(BATCH, DIM, DSTATE, dtype=DTYPE)
# 可选参数
D = torch.randn(DIM, dtype=torch.float32)
z = torch.randn(BATCH, DIM, SEQLEN, dtype=DTYPE) # 最终结果将写入此处
delta_bias = torch.randn(DIM, dtype=torch.float32)
# 其他配置
delta_softplus = True
pad_slot_id = -1
# 空的可选参数
query_start_loc = None
cache_indices = None
has_initial_state = None
# ================= 算子执行 =================
print("Running selective_scan_fwd...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.
selective_scan_fwd(
    u,
    delta,
    A,
    B,
    C,
    D,
    z,
    delta_bias,
    delta_softplus,
    query_start_loc,
    cache_indices,
    has_initial_state,
    ssm_states,
    pad_slot_id
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Mean (in z): {z.mean().item():.4f}")
print(f"Final State Mean: {ssm_states.mean().item():.4f}")
```
## 74. swap_blocks

### 支持的产品型号

- Metax C500/C550/C588/C600 系列

### 接口原型

```Python
def swap_blocks(
    src: torch.Tensor,
    dst: torch.Tensor,
    block_mapping: torch.Tensor
) -> None:
    pass
```

### 功能描述

swap_blocks 算子用于在 KV Cache 中高效地复制或交换内存块。该算子通常用于大语言模型推理中的显存管理（PagedAttention 机制），支持将数据从源物理块（Source Blocks）复制到目标物理块（Destination Blocks）。
此功能主要应用于以下场景：

1. Swap-in/Swap-out：在 CPU 内存和 GPU 显存之间移动数据块（例如处理抢占或卸载）。
2. Copy-on-write：在 GPU 显存内部复制数据块（例如在 Beam Search 中分叉序列）。

- 操作逻辑：
	算子接收源张量 src、目标张量 dst 以及一个映射表 block_mapping。
	对于 block_mapping 中的每一对索引 $(s_i, d_i)$ ，算子将 src 中索引为 $s_i$ 的块的全部内容复制到 dst 中索引为 $d_i$ 的块位置。

$$
    \forall i, \quad \text{dst}[d_i] \leftarrow \text{src}[s_i]
$$

    其中 block_mapping 的每一行包含 [src_block_index, dst_block_index]。

**主要功能包括：**

- 基于映射表批量复制 KV Cache 数据块。
- 支持 GPU 内部拷贝以及 CPU 与 GPU 之间的数据交换（取决于输入 Tensor 的设备属性）。
- 保持数据布局（Layout）和数值精度不变。

### 参数说明

- **src** (torch.Tensor, 入参): 源 KV Cache 张量，形状通常为 `[num_blocks, num_kv_heads, head_size/x, block_size, x]` 或类似的 5D 结构（取决于具体的 Cache Layout），数据类型通常为 float16 或 bfloat16
- **dst** (torch.Tensor, 出参): 目标 KV Cache 张量，形状和数据类型通常与 `src` 相同（`num_blocks` 维度可以不同，但必须足够容纳目标块）
- **block_mapping** (torch.Tensor, 入参): 块索引映射张量，形状为 `[num_pairs, 2]`，数据类型为 int64 或 int32。每一行存储一对 `(source_index, destination_index)`

### 返回值

无返回值，操作结果直接写入 `dst` 张量中

### 约束与调用

- `src` 和 `dst` 的除第一维（Block 维度）以外的其他维度必须完全一致
- `src` 和 `dst` 的数据类型必须一致
- `block_mapping` 必须位于能够被算子访问的设备上（通常与 src/dst 同设备）
- 映射中的索引值不得超出 `src` 或 `dst` 的有效 Block 数量范围
- 内存布局要求：建议输入张量是连续存储的

### 调用示例

```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
# 维度设置
NUM_BLOCKS = 16
BLOCK_SIZE = 16
NUM_KV_HEADS = 8
HEAD_SIZE = 128
# 计算 packing factor (FP16 为 8)
element_size = torch.tensor([], dtype=DTYPE).element_size()
X = 16 // element_size
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建 KV Cache Tensors (GPU)
cache_shape = (NUM_BLOCKS, NUM_KV_HEADS, HEAD_SIZE // X, BLOCK_SIZE, X)
src_cache = torch.randn(cache_shape, dtype=DTYPE)
dst_cache = torch.zeros(cache_shape, dtype=DTYPE)
# 2. 创建 Mapping (必须在 CPU 上)
mapping_data = torch.tensor([
    [0, 5],
    [2, 1]
], dtype=torch.int64, device="cpu")
# 算子执行
print(f"Running swap_blocks...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C_cache_ops.swap_blocks(
    src_cache,
    dst_cache,
    mapping_data
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
diff_0_5 = (src_cache[0] - dst_cache[5]).abs().sum()
diff_2_1 = (src_cache[2] - dst_cache[1]).abs().sum()
print("执行成功。")
print(f"Diff (Src[0]->Dst[5]): {diff_0_5.item()}")
print(f"Diff (Src[2]->Dst[1]): {diff_2_1.item()}")
```
## 75. copy_blocks

### 支持的产品型号 

- Metax C500/C550/C588/C600 系列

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
## 76. fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_out

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```
def fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_out(
    q_in: torch.Tensor,
    kv: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    position_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_head_padded: int,
    eps: float,
    cache_block_size: int
) -> None
```

### 功能描述

`fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_out` 是面向 DeepSeek‑V4 模型推理的 CUDA 多阶段融合算子。算子在同一个 GPU kernel 内部完成 **Q 头 RMS 归一化、Q 的 RoPE 旋转位置编码、Q 头 padding 填充输出、K 分量 RoPE 旋转、K 动态量化、分页 KV‑Cache 写入** 整套流水线。消除多算子拆分带来的中间显存读写、kernel launch 开销，提升推理吞吐。

> 执行分段说明：
>
>
> 1. 对输入 `q_in` 每个注意力头执行 RMS 归一化（带数值稳定系数 `eps`）；
> 2. 使用 `cos_sin_cache`、`position_ids` 对归一化后的 Q 执行 RoPE 旋转位置编码；
> 3. 将处理完成的 Q 写入 `q_out`，对输出头维度做 padding，头数扩展至 `q_head_padded`；
> 4. 从 `kv` 输入取出 K 分量，复用 `cos_sin_cache` + `position_ids` 执行 K 的 RoPE 旋转；
> 5. 对旋转后的 K 做动态量化为 uint8；
> 6. 根据 `slot_mapping` 分页槽位索引，将量化后的 K 数据写入 uint8 类型分页缓存 `k_cache`。

> 特殊边界说明：
>
>
> - `num_tokens_full`：全部 token 数量，Q‑norm + RoPE 作用全部 `num_tokens_full` 条 token；
> - `num_tokens_insert = slot_mapping.size(0)`：实际需要写入 K‑Cache 的 token 数量；
> - 约束：`num_tokens_insert <= num_tokens_full`；仅前 `num_tokens_insert` 个 token 执行 K 量化与缓存插入，剩余 token 只执行 Q 分支计算，不写 K 缓存。

- 计算公式

1. Q 分支 RMS‑Norm
	$$ \text{sum\_sq}_{n,h} = \sum_{d=0}^{511} q_{in}[n,h,d]^2 $$ $$ \text{rms}_{n,h} = \sqrt{\frac{\text{sum\_sq}_{n,h}}{512} + \epsilon} $$ $$ q_{\text{norm}}[n,h,d] = \frac{q_{in}[n,h,d]}{\text{rms}_{n,h}} $$

2. Q/K RoPE 旋转，单头维度前 64 维执行旋转（`rope_dim=64`）

$$ \begin{cases} x'_{2i}=x_{2i}\cdot \cos(\theta_i \cdot pos) - x_{2i+1}\cdot\sin(\theta_i\cdot pos) \\ x'_{2i+1}=x_{2i}\cdot \sin(\theta_i \cdot pos) + x_{2i+1}\cdot\cos(\theta_i\cdot pos) \end{cases} $$
$pos$取自$\text{position\_ids}[n]$，$\cos,\sin$从$\text{cos\_sin\_cache}[pos, :]$读取。 Q经过RoPE后padding到$\text{q\_head\_padded}$个头写入$\text{q\_out}$。

3. K 分支：对`kv[n, :]`取 K 分量做 RoPE，之后动态量化

$$ \mathbf{k}_{\text{rot}} = \text{RoPE}(\mathbf{kv}[n,:], \text{position\_ids}[n], \text{cos\_sin\_cache}) $$ $$ \text{scale}_n = \max_{d} |\mathbf{k}_{\text{rot}}[n,d]| / 127 $$ $$ \mathbf{k}_{\text{quant}}[n,d] = \text{clamp}\big(\text{round}(\mathbf{k}_{\text{rot}}[n,d]/\text{scale}_n), -128,127\big) $$

4. 分页缓存写入
	根据`slot_mapping[n]`得到缓存槽位，将 uint8 量化的 K 数据写入`k_cache`分页块对应位置。

### 参数说明

- **q_in** (torch.Tensor, 入参): Q 输入张量，形状`[num_tokens_full, num_heads_q, 512]`，bfloat16/float16，CUDA 连续张量。每个注意力头维度固定 512。
- **kv** (torch.Tensor, 入参): KV 复合输入张量，形状`[num_tokens_full, 512]`，与 q_in dtype 保持一致，CUDA 连续只读张量，从中提取 K 分量做 RoPE 和量化。
- **q_out** (torch.Tensor, 入参 / 出参): Q 输出张量，形状`[num_tokens_full, q_head_padded, 512]`，dtype 与 q_in 相同，CUDA 连续张量。存储经过 RMS‑Norm+RoPE + 头 padding 之后的 Q 结果。
- **k_cache** (torch.Tensor, 入参 / 出参): 分页 K 缓存，uint8 (byte) 类型，2 维`[num_blocks, block_bytes]`，CUDA 张量。接收量化后的 K 数据。
- **slot_mapping** (torch.Tensor, 入参): 缓存槽位映射表，形状`[num_tokens_insert]`，int64 (long)，CUDA 张量。给出每个待写入 token 对应的分页 slot 编号；`num_tokens_insert ≤ num_tokens_full`。
- **position_ids** (torch.Tensor, 入参): token 位置索引，形状`[num_tokens_full]`，int64 (long)，CUDA 张量，用于 RoPE 位置计算。
- **cos_sin_cache** (torch.Tensor, 入参): RoPE 预计算 cos/sin 缓存，形状`[max_pos, 64]`，float32，CUDA 张量；rope_dim 固定为 64。
- **q_head_padded** (int, 入参): Q 输出 padding 之后的头数，必须大于等于原始 Q 头数`num_heads_q = q_in.size(1)`。
- **eps** (float, 入参): RMS 归一化数值稳定小量，防止除零，一般取 1e‑6。
- **cache_block_size** (int, 入参): 分页缓存每个 block 的 entry 容量，用于分页内存寻址计算。

### 返回值

无返回值。Q 处理结果直接写入`q_out`；K 量化结果直接写入`k_cache`分页缓存。

### 约束与调用

- 全部张量必须部署在 CUDA 设备；`q_in`、`kv`、`q_out`必须是内存连续 contiguous。
- `q_in` shape 固定`[N, num_heads_q, 512]`；`kv` shape 固定`[N, 512]`。
- `q_out` shape 必须为`[N, q_head_padded, 512]`，dtype 和设备与`q_in`完全一致，且`q_head_padded >= q_in.size(1)`。
- `k_cache`数据类型必须为 uint8 (torch.byte)。
- `slot_mapping`、`position_ids`数据类型必须为 int64 (torch.long)。
- `cos_sin_cache`必须为 float32，第二维固定等于 64。
- `num_tokens_insert = slot_mapping.size(0)`，必须满足 `num_tokens_insert ≤ num_tokens_full = q_in.size(0)`。
- `q_in`与`kv`数据类型必须保持一致，仅支持 float16（Half）、bfloat16（BFloat16）。
- `eps`必须是大于 0 的浮点数。
- `cache_block_size`必须为正整数，与分页 KV 缓存内存布局匹配。

### 调用示例

```
import torch
import mcoplib.op as op

device = "cuda"

# 参数配置 DeepSeek‑V4典型配置
num_tokens_full = 1024
num_tokens_insert = 512   # 仅前512个token写入k_cache
num_heads_q = 128
q_head_padded = 144       # padding之后Q头数
head_dim = 512
rope_dim = 64
max_pos = 8192
eps = 1e-6
cache_block_size = 16
num_blocks = 1024
block_bytes = cache_block_size * head_dim

# 输入张量
q_in = torch.randn(
    num_tokens_full, num_heads_q, head_dim,
    dtype=torch.bfloat16, device=device
).contiguous()

kv = torch.randn(
    num_tokens_full, head_dim,
    dtype=torch.bfloat16, device=device
).contiguous()

# 输出张量
q_out = torch.empty(
    num_tokens_full, q_head_padded, head_dim,
    dtype=torch.bfloat16, device=device
).contiguous()

k_cache = torch.empty(
    num_blocks, block_bytes,
    dtype=torch.uint8, device=device
)

slot_mapping = torch.randint(
    0, num_blocks * cache_block_size,
    (num_tokens_insert,),
    dtype=torch.long, device=device
)

position_ids = torch.randint(
    0, max_pos,
    (num_tokens_full,),
    dtype=torch.long, device=device
)

cos_sin_cache = torch.randn(
    max_pos, rope_dim,
    dtype=torch.float32, device=device
)

# 调用融合算子
op.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_out(
    q_in=q_in,
    kv=kv,
    q_out=q_out,
    k_cache=k_cache,
    slot_mapping=slot_mapping,
    position_ids=position_ids,
    cos_sin_cache=cos_sin_cache,
    q_head_padded=q_head_padded,
    eps=eps,
    cache_block_size=cache_block_size
)

torch.cuda.synchronize()
print("fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_out computation completed")
print(f"q_in shape: {q_in.shape}")
print(f"q_out shape: {q_out.shape}")
print(f"k_cache shape: {k_cache.shape}")
print(f"slot_mapping shape: {slot_mapping.shape}")
print(f"position_ids shape: {position_ids.shape}")
print(f"cos_sin_cache shape: {cos_sin_cache.shape}")
```
## 77. reshape_and_cache

### 支持的产品型号

- Metax C500/C550/C588/C600 系列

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
## 78. reshape_and_cache_flash

### 支持的产品型号

- Metax C500/C550/C588/C600 系列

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
## 79. concat_and_cache_mla

### 支持的产品型号

- Metax C500/C550/C588/C600 系列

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
## 80. convert_fp8

### 支持的产品型号

- Metax C500/C550/C588/C600 系列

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
