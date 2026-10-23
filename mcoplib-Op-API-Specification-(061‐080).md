## 61. fp32_router_gemm

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

## 算子注册接口

```
ops.def("fp32_router_gemm(Tensor! output, Tensor mat-a, Tensor mat-b) -> ()");
```

## C++ 函数签名

```
void fp32_router_gemm(torch::Tensor& output,
                      torch::Tensor const& mat-a,
                      torch::Tensor const& mat-b);
```

## 功能说明

MoE 路由专用 FP32 矩阵乘 CUDA 算子，用于 token 到专家的路由分数计算。

$$ O = A \cdot B^\top $$

$$ O[i, j] = \sum_{k} A[i, k] \cdot B[j, k] $$

- $A$：`mat_a`，token 输入特征，$[N_{token}, H_{dim}]$
- $B$：`mat_b`，路由权重，$[N_{expert}, H_{dim}]$
- $O$：`output`，路由得分输出，$[N_{token}, N_{expert}]$

## 张量约束

- 维度：`output`、`mat_a`、`mat_b` 全部为 2 维张量
- 形状
	- `mat_a`: 为 $[N_{token}, H_{dim}]$
	- `mat_b`: 为 $[N_{expert}, H_{dim}]$
	- `output`: 为 $[N_{token}, N_{expert}]$
- 内存布局：`output`、`mat_a`、`mat_b` 均要求 contiguous 连续内存
- 设备：全部张量必须为 CUDA 张量，且位于同一张 GPU 设备

## 参数表

| 参数   | 方向 | 形状                        | 布局       | dtype | 说明             |
| ------ | ---- | --------------------------- | ---------- | ----- | ---------------- |
| output | OUT  | $[N_{token}, N_{expert}]$   | contiguous | fp32  | MoE 路由分数矩阵 |
| mat_a  | IN   | $[N_{token}, H_{dim}]$      | contiguous | fp32  | Token 隐藏特征   |
| mat_b  | IN   | $[N_{expert}, H_{dim}]$     | contiguous | fp32  | 路由权重矩阵     |

## Python 调用示例

```python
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
### 层次组织
- vLLM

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

`fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert` 为 DeepSeek-V4 模型专用融合算子，**融合 Q 的 RMS 归一化、Q 侧 RoPE 旋转位置编码、KV 侧 RoPE 旋转、K-Cache 分页缓存插入写入**整套逻辑。将多步 GPU 运算融合为单个 CUDA Kernel，消除中间张量显存读写开销，面向分页 full-cache 推理场景，仅支持 bfloat16 精度。

算子执行逻辑：

1. 对输入 `q` 张量执行 RMS-Norm 归一化，使用 `eps` 做数值稳定防除零；**q 为 in-place 原地修改输出**；
2. 使用 `position_ids` 与预计算 `cos_sin_cache` 对归一化后的 Q 做 RoPE 旋转位置编码；
3. 对输入只读 `kv` 张量执行 KV 分支 RoPE 旋转计算；
4. 根据 `slot_mapping` 分页槽位索引，将旋转后的 K 数据写入分页式 `k_cache` 缓存；
5. 仅 `num_tokens_insert` 数量的 token 执行 cache 插入；`num_tokens_full` 为 q 完整 token 行数，满足 `num_tokens_insert <= num_tokens_full`。

> 说明：`cos_sin_cache` 存储 cos/sin 旋转因子，shape 为 `[max_pos, 64]`；head_dim=512，RoPE 旋转维度取 64。

### 计算公式

**RMS-Norm for Q（原地更新 q）**

$$ \text{rms}[n, h] = \sqrt{\frac{1}{512} \sum_{d=0}^{511} q[n, h, d]^{2} + \epsilon} $$

$$ q'[n, h, d] = \frac{q[n, h, d]}{\text{rms}[n, h]} $$

**RoPE 旋转（Q 分支 & KV 分支共用同一套 cos/sin）**

对位置 $m = \text{posids}[n]$，取 $\cos(\theta), \sin(\theta)$ 来自 $\text{cossincache}[m]$：

$$
\begin{cases}
x'[2i] = x[2i] \cdot \cos\theta - x[2i+1] \cdot \sin\theta \\
x'[2i+1] = x[2i] \cdot \sin\theta + x[2i+1] \cdot \cos\theta
\end{cases}
$$

**分页 K-Cache 写入**

$$ \text{kcache}[\text{blockidx}, \text{offset}, :] = \text{rotatedk} $$

`blockidx`, `offset` 由 `slot_mapping` 解析得到；`cache_block_size` 为每个 cache 块内可存放 token 数量。

### 参数说明

- **q** (torch.Tensor, 入参 / 出参): Q 输入张量，形状 `[N, H, 512]`，bfloat16，CUDA 连续张量；算子内部原地完成 RMS-Norm + RoPE，输出直接覆盖本张量。`N=num_tokens_full` 完整 token 数，`H=num_heads_q` Q 头数，单头维度 512。
- **kv** (torch.Tensor, 入参): KV 输入只读张量，形状 `[N, 512]`，bfloat16，CUDA 连续张量；用于 KV 侧 RoPE 计算，数据来源模型 KV 投影输出。
- **k_cache** (torch.Tensor, 入参 / 出参): 分页 K 缓存张量，bfloat16；shape `[num_blocks, cache_block_size, 512]`，要求第三维内存连续 (stride(2)==1)；存储推理分页 KV 缓存。
- **slot_mapping** (torch.Tensor, 入参): cache 槽位映射索引张量，shape `[num_tokens_insert]`，int64 (long)，CUDA；给出待插入 cache 的 token 对应的分页 slot 编号；约束 `num_tokens_insert <= N`。
- **position_ids** (torch.Tensor, 入参): 序列位置 id 张量，shape `[N]`，int64 (long)，CUDA；每个 token 的序列位置索引，用于 RoPE 查表。
- **cos_sin_cache** (torch.Tensor, 入参): RoPE 预计算 cos/sin 缓存，float32，shape `[max_pos, 64]`，CUDA；第二维固定等于 64。
- **eps** (float, 入参): RMS-norm 数值稳定 epsilon，防止开根号除零，典型取值 $10^{-6}$。
- **cache_block_size** (int, 入参): K-Cache 分页块内 token 容量；k_cache 第二维大小必须等于该数值。

### 返回值

无返回值 (`None`)。

- q：原地输出归一化 + RoPE 之后的 Q 结果；
- k_cache：原地写入经过 RoPE 变换后的 K 缓存数据。

### 约束与调用

- 全部张量必须分配在 CUDA 设备；
- q、kv 必须是内存连续 contiguous；k_cache 要求 `stride(2)==1`；
- q/kv/k_cache 仅支持 bfloat16；cos_sin_cache 仅支持 float32；
- slot_mapping、position_ids 必须为 int64 (long)；
- shape 强制约束：
	1. q: `[num_tokens_full, num_heads_q, 512]` 3 维；
	2. kv: `[num_tokens_full, 512]` 2 维；
	3. k_cache: `[num_blocks, cache_block_size, 512]` 3 维；
	4. cos_sin_cache: `[max_pos, 64]`；
	5. q.size(0) == kv.size(0) == position_ids.size(0) = num_tokens_full；
	6. slot_mapping.size(0) = num_tokens_insert，且 `num_tokens_insert <= num_tokens_full`；
- eps 必须大于 0；cache_block_size 为正整数。

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"

num_tokens_full = 1024
num_tokens_insert = 512
num_heads_q = 128
head_dim = 512
cache_block_size = 256
num_blocks = 2048
max_rope_pos = 8192
eps = 1e-6

q = torch.randn(num_tokens_full, num_heads_q, head_dim,
    dtype=torch.bfloat16, device=device).contiguous()
kv = torch.randn(num_tokens_full, head_dim,
    dtype=torch.bfloat16, device=device).contiguous()
k_cache = torch.empty(num_blocks, cache_block_size, head_dim,
    dtype=torch.bfloat16, device=device)
slot_mapping = torch.randint(0, num_blocks * cache_block_size,
    size=(num_tokens_insert,), dtype=torch.long, device=device)
position_ids = torch.randint(0, max_rope_pos,
    size=(num_tokens_full,), dtype=torch.long, device=device)
cos_sin_cache = torch.randn(max_rope_pos, 64,
    dtype=torch.float32, device=device)

op.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert(
    q=q, kv=kv, k_cache=k_cache, slot_mapping=slot_mapping,
    position_ids=position_ids, cos_sin_cache=cos_sin_cache,
    eps=eps, cache_block_size=cache_block_size)

torch.cuda.synchronize()
print("computation completed")
```

## 63. fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

`fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert` 为 DeepSeek-V4 模型 FP8 推理专用融合算子。融合 **Q 的 RMS 归一化、Q 侧 RoPE 旋转位置编码、Q 动态 FP8-E4M3 量化、KV 侧 RoPE 旋转、K 数据 FP8-E4M3 量化、分页 FP8 K-Cache 缓存插入写入** 整套计算逻辑。

算子执行逻辑：

1. 对只读输入 `q` 张量执行 RMS-Norm 归一化，使用 `eps` 做数值稳定防除零；
2. 使用 `position_ids` 与预计算 `cos_sin_cache` 对归一化后的 Q 做 RoPE 旋转位置编码；
3. 基于 `q_fp8_scale_inv` 将旋转完成的 Q 量化为 FP8-E4M3，输出写入 `q_fp8`；
4. 对只读输入 `kv` 张量执行 KV 分支 RoPE 旋转计算；
5. 基于标量 `fp8_scale` 对旋转后的 K 做 FP8-E4M3 量化；
6. 根据 `slot_mapping` 分页槽位索引，将量化后的 K 数据写入分页式 FP8 `k_cache` 缓存；
7. 仅 `num_tokens_insert` 数量的 token 执行 cache 插入。

### 计算公式

**RMS-Norm for Q**

$$ \text{rms}[n, h] = \sqrt{\frac{1}{512} \sum_{d=0}^{511} q[n, h, d]^{2} + \epsilon} $$

$$ \text{qnorm}[n, h, d] = \frac{q[n, h, d]}{\text{rms}[n, h]} $$

**RoPE 旋转**

对位置 $m = \text{posids}[n]$，取 $\cos(\theta), \sin(\theta)$ 来自 $\text{cossincache}[m]$：

$$
\begin{cases}
x'[2i] = x[2i] \cdot \cos\theta - x[2i+1] \cdot \sin\theta \\
x'[2i+1] = x[2i] \cdot \sin\theta + x[2i+1] \cdot \cos\theta
\end{cases}
$$

**Q 侧 FP8-E4M3 量化**

$q'$ 为经过 RMS-Norm+RoPE 后的 Q 张量，`q_fp8_scale_inv` 为 Q 量化逆缩放标量：

$$ \text{qfp8}[n, h, d] = \text{clamp}\big(\text{round}\big(q'[n, h, d] \cdot \text{qfp8scaleinv}\big), -128, 127\big) $$

**K 侧 FP8-E4M3 量化**

`rotatedk` 为经过 RoPE 旋转后的 K 张量，`fp8_scale` 为 KV 量化缩放标量：

$$ \text{kfp8} = \text{clamp}\big(\text{round}\big(\text{rotatedk} \cdot \text{fp8scale}\big), -128, 127\big) $$

**分页 FP8 K-Cache 写入**

$$ \text{kcache}[\text{blockidx}, \text{offset}, :] = \text{kfp8} $$

### 参数说明

- **q** (torch.Tensor, 入参): Q 输入张量，只读，形状 `[N, H, 512]`，bfloat16。
- **kv** (torch.Tensor, 入参): KV 输入只读张量，形状 `[N, 512]`，bfloat16。
- **q_fp8** (torch.Tensor, 入参 / 出参): Q 输出张量，FP8-E4M3，shape 与 q 完全一致 `[N, H, 512]`。
- **k_cache** (torch.Tensor, 入参 / 出参): 分页 K 缓存张量，FP8-E4M3；shape `[num_blocks, cache_block_size, 512]`。
- **slot_mapping** (torch.Tensor, 入参): cache 槽位映射索引张量，shape `[num_tokens_insert]`，int64。
- **position_ids** (torch.Tensor, 入参): 序列位置 id 张量，shape `[N]`，int64。
- **cos_sin_cache** (torch.Tensor, 入参): RoPE 预计算 cos/sin 缓存，float32，shape `[max_pos, 64]`。
- **fp8_scale** (torch.Tensor, 入参): KV 侧 FP8 量化缩放标量张量，float32，shape `[1]`。
- **q_fp8_scale_inv** (torch.Tensor, 入参): Q 侧 FP8 量化逆缩放标量张量，float32，shape `[1]`。
- **eps** (float, 入参): RMS-norm 数值稳定 epsilon。
- **cache_block_size** (int, 入参): K-Cache 分页块内 token 容量。

### 返回值

无返回值 (`None`)。

### 约束与调用

- 全部张量必须分配在 CUDA 设备；
- q、kv、q_fp8 必须是内存连续 `contiguous`；k_cache 要求 `stride(2)==1`；
- q/kv 仅支持 bfloat16；q_fp8/k_cache 仅支持 `float8_e4m3fn`；cos_sin_cache、fp8_scale、q_fp8_scale_inv 仅支持 float32；
- slot_mapping、position_ids 必须为 int64 (long)；
- shape 强制约束：
	1. q: `[num_tokens_full, num_heads_q, 512]` 3 维；
	2. kv: `[num_tokens_full, 512]` 2 维；
	3. q_fp8 与 q 维度完全一致；
	4. k_cache: `[num_blocks, cache_block_size, 512]` 3 维；
	5. cos_sin_cache: `[max_pos, 64]`；
	6. fp8_scale、q_fp8_scale_inv 为一维标量张量，size(0)=1；
	7. q.size(0) == kv.size(0) == position_ids.size(0) = num_tokens_full；
	8. slot_mapping.size(0) = num_tokens_insert，且 `num_tokens_insert <= num_tokens_full`；
- eps 必须大于 0；cache_block_size 为正整数。

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"

num_tokens_full = 1024
num_tokens_insert = 512
num_heads_q = 128
head_dim = 512
cache_block_size = 256
num_blocks = 2048
max_rope_pos = 8192
eps = 1e-6

q = torch.randn(num_tokens_full, num_heads_q, head_dim,
    dtype=torch.bfloat16, device=device).contiguous()
kv = torch.randn(num_tokens_full, head_dim,
    dtype=torch.bfloat16, device=device).contiguous()
q_fp8 = torch.empty_like(q, dtype=torch.float8_e4m3fn, device=device).contiguous()
k_cache = torch.empty(num_blocks, cache_block_size, head_dim,
    dtype=torch.float8_e4m3fn, device=device)
slot_mapping = torch.randint(0, num_blocks * cache_block_size,
    size=(num_tokens_insert,), dtype=torch.long, device=device)
position_ids = torch.randint(0, max_rope_pos,
    size=(num_tokens_full,), dtype=torch.long, device=device)
cos_sin_cache = torch.randn(max_rope_pos, 64,
    dtype=torch.float32, device=device)
fp8_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
q_fp8_scale_inv = torch.tensor([0.125], dtype=torch.float32, device=device)

op.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert(
    q=q, kv=kv, q_fp8=q_fp8, k_cache=k_cache, slot_mapping=slot_mapping,
    position_ids=position_ids, cos_sin_cache=cos_sin_cache,
    fp8_scale=fp8_scale, q_fp8_scale_inv=q_fp8_scale_inv,
    eps=eps, cache_block_size=cache_block_size)

torch.cuda.synchronize()
print("computation completed")
```

## 64. fused_deepseek_v4_qnorm_rope_kv_rope_insert

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

### 功能描述

该算子是面向 DeepSeek V4（SparseMLA 混合注意力）推理场景的融合算子。DeepSeek V4 采用低秩压缩注意力：每个查询头维度 $D = 512$（前 448 维为位置无关的 latent 分量，尾部 64 维为解耦 RoPE 分量），所有查询头共享同一份压缩 KV 向量。该算子将推理前向中原本分散的四个操作合并为单次 CUDA kernel 执行：

1. **Q-Norm（QK-Norm）**：对 Q 张量的每个注意力头，在完整的 head_dim（512 维）上执行无权重参数的 RMS 归一化，结果原地写回 q；
2. **Q-RoPE**：对归一化后的 Q，仅对尾部 RoPE 维度（第 448 至 511 维，共 64 维）按 `position_ids` 对应的 cos/sin 值执行旋转位置编码；
3. **KV-RoPE**：对压缩 KV 向量 `kv` 的尾部 64 维执行同样的旋转位置编码；
4. **KV-Insert**：将旋转后的 kv 向量按照 `slot_mapping` 写入分页 KV 缓存 `k_cache`。

### 计算公式

符号约定：

- $N$ ：query token 总数；$H$ ：查询头数；$D = 512$ ：单头维度
- $dr = 64$ ：RoPE 尾部维度，旋转作用于第 $L = D - dr = 448$ 维起的尾部
- $Ninsert$ ：实际写入 KV 缓存的 token 数
- $pi = \text{posids}[i]$ ：第 i 个 token 的位置索引
- $thetat$ ：旋转基频率

**第 1 步：Q-Norm（逐头 RMS 归一化，无权重参数）**

$$ \text{rms}[i, h] = \sqrt{\frac{1}{D} \sum_{d=0}^{D-1} q[i, h, d]^{2} + \epsilon} $$

$$ \text{qhat}[i, h, d] = \frac{q[i, h, d]}{\text{rms}[i, h]} $$

**第 2 步：Q-RoPE（尾部 dr 维旋转位置编码，原地写回 q）**

对尾部维度按下标 $t$ 两两配对旋转（cos、sin 值取自 `cos_sin_cache[pi, :]`）：

$$
\begin{cases}
q'[i, h, L+t] = \text{qhat}[i, h, L+t] \cdot \cos(pi \cdot thetat) - \text{qhat}[i, h, L+dr/2+t] \cdot \sin(pi \cdot thetat) \\
q'[i, h, L+dr/2+t] = \text{qhat}[i, h, L+t] \cdot \sin(pi \cdot thetat) + \text{qhat}[i, h, L+dr/2+t] \cdot \cos(pi \cdot thetat)
\end{cases}
$$

$$ q[i, h, d] \leftarrow q'[i, h, d] \quad \text{for} \ d \in [L, D) $$

$$ q[i, h, d] \leftarrow \text{qhat}[i, h, d] \quad \text{for} \ d \in [0, L) $$

**第 3 步：KV-RoPE（压缩 KV 尾部 dr 维旋转）**

$$
\begin{cases}
\text{kvhat}[i, L+t] = \text{kv}[i, L+t] \cdot \cos(pi \cdot thetat) - \text{kv}[i, L+dr/2+t] \cdot \sin(pi \cdot thetat) \\
\text{kvhat}[i, L+dr/2+t] = \text{kv}[i, L+t] \cdot \sin(pi \cdot thetat) + \text{kv}[i, L+dr/2+t] \cdot \cos(pi \cdot thetat)
\end{cases}
$$

**第 4 步：KV-Insert（分页缓存写入，仅 Ninsert 个 token）**

对 $i$ 从 0 到 $Ninsert - 1$，物理槽位 $si = \text{slotmapping}[i]$ 经块大小 $Bc = \text{cacheblocksize}$ 分解：

$$ bi = \lfloor si / Bc \rfloor, \quad oi = si \bmod Bc $$

$$ \text{kcache}[bi, oi \cdot D : (oi + 1) \cdot D] = \text{kvhat}[i, :] $$

### 参数说明

- **q** (torch.Tensor, 入参/出参): 查询张量，形状 [N, H, 512]，bfloat16（或 float16），连续 CUDA 张量。
- **kv** (torch.Tensor, 入参): 压缩 KV 向量张量，形状 [N, 512]，bfloat16（或 float16），连续 CUDA 张量，只读。
- **k_cache** (torch.Tensor, 入参/出参): 分页 KV 缓存张量，形状 [num_blocks, block_stride_elements]。
- **slot_mapping** (torch.Tensor, 入参): 缓存物理槽位映射张量，形状 [Ninsert]，int64，CUDA 张量。
- **position_ids** (torch.Tensor, 入参): 位置索引张量，形状 [N]，int64，CUDA 张量。
- **cos_sin_cache** (torch.Tensor, 入参): 预计算的旋转位置编码表，形状 [max_pos, rope_cache_dim]，float32。
- **eps** (float, 入参): RMS 归一化的数值稳定小量（通常取 1e-6）。
- **cache_block_size** (int, 入参): 分页 KV 缓存的块大小 Bc。

### 返回值

无返回值（None）。Q-Norm/RoPE 结果原地写入入参 `q`，RoPE 后的 KV 向量按 `slot_mapping` 写入 `k_cache`。

### 约束与调用

- 所有张量必须位于 CUDA 设备上；q、kv 必须满足连续内存布局，k_cache 需为 2 维张量。
- q 形状固定为 [N, H, 512]，kv 形状固定为 [N, 512]。
- q/kv/k_cache 数据类型一致：支持 float16、bfloat16；cos_sin_cache 必须为 float32；slot_mapping、position_ids 必须为 int64。
- `eps` 必须为正数。
- `cache_block_size` 必须为正整数，且 k_cache 的块步长满足 `k_cache.stride(0) >= cache_block_size * 512`。
- `slot_mapping.numel()` 决定实际写入缓存的 token 数，槽位取值需在缓存容量范围内且不越界、不冲突。
- `position_ids` 中所有位置必须小于 cos_sin_cache 的第一维长度 max_pos。
- 该算子面向 DeepSeek V4 架构的固定 head_dim=512 设计。

### 调用示例

```python
import torch
import torch.ops._C as ops

device = "cuda"
N = 128
H = 64
D = 512
dr = 64
eps = 1e-6
cache_block_size = 16
num_blocks = 32
block_stride_elements = cache_block_size * D

q = torch.randn(N, H, D, dtype=torch.bfloat16, device=device)
kv = torch.randn(N, D, dtype=torch.bfloat16, device=device)
k_cache = torch.zeros(num_blocks, block_stride_elements, dtype=torch.bfloat16, device=device)

slot_capacity = num_blocks * cache_block_size
N_insert = N
slot_mapping = torch.randperm(slot_capacity, device=device)[:N_insert].to(torch.int64)
position_ids = torch.arange(N, dtype=torch.int64, device=device)
max_pos = 4096
cos_sin_cache = torch.randn(max_pos, 2 * dr, dtype=torch.float32, device=device)

ops.fused_deepseek_v4_qnorm_rope_kv_rope_insert(
    q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache,
    eps, cache_block_size
)
torch.cuda.synchronize()
print("computation completed")
```

## 65. fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

### 功能描述

该算子是 `fused_deepseek_v4_qnorm_rope_kv_rope_insert` 的量化缓存变体。将 KV 缓存以 int8 量化字节形式写入 uint8 分页缓存，并为 Q 输出增加头维 padding 支持。

### 计算公式

符号约定：

- $N$ ：query token 总数；$H$ ：真实查询头数；$Hp$ ：padding 后的 Q 头数
- $D = 512$ ：单头维度；$dr = 64$ ：RoPE 尾部维度；$L = 448$
- $Ninsert$ ：实际写入 KV 缓存的 token 数
- $pi = \text{posids}[i]$ ：第 i 个 token 的位置索引

**第 1 步：Q-Norm（逐头 RMS 归一化，无权重参数）**

$$ \text{rms}[i, h] = \sqrt{\frac{1}{D} \sum_{d=0}^{D-1} \text{qin}[i, h, d]^{2} + \epsilon} $$

$$ \text{qhat}[i, h, d] = \frac{\text{qin}[i, h, d]}{\text{rms}[i, h]} $$

**第 2 步：Q-RoPE（尾部 dr 维旋转位置编码）**

$$
\begin{cases}
q'[i, h, L+t] = \text{qhat}[i, h, L+t] \cdot \cos(pi \cdot thetat) - \text{qhat}[i, h, L+dr/2+t] \cdot \sin(pi \cdot thetat) \\
q'[i, h, L+dr/2+t] = \text{qhat}[i, h, L+t] \cdot \sin(pi \cdot thetat) + \text{qhat}[i, h, L+dr/2+t] \cdot \cos(pi \cdot thetat)
\end{cases}
$$

**第 3 步：Q 输出重组（padded 输出张量）**

$$ \text{qout}[i, h, d] = q'[i, h, d] \quad \text{for} \ 0 \leq h < H, \ d \in [L, D) $$

$$ \text{qout}[i, h, d] = \text{qhat}[i, h, d] \quad \text{for} \ 0 \leq h < H, \ d \in [0, L) $$

$$ \text{qout}[i, h, d] = 0 \quad \text{for} \ H \leq h < Hp $$

**第 4 步：KV-RoPE（压缩 KV 尾部 dr 维旋转）**

$$
\begin{cases}
\text{kvhat}[i, L+t] = \text{kv}[i, L+t] \cdot \cos(pi \cdot thetat) - \text{kv}[i, L+dr/2+t] \cdot \sin(pi \cdot thetat) \\
\text{kvhat}[i, L+dr/2+t] = \text{kv}[i, L+t] \cdot \sin(pi \cdot thetat) + \text{kv}[i, L+dr/2+t] \cdot \cos(pi \cdot thetat)
\end{cases}
$$

**第 5 步：KV 动态量化 + 分页缓存写入（仅 Ninsert 个 token）**

对 i 从 0 到 Ninsert-1，旋转后的 KV 向量逐 token 做对称动态量化：

$$ si = \frac{\max_{d} |\text{kvhat}[i, d]|}{127}, \quad \text{kvtilde}[i, d] = \text{clip}\left( \text{round}\left( \frac{\text{kvhat}[i, d]}{si} \right), -128, 127 \right) $$

物理槽位 $mi = \text{slotmapping}[i]$ 经块大小 $Bc = \text{cacheblocksize}$ 分解：

$$ bi = \lfloor mi / Bc \rfloor, \quad oi = mi \bmod Bc $$

$$ \text{kcache}[bi, oi \cdot D : (oi + 1) \cdot D] = \text{int8bytes}(\text{kvtilde}[i, :]) $$

### 参数说明

- **q_in** (torch.Tensor, 入参): 查询输入张量，形状为 [N, num_heads_q, 512]，bfloat16 或 float16，连续 CUDA 张量，只读。
- **kv** (torch.Tensor, 入参): 压缩 KV 向量张量，形状为 [N, 512]，bfloat16 或 float16，连续 CUDA 张量，只读。
- **k_cache** (torch.Tensor, 入参/出参): 分页量化 KV 缓存张量，形状为 [num_blocks, block_bytes]，uint8。
- **slot_mapping** (torch.Tensor, 入参): 缓存物理槽位映射张量，形状为 [Ninsert]，int64，CUDA 张量。
- **position_ids** (torch.Tensor, 入参): 位置索引张量，形状为 [N]，int64，CUDA 张量。
- **cos_sin_cache** (torch.Tensor, 入参): 预计算的旋转位置编码表，形状固定为 [max_pos, 64]，float32，CUDA 张量。
- **q_head_padded** (int, 入参): 输出 Q 的 padding 头数 Hp，必须满足 `Hp >= num_heads_q`。
- **eps** (float, 入参): RMS 归一化的数值稳定小量。
- **cache_block_size** (int, 入参): 分页缓存的块大小 Bc。

### 返回值

返回 `torch.Tensor`：处理后的 Q 输出张量 `q_out`，形状为 `[N, q_head_padded, 512]`。

### 约束与调用

- 所有张量必须位于 CUDA 设备上。
- q_in 形状固定为 [N, num_heads_q, 512]，kv 形状固定为 [N, 512]。
- k_cache 必须为 uint8 类型的 2 维张量；cos_sin_cache 必须为 float32，形状固定为 [max_pos, 64]；slot_mapping、position_ids 必须为 int64。
- `q_head_padded >= q_in.size(1)`。
- `kv.size(0)` 与 `position_ids.size(0)` 必须等于 `q_in.size(0)`。
- `slot_mapping.size(0) <= N`。
- `eps` 必须为正数；`cache_block_size` 必须为正整数。
- slot_mapping 中各槽位取值需在缓存容量范围内、互不冲突；position_ids 中所有位置必须小于 max_pos。

### 调用示例

```python
import torch
import torch.ops._C as ops

device = "cuda"
N = 128
H = 64
Hp = 72
D = 512
dr = 64
eps = 1e-6
cache_block_size = 16
num_blocks = 32
block_bytes = cache_block_size * D

q_in = torch.randn(N, H, D, dtype=torch.bfloat16, device=device)
kv = torch.randn(N, D, dtype=torch.bfloat16, device=device)
k_cache = torch.zeros(num_blocks, block_bytes, dtype=torch.uint8, device=device)

slot_capacity = num_blocks * cache_block_size
N_insert = N
slot_mapping = torch.randperm(slot_capacity, device=device)[:N_insert].to(torch.int64)
position_ids = torch.arange(N, dtype=torch.int64, device=device)
max_pos = 4096
cos_sin_cache = torch.randn(max_pos, dr, dtype=torch.float32, device=device)

q_out = ops.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
    q_in, kv, k_cache, slot_mapping, position_ids, cos_sin_cache,
    Hp, eps, cache_block_size
)
torch.cuda.synchronize()
print(f"q_out shape: {q_out.shape}")
print(f"Padding heads all zero: {bool((q_out[:, H:, :] == 0).all())}")
```

## 66. gptq_gemm

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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

`gptq_gemm` 算子实现 GPTQ 量化矩阵乘法。

- 计算公式：

$$ C = A \times \text{Dequant}(B_q, \text{scales}, \text{zeros}, g_{idx}) $$

其中：

- $A$ 是输入激活张量 (`a`)
- $B_q$ 是压缩存储的量化权重 (`b_q_weight`)
- $\text{Dequant}$ 是基于 `scales`、`zeros`、`bit` 和 `group_size` 的反量化过程
- `perm_space` 和 `temp_space` 用于存储计算过程中的中间状态

**主要功能包括：**

- 支持 2-bit, 3-bit, 4-bit, 8-bit 量化权重计算。
- 支持 GPTQ 组量化及 Act-Order 特性。
- 通过预分配显存接口减少运行时开销。
- 自动处理 FP16/BF16 输入数据类型。

### 参数说明

- **a** (torch.Tensor, 入参): 输入激活张量，形状为 `[m, k]`，数据类型为 float16 或 bfloat16
- **b_q_weight** (torch.Tensor, 入参): 量化权重张量，形状为 `[k_packed, n]`，数据类型为 int32
- **b_gptq_qzeros** (torch.Tensor, 入参): 量化零点张量，用于反量化
- **b_gptq_scales** (torch.Tensor, 入参): 量化缩放因子张量
- **b_g_idx** (torch.Tensor, 入参): 分组索引张量，形状为 `[k]`，数据类型为 int32
- **use_exllama** (bool, 入参): 是否启用 ExLlama 优化内核
- **bit** (int, 入参): 量化位数，支持 2, 3, 4, 8
- **group_size** (int, 入参): 量化分组大小
- **perm_space** (torch.Tensor, 入参): 预分配的重排索引缓冲区，形状至少为 `[n]`
- **temp_space** (torch.Tensor, 入参): 预分配的临时计算缓冲区
- **is_bf16** (bool, 入参): 输入张量 `a` 是否为 bfloat16 类型

### 返回值

返回计算结果张量，形状为 `[m, n]`，数据类型与输入 `a` 相同

### 约束与调用

- 所有输入张量必须位于 CUDA 设备上
- `perm_space` 和 `temp_space` 必须预先分配且大小足够
- `b_q_weight` 的行数必须符合打包规则 `k * bit / 32`
- 输入 `a` 的最后一维必须与权重逻辑维度 `k` 一致
- 内存布局要求：输入张量必须是连续存储的

### 调用示例

```Python
import torch
import mcoplib._C
SEED = 0
DEVICE = "cuda"
BITS = 4
GROUPSIZE = 128
M = 128
K = 1024
N = 4096
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
PACK_FACTOR = 32 // BITS
K_PACKED = K // PACK_FACTOR
NUM_GROUPS = (K + GROUPSIZE - 1) // GROUPSIZE
a = torch.randn(M, K, dtype=torch.float16)
b_q_weight = torch.randint(-2000000000, 2000000000, (K_PACKED, N), dtype=torch.int32)
b_gptq_scales = torch.ones(NUM_GROUPS, N, dtype=torch.float16)
b_gptq_qzeros = torch.randint(0, 2000000000, (NUM_GROUPS, N // PACK_FACTOR), dtype=torch.int32)
b_g_idx = torch.arange(K, dtype=torch.int32) // GROUPSIZE
use_exllama = False
is_bf16 = (a.dtype == torch.bfloat16)
perm_space = torch.empty((N,), dtype=torch.int32, device=DEVICE)
temp_space = torch.empty((M, N), dtype=torch.float16, device=DEVICE)
if torch.cuda.is_available():
    torch.cuda.synchronize()
output = torch.ops._C.gptq_gemm(
    a, b_q_weight, b_gptq_qzeros, b_gptq_scales, b_g_idx,
    use_exllama, BITS, GROUPSIZE, perm_space, temp_space, is_bf16)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print(f"执行成功。Output Shape: {output.shape}")
```

## 67. gptq_shuffle

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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

gptq_shuffle 算子用于对 GPTQ 量化后的权重张量进行重排（Shuffle），以适配 ExLlama 等高性能推理内核的内存布局要求。

- 处理逻辑：
	算子接收打包的权重矩阵和排列索引，根据指定的量化位数（bit）重新组织数据。
	逻辑上的权重维度计算如下：

$$ \text{Height} = \text{q-weight-size}(0) \times \frac{32}{\text{bit}} $$

$$ \text{Width} = \text{q-weight-size}(1) $$

    算子利用 q_perm 映射行索引，调整内部数据块的顺序。

**主要功能包括：**

- 对 FP16/BF16 模型经 GPTQ 量化后的 INT32 打包权重进行预处理。
- 支持指定量化位数（如 4-bit），兼容 ExLlama 内核格式。
- 处理带有 `act-order`（Activation Order）特性的模型权重重排。

### 参数说明

- **q_weight** (torch.Tensor, 入参/出参): 量化后的权重张量，通常为 `int32` 类型。形状为 `[in_features // (32/bit), out_features]`
- **q_perm** (torch.Tensor, 入参): 排列索引张量，通常为 `int16` 或 `int32` 类型。形状为 `[in_features]`
- **bit** (int, 入参): 量化位数，通常为 4

### 返回值

无返回值，操作直接作用于输入张量或底层状态

### 约束与调用

- 输入张量 `q_weight` 和 `q_perm` 必须位于 CUDA 设备上
- `q_weight` 的数据类型通常应为 `torch.int32`
- `bit` 参数必须与权重打包时的配置一致
- `q_perm` 的长度必须匹配模型逻辑上的输入特征维度
- 内存布局要求：输入张量建议是连续存储的

### 调用示例

```Python
import torch
import mcoplib._C
SEED = 0
DEVICE = "cuda"
BITS = 4
IN_FEATURES = 1024
OUT_FEATURES = 4096
PACK_FACTOR = 32 // BITS
PACKED_ROWS = IN_FEATURES // PACK_FACTOR
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
q_weight = torch.randint(low=-2147483648, high=2147483647,
    size=(PACKED_ROWS, OUT_FEATURES), dtype=torch.int32)
q_perm = torch.randperm(IN_FEATURES, dtype=torch.int32)
print(f"Running gptq_shuffle...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.gptq_shuffle(q_weight, q_perm, BITS)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
```

## 68. static_scaled_fp8_quant

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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

static_scaled_fp8_quant 算子实现基于静态缩放因子的 FP8 量化功能。

- 计算公式：

$$ \text{output} = \text{cast}_{\text{fp8}}(\text{input} \cdot \text{scale}) $$

其中：

- `input` 是输入的高精度张量
- `scale` 是用户提供的静态标量缩放因子
- `cast_fp8` 表示将结果截断并转换为目标 FP8 数据类型

**主要功能包括：**

- 利用预设的静态缩放因子执行高效的 FP8 量化。
- 支持将结果直接写入预分配的 `output` 张量。
- 适用于输入张量维度为 2D 的场景。

### 参数说明

- **output** (torch.Tensor, 出参): 输出张量，存储量化后的 FP8 数据
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[rows, cols]`
- **scale** (torch.Tensor, 入参): 静态缩放因子张量，必须包含单个元素

### 返回值

无返回值，计算结果直接写入输出张量 output 中

### 约束与调用

- 所有输入张量必须位于 CUDA 设备上
- 输入 `input` 必须是 2 维张量
- `scale` 张量的元素个数必须为 1
- `output` 张量的数据类型必须符合当前平台的 FP8 标准
- 内存布局要求：建议输入张量是连续存储的

### 调用示例

```Python
import torch
import mcoplib._C
SEED = 0
DEVICE = "cuda"
INPUT_DTYPE = torch.float16
OUTPUT_DTYPE = torch.float8_e4m3fn
ROWS = 128
COLS = 128
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
input_tensor = torch.randn(ROWS, COLS, dtype=INPUT_DTYPE)
scale = torch.tensor([1.0], dtype=torch.float32)
output_tensor = torch.empty_like(input_tensor, dtype=OUTPUT_DTYPE)
print(f"Running static_scaled_fp8_quant...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.static_scaled_fp8_quant(output_tensor, input_tensor, scale)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output type: {output_tensor.dtype}")
```

## 69. dynamic_scaled_fp8_quant

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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

dynamic_scaled_fp8_quant 算子实现基于动态缩放因子的张量级（Per-Tensor）FP8 量化。

- 计算公式：
	1. 计算全局缩放因子：

$$ \text{scale} = \frac{\max(|\text{input}|)}{\text{FP8MAX}} $$

	2. 执行量化：

$$ \text{out} = \text{cast}_{\text{fp8}}\left(\frac{\text{input}}{\text{scale}}\right) $$

其中：

- `input` 是输入的高精度张量
- `FP8MAX` 是目标 FP8 类型可表示的最大浮点数值
- `scale` 是计算得到的标量缩放因子
- `out` 是量化后的 FP8 结果

**主要功能包括：**

- 动态计算输入张量的全局最大绝对值。
- 计算并输出用于反量化的缩放因子 `scale`。
- 将输入数据量化为 FP8 格式。

### 参数说明

- **out** (torch.Tensor, 出参): 输出张量，存储量化后的 FP8 数据
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[..., hidden_size]`
- **scale** (torch.Tensor, 出参): 缩放因子张量，形状为 `[1]`，数据类型必须为 float32

### 返回值

无返回值，计算结果直接写入 `out` 和 `scale` 张量中

### 约束与调用

- 所有输入张量必须位于 CUDA 设备上
- 输入 `input` 和输出 `out` 的最后一维必须是连续的
- `scale` 张量必须预分配
- 算子内部会异步调用 `cudaMemset` 初始化 `scale`

### 调用示例

```Python
import torch
import mcoplib._C
SEED = 0
DEVICE = "cuda"
INPUT_DTYPE = torch.float16
OUTPUT_DTYPE = torch.float8_e4m3fn
BATCH = 16
SEQ_LEN = 128
HIDDEN_SIZE = 1024
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
input_tensor = torch.randn(BATCH, SEQ_LEN, HIDDEN_SIZE, dtype=INPUT_DTYPE)
output_tensor = torch.empty_like(input_tensor, dtype=OUTPUT_DTYPE)
scale = torch.zeros(1, dtype=torch.float32)
print(f"Running dynamic_scaled_fp8_quant...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.dynamic_scaled_fp8_quant(output_tensor, input_tensor, scale)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Calculated Scale: {scale.item()}")
```

## 70. dynamic_per_token_scaled_fp8_quant

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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

`dynamic_per_token_scaled_fp8_quant` 算子实现基于 Token 粒度（Per-Token）的动态 FP8 量化。

- 计算公式：
	对于输入张量 $X$ 的第 $i$ 行（Token）：
	1. 计算行最大绝对值：

$$ m[i] = \max_{j}(|X[i, j]|) $$

	2. 应用上限截断（如果提供了 scale_ub）：

$$ s'[i] = \min(m[i], \text{scale-ub}) \quad \text{if scale-ub is provided} $$

$$ s'[i] = m[i] \quad \text{otherwise} $$

	3. 计算缩放因子（确保数值稳定性）：

$$ \text{scale}[i] = \max\left(\frac{s'[i]}{\text{FP8MAX}}, \epsilon\right) $$

	4. 执行量化：

$$ \text{out}[i, j] = \text{cast}_{\text{fp8}}\left(\frac{X[i, j]}{\text{scale}[i]}\right) $$

其中：

- `FP8MAX` 是目标 FP8 类型的最大表示值
- `epsilon` 是最小缩放因子，防止除零

**主要功能包括：**

- 逐行归约：利用 BlockReduce 高效并行计算每一行的最大值。
- 动态缩放：为每个 Token 生成独立的 Scale，并写入 `scales` 张量。
- FP8 转换：利用计算出的 Scale 将高精度数据转换为 FP8。

### 参数说明

- **out** (torch.Tensor, 出参): 输出张量，存储量化后的 FP8 数据
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[num_tokens, hidden_size]`
- **scales** (torch.Tensor, 出参): 缩放因子张量，形状为 `[num_tokens, 1]`
- **scale_ub** (Optional[torch.Tensor], 入参): 可选的标量张量，指定缩放因子的上限值

### 返回值

无返回值，计算结果直接写入 `out` 和 `scales` 张量中

### 约束与调用

- 所有输入张量必须位于 CUDA 设备上
- 输入 `input` 和输出 `out` 的最后一维必须是连续的
- `scales` 张量的第一维必须等于 `input` 的 Token 数量
- `input` 必须至少包含 2 个维度
- 内存布局要求：建议输入张量是行优先存储的

### 调用示例

```Python
import torch
import mcoplib._C
SEED = 0
DEVICE = "cuda"
INPUT_DTYPE = torch.float16
OUTPUT_DTYPE = torch.float8_e4m3fn
NUM_TOKENS = 128
HIDDEN_SIZE = 4096
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
input_tensor = torch.randn(NUM_TOKENS, HIDDEN_SIZE, dtype=INPUT_DTYPE)
output_tensor = torch.empty_like(input_tensor, dtype=OUTPUT_DTYPE)
scales = torch.empty((NUM_TOKENS, 1), dtype=torch.float32)
scale_ub = None
print(f"Running dynamic_per_token_scaled_fp8_quant...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.dynamic_per_token_scaled_fp8_quant(
    output_tensor, input_tensor, scales, scale_ub)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output type: {output_tensor.dtype}")
print(f"Scales shape: {scales.shape}")
```

## 71. static_scaled_int8_quant

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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

static_scaled_int8_quant 算子实现静态缩放的 INT8 量化。

- 计算公式：

$$ \text{out} = \text{clamp}\left(\text{round}\left(\frac{\text{input}}{\text{scale}}\right) + \text{azp}, -128, 127\right) $$

其中：

- `input` 是输入张量
- `scale` 是静态缩放因子
- `azp` 是非对称零点（可选标量）

### 参数说明

- **out** (torch.Tensor, 出参): 输出张量，存储量化后的 INT8 数据
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[..., hidden_size]`
- **scale** (torch.Tensor, 入参): 静态缩放因子张量，必须包含单个元素
- **azp** (Optional[torch.Tensor], 入参): 可选的零点张量

### 返回值

无返回值，计算结果直接写入输出张量 `out` 中

### 约束与调用

- 所有输入张量必须位于 CUDA 设备上
- 输入 `input` 和输出 `out` 必须是连续存储的
- `scale` 和 `azp`（如果提供）必须是标量

### 调用示例

```Python
import torch
import mcoplib._C
SEED = 0
DEVICE = "cuda"
INPUT_DTYPE = torch.float16
OUTPUT_DTYPE = torch.int8
BATCH = 16
SEQ_LEN = 128
HIDDEN_SIZE = 1024
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
input_tensor = torch.randn(BATCH, SEQ_LEN, HIDDEN_SIZE, dtype=INPUT_DTYPE)
output_tensor = torch.empty_like(input_tensor, dtype=OUTPUT_DTYPE)
scale = torch.tensor([0.005], dtype=torch.float32)
azp = torch.tensor([10], dtype=torch.int32)
print(f"Running static_scaled_int8_quant...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.static_scaled_int8_quant(output_tensor, input_tensor, scale, azp)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
```

## 72. dynamic_scaled_int8_quant

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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

dynamic_scaled_int8_quant 算子实现动态缩放的 INT8 量化。

- 计算公式：
	1. 计算缩放因子（对称）：

$$ \text{scale} = \frac{\max(|\text{input}|)}{127.0} $$

	2. 计算零点（非对称）：

$$ \text{minval} = \min(\text{input}), \quad \text{maxval} = \max(\text{input}) $$

$$ \text{scale} = \frac{\text{maxval} - \text{minval}}{255.0} $$

$$ \text{azp} = \text{round}\left(-128 - \frac{\text{minval}}{\text{scale}}\right) $$

	3. 执行量化：

$$ \text{out} = \text{clamp}\left(\text{round}\left(\frac{\text{input}}{\text{scale}}\right) + \text{azp}, -128, 127\right) $$

### 参数说明

- **out** (torch.Tensor, 出参): 输出张量，存储量化后的 INT8 数据
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[..., hidden_size]`
- **scales** (torch.Tensor, 出参): 缩放因子张量
- **azp** (Optional[torch.Tensor], 出参): 可选的零点张量

### 返回值

无返回值，计算结果直接写入 `out`, `scales` 和 `azp` 张量中

### 约束与调用

- 所有输入张量必须位于 CUDA 设备上
- 输入 `input`、输出 `out`、`scales` 和 `azp` 必须是连续存储的
- `scales` 和 `azp` 的形状必须匹配归约后的维度

### 调用示例

```Python
import torch
import mcoplib._C
SEED = 0
DEVICE = "cuda"
INPUT_DTYPE = torch.float16
OUTPUT_DTYPE = torch.int8
NUM_TOKENS = 128
HIDDEN_SIZE = 1024
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
input_tensor = torch.randn(NUM_TOKENS, HIDDEN_SIZE, dtype=INPUT_DTYPE)
output_tensor = torch.empty_like(input_tensor, dtype=OUTPUT_DTYPE)
scales = torch.empty((NUM_TOKENS, 1), dtype=torch.float32)
azp = None
print(f"Running dynamic_scaled_int8_quant...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.dynamic_scaled_int8_quant(output_tensor, input_tensor, scales, azp)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Scales shape: {scales.shape}")
```

## 73. selective_scan_fwd

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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

selective_scan_fwd 算子实现选择性状态空间模型（Selective State Space Model, SSM）的前向扫描计算。

- 计算公式：
	对于序列中的每个时间步 $t$：
	1. 参数离散化：

$$ \Delta[t] = \text{softplus}(\text{delta}[t] + \text{delta-bias}) \quad (\text{若 delta-softplus=True}) $$

$$ \bar{A}[t] = \exp(\Delta[t] \cdot A) $$

$$ \bar{B}[t] = \Delta[t] \cdot B[t] $$

	2. 状态更新（扫描）：

$$ h[t] = \bar{A}[t] \cdot h[t-1] + \bar{B}[t] \cdot u[t] $$

	3. 输出计算：

$$ y[t] = C[t] \cdot h[t] + D \cdot u[t] $$

	4. 门控输出（若提供 z）：

$$ \text{out}[t] = y[t] \cdot \text{SiLU}(z[t]) = y[t] \cdot (z[t] \cdot \sigma(z[t])) $$

**主要功能包括：**

- 高效并行扫描。
- 内存优化（In-place）：非门控输出 $y[t]$ 写入 `delta` 张量，门控输出写入 `z` 张量。
- 变长序列支持：通过 `query_start_loc` 支持 Packed Sequence。
- 推理缓存支持：结合 `ssm_states` 和 `cache_indices`，支持自回归生成过程中的状态缓存管理。

### 参数说明

- **u** (torch.Tensor, 入参): 输入信号张量
- **delta** (torch.Tensor, 入参/出参): 时间步长参数张量
- **A** (torch.Tensor, 入参): 状态转移矩阵参数
- **B** (torch.Tensor, 入参): 输入投影参数
- **C** (torch.Tensor, 入参): 输出投影参数
- **D_** (Optional[torch.Tensor], 入参): 输入跳跃连接参数
- **z_** (Optional[torch.Tensor], 入参/出参): 门控分支张量
- **delta_bias_** (Optional[torch.Tensor], 入参): `delta` 的偏置项
- **delta_softplus** (bool, 入参): 是否对 `delta` 应用 Softplus 激活
- **query_start_loc** (Optional[torch.Tensor], 入参): 变长序列模式下，存储每个序列起始位置的索引
- **cache_indices** (Optional[torch.Tensor], 入参): 缓存索引
- **has_initial_state** (Optional[torch.Tensor], 入参): 指示每个样本是否有初始状态
- **ssm_states** (torch.Tensor, 入参/出参): SSM 递归状态张量
- **pad_slot_id** (int, 入参): 填充槽位 ID

### 返回值

无返回值。计算结果原地更新到 `delta`、`z` 和 `ssm_states` 中。

### 约束与调用

- 所有输入张量必须位于 CUDA 设备上。
- `dstate` (状态维度) 必须小于等于 256。
- `u` 和 `delta` 的最后一维 Stride 必须为 1。
- 支持的数据类型：`u`, `delta`, `z`, `B`, `C` 支持 `float`, `half`, `bfloat16`；`A` 必须为 `float`。

### 调用示例

```Python
import torch
import mcoplib._C
BATCH = 2
DIM = 64
SEQLEN = 128
DSTATE = 16
N_GROUPS = 1
DEVICE = "cuda"
DTYPE = torch.bfloat16
torch.set_default_device(DEVICE)
torch.manual_seed(0)
u = torch.randn(BATCH, DIM, SEQLEN, dtype=DTYPE)
delta = torch.randn(BATCH, DIM, SEQLEN, dtype=DTYPE)
A = -torch.rand(DIM, DSTATE, dtype=torch.float32)
B = torch.randn(BATCH, N_GROUPS, DSTATE, SEQLEN, dtype=DTYPE)
C = torch.randn(BATCH, N_GROUPS, DSTATE, SEQLEN, dtype=DTYPE)
ssm_states = torch.zeros(BATCH, DIM, DSTATE, dtype=DTYPE)
D = torch.randn(DIM, dtype=torch.float32)
z = torch.randn(BATCH, DIM, SEQLEN, dtype=DTYPE)
delta_bias = torch.randn(DIM, dtype=torch.float32)
delta_softplus = True
pad_slot_id = -1
query_start_loc = None
cache_indices = None
has_initial_state = None
print("Running selective_scan_fwd...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.selective_scan_fwd(
    u, delta, A, B, C, D, z, delta_bias, delta_softplus,
    query_start_loc, cache_indices, has_initial_state,
    ssm_states, pad_slot_id)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Mean (in z): {z.mean().item():.4f}")
print(f"Final State Mean: {ssm_states.mean().item():.4f}")
```

## 74. swap_blocks

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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

swap_blocks 算子用于在 KV Cache 中高效地复制或交换内存块。

- 操作逻辑：
	算子接收源张量 src、目标张量 dst 以及一个映射表 block_mapping。
	对于 block_mapping 中的每一对索引 $(s[i], d[i])$，算子将 src 中索引为 $s[i]$ 的块的全部内容复制到 dst 中索引为 $d[i]$ 的块位置。

$$ \forall i, \quad \text{dst}[d[i]] \leftarrow \text{src}[s[i]] $$

### 参数说明

- **src** (torch.Tensor, 入参): 源 KV Cache 张量
- **dst** (torch.Tensor, 出参): 目标 KV Cache 张量
- **block_mapping** (torch.Tensor, 入参): 块索引映射张量，形状为 `[num_pairs, 2]`

### 返回值

无返回值，操作结果直接写入 `dst` 张量中

### 约束与调用

- `src` 和 `dst` 的除第一维（Block 维度）以外的其他维度必须完全一致
- `src` 和 `dst` 的数据类型必须一致
- `block_mapping` 必须位于能够被算子访问的设备上
- 映射中的索引值不得超出 `src` 或 `dst` 的有效 Block 数量范围

### 调用示例

```Python
import torch
import mcoplib._C
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
NUM_BLOCKS = 16
BLOCK_SIZE = 16
NUM_KV_HEADS = 8
HEAD_SIZE = 128
element_size = torch.tensor([], dtype=DTYPE).element_size()
X = 16 // element_size
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
cache_shape = (NUM_BLOCKS, NUM_KV_HEADS, HEAD_SIZE // X, BLOCK_SIZE, X)
src_cache = torch.randn(cache_shape, dtype=DTYPE)
dst_cache = torch.zeros(cache_shape, dtype=DTYPE)
mapping_data = torch.tensor([[0, 5], [2, 1]], dtype=torch.int64, device="cpu")
print(f"Running swap_blocks...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C_cache_ops.swap_blocks(src_cache, dst_cache, mapping_data)
if torch.cuda.is_available():
    torch.cuda.synchronize()
diff_0_5 = (src_cache[0] - dst_cache[5]).abs().sum()
diff_2_1 = (src_cache[2] - dst_cache[1]).abs().sum()
print("执行成功。")
print(f"Diff (Src[0]->Dst[5]): {diff_0_5.item()}")
print(f"Diff (Src[2]->Dst[1]): {diff_2_1.item()}")
```

## 75. copy_blocks

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```python
def copy_blocks(
    key_caches: List[torch.Tensor],
    value_caches: List[torch.Tensor],
    block_mapping: torch.Tensor
) -> None:
    pass
```

### 功能描述

`copy_blocks` 算子用于在 KV Cache 中跨层批量复制内存块（Block）。

- 操作逻辑：
	对于每一层 layer_idx，以及映射表中的每一对索引 (src, dst)，算子将源块的内容完全覆盖复制到目标块。
	数学表达如下：

$$ \forall l \in [0, \text{num-layers}), \quad \forall (s, d) \in \text{block-mapping}: $$

$$ \text{key-caches}[l][d] \leftarrow \text{key-caches}[l][s] $$

$$ \text{value-caches}[l][d] \leftarrow \text{value-caches}[l][s] $$

### 参数说明

- **key_caches** (List[torch.Tensor], 入参): 包含每一层 Key Cache 的列表
- **value_caches** (List[torch.Tensor], 入参): 包含每一层 Value Cache 的列表
- **block_mapping** (torch.Tensor, 入参): 块索引映射张量，形状为 `[num_pairs, 2]`，数据类型必须为 `int64`

### 返回值

无返回值。操作结果直接原地修改 `key_caches` 和 `value_caches` 中指定的目标块内存。

### 约束与调用

- 设备一致性：`key_caches`、`value_caches` 和 `block_mapping` 中的所有 Tensor 必须位于相同的 CUDA 设备上。
- 层数匹配：`key_caches` 和 `value_caches` 的列表长度必须相等。
- 内存布局：所有层的 Tensor 必须具有相同的 Block Size 和内存布局。
- 映射表位置：`block_mapping` 必须位于 GPU 显存中。

### 调用示例

```Python
import torch
import mcoplib._C
NUM_LAYERS = 2
NUM_BLOCKS = 16
BLOCK_SIZE = 16
NUM_KV_HEADS = 8
HEAD_SIZE = 128
DEVICE = "cuda"
DTYPE = torch.float16
torch.set_default_device(DEVICE)
torch.manual_seed(0)
element_size = torch.tensor([], dtype=DTYPE).element_size()
X = 16 // element_size
cache_shape = (NUM_BLOCKS, NUM_KV_HEADS, HEAD_SIZE // X, BLOCK_SIZE, X)
key_caches = [torch.randn(cache_shape, dtype=DTYPE) for _ in range(NUM_LAYERS)]
value_caches = [torch.randn(cache_shape, dtype=DTYPE) for _ in range(NUM_LAYERS)]
block_mapping = torch.tensor([[0, 5], [2, 1]], dtype=torch.int64)
src_key_backup = key_caches[0][0].clone()
src_val_backup = value_caches[0][2].clone()
print("Running copy_blocks...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C_cache_ops.copy_blocks(key_caches, value_caches, block_mapping)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
diff_key = (key_caches[0][5] - src_key_backup).abs().sum()
diff_val = (value_caches[0][1] - src_val_backup).abs().sum()
print(f"Key Copy Diff (L0, 0->5): {diff_key.item():.4f}")
print(f"Val Copy Diff (L0, 2->1): {diff_val.item():.4f}")
```

## 76. fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_out

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

`fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_out` 是面向 DeepSeek-V4 模型推理的 CUDA 多阶段融合算子。算子在同一个 GPU kernel 内部完成 **Q 头 RMS 归一化、Q 的 RoPE 旋转位置编码、Q 头 padding 填充输出、K 分量 RoPE 旋转、K 动态量化、分页 KV-Cache 写入** 整套流水线。

- 计算公式

1. Q 分支 RMS-Norm

$$ \text{sumsq}[n, h] = \sum_{d=0}^{511} \text{qin}[n, h, d]^2 $$

$$ \text{rms}[n, h] = \sqrt{\frac{\text{sumsq}[n, h]}{512} + \epsilon} $$

$$ \text{qnorm}[n, h, d] = \frac{\text{qin}[n, h, d]}{\text{rms}[n, h]} $$

2. Q/K RoPE 旋转，单头维度前 64 维执行旋转

$$
\begin{cases}
x'[2i] = x[2i] \cdot \cos(\theta_i \cdot pos) - x[2i+1] \cdot \sin(\theta_i \cdot pos) \\
x'[2i+1] = x[2i] \cdot \sin(\theta_i \cdot pos) + x[2i+1] \cdot \cos(\theta_i \cdot pos)
\end{cases}
$$

3. K 分支：对 `kv[n, :]` 取 K 分量做 RoPE，之后动态量化

$$ \text{krot} = \text{RoPE}(\text{kv}[n, :], \text{posids}[n], \text{cossincache}) $$

$$ \text{scale}[n] = \max_{d} |\text{krot}[n, d]| / 127 $$

$$ \text{kquant}[n, d] = \text{clamp}(\text{round}(\text{krot}[n, d] / \text{scale}[n]), -128, 127) $$

4. 分页缓存写入

### 参数说明

- **q_in** (torch.Tensor, 入参): Q 输入张量，形状 `[num_tokens_full, num_heads_q, 512]`，bfloat16/float16，CUDA 连续张量。
- **kv** (torch.Tensor, 入参): KV 复合输入张量，形状 `[num_tokens_full, 512]`，与 q_in dtype 保持一致，CUDA 连续只读张量。
- **q_out** (torch.Tensor, 入参 / 出参): Q 输出张量，形状 `[num_tokens_full, q_head_padded, 512]`，dtype 与 q_in 相同。
- **k_cache** (torch.Tensor, 入参 / 出参): 分页 K 缓存，uint8 (byte) 类型，2 维 `[num_blocks, block_bytes]`。
- **slot_mapping** (torch.Tensor, 入参): 缓存槽位映射表，形状 `[num_tokens_insert]`，int64 (long)。
- **position_ids** (torch.Tensor, 入参): token 位置索引，形状 `[num_tokens_full]`，int64 (long)。
- **cos_sin_cache** (torch.Tensor, 入参): RoPE 预计算 cos/sin 缓存，形状 `[max_pos, 64]`，float32。
- **q_head_padded** (int, 入参): Q 输出 padding 之后的头数。
- **eps** (float, 入参): RMS 归一化数值稳定小量。
- **cache_block_size** (int, 入参): 分页缓存每个 block 的 entry 容量。

### 返回值

无返回值。Q 处理结果直接写入 `q_out`；K 量化结果直接写入 `k_cache` 分页缓存。

### 约束与调用

- 全部张量必须部署在 CUDA 设备；`q_in`、`kv`、`q_out` 必须是内存连续 contiguous。
- `q_in` shape 固定 `[N, num_heads_q, 512]`；`kv` shape 固定 `[N, 512]`。
- `q_out` shape 必须为 `[N, q_head_padded, 512]`，dtype 和设备与 `q_in` 完全一致，且 `q_head_padded >= q_in.size(1)`。
- `k_cache` 数据类型必须为 uint8 (torch.byte)。
- `slot_mapping`、`position_ids` 数据类型必须为 int64 (torch.long)。
- `cos_sin_cache` 必须为 float32，第二维固定等于 64。
- `num_tokens_insert = slot_mapping.size(0)`，必须满足 `num_tokens_insert <= num_tokens_full = q_in.size(0)`。
- `q_in` 与 `kv` 数据类型必须保持一致。
- `eps` 必须是大于 0 的浮点数。
- `cache_block_size` 必须为正整数。

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"

num_tokens_full = 1024
num_tokens_insert = 512
num_heads_q = 128
q_head_padded = 144
head_dim = 512
rope_dim = 64
max_pos = 8192
eps = 1e-6
cache_block_size = 16
num_blocks = 1024
block_bytes = cache_block_size * head_dim

q_in = torch.randn(num_tokens_full, num_heads_q, head_dim,
    dtype=torch.bfloat16, device=device).contiguous()
kv = torch.randn(num_tokens_full, head_dim,
    dtype=torch.bfloat16, device=device).contiguous()
q_out = torch.empty(num_tokens_full, q_head_padded, head_dim,
    dtype=torch.bfloat16, device=device).contiguous()
k_cache = torch.empty(num_blocks, block_bytes, dtype=torch.uint8, device=device)
slot_mapping = torch.randint(0, num_blocks * cache_block_size,
    (num_tokens_insert,), dtype=torch.long, device=device)
position_ids = torch.randint(0, max_pos,
    (num_tokens_full,), dtype=torch.long, device=device)
cos_sin_cache = torch.randn(max_pos, rope_dim,
    dtype=torch.float32, device=device)

op.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_out(
    q_in=q_in, kv=kv, q_out=q_out, k_cache=k_cache,
    slot_mapping=slot_mapping, position_ids=position_ids,
    cos_sin_cache=cos_sin_cache, q_head_padded=q_head_padded,
    eps=eps, cache_block_size=cache_block_size)

torch.cuda.synchronize()
print("computation completed")
```

## 77. reshape_and_cache

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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

reshape_and_cache 算子用于将输入的键（Key）和值（Value）张量重塑并存储到分页 KV 缓存（Paged KV Cache）中。

- 映射逻辑与公式：
	1. 计算物理坐标：

$$ \text{slot-idx} = M[t] $$

$$ b = \lfloor \text{slot-idx} / \text{block-size} \rfloor $$

$$ o = \text{slot-idx} \bmod \text{block-size} $$

	2. Key Cache 写入：

$$ KC[b, h, \lfloor d/x \rfloor, o, d \bmod x] = K[t, h, d] $$

	3. Value Cache 写入：

$$ VC[b, h, d, o] = V[t, h, d] $$

### 参数说明

- **key** (torch.Tensor, 入参): 输入键张量，形状为 `[num_tokens, num_heads, head_size]`
- **value** (torch.Tensor, 入参): 输入值张量，形状为 `[num_tokens, num_heads, head_size]`
- **key_cache** (torch.Tensor, 出参): 分页键缓存
- **value_cache** (torch.Tensor, 出参): 分页值缓存
- **slot_mapping** (torch.Tensor, 入参): 槽位映射张量，形状为 `[num_tokens]`
- **kv_cache_dtype** (str, 入参): KV 缓存的数据类型字符串
- **k_scale** (torch.Tensor, 入参): 键的缩放因子
- **v_scale** (torch.Tensor, 入参): 值的缩放因子

### 返回值

无返回值，计算结果直接写入 `key_cache` 和 `value_cache` 中

### 约束与调用

- 所有输入张量必须位于 CUDA 设备上
- `key` 和 `value` 的维度必须匹配
- `slot_mapping` 的大小必须等于 `key` 的第一维
- 必须使用 `torch.ops._C_cache_ops` 命名空间进行调用

### 调用示例

```Python
import torch
import random
import mcoplib._C
SEED = 0
DEVICE = "cuda"
DTYPE = torch.bfloat16
NUM_TOKENS = 128
NUM_HEADS = 32
HEAD_SIZE = 128
BLOCK_SIZE = 16
NUM_BLOCKS = 1024
X = 16
torch.manual_seed(SEED)
random.seed(SEED)
torch.set_default_device(DEVICE)
key = torch.randn(NUM_TOKENS, NUM_HEADS, HEAD_SIZE, dtype=DTYPE)
value = torch.randn(NUM_TOKENS, NUM_HEADS, HEAD_SIZE, dtype=DTYPE)
key_cache = torch.zeros(NUM_BLOCKS, NUM_HEADS, HEAD_SIZE // X, BLOCK_SIZE, X, dtype=DTYPE)
value_cache = torch.zeros(NUM_BLOCKS, NUM_HEADS, HEAD_SIZE, BLOCK_SIZE, dtype=DTYPE)
slot_mapping = torch.randint(0, NUM_BLOCKS * BLOCK_SIZE, (NUM_TOKENS,), dtype=torch.long)
kv_cache_dtype = "auto"
k_scale = torch.tensor(1.0, dtype=torch.float32)
v_scale = torch.tensor(1.0, dtype=torch.float32)
print(f"Running reshape_and_cache...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C_cache_ops.reshape_and_cache(
    key, value, key_cache, value_cache, slot_mapping,
    kv_cache_dtype, k_scale, v_scale)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
slot_idx = slot_mapping[0].item()
block_idx = slot_idx // BLOCK_SIZE
block_offset = slot_idx % BLOCK_SIZE
print(f"Check Value Cache at Block {block_idx}, Offset {block_offset}:")
print(value_cache[block_idx, 0, :, block_offset].mean().item())
```

## 78. reshape_and_cache_flash

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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

reshape_and_cache_flash 算子是 reshape_and_cache 的高性能版本。

- 映射逻辑与计算公式：
	1. 计算物理坐标：

$$ \text{slot-idx} = M[t] $$

$$ b = \lfloor \text{slot-idx} / \text{block-size} \rfloor $$

$$ o = \text{slot-idx} \bmod \text{block-size} $$

	2. Key Cache 写入：

$$ KC[\text{addr}_k] = K[t, h, d] \times \text{k-scale} $$

	3. Value Cache 写入：

$$ VC[\text{addr}_v] = V[t, h, d] \times \text{v-scale} $$

### 参数说明

- **key** (torch.Tensor, 入参): 输入键张量
- **value** (torch.Tensor, 入参): 输入值张量
- **key_cache** (torch.Tensor, 出参): 分页键缓存
- **value_cache** (torch.Tensor, 出参): 分页值缓存
- **slot_mapping** (torch.Tensor, 入参): 槽位映射张量
- **kv_cache_dtype** (str, 入参): KV 缓存的数据类型字符串
- **k_scale** (torch.Tensor, 入参): 键的缩放因子
- **v_scale** (torch.Tensor, 入参): 值的缩放因子

### 返回值

无返回值，计算结果直接写入 `key_cache` 和 `value_cache` 中

### 约束与调用

- 所有输入张量必须位于 CUDA 设备上
- `key` 和 `value` 的维度必须匹配
- `slot_mapping` 的长度必须等于 `key` 的第一维 `num_tokens`
- 算子内部会对 `slot_idx < 0` 的情况直接返回

### 调用示例

```Python
import torch
import random
import mcoplib._C
SEED = 42
DEVICE = "cuda"
DTYPE = torch.bfloat16
NUM_TOKENS = 64
NUM_HEADS = 16
HEAD_SIZE = 128
BLOCK_SIZE = 16
NUM_BLOCKS = 512
X = 16
torch.manual_seed(SEED)
random.seed(SEED)
torch.set_default_device(DEVICE)
key = torch.randn(NUM_TOKENS, NUM_HEADS, HEAD_SIZE, dtype=DTYPE).contiguous()
value = torch.randn(NUM_TOKENS, NUM_HEADS, HEAD_SIZE, dtype=DTYPE).contiguous()
key_cache = torch.zeros(NUM_BLOCKS, NUM_HEADS, HEAD_SIZE // X, BLOCK_SIZE, X, dtype=DTYPE).contiguous()
value_cache = torch.zeros(NUM_BLOCKS, NUM_HEADS, HEAD_SIZE, BLOCK_SIZE, dtype=DTYPE).contiguous()
slot_mapping = torch.arange(0, NUM_TOKENS, dtype=torch.long).contiguous()
kv_cache_dtype = "auto"
k_scale = torch.tensor(1.0, dtype=torch.float32)
v_scale = torch.tensor(1.0, dtype=torch.float32)
print(f"Running reshape_and_cache_flash...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
key_input = (key * 2.0).contiguous()
value_input = (value * 2.0).contiguous()
try:
    torch.ops._C_cache_ops.reshape_and_cache_flash(
        key_input, value_input, key_cache, value_cache,
        slot_mapping, kv_cache_dtype, k_scale, v_scale)
except Exception as e:
    print(f"执行异常: {e}")
    exit()
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
valid_idx = 10
slot_idx = slot_mapping[valid_idx].item()
block_idx = slot_idx // BLOCK_SIZE
block_offset = slot_idx % BLOCK_SIZE
original_val = value[valid_idx, 0, 0].item()
cached_val = value_cache[block_idx, 0, 0, block_offset].item()
print(f"Check Value Cache at Block {block_idx}, Offset {block_offset}:")
print(f"Original Value : {original_val:.6f}")
print(f"Cached Value   : {cached_val:.6f}")
```

## 79. concat_and_cache_mla

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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

concat_and_cache_mla 算子专用于 MLA（Multi-Head Latent Attention）机制（如 DeepSeek-V2/V3 模型）的 KV Cache 管理。

- 操作逻辑：
	算子接收 kv_c 和 k_pe 两个输入张量。
	对于每个 Token，算子根据 slot_mapping 找到对应的物理块位置和偏移。
	算子将 kv_c 和 k_pe 在特征维度（最后一维）上进行拼接，并将结果写入 kv_cache。

$$ \text{Cache}[\text{slot-idx}] \leftarrow \text{Concat}(\text{kv-c}, \text{k-pe}) $$

### 参数说明

- **kv_c** (torch.Tensor, 入参): 压缩的 KV 潜在向量，形状为 `[num_tokens, kv_lora_rank]`
- **k_pe** (torch.Tensor, 入参): Key 的位置编码部分，形状为 `[num_tokens, pe_dim]`
- **kv_cache** (torch.Tensor, 出参): 目标 KV Cache 张量
- **slot_mapping** (torch.Tensor, 入参): 物理槽位映射张量，形状为 `[num_tokens]`
- **kv_cache_dtype** (str, 入参): Cache 的数据类型字符串
- **scale** (torch.Tensor, 入参): 用于 FP8 量化的缩放因子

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
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
NUM_TOKENS = 4
KV_LORA_RANK = 512
PE_DIM = 64
NUM_BLOCKS = 16
BLOCK_SIZE = 16
TOTAL_DIM = KV_LORA_RANK + PE_DIM
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
kv_c = torch.randn((NUM_TOKENS, KV_LORA_RANK), dtype=DTYPE)
k_pe = torch.randn((NUM_TOKENS, PE_DIM), dtype=DTYPE)
kv_cache = torch.zeros((NUM_BLOCKS, BLOCK_SIZE, TOTAL_DIM), dtype=DTYPE)
slot_mapping = torch.arange(NUM_TOKENS, dtype=torch.int64)
kv_cache_dtype = "auto"
scale = torch.tensor([1.0], dtype=torch.float32)
print(f"Running concat_and_cache_mla...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C_cache_ops.concat_and_cache_mla(
    kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale)
if torch.cuda.is_available():
    torch.cuda.synchronize()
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
### 层次组织
- vLLM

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

convert_fp8 算子用于在浮点格式（FP16/BF16/FP32）与 FP8 格式之间进行高效的数据转换。

- 操作逻辑：
	算子接收源张量 `src_cache` 和目标张量 `dst_cache`，根据 `kv_cache_dtype` 和输入张量的数据类型自动判断转换方向。
- 量化 (Float to FP8):

$$ \text{dst-cache}[i] \leftarrow \text{CastToFP8}(\text{src-cache}[i] \times \text{scale}) $$

- 反量化 (FP8 to Float):

$$ \text{dst-cache}[i] \leftarrow \text{CastToFloat}(\text{src-cache}[i]) \times \text{scale} $$

### 参数说明

- **dst_cache** (torch.Tensor, 出参): 目标 Cache 张量
- **src_cache** (torch.Tensor, 入参): 源 Cache 张量
- **scale** (float, 入参): 缩放因子
- **kv_cache_dtype** (str, 入参): 指定 KV Cache 的数据类型模式

### 返回值

无返回值，操作结果直接写入 `dst_cache` 张量中

### 约束与调用

- `src_cache` 和 `dst_cache` 必须位于同一个 CUDA 设备上
- `src_cache` 和 `dst_cache` 的元素总数必须一致
- 必须满足支持的类型组合
- 输入张量的第一维通常被视为 Block 维度

### 调用示例

```python
import torch
import mcoplib._C
SEED = 0
DEVICE = "cuda"
NUM_BLOCKS = 16
BLOCK_SIZE = 16
HEAD_DIM = 128
SHAPE = (NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM)
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
src_fp16 = torch.randn(SHAPE, dtype=torch.float16)
dst_fp8 = torch.empty(SHAPE, dtype=torch.uint8)
scale_quant = 2.0
kv_cache_dtype = "auto"
print(f"Running convert_fp8 (Quantization)...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C_cache_ops.convert_fp8(dst_fp8, src_fp16, scale_quant, kv_cache_dtype)
if torch.cuda.is_available():
    torch.cuda.synchronize()
dst_recover = torch.empty(SHAPE, dtype=torch.float16)
scale_dequant = 1.0 / scale_quant
print(f"Running convert_fp8 (Dequantization)...")
torch.ops._C_cache_ops.convert_fp8(dst_recover, dst_fp8, scale_dequant, kv_cache_dtype)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Source Mean: {src_fp16.float().mean().item():.4f}")
print(f"Recovered Mean: {dst_recover.float().mean().item():.4f}")
```