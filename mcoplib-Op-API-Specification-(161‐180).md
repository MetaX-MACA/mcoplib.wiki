## 161. fused_kimi_k3_mla_decode_q_concat_kv_cache_insert

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```python
def fused_kimi_k3_mla_decode_q_concat_kv_cache_insert(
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

fused_kimi_k3_mla_decode_q_concat_kv_cache_insert 算子是面向 Kimi K3 MLA（Multi-head Latent Attention）解码阶段的融合算子，将查询（Query）张量的拼接重组与键值（KV）缓存插入操作合并执行。该算子接收拆分后的 Q 分量（ql_nope 与 q_pe）以及 KV 分量（kv_c_normed 与 k_pe），通过单步 CUDA 核函数完成多头查询张量的拼接写入与分页 KV 缓存的定向插入，减少解码阶段的内存读写开销与 kernel 启动次数，提升大模型推理效率。

- 计算公式：

查询张量拼接重组，将 ql_nope 与 q_pe 沿特征维度拼接，生成完整的 MQA 查询张量：

$$
\text{mqa\_q}[b, h, :] = \text{concat}\left(\text{ql\_nope}[b, h, :], \text{q\_pe}[b, h, :]\right)
$$

其中拼接后特征维度满足：

$$
d_{\text{mqa\_q}} = d_{\text{nope}} + d_{\text{pe}} = 512 + 64 = 576
$$

KV 缓存插入，根据 slot_mapping 提供的缓存槽位索引，将 kv_c_normed 与 k_pe 拼接后写入分页 KV 缓存：

$$
\text{k\_cache}\left[\left\lfloor \frac{\text{slot\_mapping}[b]}{\text{cache\_block\_size}} \right\rfloor, \text{slot\_mapping}[b] \bmod \text{cache\_block\_size}, :\right] = \text{concat}\left(\text{kv\_c\_normed}[b, :], \text{k\_pe}[b, :]\right)
$$

其中：

- $b \in [0, B)$ ：batch 内 token 索引，$B$ 为 batch size（num_tokens）
- $h \in [0, H)$ ：注意力头索引，$H$ 为查询头数（num_heads）
- $\text{ql\_nope} \in \mathbb{R}^{B \times H \times 512}$ ：查询张量的 nope（非位置编码）分量
- $\text{q\_pe} \in \mathbb{R}^{B \times H \times 64}$ ：查询张量的 pe（位置编码）分量
- $\text{kv\_c\_normed} \in \mathbb{R}^{B \times 512}$ ：KV 缓存的压缩表示（已归一化）
- $\text{k\_pe} \in \mathbb{R}^{B \times 64}$ ：键张量的 pe 分量
- $\text{mqa\_q} \in \mathbb{R}^{B \times H \times 576}$ ：拼接重组后的 MQA 查询张量（出参）
- $\text{k\_cache} \in \mathbb{R}^{\text{nblk} \times \text{cache\_block\_size} \times 576}$ ：分页 KV 缓存张量（出参），$\text{nblk}$ 为缓存块数量
- $\text{slot\_mapping} \in \mathbb{Z}^{B}$ ：缓存槽位映射张量，指定每个 token 写入缓存的线性槽位索引
- $\text{cache\_block\_size}$ ：单个缓存块的槽位数量（分页大小）

可选 RoPE 旋转位置编码，若传入 position_ids 与 cos_sin_cache，则对 q_pe 与 k_pe 分量先执行旋转位置编码变换，再执行上述拼接与缓存插入：

$$
\begin{cases}
\text{q\_pe}'[b, h, 2i] = \text{q\_pe}[b, h, 2i] \cdot \cos(\theta_i) - \text{q\_pe}[b, h, 2i+1] \cdot \sin(\theta_i) \\
\text{q\_pe}'[b, h, 2i+1] = \text{q\_pe}[b, h, 2i] \cdot \sin(\theta_i) + \text{q\_pe}[b, h, 2i+1] \cdot \cos(\theta_i)
\end{cases}
$$

$$
\begin{cases}
\text{k\_pe}'[b, 2i] = \text{k\_pe}[b, 2i] \cdot \cos(\theta_i) - \text{k\_pe}[b, 2i+1] \cdot \sin(\theta_i) \\
\text{k\_pe}'[b, 2i+1] = \text{k\_pe}[b, 2i] \cdot \sin(\theta_i) + \text{k\_pe}[b, 2i+1] \cdot \cos(\theta_i)
\end{cases}
$$

其中 $\theta_i$ 为旋转角度，由 position_ids 索引 cos_sin_cache 获取。

### 参数说明

- **ql_nope** (torch.Tensor, 入参): 查询张量的 nope 分量，形状为 [B, H, 512]，数据类型为 bfloat16，存储待拼接的查询特征
- **q_pe** (torch.Tensor, 入参): 查询张量的 pe 分量，形状为 [B, H, 64]，数据类型为 bfloat16，存储待拼接（或待旋转编码）的查询位置特征
- **kv_c_normed** (torch.Tensor, 入参): KV 缓存的压缩表示（已归一化），形状为 [B, 512]，数据类型为 bfloat16，存储待写入缓存的键值特征
- **k_pe** (torch.Tensor, 入参): 键张量的 pe 分量，形状为 [B, 64]，数据类型为 bfloat16，存储待拼接（或待旋转编码）的键位置特征
- **mqa_q** (torch.Tensor, 出参): 拼接重组后的 MQA 查询张量，形状为 [B, H, 576]，数据类型为 bfloat16，存储 ql_nope 与 q_pe 拼接后的结果
- **k_cache** (torch.Tensor, 出参): 分页 KV 缓存张量，形状为 [nblk, cache_block_size, 576]，数据类型为 bfloat16，存储按 slot_mapping 插入的 KV 数据
- **slot_mapping** (torch.Tensor, 入参): 缓存槽位映射张量，形状为 [B]，数据类型为 int64，指定每个 token 在分页缓存中的线性槽位索引
- **cache_block_size** (int, 入参): 单个缓存块的槽位数量（分页大小），用于将线性槽位索引映射为块索引与块内偏移
- **position_ids** (Optional[torch.Tensor], 入参): 可选的序列位置索引张量，形状为 [B]，数据类型为 int64，若传入且 cos_sin_cache 同时传入，则对 q_pe/k_pe 执行 RoPE 旋转编码
- **cos_sin_cache** (Optional[torch.Tensor], 入参): 可选的旋转位置编码缓存张量，数据类型为 float32，存储预计算的余弦/正弦值，若传入且 position_ids 同时传入，则启用 RoPE 计算

### 返回值

无返回值，计算结果直接写入出参张量 mqa_q 与 k_cache 中。

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 支持的数据类型：bfloat16（at::ScalarType::BFloat16），mqa_q 与 k_cache 的数据类型必须与 ql_nope 完全一致
- ql_nope 形状必须为 [B, H, 512]，q_pe 形状必须为 [B, H, 64]，kv_c_normed 形状必须为 [B, 512]，k_pe 形状必须为 [B, 64]
- mqa_q 形状必须为 [B, H, 576]，且第一维（B）与第二维（H）需与 ql_nope 完全匹配
- k_cache 必须为 3 维连续张量，形状为 [nblk, cache_block_size, 576]，且最后一维 stride 必须为 1（内存连续）
- slot_mapping 形状必须为 [B]，数据类型必须为 int64，其元素值需满足 $0 \leq \text{slot\_mapping}[b] < \text{nblk} \times \text{cache\_block\_size}$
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

# 创建输入张量：查询分量
ql_nope = torch.randn(batch_size, num_heads, 512, dtype=torch.bfloat16, device=device)
q_pe = torch.randn(batch_size, num_heads, 64, dtype=torch.bfloat16, device=device)

# 创建输入张量：KV 分量
kv_c_normed = torch.randn(batch_size, 512, dtype=torch.bfloat16, device=device)
k_pe = torch.randn(batch_size, 64, dtype=torch.bfloat16, device=device)

# 创建输出张量
mqa_q = torch.empty(batch_size, num_heads, 576, dtype=torch.bfloat16, device=device)
k_cache = torch.empty(num_blocks, cache_block_size, 576, dtype=torch.bfloat16, device=device)

# 创建槽位映射张量（线性槽位索引）
slot_mapping = torch.randint(0, num_blocks * cache_block_size, (batch_size,), dtype=torch.int64, device=device)

# 可选：创建 RoPE 相关张量
position_ids = torch.arange(batch_size, dtype=torch.int64, device=device)
max_position = 2048
cos_sin_cache = torch.randn(max_position, 64, dtype=torch.float32, device=device)

# 调用 fused_kimi_k3_mla_decode_q_concat_kv_cache_insert 算子
op.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert(
    ql_nope,
    q_pe,
    kv_c_normed,
    k_pe,
    mqa_q,
    k_cache,
    slot_mapping,
    cache_block_size,
    position_ids,      # 若不需要 RoPE，可设为 None
    cos_sin_cache      # 若不需要 RoPE，可设为 None
)

print("fused_kimi_k3_mla_decode_q_concat_kv_cache_insert computation completed")
print(f"ql_nope shape: {ql_nope.shape}, dtype: {ql_nope.dtype}")
print(f"q_pe shape: {q_pe.shape}, dtype: {q_pe.dtype}")
print(f"mqa_q shape: {mqa_q.shape}, dtype: {mqa_q.dtype}")
print(f"k_cache shape: {k_cache.shape}, dtype: {k_cache.dtype}")
print(f"slot_mapping shape: {slot_mapping.shape}, dtype: {slot_mapping.dtype}")
```
## 162.fused_kimi_k3_mla_key_concat_kv_cache_insert

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```
def fused_kimi_k3_mla_key_concat_kv_cache_insert(
    q: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    kv_c_normed: torch.Tensor,
    k_out: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    cache_block_size: int,
    position_ids: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None
) -> None
```

### 功能描述

`fused_kimi_k3_mla_key_concat_kv_cache_insert` 为 Kimi‑K3 MLA（Multi‑Head Latent Attention）架构专用融合算子。
算子支持可选 RoPE 旋转位置编码，完成**Q 的 RoPE（可选）、key 分量拼接组装、MLA K 输出写入、分页 KV‑Cache K 缓存插入写入**融合计算，合并多步 GPU 操作为单个 CUDA Kernel，消除中间张量显存读写开销，服务 MLA 推理分页 full‑cache 场景。

算子执行逻辑：

1. 若传入合法`position_ids`与`cos_sin_cache`，开启 RoPE 分支，对`q`张量原地执行 RoPE 旋转位置编码；不传入则跳过 RoPE 计算。
2. 读取输入`k_nope`、`k_pe`完成 MLA latent‑key 相关分量处理。
3. 组装 MLA 的 key 输出，结果写入输出张量`k_out`。
4. 将`kv_c_normed`与组装后的 key 相关分量拼接，得到完整待缓存 key 数据。
5. 根据`slot_mapping`分页槽位索引，将拼接完成的 key 数据写入分页式`k_cache`缓存。

> 维度说明：
>
>
> - MLA 中：`k_nope`为不带位置编码的 key 隐向量，单头维度 128；`k_pe`为用于 RoPE 的位置相关 key 分量，维度 64；
> - 缓存拼接后单 token 总维度：`128 + 64 + 384 = 576`，对应`k_cache`最后一维 576。

### 计算公式

**可选 RoPE 旋转**（作用于 q，position_ids、cos_sin_cache 不为 None 时启用）
	 对位置 $m=\text{position\_ids}[t]$，取 $\cos(\theta),\sin(\theta)$ 来自 $\text{cos\_sin\_cache}[m]$： 
		$$ \begin{cases} q'_{2i}=q_{2i}\cos\theta - q_{2i+1}\sin\theta \\ q'_{2i+1}=q_{2i}\sin\theta + q_{2i+1}\cos\theta \end{cases} $$ 

**MLA Key组装输出 k_out**

​	 $t$ 为token索引，$h$为head索引： $$ \text{k\_out}_{t,h,:} = f\big(\text{k\_nope}_{t,h,:},\ \text{k\_pe}_{t,:}\big) $$

**缓存侧key拼接** 

​	$$ \text{cache\_key}_{t,:}= \text{concat}\big(\text{k\_nope}_{t,h,:},\ \text{k\_pe}_{t,:},\ \text{kv\_c\_normed}_{t,:}\big) $$ 

**分页 K‑Cache 写入**

​	 $$ \text{k\_cache}\big[\text{block\_idx},\text{offset},:\big] = \text{cache\_key}_{t,:} $$ $\text{block\_idx},\text{offset}$由$\text{slot\_mapping}[t]$解析得到；$\text{cache\_block\_size}$为每个 cache 块内可存放 token 数量。

### 参数说明

- **q** (torch.Tensor, 入参 / 出参): Q 张量，形状`[Tp, H, 192]`，bfloat16/float16，CUDA 设备；**原地修改**，开启 RoPE 时会被 RoPE 旋转覆盖；`Tp=num_tokens`总 token 数，`H=num_heads`注意力头数。
- **k_nope** (torch.Tensor, 入参): MLA 不带位置编码的 key 隐向量，只读，形状`[Tp, H, 128]`，bfloat16/float16，CUDA 设备。
- **k_pe** (torch.Tensor, 入参): MLA 位置相关 key 分量，只读，形状`[Tp, 64]`，bfloat16/float16，CUDA 设备；**要求最后一维 stride=1，不强制整体 contiguous**。
- **kv_c_normed** (torch.Tensor, 入参): MLA 归一化后的 latent kv 分量，只读，形状`[Tp, 512]`，bfloat16/float16，CUDA 连续张量。
- **k_out** (torch.Tensor, 入参 / 出参): MLA 组装完成的 key 输出张量，形状`[Tp, H, 192]`，bfloat16/float16，CUDA**连续张量**。
- **k_cache** (torch.Tensor, 入参 / 出参): 分页 K 缓存张量，bfloat16/float16；shape `[nblk, cache_block_size, 576]`；要求第三维内存连续 (`stride(2)==1`)，原地写入拼接后的 key 缓存数据。
- **slot_mapping** (torch.Tensor, 入参): cache 槽位映射索引张量，shape `[Tp]`，int64 (long)，CUDA；每个 token 对应的分页 slot 编号。
- **cache_block_size** (int, 入参): K‑Cache 分页块内 token 容量；`k_cache.size(1)`必须等于该数值。
- **position_ids** (Optional [torch.Tensor], 入参): 序列位置 id 张量，shape `[Tp]`，int64 (long)，CUDA；不为`None`时开启 q 的 RoPE 旋转；与`cos_sin_cache`成对出现。
- **cos_sin_cache** (Optional [torch.Tensor], 入参): RoPE 预计算 cos/sin 缓存，float32，CUDA；不为`None`时开启 q 的 RoPE 旋转；与`position_ids`成对出现。

### 返回值

无返回值 (`None`)

- q：开启 RoPE 时原地输出旋转后的 Q；不开启则 q 内容不变。
- k_out：输出 MLA 组装后的 key 结果。
- k_cache：原地写入拼接完成的 MLA key 缓存数据。

### 约束与调用

- 全部张量必须分配在 CUDA 设备；
- q、k_nope、k_pe、kv_c_normed、k_out、k_cache 必须为同一 dtype，仅支持 bfloat16 /float16；
- kv_c_normed、k_out 必须是内存连续`contiguous`；k_pe 仅要求**最后一维 stride=1**，不需要整体 contiguous；k_cache 要求`stride(2)==1`；
- slot_mapping、position_ids (如果传入) 必须为 int64 (long)；cos_sin_cache (如果传入) 为 float32；
- shape 强制约束：
	1. q: `[Tp, H, 192]` 3 维；
	2. k_nope: `[Tp, H, 128]` 3 维；
	3. k_pe: `[Tp, 64]` 2 维，`stride(1)==1`；
	4. kv_c_normed: `[Tp, 512]` 2 维；
	5. k_out: `[Tp, H, 192]` 3 维，与 q 头数、token 数对齐；
	6. k_cache: `[nblk, cache_block_size, 576]` 3 维；
	7. slot_mapping.size(0) == Tp；
	8. 若开启 RoPE：`position_ids`、`cos_sin_cache`必须同时传入，`position_ids.size(0) == Tp`；
- cache_block_size 为正整数；`Tp`可以等于 0（空 token 直接返回不执行计算）。

### 调用示例

```
import torch
import mcoplib.op as op

device = "cuda"

# 参数配置
Tp = 1024      # total tokens
H = 128        # num_heads
cache_block_size = 256
nblk = 2048    # num cache blocks
max_rope_pos = 8192
apply_rope = True

# 创建张量
q = torch.randn(Tp, H, 192, dtype=torch.bfloat16, device=device).contiguous()
k_nope = torch.randn(Tp, H, 128, dtype=torch.bfloat16, device=device).contiguous()
k_pe = torch.randn(Tp, 64, dtype=torch.bfloat16, device=device)
kv_c_normed = torch.randn(Tp, 512, dtype=torch.bfloat16, device=device).contiguous()

k_out = torch.empty(Tp, H, 192, dtype=torch.bfloat16, device=device).contiguous()
k_cache = torch.empty(nblk, cache_block_size, 576, dtype=torch.bfloat16, device=device)

slot_mapping = torch.randint(0, nblk*cache_block_size, size=(Tp,), dtype=torch.long, device=device)

# RoPE可选输入
if apply_rope:
    position_ids = torch.randint(0, max_rope_pos, size=(Tp,), dtype=torch.long, device=device)
    cos_sin_cache = torch.randn(max_rope_pos, 96, dtype=torch.float32, device=device)
else:
    position_ids = None
    cos_sin_cache = None

# 调用算子
op.fused_kimi_k3_mla_key_concat_kv_cache_insert(
    q=q,
    k_nope=k_nope,
    k_pe=k_pe,
    kv_c_normed=kv_c_normed,
    k_out=k_out,
    k_cache=k_cache,
    slot_mapping=slot_mapping,
    cache_block_size=cache_block_size,
    position_ids=position_ids,
    cos_sin_cache=cos_sin_cache
)

torch.cuda.synchronize()
print("fused_kimi_k3_mla_key_concat_kv_cache_insert computation completed")
print(f"q shape: {q.shape}, dtype: {q.dtype}")
print(f"k_out shape: {k_out.shape}, dtype: {k_out.dtype}")
print(f"k_cache shape: {k_cache.shape}, dtype: {k_cache.dtype}")
print(f"num_tokens(Tp) = {Tp}, num_heads(H) = {H}")
```
## 163.fused_kimi_k3_mla_key_concat_ds_mla_insert

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```
def fused_kimi_k3_mla_key_concat_ds_mla_insert(
    q: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    kv_c_normed: torch.Tensor,
    k_out: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    cache_block_size: int,
    position_ids: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None
) -> None
```

### 功能描述

`fused_kimi_k3_mla_key_concat_ds_mla_insert` 为 Kimi‑K3 MLA 架构**DS‑MLA 压缩缓存版本**专用融合算子。
算子支持可选 RoPE 旋转位置编码，完成**Q 的 RoPE（可选）、key 分量拼接组装、MLA K 输出写入、DS‑MLA 压缩分页 KV‑Cache 插入写入**融合计算，合并多步 GPU 操作为单个 CUDA Kernel，消除中间张量显存读写开销，服务 DS‑MLA 压缩推理分页缓存场景。

算子执行逻辑：

1. 若传入合法`position_ids`与`cos_sin_cache`，开启 RoPE 分支，对`q`张量原地执行 RoPE 旋转位置编码；不传入则跳过 RoPE 计算。
2. 读取输入`k_nope`、`k_pe`完成 MLA latent‑key 相关分量处理。
3. 组装 MLA 的 key 输出，结果写入输出张量`k_out`。
4. 将`kv_c_normed`与组装后的 key 相关分量拼接，执行 DS‑MLA 压缩编码，输出 uint8 字节流写入分页`k_cache`缓存。

> 维度说明：
>
>
> - MLA 中：`k_nope`为不带位置编码的 key 隐向量，单头维度 128；`k_pe`为用于 RoPE 的位置相关 key 分量，维度 64；
> - DS‑MLA 压缩后每个 token 缓存条目占用 656 字节，`k_cache`存储原始 uint8 字节流。

### 计算公式

**可选 RoPE 旋转（作用于 q，position_ids、cos_sin_cache 不为 None 时启用）** 

​	对位置 $m=\text{position\_ids}[t]$，取 $\cos(\theta),\sin(\theta)$ 来自 $\text{cos\_sin\_cache}[m]$： $$ \begin{cases} q'_{2i}=q_{2i}\cos\theta - q_{2i+1}\sin\theta \\ q'_{2i+1}=q_{2i}\sin\theta + q_{2i+1}\cos\theta \end{cases} $$ 

**MLA Key组装输出 k_out** 

​	$t$ 为token索引，$h$为head索引： $$ \text{k\_out}_{t,h,:} = f\big(\text{k\_nope}_{t,h,:},\ \text{k\_pe}_{t,:}\big) $$ 

**DS‑MLA压缩缓存编码** 

​	$$ \text{ds\_mla\_byte}_{t,:}= \text{ds\_compress}\big(\text{concat}\big(\text{k\_nope}_{t,h,:},\ \text{k\_pe}_{t,:},\ \text{kv\_c\_normed}_{t,:}\big)\big) $$ 

**分页 DS‑MLA K‑Cache 写入**

​	 $$ \text{k\_cache}\big[\text{block\_idx},\text{offset},:\big] = \text{ds\_mla\_byte}_{t,:} $$ $\text{block\_idx},\text{offset}$由$\text{slot\_mapping}[t]$解析得到；$\text{cache\_block\_size}$为每个 cache 块内可存放 token 数量。

### 参数说明

- **q** (torch.Tensor, 入参 / 出参): Q 张量，形状`[Tp, H, 192]`，bfloat16/float16，CUDA 设备；**原地修改**，开启 RoPE 时会被 RoPE 旋转覆盖；`Tp=num_tokens`总 token 数，`H=num_heads`注意力头数。
- **k_nope** (torch.Tensor, 入参): MLA 不带位置编码的 key 隐向量，只读，形状`[Tp, H, 128]`，bfloat16/float16，CUDA 设备。
- **k_pe** (torch.Tensor, 入参): MLA 位置相关 key 分量，只读，形状`[Tp, 64]`，bfloat16/float16，CUDA 设备；**要求最后一维 stride=1，不强制整体 contiguous**。
- **kv_c_normed** (torch.Tensor, 入参): MLA 归一化后的 latent kv 分量，只读，形状`[Tp, 512]`，bfloat16/float16，CUDA 连续张量。
- **k_out** (torch.Tensor, 入参 / 出参): MLA 组装完成的 key 输出张量，形状`[Tp, H, 192]`，bfloat16/float16，CUDA**连续张量**。
- **k_cache** (torch.Tensor, 入参 / 出参): DS‑MLA 压缩分页 K 缓存张量，uint8 (torch.byte)；shape `[nblk, cache_block_size, 656]`；要求第三维内存连续 (`stride(2)==1`)，原地写入 DS‑MLA 压缩后的字节缓存数据。
- **slot_mapping** (torch.Tensor, 入参): cache 槽位映射索引张量，shape `[Tp]`，int64 (long)，CUDA；每个 token 对应的分页 slot 编号。
- **cache_block_size** (int, 入参): K‑Cache 分页块内 token 容量；`k_cache.size(1)`必须等于该数值。
- **position_ids** (Optional [torch.Tensor], 入参): 序列位置 id 张量，shape `[Tp]`，int64 (long)，CUDA；不为`None`时开启 q 的 RoPE 旋转；与`cos_sin_cache`成对出现。
- **cos_sin_cache** (Optional [torch.Tensor], 入参): RoPE 预计算 cos/sin 缓存，float32，CUDA；不为`None`时开启 q 的 RoPE 旋转；与`position_ids`成对出现。

### 返回值

无返回值 (`None`)

- q：开启 RoPE 时原地输出旋转后的 Q；不开启则 q 内容不变。
- k_out：输出 MLA 组装后的 key 结果。
- k_cache：原地写入 DS‑MLA 压缩编码后的 uint8 格式缓存字节流。

### 约束与调用

- 全部张量必须分配在 CUDA 设备；
- q、k_nope、k_pe、kv_c_normed、k_out 必须为同一 dtype，仅支持 bfloat16 /float16；**k_cache 固定为 uint8 (byte)**；
- kv_c_normed、k_out 必须是内存连续`contiguous`；k_pe 仅要求**最后一维 stride=1**，不需要整体 contiguous；k_cache 要求`stride(2)==1`；
- slot_mapping、position_ids (如果传入) 必须为 int64 (long)；cos_sin_cache (如果传入) 为 float32；
- shape 强制约束：
	1. q: `[Tp, H, 192]` 3 维；
	2. k_nope: `[Tp, H, 128]` 3 维；
	3. k_pe: `[Tp, 64]` 2 维，`stride(1)==1`；
	4. kv_c_normed: `[Tp, 512]` 2 维；
	5. k_out: `[Tp, H, 192]` 3 维，与 q 头数、token 数对齐；
	6. k_cache: `[nblk, cache_block_size, 656]` 3 维，dtype=uint8；
	7. slot_mapping.size(0) == Tp；
	8. 若开启 RoPE：`position_ids`、`cos_sin_cache`必须同时传入，`position_ids.size(0) == Tp`；
- cache_block_size 为正整数；`Tp`可以等于 0（空 token 直接返回不执行计算）。

### 调用示例

```
import torch
import mcoplib.op as op

device = "cuda"

# 参数配置
Tp = 1024      # total tokens
H = 128        # num_heads
cache_block_size = 256
nblk = 2048    # num cache blocks
max_rope_pos = 8192
apply_rope = True

# 创建张量
q = torch.randn(Tp, H, 192, dtype=torch.bfloat16, device=device).contiguous()
k_nope = torch.randn(Tp, H, 128, dtype=torch.bfloat16, device=device).contiguous()
k_pe = torch.randn(Tp, 64, dtype=torch.bfloat16, device=device)
kv_c_normed = torch.randn(Tp, 512, dtype=torch.bfloat16, device=device).contiguous()

k_out = torch.empty(Tp, H, 192, dtype=torch.bfloat16, device=device).contiguous()
# DS‑MLA缓存 uint8，最后一维固定656
k_cache = torch.empty(nblk, cache_block_size, 656, dtype=torch.uint8, device=device)

slot_mapping = torch.randint(0, nblk*cache_block_size, size=(Tp,), dtype=torch.long, device=device)

# RoPE可选输入
if apply_rope:
    position_ids = torch.randint(0, max_rope_pos, size=(Tp,), dtype=torch.long, device=device)
    cos_sin_cache = torch.randn(max_rope_pos, 96, dtype=torch.float32, device=device)
else:
    position_ids = None
    cos_sin_cache = None

# 调用算子
op.fused_kimi_k3_mla_key_concat_ds_mla_insert(
    q=q,
    k_nope=k_nope,
    k_pe=k_pe,
    kv_c_normed=kv_c_normed,
    k_out=k_out,
    k_cache=k_cache,
    slot_mapping=slot_mapping,
    cache_block_size=cache_block_size,
    position_ids=position_ids,
    cos_sin_cache=cos_sin_cache
)

torch.cuda.synchronize()
print("fused_kimi_k3_mla_key_concat_ds_mla_insert computation completed")
print(f"q shape: {q.shape}, dtype: {q.dtype}")
print(f"k_out shape: {k_out.shape}, dtype: {k_out.dtype}")
print(f"k_cache shape: {k_cache.shape}, dtype: {k_cache.dtype}")
print(f"num_tokens(Tp) = {Tp}, num_heads(H) = {H}")
```
## 164.fused_kimi_k3_mla_qkv_quant_kv_cache_fp8_insert

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```
def fused_kimi_k3_mla_qkv_quant_kv_cache_fp8_insert(
    q: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    kv_c_normed: torch.Tensor,
    v: torch.Tensor,
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    q_scale_inv: torch.Tensor,
    k_scale_inv: torch.Tensor,
    v_scale_inv: torch.Tensor,
    cache_scale_inv: torch.Tensor,
    cache_block_size: int,
    position_ids: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None
) -> None
```

### 功能描述

`fused_kimi_k3_mla_qkv_quant_kv_cache_fp8_insert` 为 Kimi‑K3 MLA 架构 FP8 推理专用融合算子。
算子支持可选 RoPE 旋转位置编码，将**Q 执行可选 RoPE、K 分量组装、Q/K/V FP8‑E4M3 量化、MLA KV 分页 FP8‑E4M3 缓存插入写入**合并为单个 CUDA Kernel，消除中间张量显存读写开销，服务 MLA FP8 分页 full‑cache 推理场景。

算子执行逻辑：

1. 若传入合法`position_ids`与`cos_sin_cache`，开启 RoPE 分支，对输入`q`执行 RoPE 旋转位置编码；不传入则跳过 RoPE 计算；输入`q`只读，旋转结果用于后续量化。
2. 读取输入`k_nope`、`k_pe`完成 MLA latent‑key 分量组装。
3. 分别对 RoPE 处理后的 Q、组装完成的 K、原始 V 张量，使用对应逆缩放标量执行 FP8‑E4M3 量化，输出`q_fp8`、`k_fp8`、`v_fp8`。
4. 将`k_nope`、`k_pe`、`kv_c_normed`拼接得到待缓存 key 数据，使用`cache_scale_inv`执行 FP8‑E4M3 量化。
5. 根据`slot_mapping`分页槽位索引，将量化后的 key 数据写入分页 FP8‑E4M3 `k_cache`缓存。

> 维度说明：
>
>
> - MLA 中：`k_nope`为不带位置编码的 key 隐向量，单头维度 128；`k_pe`为用于 RoPE 的位置相关 key 分量，维度 64；
> - 缓存拼接后单 token 总维度：`128 + 64 + 384 = 576`，对应`k_cache`最后一维 576。

### 计算公式

**可选 RoPE 旋转（作用于 q，position_ids、cos_sin_cache 不为 None 时启用）** 

​	对位置 $m=\text{position\_ids}[t]$，取 $\cos(\theta),\sin(\theta)$ 来自 $\text{cos\_sin\_cache}[m]$： $$ \begin{cases} q'_{2i}=q_{2i}\cos\theta - q_{2i+1}\sin\theta \\ q'_{2i+1}=q_{2i}\sin\theta + q_{2i+1}\cos\theta \end{cases} $$ 

**Q侧 FP8‑E4M3量化** 

​	$q'$ 为经过可选RoPE后的Q张量，$\text{q\_scale\_inv}$ 为Q量化逆缩放标量： 	

​	$$ q_{\text{fp8},t,h,d}= \text{clamp}\big(\text{round}\big(q'_{t,h,d} \cdot \text{q\_scale\_inv}\big), -128, 127\big) $$

 **MLA Key组装输出**

​	 $t$ 为token索引，$h$为head索引： $$ k'_{t,h,:} = f\big(\text{k\_nope}_{t,h,:},\ \text{k\_pe}_{t,:}\big) $$ 

**K侧 FP8‑E4M3量化**

​	 $\text{k\_scale\_inv}$ 为K量化逆缩放标量： $$ k_{\text{fp8},t,h,d}= \text{clamp}\big(\text{round}\big(k'_{t,h,d} \cdot \text{k\_scale\_inv}\big), -128, 127\big) $$ 

**V侧 FP8‑E4M3量化**

​	 $\text{v\_scale\_inv}$ 为V量化逆缩放标量： $$ v_{\text{fp8},t,h,d}= \text{clamp}\big(\text{round}\big(v_{t,h,d} \cdot \text{v\_scale\_inv}\big), -128, 127\big) $$ 

**缓存侧key拼接与FP8量化**

​	 $$ \text{cache\_key\_raw}_{t,:}= \text{concat}\big(\text{k\_nope}_{t,h,:},\ \text{k\_pe}_{t,:},\ \text{kv\_c\_normed}_{t,:}\big) $$ $$ \text{cache\_key}_{\text{fp8},t,:}= \text{clamp}\big(\text{round}\big(\text{cache\_key\_raw}_{t,:} \cdot \text{cache\_scale\_inv}\big), -128, 127\big) $$

 **分页 FP8 K‑Cache 写入** 

$$ \text{k\_cache}\big[\text{block\_idx},\text{offset},:\big] = \text{cache\_key}_{\text{fp8},t,:} $$ $\text{block\_idx},\text{offset}$由$\text{slot\_mapping}[t]$解析得到；$\text{cache\_block\_size}$为每个 cache 块内可存放 token 数量。

### 参数说明

- **q** (torch.Tensor, 入参): Q 输入张量，只读，形状`[Tp, H, 192]`，bfloat16/float16，CUDA 设备；`Tp=num_tokens`总 token 数，`H=num_heads`注意力头数。
- **k_nope** (torch.Tensor, 入参): MLA 不带位置编码的 key 隐向量，只读，形状`[Tp, H, 128]`，bfloat16/float16，CUDA 设备。
- **k_pe** (torch.Tensor, 入参): MLA 位置相关 key 分量，只读，形状`[Tp, 64]`，bfloat16/float16，CUDA 设备；**要求最后一维 stride=1，不强制整体 contiguous**。
- **kv_c_normed** (torch.Tensor, 入参): MLA 归一化后的 latent kv 分量，只读，形状`[Tp, 512]`，bfloat16/float16，CUDA 连续张量。
- **v** (torch.Tensor, 入参): Value 输入张量，只读，形状`[Tp, H, 128]`，bfloat16/float16，CUDA 设备。
- **q_fp8** (torch.Tensor, 入参 / 出参): Q 的 FP8‑E4M3 输出张量，shape`[Tp, H, 192]`，CUDA 连续张量。
- **k_fp8** (torch.Tensor, 入参 / 出参): 组装后 K 的 FP8‑E4M3 输出张量，shape`[Tp, H, 192]`，CUDA 连续张量。
- **v_fp8** (torch.Tensor, 入参 / 出参): V 的 FP8‑E4M3 输出张量，shape`[Tp, H, 128]`，CUDA 连续张量。
- **k_cache** (torch.Tensor, 入参 / 出参): 分页 K 缓存张量，FP8‑E4M3；shape `[nblk, cache_block_size, 576]`；要求第三维内存连续 (`stride(2)==1`)，原地写入量化后的 key 缓存数据。
- **slot_mapping** (torch.Tensor, 入参): cache 槽位映射索引张量，shape `[Tp]`，int64 (long)，CUDA；每个 token 对应的分页 slot 编号。
- **q_scale_inv** (torch.Tensor, 入参): Q 侧 FP8 量化逆缩放标量张量，float32，shape`[1]`，CUDA。
- **k_scale_inv** (torch.Tensor, 入参): K 侧 FP8 量化逆缩放标量张量，float32，shape`[1]`，CUDA。
- **v_scale_inv** (torch.Tensor, 入参): V 侧 FP8 量化逆缩放标量张量，float32，shape`[1]`，CUDA。
- **cache_scale_inv** (torch.Tensor, 入参): K‑Cache 缓存 FP8 量化逆缩放标量张量，float32，shape`[1]`，CUDA。
- **cache_block_size** (int, 入参): K‑Cache 分页块内 token 容量；`k_cache.size(1)`必须等于该数值。
- **position_ids** (Optional [torch.Tensor], 入参): 序列位置 id 张量，shape `[Tp]`，int64 (long)，CUDA；不为`None`时开启 q 的 RoPE 旋转；与`cos_sin_cache`成对出现。
- **cos_sin_cache** (Optional [torch.Tensor], 入参): RoPE 预计算 cos/sin 缓存，float32，CUDA；不为`None`时开启 q 的 RoPE 旋转；与`position_ids`成对出现。

### 返回值

无返回值 (`None`)

- q_fp8：输出经过可选 RoPE+FP8 量化后的 Q 结果；
- k_fp8：输出 MLA 组装完成后 FP8 量化的 K 结果；
- v_fp8：输出 FP8 量化后的 V 结果；
- k_cache：原地写入拼接 + FP8 量化后的 MLA key 缓存数据。

### 约束与调用

- 全部张量必须分配在 CUDA 设备；
- q、k_nope、k_pe、kv_c_normed、v 必须为同一 dtype，仅支持 bfloat16 /float16；
- q_fp8、k_fp8、v_fp8、k_cache 仅支持`float8_e4m3fn`；
- q_scale_inv、k_scale_inv、v_scale_inv、cache_scale_inv 为 float32 一维标量张量，size (0)=1；
- q_fp8、k_fp8、v_fp8、kv_c_normed 必须是内存连续`contiguous`；k_pe 仅要求**最后一维 stride=1**，不需要整体 contiguous；k_cache 要求`stride(2)==1`；
- slot_mapping、position_ids (如果传入) 必须为 int64 (long)；cos_sin_cache (如果传入) 为 float32；
- shape 强制约束：
	1. q: `[Tp, H, 192]` 3 维；
	2. k_nope: `[Tp, H, 128]` 3 维；
	3. k_pe: `[Tp, 64]` 2 维，`stride(1)==1`；
	4. kv_c_normed: `[Tp, 512]` 2 维；
	5. v: `[Tp, H, 128]` 3 维；
	6. q_fp8: `[Tp, H, 192]` 3 维；
	7. k_fp8: `[Tp, H, 192]` 3 维；
	8. v_fp8: `[Tp, H, 128]` 3 维；
	9. k_cache: `[nblk, cache_block_size, 576]` 3 维；
	10. slot_mapping.size(0) == Tp；
	11. 若开启 RoPE：`position_ids`、`cos_sin_cache`必须同时传入，`position_ids.size(0) == Tp`；
- cache_block_size 为正整数；`Tp`可以等于 0（空 token 直接返回不执行计算）。

### 调用示例

```
import torch
import mcoplib.op as op

device = "cuda"

# 参数配置
Tp = 1024      # total tokens
H = 128        # num_heads
cache_block_size = 256
nblk = 2048    # num cache blocks
max_rope_pos = 8192
apply_rope = True

# 创建输入张量
q = torch.randn(Tp, H, 192, dtype=torch.bfloat16, device=device).contiguous()
k_nope = torch.randn(Tp, H, 128, dtype=torch.bfloat16, device=device).contiguous()
k_pe = torch.randn(Tp, 64, dtype=torch.bfloat16, device=device)
kv_c_normed = torch.randn(Tp, 512, dtype=torch.bfloat16, device=device).contiguous()
v = torch.randn(Tp, H, 128, dtype=torch.bfloat16, device=device).contiguous()

# FP8输出张量
q_fp8 = torch.empty(Tp, H, 192, dtype=torch.float8_e4m3fn, device=device).contiguous()
k_fp8 = torch.empty(Tp, H, 192, dtype=torch.float8_e4m3fn, device=device).contiguous()
v_fp8 = torch.empty(Tp, H, 128, dtype=torch.float8_e4m3fn, device=device).contiguous()
k_cache = torch.empty(nblk, cache_block_size, 576, dtype=torch.float8_e4m3fn, device=device)

slot_mapping = torch.randint(0, nblk*cache_block_size, size=(Tp,), dtype=torch.long, device=device)

# FP8逆缩放标量
q_scale_inv = torch.tensor([1.0], dtype=torch.float32, device=device)
k_scale_inv = torch.tensor([1.0], dtype=torch.float32, device=device)
v_scale_inv = torch.tensor([1.0], dtype=torch.float32, device=device)
cache_scale_inv = torch.tensor([1.0], dtype=torch.float32, device=device)

# RoPE可选输入
if apply_rope:
    position_ids = torch.randint(0, max_rope_pos, size=(Tp,), dtype=torch.long, device=device)
    cos_sin_cache = torch.randn(max_rope_pos, 96, dtype=torch.float32, device=device)
else:
    position_ids = None
    cos_sin_cache = None

# 调用算子
op.fused_kimi_k3_mla_qkv_quant_kv_cache_fp8_insert(
    q=q,
    k_nope=k_nope,
    k_pe=k_pe,
    kv_c_normed=kv_c_normed,
    v=v,
    q_fp8=q_fp8,
    k_fp8=k_fp8,
    v_fp8=v_fp8,
    k_cache=k_cache,
    slot_mapping=slot_mapping,
    q_scale_inv=q_scale_inv,
    k_scale_inv=k_scale_inv,
    v_scale_inv=v_scale_inv,
    cache_scale_inv=cache_scale_inv,
    cache_block_size=cache_block_size,
    position_ids=position_ids,
    cos_sin_cache=cos_sin_cache
)

torch.cuda.synchronize()
print("fused_kimi_k3_mla_qkv_quant_kv_cache_fp8_insert computation completed")
print(f"q shape: {q.shape}, dtype: {q.dtype}")
print(f"q_fp8 shape: {q_fp8.shape}, dtype: {q_fp8.dtype}")
print(f"k_fp8 shape: {k_fp8.shape}, dtype: {k_fp8.dtype}")
print(f"v_fp8 shape: {v_fp8.shape}, dtype: {v_fp8.dtype}")
print(f"k_cache shape: {k_cache.shape}, dtype: {k_cache.dtype}")
print(f"num_tokens(Tp) = {Tp}, num_heads(H) = {H}")
```
## 165.fused_minimax_m3_qknorm_rope_kv_insert

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```
def fused_minimax_m3_qknorm_rope_kv_insert(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    rotary_dim: int,
    eps: float,
    index_q_norm_weight: Optional[torch.Tensor] = None,
    index_k_norm_weight: Optional[torch.Tensor] = None,
    num_index_heads: int = 0,
    slot_mapping: Optional[torch.Tensor] = None,
    index_slot_mapping: Optional[torch.Tensor] = None,
    kv_cache: Optional[torch.Tensor] = None,
    index_cache: Optional[torch.Tensor] = None,
    block_size: int = 0,
    q_out: Optional[torch.Tensor] = None,
    index_q_out: Optional[torch.Tensor] = None,
    kv_cache_dtype: str = "",
    skip_index_branch: bool = False,
    q_fp8_out: Optional[torch.Tensor] = None,
    q_fp8_scale: float = 1.0
) -> None
```

### 功能描述

`fused_minimax_m3_qknorm_rope_kv_insert` 为 Minimax‑M3 稀疏索引注意力专用融合算子。
算子将**Q/K RMS‑Norm、RoPE 旋转位置编码、可选 Index 分支（索引 Q/K 归一化 + RoPE）、可选 FP8‑E4M3 Q 输出、分页 KV‑Cache 插入、Index‑Cache 插入**融合为单个 CUDA Kernel，消除中间张量显存读写。支持 Dense 模式与 Sparse Index 分支模式；Sparse 模式下 qkv 张量内部打包主分支 QKV 与 Index 分支 QK 数据；支持 FP8 输出与分页缓存写入，`skip_index_branch`可关闭 Index 分支逻辑。

算子执行逻辑：

1. 从打包输入`qkv`张量拆分主分支 Q/K/V；若`num_index_heads>0`（sparse 模式），拆分 Index 分支 Q、Index‑K；
2. 主分支：对 Q、K 分别执行 RMS‑Norm，使用`q_norm_weight`/`k_norm_weight`做权重缩放；
3. 使用`positions`与`cos_sin_cache`对归一化后的 Q、K 执行 RoPE 旋转位置编码；
4. Index 分支（`num_index_heads>0 && skip_index_branch=False`）：对 Index‑Q、Index‑K 执行 RMS‑Norm 与 RoPE 旋转；
5. 可选输出路径：
	- 提供`q_out`：将主分支归一化 + RoPE 后的 Q 写出至`q_out`；
	- 提供`q_fp8_out`：使用`q_fp8_scale`将 Q 量化为 FP8‑E4M3 输出；
	- 提供`index_q_out`：写出 Index 分支处理后的 Index‑Q；
6. 缓存插入路径（sparse 模式才允许插入 KV 缓存）：
	- 提供`kv_cache`、`slot_mapping`：将处理后的 K/V 写入分页`kv_cache`；
	- 提供`index_cache`、`index_slot_mapping`：将 Index‑K 写入分页`index_cache`；

> 维度说明
>
>
> - 单头维度固定为 128；`rotary_dim`为 RoPE 旋转维度，必须是 8 的倍数且 ≤128；
> - dense 模式：qkv 最后一维 = `(num_heads + 2*num_kv_heads)*128`；
> - sparse 模式：qkv 最后一维 = `(num_heads + 2*num_kv_heads + num_index_heads +1)*128`；
> - `num_index_heads=0`代表 dense 模式，无 index 分支。

### 计算公式

**主分支 Q RMS‑Norm**

​	 $t$为token索引，$h$为head索引，$d$为head内维度索引： $$ \text{rms}_{t,h}= \sqrt{\frac{1}{128}\sum_{d=0}^{127} q_{t,h,d}^2 + \epsilon} $$ $$ q_{\text{norm},t,h,d}= \frac{q_{t,h,d}}{\text{rms}_{t,h}} \cdot \text{q\_norm\_weight}_{d} $$ 

**主分支 K RMS‑Norm**

​	 $$ \text{rms\_k}_{t,h}= \sqrt{\frac{1}{128}\sum_{d=0}^{127} k_{t,h,d}^2 + \epsilon} $$ $$ k_{\text{norm},t,h,d}= \frac{k_{t,h,d}}{\text{rms\_k}_{t,h}} \cdot \text{k\_norm\_weight}_{d} $$ 

**RoPE旋转（主分支Q、K，Index‑Q、Index‑K共用同一套cos/sin）** 

​	对位置 $m=\text{positions}[t]$，取 $\cos(\theta),\sin(\theta)$ 来自 $\text{cos\_sin\_cache}[m]$： $$ \begin{cases} x'_{2i}=x_{2i}\cos\theta - x_{2i+1}\sin\theta \\ x'_{2i+1}=x_{2i}\sin\theta + x_{2i+1}\cos\theta \end{cases} $$

 **Index分支 Q RMS‑Norm（仅$\text{num\_index\_heads}>0$且不$\text{skip\_index\_branch}$）**

​	 $$ \text{rms\_iq}_{t,h}= \sqrt{\frac{1}{128}\sum_{d=0}^{127} \text{iq}_{t,h,d}^2 + \epsilon} $$ $$ \text{iq}_{\text{norm},t,h,d}= \frac{\text{iq}_{t,h,d}}{\text{rms\_iq}_{t,h}} \cdot \text{index\_q\_norm\_weight}_{d} $$ 

**Index分支 K RMS‑Norm（仅$\text{num\_index\_heads}>0$且不$\text{skip\_index\_branch}$）**

​	 $$ \text{rms\_ik}_{t}= \sqrt{\frac{1}{128}\sum_{d=0}^{127} \text{ik}_{t,d}^2 + \epsilon} $$ $$ \text{ik}_{\text{norm},t,d}= \frac{\text{ik}_{t,d}}{\text{rms\_ik}_{t}} \cdot \text{index\_k\_norm\_weight}_{d} $$ 

**Q FP8‑E4M3可选量化（$\text{q\_fp8\_out}$有效时）**

​	 $q'$ 为主分支经过Norm+RoPE后的Q张量： $$ q_{\text{fp8},t,h,d}= \text{clamp}\big(\text{round}\big(q'_{t,h,d} \cdot \text{q\_fp8\_scale}\big), -128, 127\big) $$ 

**分页 KV‑Cache写入**

​	 $$ \text{kv\_cache}\big[\text{block\_idx},\text{head\_idx},\text{offset},:\big] = \text{concat}\big(k'_{t,h,:},\ v_{t,h,:}\big) $$ $\text{block\_idx},\text{offset}$由$\text{slot\_mapping}[t]$解析得到；$\text{block\_size}$为每个 cache 块内可存放 token 数量。

 **分页 Index‑Cache写入**

​	 $$ \text{index\_cache}\big[\text{block\_idx},\text{offset},:\big] = \text{ik}'_{t,:} $$ $\text{block\_idx},\text{offset}$由$\text{index\_slot\_mapping}[t]$（未提供则复用$\text{slot\_mapping}[t]$）解析得到。

### 参数说明

- **qkv** (torch.Tensor, 入参 / 出参): 打包 QKV 输入张量，原地可被改写；shape`[N, qkv_row]`，fp16/bf16，CUDA 连续；`N=num_tokens`。
- **q_norm_weight** (torch.Tensor, 入参): Q 归一化权重，只读，shape`[128]`，与 qkv 同 dtype，CUDA。
- **k_norm_weight** (torch.Tensor, 入参): K 归一化权重，只读，shape`[128]`，与 qkv 同 dtype，CUDA。
- **cos_sin_cache** (torch.Tensor, 入参): RoPE 预计算 cos/sin 缓存，shape`[max_pos, rotary_dim]`，与 qkv 同 dtype，CUDA 连续。
- **positions** (torch.Tensor, 入参): token 序列位置索引，shape`[N]`，int64(long)，CUDA。
- **num_heads** (int, 入参): 主分支 Q 注意力头数。
- **num_kv_heads** (int, 入参): 主分支 KV 头数。
- **rotary_dim** (int, 入参): RoPE 旋转维度，8 的倍数，取值范围`0 < rotary_dim ≤128`。
- **eps** (float, 入参): RMS‑Norm 数值稳定小量，>0，典型值\(10^{-6}\)。
- **index_q_norm_weight** (Optional [torch.Tensor], 入参): Index‑Q 归一化权重，shape`[128]`；开启 index 分支时必须提供，与 qkv 同 dtype。
- **index_k_norm_weight** (Optional [torch.Tensor], 入参): Index‑K 归一化权重，shape`[128]`；开启 index 分支时必须提供，与 qkv 同 dtype。
- **num_index_heads** (int, 入参): Index‑Q 头数；等于 0 代表 dense 模式，不启用 index 分支；大于 0 为 sparse 模式。
- **slot_mapping** (Optional [torch.Tensor], 入参): KV‑Cache 槽位映射，shape`[N]`，int64；开启 kv_cache 插入时必须传入。
- **index_slot_mapping** (Optional [torch.Tensor], 入参): Index‑Cache 槽位映射；不传则复用 slot_mapping；shape`[N]` int64。
- **kv_cache** (Optional [torch.Tensor], 入参 / 出参): 分页主 KV 缓存；sparse 模式下才允许传入；逻辑 shape`[nb, nkv, bs, 2*128]`；支持 bf16/fp16 或者 fp8‑e4m3 (uint8 存储)；要求最后一维`stride(3)==1`。
- **index_cache** (Optional [torch.Tensor], 入参 / 出参): Index 分支分页缓存；sparse 模式且处理 index 分支时使用；dtype 支持与 qkv 一致或 fp8‑e4m3。
- **block_size** (int, 入参): cache 块内 token 容量，对应 kv_cache 第二维 bs。
- **q_out** (Optional [torch.Tensor], 入参 / 出参): 主分支输出 Q 张量，shape`[N, num_heads*128]`，与 qkv 同 dtype，CUDA 连续；不为 None 时将 norm+rope 后的 Q 写出到此张量，不依赖 qkv 原地输出。
- **index_q_out** (Optional [torch.Tensor], 入参 / 出参): Index‑Q 输出张量，shape`[N, num_index_heads*128]`；支持原始半精度或 fp8‑e4m3；sparse index 分支生效。
- **kv_cache_dtype** (str, 入参): KV 缓存数据类型字符串，`"auto"`使用原始半精度，fp8 模式对应 fp8‑e4m3。
- **skip_index_branch** (bool, 入参): 是否跳过 Index 分支计算；sparse 模式下可置 True 关闭 index 逻辑。
- **q_fp8_out** (Optional [torch.Tensor], 入参 / 出参): FP8‑E4M3 Q 输出张量，shape`[N, num_heads*128]`，float8_e4m3fn，CUDA 连续。
- **q_fp8_scale** (float, 入参): Q 做 FP8 量化的缩放系数，必须 > 0；仅 q_fp8_out 有效时生效。

### 返回值

无返回值 (`None`)

- qkv：部分路径原地更新；
- q_out：可选输出，主分支 Norm+RoPE 后的 Q；
- index_q_out：可选输出，Index 分支 Norm+RoPE 后的 Index‑Q；
- q_fp8_out：可选输出，FP8‑E4M3 量化 Q；
- kv_cache：可选原地写入，主分支分页 KV 缓存；
- index_cache：可选原地写入，Index 分支分页缓存。

### 约束与调用

- 全部张量必须位于 CUDA 设备；
- qkv、q_norm_weight、k_norm_weight、index_q_norm_weight/index_k_norm_weight (如有) 仅支持 float16 /bfloat16；
- positions、slot_mapping、index_slot_mapping (如有) 必须为 int64 (long)；
- cos_sin_cache dtype 与 qkv 保持一致，shape`[max_pos, rotary_dim]`，必须 contiguous；
- qkv：dense 模式最后一维：`(num_heads + 2*num_kv_heads)*128`；sparse 模式：`(num_heads + 2*num_kv_heads + num_index_heads +1)*128`；
- `rotary_dim`必须 > 0、是 8 的倍数、≤128；
- `num_index_heads>0`为 sparse 模式；kv_cache 插入仅允许 sparse 模式；
- 开启 index 分支 (`num_index_heads>0 && !skip_index_branch`)，必须提供`index_q_norm_weight`、`index_k_norm_weight`；
- kv_cache 逻辑 shape `[nb, nkv, block_size, 2*128]`，要求`stride(3)==1`；dtype：auto 与 qkv 一致，fp8 模式底层存储 uint8；
- q_out、index_q_out、q_fp8_out 传入时必须是 CUDA contiguous；
- q_fp8_scale 必须为有限正数；
- N 可以等于 0，空 token 直接返回；
- block_size 为正整数。

### 调用示例

```
import torch
import mcoplib.op as op

device = "cuda"

# 参数配置
N = 1024        # num_tokens
num_heads = 128
num_kv_heads = 8
num_index_heads = 16
rotary_dim = 64
block_size = 256
nb = 2048
max_pos = 8192
eps = 1e-6
skip_index_branch = False
kv_cache_dtype = "auto"
q_fp8_scale = 1.0

# 计算qkv最后一维
kHeadDim = 128
has_index = num_index_heads > 0
if has_index:
    qkv_row = (num_heads + 2*num_kv_heads + num_index_heads + 1) * kHeadDim
else:
    qkv_row = (num_heads + 2*num_kv_heads) * kHeadDim

# 输入张量
qkv = torch.randn(N, qkv_row, dtype=torch.bfloat16, device=device).contiguous()
q_norm_weight = torch.randn(kHeadDim, dtype=torch.bfloat16, device=device)
k_norm_weight = torch.randn(kHeadDim, dtype=torch.bfloat16, device=device)
cos_sin_cache = torch.randn(max_pos, rotary_dim, dtype=torch.bfloat16, device=device).contiguous()
positions = torch.randint(0, max_pos, size=(N,), dtype=torch.long, device=device)

# index分支权重，sparse模式才有效
index_q_norm_weight = torch.randn(kHeadDim, dtype=torch.bfloat16, device=device) if has_index else None
index_k_norm_weight = torch.randn(kHeadDim, dtype=torch.bfloat16, device=device) if has_index else None

# cache相关，sparse模式
slot_mapping = torch.randint(0, nb*block_size, size=(N,), dtype=torch.long, device=device) if has_index else None
index_slot_mapping = None

# kv_cache [nb, nkv, block_size, 2*128]
kv_cache = torch.empty(nb, num_kv_heads, block_size, 2*kHeadDim, dtype=torch.bfloat16, device=device) if has_index else None
index_cache = torch.empty(nb, block_size, kHeadDim, dtype=torch.bfloat16, device=device) if (has_index and not skip_index_branch) else None

# 可选输出
q_out = torch.empty(N, num_heads*kHeadDim, dtype=torch.bfloat16, device=device).contiguous()
index_q_out = torch.empty(N, num_index_heads*kHeadDim, dtype=torch.bfloat16, device=device).contiguous() if (has_index and not skip_index_branch) else None
q_fp8_out = torch.empty(N, num_heads*kHeadDim, dtype=torch.float8_e4m3fn, device=device).contiguous()

# 算子调用
op.fused_minimax_m3_qknorm_rope_kv_insert(
    qkv=qkv,
    q_norm_weight=q_norm_weight,
    k_norm_weight=k_norm_weight,
    cos_sin_cache=cos_sin_cache,
    positions=positions,
    num_heads=num_heads,
    num_kv_heads=num_kv_heads,
    rotary_dim=rotary_dim,
    eps=eps,
    index_q_norm_weight=index_q_norm_weight,
    index_k_norm_weight=index_k_norm_weight,
    num_index_heads=num_index_heads,
    slot_mapping=slot_mapping,
    index_slot_mapping=index_slot_mapping,
    kv_cache=kv_cache,
    index_cache=index_cache,
    block_size=block_size,
    q_out=q_out,
    index_q_out=index_q_out,
    kv_cache_dtype=kv_cache_dtype,
    skip_index_branch=skip_index_branch,
    q_fp8_out=q_fp8_out,
    q_fp8_scale=q_fp8_scale
)

torch.cuda.synchronize()
print("fused_minimax_m3_qknorm_rope_kv_insert computation completed")
print(f"qkv shape: {qkv.shape}, dtype: {qkv.dtype}")
print(f"q_out shape: {q_out.shape}, dtype: {q_out.dtype}")
print(f"q_fp8_out shape: {q_fp8_out.shape}, dtype: {q_fp8_out.dtype}")
if index_q_out is not None:
    print(f"index_q_out shape: {index_q_out.shape}, dtype: {index_q_out.dtype}")
print(f"num_tokens(N) = {N}")
```
## 166. fused_unpack

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```python
def fused_unpack(
    packed: torch.Tensor,
    topk: int,
    n: int,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    scale: torch.Tensor
) -> None
```

> 说明：该算子通过 `TORCH_LIBRARY` 注册到 `torch.ops`（CUDA 后端分发，`torch::kCUDA`），
> Python 侧通过 `torch.ops._C.fused_unpack(...)` 调用。`topk_weights`、`topk_ids`、`scale` 由调用方预分配并传入
> （`Tensor(a!)` / `Tensor(b!)` / `Tensor(c!)`），算子无返回值。

### 功能描述

fused_unpack 算子是 MoE（混合专家）量化路由链路中的**解包（unpack）算子**：将上游算子以紧凑格式**打包存放**的路由结果，一次性拆解为三个独立的输出张量——专家权重 `topk_weights`、专家索引 `topk_ids` 与量化缩放因子 `scale`。在量化 MoE（如 fp8/int8 block-wise）推理链路中，gating 的 Top-K 路由结果常与量化 scale 一起以打包形式写入显存，用于减少中间张量数量与 kernel 调用次数；在 expert GEMM 消费这些结果之前，由本算子在单次 CUDA kernel 内完成并行拆包，供后续计算直接使用。

处理流程（对每个 token 的每个选中专家）：

1. 从 `packed` 的对应位置解码出该专家的路由权重，写入 `topk_weights`；
2. 解码出专家索引（全局专家编号），写入 `topk_ids`；
3. 提取该 token（或该专家）的量化缩放因子，写入 `scale`，供后续反量化使用。

### 计算公式

符号约定：

- $n$ ：token 数（入参 `n` ）；$K$ ：每 token 选择的专家数（入参 `topk` ）
- `packed` 为上游打包张量，内部按实现约定的编码格式紧凑存放每对 (权重, 索引, 缩放因子)

对 $i \in [0, n)$ 、 $j \in [0, K)$ ：

$$
\text{topk\_weights}[i, j] = \text{decode\_w}\left( \text{packed},\ i,\ j \right)
$$



$$
\text{topk\_ids}[i, j] = \text{decode\_id}\left( \text{packed},\ i,\ j \right)
$$



$$
\text{scale}[i] \ (\text{或}\ \text{scale}[i, j]) = \text{decode\_scale}\left( \text{packed},\ i,\ j \right)
$$

> 注：`decode_*` 表示对打包编码的解析与必要的类型转换（如定点/浮点还原、缩放系数提取），
> 具体编码位宽、排布与端序以实际 kernel 实现为准，本节公式为通用解包语义。

### 参数说明

- **packed** (torch.Tensor, 入参): 打包输入张量，CUDA 设备，只读；内部紧凑存放 $n$ 个 token 各自的 topk 组 （权重, 专家索引, 缩放因子） ，其形状与数据类型由上游打包算子的输出布局决定
- **topk** (int, 入参): 每个 token 选择的专家数 $K$ ，必须为正整数
- **n** (int, 入参): 处理的 token 数，必须为正整数
- **topk_weights** (torch.Tensor, 出参): 路由权重张量，由调用方预分配，典型形状为 [n, topk]，浮点类型；存放解包（及必要类型还原）后的专家权重
- **topk_ids** (torch.Tensor, 出参): 专家索引张量，由调用方预分配，典型形状为 [n, topk]，整数类型；存放每个 token 选中的 topk 个专家的全局索引
- **scale** (torch.Tensor, 出参): 量化缩放因子张量，由调用方预分配，典型形状为 [n] 或 [n, topk]，浮点类型；存放反量化所需的缩放系数

### 返回值

无返回值（None）。解包结果分别写入出参 `topk_weights`、`topk_ids`、`scale`。

### 约束与调用

- packed、topk_weights、topk_ids、scale 必须位于同一 CUDA 设备上
- `topk > 0`、`n > 0`
- 三个输出张量由调用方预分配，其形状、数据类型需与实现约定一致（典型为 topk_weights [n, topk] 浮点、topk_ids [n, topk] 整数、scale [n] 或 [n, topk] 浮点）
- packed 的元素总数与编码布局需足以覆盖 $n \times K$ 组解码数据，否则将越界读取
- 本算子仅做解码与搬运，不包含数值计算（如 softmax/归一化）；权重还原（反量化）由消费方结合 scale 完成

### 调用示例

```python
import torch
import torch.ops._C as ops  # vLLM 自定义算子库

device = "cuda"
# ---- MoE 量化路由解包典型配置 ----
n = 4096          # token 数
topk = 8          # 每 token 选择的专家数
num_experts = 256

# ---- packed：上游打包结果（布局/类型以实际打包算子为准，此处仅为示意）----
# 示意：每 token 的 topk 组 (weight, id) 以 uint8 紧凑编码存放
packed = torch.randint(0, 256, (n, topk * 4,), dtype=torch.uint8, device=device)

# ---- 预分配输出张量 ----
topk_weights = torch.empty(n, topk, dtype=torch.float32, device=device)
topk_ids = torch.empty(n, topk, dtype=torch.int32, device=device)
scale = torch.empty(n, dtype=torch.float32, device=device)

# ---- 调用 fused_unpack 算子 ----
ops.fused_unpack(
    packed,
    topk,
    n,
    topk_weights,
    topk_ids,
    scale
)
torch.cuda.synchronize()

print("fused_unpack computation completed")
print(f"packed shape: {packed.shape}")
print(f"topk_weights shape: {topk_weights.shape}, dtype: {topk_weights.dtype}")
print(f"topk_ids shape: {topk_ids.shape}, dtype: {topk_ids.dtype}")
print(f"scale shape: {scale.shape}, dtype: {scale.dtype}")
```
## 167. ggml_moe_a8

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

## 算子注册接口

```
ops.def(
  "ggml_moe_a8(Tensor X, Tensor W, "
  "Tensor sorted_token_ids, Tensor expert_ids, "
  "Tensor num_tokens_post_padded, int type, "
  "SymInt row, SymInt top_k, SymInt tokens) -> Tensor");
```

## C++ 函数签名

```
torch::Tensor ggml_moe_a8(torch::Tensor X, torch::Tensor W,
                          torch::Tensor sorted_token_ids,
                          torch::Tensor expert_ids,
                          torch::Tensor num_tokens_post_padded, int64_t type,
                          int64_t row, int64_t top_k, int64_t tokens);
```

## 功能说明

GGML 量化 MoE CUDA 算子，输入特征先执行 q8_1 量化，再按专家路由信息，调用对应 GGML 量化矩阵核完成 MoE 加权计算。支持多种 GGML 量化权重类型，输出聚合后的 MoE 中间结果。

$$ Y_{i,:} = X_{i,:} W_{e(i)} $$

- $X$：`X`，原始输入 token 特征，$[N_{token}, H_{dim}]$

- $W_{e(i)}$：`W`，第 $e(i)$ 个专家的 GGML 量化权重

- $Y$：输出张量，$[N_{token}\times top\_k, row]$ -
- $e(i)$：由`sorted_token_ids`、`expert_ids`指定每个 token 分配的专家编号

## 张量约束

- 维度要求：`X`为二维张量；`W`为 GGML 量化权重存储张量；`sorted_token_ids`、`expert_ids`、`num_tokens_post_padded`为一维 int32 张量
- 形状要求：`X`形状为\([tokens, col]\)；输出Y形状自动推导为\([tokens \times top\_k, row]\)
- 内存布局：输入张量需为 CUDA 连续张量
- 设备要求：全部张量必须在同一 CUDA 设备

## 参数表

表格

| 参数                   | 方向 | 形状                           | 布局       | dtype            | 说明                                     |
| ---------------------- | ---- | ------------------------------ | ---------- | ---------------- | ---------------------------------------- |
| X                      | IN   | \([tokens, col]\)              | contiguous | float / bfloat16 | Token 原始输入特征                       |
| W                      | IN   | 量化打包权重                   | contiguous | uint8            | GGML 专家量化权重                        |
| sorted_token_ids       | IN   | \([N_{active}]\)               | contiguous | int32            | 路由排序后的 token 索引                  |
| expert_ids             | IN   | \([N_{active}]\)               | contiguous | int32            | 每个 token 对应的专家 ID                 |
| num_tokens_post_padded | IN   | \([1]\)                        | contiguous | int32            | Padding 之后有效 token 数量              |
| type                   | IN   | —                              | —          | int64            | GGML 量化类型编号，2~14 对应不同量化格式 |
| row                    | IN   | —                              | —          | int64            | 权重矩阵输出维度大小                     |
| top_k                  | IN   | —                              | —          | int64            | MoE 每个 token 选取专家数量              |
| tokens                 | IN   | —                              | —          | int64            | 输入 token 总数                          |
| 返回值 Y               | OUT  | \([tokens\times top\_k, row]\) | contiguous | 同 X             | MoE 矩阵乘结果                           |

## Python 调用示例

```
import torch

tokens = 1024
col = 7168
row = 2048
top_k = 8
type_id = 12

X = torch.randn((tokens, col), dtype=torch.bfloat16, device="cuda")
W = torch.empty((), dtype=torch.uint8, device="cuda")
sorted_token_ids = torch.randint(0, tokens, (tokens*top_k,), dtype=torch.int32, device="cuda")
expert_ids = torch.randint(0, 256, (tokens*top_k,), dtype=torch.int32, device="cuda")
num_tokens_post_padded = torch.tensor([tokens], dtype=torch.int32, device="cuda")

Y = torch.ops.custom.ggml_moe_a8(X, W, sorted_token_ids, expert_ids, num_tokens_post_padded, type_id, row, top_k, tokens)
```
## 168. grouped_topk

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```python
def grouped_topk(
    scores: torch.Tensor,
    n_group: int,
    topk_group: int,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float,
    bias: torch.Tensor,
    scoring_func: int
) -> tuple[torch.Tensor, torch.Tensor]
```

> 说明：该算子通过 `TORCH_LIBRARY` 注册到 `torch.ops`（CUDA 后端分发，`torch::kCUDA`），
> Python 侧通过 `torch.ops._C.grouped_topk(...)` 调用，返回 `(topk_values, topk_indices)` 二元组。

### 功能描述

grouped_topk 算子实现混合专家（MoE）架构中 DeepSeek-V3 风格的**分组 Top-K 专家路由**（grouped top-k gating）。与直接从全部专家中选取 Top-K 不同，该算子采用「**先选组、再选专家**」的两阶段策略：先将全部专家按顺序均分为 n_group 个组，根据各组内专家得分（叠加专家偏置 bias）选出得分最高的 topk_group 个组，再在被选中组的专家集合中选出全局 Top-K 个专家及其权重。该策略在保证路由精度的同时限制候选专家范围，降低 MoE 层的计算与通信开销，是 DeepSeek 系列大模型 gating 网络的核心算子。

算子内部处理流程：

1. **评分变换**：根据 `scoring_func` 对输入分数做变换——`SCORING_NONE`（0）直接使用原始分数，`SCORING_SIGMOID`（1）先执行 sigmoid 将 logits 映射为 (0,1) 区间的门控概率（DeepSeek-V3 的 sigmoid 路由）；
2. **组得分计算**：将 num_experts 个专家均分为 n_group 组（每组 $\text{num\_experts}/\text{n\_group}$ 个专家），对每个 token 计算每组内「变换后得分 + 专家偏置 bias」的组内最大值，作为该组的组得分；
3. **组选择**：按组得分选出 topk_group 个组，其余组的专家全部掩蔽（不参与后续专家选择）；
4. **专家选择**：在选中组的专家范围内，按变换后得分（不含 bias）选出得分最高的 topk 个专家，得到专家索引与原始权重；
5. **权重归一化（可选）**：若 `renormalize` 为 True，将每个 token 的 topk 权重除以它们的和，使权重之和为 1；
6. **路由缩放**：将权重乘以 `routed_scaling_factor`（DeepSeek-V3 典型值为 2.5），得到最终路由权重。

### 计算公式

符号约定：

- $N$ ：token 数（ `scores.size(0)` ），$E$ ：专家总数（ `scores.size(1)` ）
- $G$ ：分组数 n_group，$G_k$ ：选择的组数 topk_group，$K$ ：选择的专家数 topk
- 每组专家数 $E_g = E / G$ ；第 $m$ 组包含专家索引区间 $[m E_g, (m+1) E_g)$
- $s_{i,e}$ ：第 $i$ 个 token 对第 $e$ 个专家的原始得分（logits）

**第 1 步：评分变换**

$$
s'_{i,e} =
\begin{cases}
\text{sigmoid}(s_{i,e}) = \dfrac{1}{1 + e^{-s_{i,e}}}, & \text{scoring\_func} = 1 \ (\text{SCORING\_SIGMOID}) \\[6pt]
s_{i,e}, & \text{scoring\_func} = 0 \ (\text{SCORING\_NONE})
\end{cases}
$$

**第 2 步：组得分（叠加专家偏置后的组内最大得分）**

$$
g_{i,m} = \max_{e \in \text{group } m} \left( s'_{i,e} + \text{bias}_e \right), \quad m \in [0, G)
$$

其中 $\text{bias} \in \mathbb{R}^{E}$ 为专家偏置张量，仅在组选择阶段参与计算。

**第 3 步：组选择**

按 $g_{i,m}$ 降序选取前 $G_k$ 个组，得到组掩码：

$$
M_{i,m} = \mathbb{I}\left( \text{rank}(g_{i,m}) < G_k \right)
$$

**第 4 步：专家选择（在选中组的专家范围内取 Top-K，按不含 bias 的变换后得分）**

$$
\mathcal{T}_i = \text{topk}\left( \left\{ s'_{i,e} \,\middle|\, M_{i, \lfloor e / E_g \rfloor} = 1 \right\}, K \right)
$$



$$
\text{topk\_indices}_{i,j} = \text{idx}_{i,j}, \quad w_{i,j} = s'_{i,\text{idx}_{i,j}}, \quad j \in [0, K)
$$

**第 5 步：权重归一化（可选）与路由缩放**

$$
\bar{w}_{i,j} =
\begin{cases}
\dfrac{w_{i,j}}{\sum_{j'=0}^{K-1} w_{i,j'}}, & \text{renormalize} = \text{True} \\[8pt]
w_{i,j}, & \text{renormalize} = \text{False}
\end{cases}
$$



$$
\text{topk\_values}_{i,j} = \bar{w}_{i,j} \times \text{routed\_scaling\_factor}
$$

### 参数说明

- **scores** (torch.Tensor, 入参): gating 网络输出的原始得分张量，形状为 [num_tokens, num_experts]，2 维 CUDA 张量
- **n_group** (int, 入参): 专家分组数 $G$ ，必须满足 $G > 0$ 、 $G \leq 32$ ，且 num_experts 能被其整除
- **topk_group** (int, 入参): 参与专家选择的组数 $G_k$ ，必须满足 $0 < G_k \leq G$
- **topk** (int, 入参): 每个 token 最终选择的专家数 $K$ ，必须满足 $0 < K \leq 32$ 且 $K \leq G_k \cdot (E / G)$
- **renormalize** (bool, 入参): 是否对选出的 topk 权重做归一化（除以权重和）
- **routed_scaling_factor** (float, 入参): 路由权重缩放因子，在（可选的）归一化之后对每个专家权重做乘法缩放
- **bias** (torch.Tensor, 入参): 专家偏置张量，形状为 [num_experts]（或可按元素对应到专家维度的形状），仅在**组选择**阶段叠加到变换后得分上，不参与组内专家排序
- **scoring_func** (int, 入参): 评分变换方式，取值 `SCORING_NONE = 0`（恒等）或 `SCORING_SIGMOID = 1`（sigmoid），其他取值报错

### 返回值

二元组 `(topk_values, topk_indices)`：

- **topk_values** (torch.Tensor): 路由权重张量，形状为 [num_tokens, topk]，**固定 float32** 输出（避免 Python 端二次类型转换），存放经（可选）归一化与 routed_scaling_factor 缩放后的专家权重
- **topk_indices** (torch.Tensor): 专家索引张量，形状为 [num_tokens, topk]，**int32**，存放每个 token 选中的 topk 个专家在全部专家中的索引（全局索引，取值范围 $[0, E)$ ）

### 约束与调用

- scores 必须为 CUDA 设备上的 **2 维**张量，形状为 [num_tokens, num_experts]
- `n_group > 0`、`topk > 0`、`topk_group > 0`，且 `topk_group <= n_group`
- num_experts 必须能被 n_group 整除（ `num_experts % n_group == 0` ）
- 当前实现限制 `n_group <= 32`、`topk <= 32`
- `topk <= topk_group * (num_experts / n_group)`（保证选中组内的专家总数足以选出 topk 个）
- `scoring_func` 必须为 0（SCORING_NONE）或 1（SCORING_SIGMOID）
- bias 的标量类型与 scores 可不同，内部按类型分发处理，但其专家维度需与 num_experts 对应
- 输出张量由算子内部以 float32 / int32 在 CUDA 上分配，调用方无需预分配

### 调用示例

```python
import torch
import torch.ops._C as ops  # vLLM 自定义算子库

device = "cuda"
# ---- DeepSeek-V3 典型路由配置 ----
num_tokens = 4096
num_experts = 256          # 专家总数
n_group = 8                # 分 8 组，每组 32 个专家
topk_group = 4             # 选取得分最高的 4 个组
topk = 8                   # 每组候选内选全局 Top-8 专家
renormalize = True
routed_scaling_factor = 2.5
SCORING_SIGMOID = 1        # DeepSeek-V3 使用 sigmoid 路由

# gating 网络原始输出（logits）
scores = torch.randn(num_tokens, num_experts, dtype=torch.float32, device=device)
# 专家偏置（组选择阶段使用）
bias = torch.randn(num_experts, dtype=torch.float32, device=device)

# ---- 调用 grouped_topk 算子 ----
topk_values, topk_indices = ops.grouped_topk(
    scores,
    n_group,
    topk_group,
    topk,
    renormalize,
    routed_scaling_factor,
    bias,
    SCORING_SIGMOID
)
torch.cuda.synchronize()

print("grouped_topk computation completed")
print(f"scores shape: {scores.shape}")
print(f"topk_values shape: {topk_values.shape}, dtype: {topk_values.dtype}")
print(f"topk_indices shape: {topk_indices.shape}, dtype: {topk_indices.dtype}")
print(f"weights sum (first 4 tokens): {topk_values[:4].sum(dim=-1).tolist()}")
print(f"selected experts (first token): {topk_indices[0].tolist()}")
```
## 169. minimax_allreduce_rms

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```python
def minimax_allreduce_rms(
    input: torch.Tensor,
    norm_weight: torch.Tensor,
    workspace: torch.Tensor,
    rank: int,
    nranks: int,
    eps: float
) -> torch.Tensor
```

### 功能描述

minimax_allreduce_rms 算子是融合 All-Reduce 集合通信与 RMS 归一化的自定义算子，基于 MiniMax 优化实现。该算子先对输入张量执行 All-Reduce 求和（跨进程规约），再对规约结果执行 RMS（Root Mean Square）归一化，通过单步核函数完成通信与计算融合，减少分布式场景下的内存读写与 kernel 启动开销，提升大模型推理/训练效率。

- 计算公式：

All-Reduce 求和，将所有进程的输入张量规约求和：

$$
\text{allreduce\_out}[i] = \sum_{r=0}^{N-1} \text{input}_r[i]
$$

RMS 归一化，对规约后的张量在特征维度计算 RMS 值并归一化：

$$
\text{rms}_{t} = \sqrt{\frac{1}{H} \sum_{h=0}^{H-1} \text{allreduce\_out}_{t,h}^2 + \text{eps}}
$$

$$
\text{output}_{t,h} = \frac{\text{allreduce\_out}_{t,h}}{\text{rms}_{t}} \cdot \text{norm\_weight}_{h}
$$

其中：

- $N$ ：参与通信的进程总数（nranks）
- $r$ ：进程索引（rank）
- $t \in [0, T)$ ：token 索引，$T$ 为 token 总数
- $h \in [0, H)$ ：特征维度索引，$H$ 为隐藏层维度（hidden_dim）
- $\text{input} \in \mathbb{R}^{T \times H}$ ：输入张量，bf16/fp16
- $\text{norm\_weight} \in \mathbb{R}^{H}$ ：RMS 归一化权重
- $\text{output} \in \mathbb{R}^{T \times H}$ ：归一化后的输出张量
- $\text{workspace}$ ：通信工作区缓冲区

### 参数说明

- **input** (torch.Tensor, 入参): 原始输入张量，形状为 [T, H]，数据类型为 bfloat16 或 float16，存储待规约与归一化的数据
- **norm_weight** (torch.Tensor, 入参): RMS 归一化权重张量，形状为 [H]，数据类型与 input 一致，用于特征维度的缩放
- **workspace** (torch.Tensor, 入参): 通信工作区缓冲区张量，用于 All-Reduce 操作的中间数据存储，需预分配足够空间
- **rank** (int, 入参): 当前进程在通信组中的索引，范围 [0, nranks)
- **nranks** (int, 入参): 参与通信的进程总数
- **eps** (float, 入参): 数值稳定小量，用于避免 RMS 计算中除零或数值溢出（通常取 1e-6）

### 返回值

torch.Tensor: 归一化后的输出张量，形状与 input 一致（[T, H]），数据类型与 input 相同，存储 All-Reduce 规约并 RMS 归一化后的结果。

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 输入张量 input 支持的数据类型：bfloat16、float16
- norm_weight 的数据类型必须与 input 一致，形状必须为 [H]（与 input 最后一维匹配）
- workspace 必须预分配足够的通信缓冲区空间
- rank 必须满足 $0 \leq \text{rank} < \text{nranks}$
- 算子内部通过 PDL（Programmatic Dependent Launch）机制优化 kernel 启动延迟
- 返回的输出张量为新分配的张量（torch::empty_like(input)）

### 调用示例

```python
import torch
import mcoplib.op as op

# 定义运行设备
device = "cuda"

# 定义算子所需的参数
num_tokens = 8
hidden_size = 4096
rank = 0
nranks = 4

# 创建输入张量
input_tensor = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
norm_weight = torch.randn(hidden_size, dtype=torch.bfloat16, device=device)

# 创建工作区缓冲区（大小由通信库要求决定）
workspace = torch.empty(1024 * 1024, dtype=torch.uint8, device=device)  # 示例大小

# 定义数值稳定小量
eps = 1e-6

# 调用 minimax_allreduce_rms 算子
output = op.minimax_allreduce_rms(
    input_tensor,
    norm_weight,
    workspace,
    rank,
    nranks,
    eps
)

print("minimax_allreduce_rms computation completed")
print(f"input shape: {input_tensor.shape}, dtype: {input_tensor.dtype}")
print(f"output shape: {output.shape}, dtype: {output.dtype}")
```
## 170. minimax_allreduce_rms_qk

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```python
def minimax_allreduce_rms_qk(
    qkv: torch.Tensor,
    norm_weight_q: torch.Tensor,
    norm_weight_k: torch.Tensor,
    workspace: torch.Tensor,
    q_size: int,
    kv_size: int,
    rank: int,
    nranks: int,
    eps: float
) -> Tuple[torch.Tensor, torch.Tensor]
```

### 功能描述

minimax_allreduce_rms_qk 算子是融合 All-Reduce 集合通信与 RMS 归一化的自定义算子，专门针对 QKV（Query-Key-Value）融合张量优化实现。该算子将输入的 QKV 张量拆分为 Q（查询）与 K（键）分量，分别执行 All-Reduce 求和与 RMS 归一化，通过单步核函数完成通信与计算融合，减少分布式场景下的内存读写与 kernel 启动开销，提升大模型注意力机制的计算效率。

- 计算公式：

QKV 拆分，将输入张量按特征维度拆分为 Q 与 K 分量：

$$
\text{Q} = \text{qkv}[:, :q\_size], \quad \text{K} = \text{qkv}[:, q\_size : q\_size + kv\_size]
$$

All-Reduce 求和，分别对 Q 与 K 执行跨进程规约：

$$
\text{Q\_allreduce}[i] = \sum_{r=0}^{N-1} \text{Q}_r[i], \quad \text{K\_allreduce}[i] = \sum_{r=0}^{N-1} \text{K}_r[i]
$$

RMS 归一化，分别对 Q 与 K 执行 RMS 归一化：

$$
\text{rms\_q}_{t} = \sqrt{\frac{1}{q\_size} \sum_{h=0}^{q\_size-1} \text{Q\_allreduce}_{t,h}^2 + \text{eps}}
$$

$$
\text{q\_out}_{t,h} = \frac{\text{Q\_allreduce}_{t,h}}{\text{rms\_q}_{t}} \cdot \text{norm\_weight\_q}_{h}
$$

$$
\text{rms\_k}_{t} = \sqrt{\frac{1}{kv\_size} \sum_{h=0}^{kv\_size-1} \text{K\_allreduce}_{t,h}^2 + \text{eps}}
$$

$$
\text{k\_out}_{t,h} = \frac{\text{K\_allreduce}_{t,h}}{\text{rms\_k}_{t}} \cdot \text{norm\_weight\_k}_{h}
$$

其中：

- $N$ ：参与通信的进程总数（nranks）
- $t \in [0, T)$ ：token 索引，$T$ 为 token 总数
- $\text{qkv} \in \mathbb{R}^{T \times (q\_size + 2 \times kv\_size)}$ ：输入 QKV 融合张量
- $\text{norm\_weight\_q} \in \mathbb{R}^{q\_size}$ ：Q 分量 RMS 归一化权重
- $\text{norm\_weight\_k} \in \mathbb{R}^{kv\_size}$ ：K 分量 RMS 归一化权重
- $\text{q\_out} \in \mathbb{R}^{T \times q\_size}$ ：归一化后的 Q 输出张量
- $\text{k\_out} \in \mathbb{R}^{T \times kv\_size}$ ：归一化后的 K 输出张量

### 参数说明

- **qkv** (torch.Tensor, 入参): QKV 融合输入张量，形状为 [T, q_size + 2*kv_size]，数据类型为 bfloat16 或 float16，需为连续张量，存储待规约与归一化的 QKV 数据
- **norm_weight_q** (torch.Tensor, 入参): Q 分量 RMS 归一化权重张量，形状为 [q_size]，数据类型与 qkv 一致
- **norm_weight_k** (torch.Tensor, 入参): K 分量 RMS 归一化权重张量，形状为 [kv_size]，数据类型与 qkv 一致
- **workspace** (torch.Tensor, 入参): 通信工作区缓冲区张量，用于 All-Reduce 操作的中间数据存储，需预分配足够空间
- **q_size** (int, 入参): Q 分量的特征维度大小
- **kv_size** (int, 入参): K/V 分量的特征维度大小
- **rank** (int, 入参): 当前进程在通信组中的索引，范围 [0, nranks)
- **nranks** (int, 入参): 参与通信的进程总数
- **eps** (float, 入参): 数值稳定小量，用于避免 RMS 计算中除零或数值溢出（通常取 1e-6）

### 返回值

Tuple[torch.Tensor, torch.Tensor]: 返回归一化后的 Q 与 K 输出张量元组：

- q_out: 形状为 [T, q_size]，数据类型与 qkv 相同
- k_out: 形状为 [T, kv_size]，数据类型与 qkv 相同

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 输入张量 qkv 支持的数据类型：bfloat16、float16
- qkv 必须为 2 维连续张量，形状为 [T, q_size + 2*kv_size]
- norm_weight_q 形状必须为 [q_size]，norm_weight_k 形状必须为 [kv_size]
- workspace 必须预分配足够的通信缓冲区空间
- rank 必须满足 $0 \leq \text{rank} < \text{nranks}$
- 算子内部通过 PDL（Programmatic Dependent Launch）机制优化 kernel 启动延迟
- 返回的 q_out 与 k_out 为新分配的张量

### 调用示例

```python
import torch
import mcoplib.op as op

# 定义运行设备
device = "cuda"

# 定义算子所需的参数
num_tokens = 8
q_size = 4096
kv_size = 1024
rank = 0
nranks = 4

# 创建输入张量
qkv = torch.randn(num_tokens, q_size + 2 * kv_size, dtype=torch.bfloat16, device=device)
norm_weight_q = torch.randn(q_size, dtype=torch.bfloat16, device=device)
norm_weight_k = torch.randn(kv_size, dtype=torch.bfloat16, device=device)

# 创建工作区缓冲区
workspace = torch.empty(1024 * 1024, dtype=torch.uint8, device=device)  # 示例大小

# 定义数值稳定小量
eps = 1e-6

# 调用 minimax_allreduce_rms_qk 算子
q_out, k_out = op.minimax_allreduce_rms_qk(
    qkv,
    norm_weight_q,
    norm_weight_k,
    workspace,
    q_size,
    kv_size,
    rank,
    nranks,
    eps
)

print("minimax_allreduce_rms_qk computation completed")
print(f"qkv shape: {qkv.shape}, dtype: {qkv.dtype}")
print(f"q_out shape: {q_out.shape}, dtype: {q_out.dtype}")
print(f"k_out shape: {k_out.shape}, dtype: {k_out.dtype}")
```
## 171. mnnvl_lamport_all_gather

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```python
def mnnvl_lamport_all_gather(
    fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    local_buffer: int,
    multicast_buffer: int,
    epoch_buffer: int,
    stage_sz_bytes: int
) -> None
```

### 功能描述

mnnvl_lamport_all_gather 算子是基于 Lamport 时钟同步机制与多节点 NVLink（MNNVL）优化的 All-Gather 集合通信算子。该算子利用本地缓冲区（local_buffer）、多播缓冲区（multicast_buffer）与纪元缓冲区（epoch_buffer）实现跨节点的高效数据收集，通过 Lamport 时钟保证分布式系统中的操作顺序一致性，支持大规模多 GPU 集群场景下的数据聚合，提升大模型推理/训练中的通信效率与可扩展性。

- 计算公式：

All-Gather 操作将每个进程的输入数据收集到所有进程：

$$
\text{out} = \text{concat}[\text{inp}_0, \text{inp}_1, ..., \text{inp}_{N-1}]
$$

其中：

- $N$ ：参与通信的进程总数（world_size）
- $\text{inp}_r$ ：第 $r$ 个进程的输入张量
- $\text{out}$ ：输出张量，包含所有进程数据的拼接结果，长度为 $\text{inp.numel()} \times N$

数据流：

1. 将输入数据写入本地缓冲区（local_buffer）
2. 通过多播缓冲区（multicast_buffer）跨节点广播数据
3. 使用纪元缓冲区（epoch_buffer）的 Lamport 时钟同步操作顺序
4. 结果写入输出张量 out

### 参数说明

- **fa** (int, 入参): CustomAllreduce 对象的指针地址（由外部管理），用于访问通信上下文
- **inp** (torch.Tensor, 入参): 输入张量，位于 CUDA 设备上，数据类型支持 float32、float16、bfloat16，存储待收集的本地数据
- **out** (torch.Tensor, 出参): 输出张量，位于 CUDA 设备上，数据类型与 inp 一致，形状为 inp 形状的 world_size 倍，存储收集后的全局数据
- **local_buffer** (int, 入参): 本地缓冲区的指针地址，用于节点内数据暂存
- **multicast_buffer** (int, 入参): 多播缓冲区的指针地址，用于跨节点数据广播
- **epoch_buffer** (int, 入参): 纪元缓冲区的指针地址，存储 Lamport 时钟计数器（uint32 类型）
- **stage_sz_bytes** (int, 入参): 单个阶段缓冲区的大小（字节），必须足够容纳输入数据乘以 world_size

### 返回值

无返回值，计算结果直接写入出参张量 out 中。

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 输入张量 inp 支持的数据类型：float32、float16、bfloat16
- 输出张量 out 的数据类型必须与 inp 一致
- 输入输出张量必须满足弱连续性要求（_is_weak_contiguous）
- 输出张量元素数量必须等于输入张量元素数量乘以 world_size（$\text{inp.numel()} \times \text{world\_size} = \text{out.numel()}$）
- 输入数据大小乘以 world_size 不得超过阶段缓冲区大小（$\text{inp.numel()} \times \text{element\_size} \times \text{world\_size} \leq \text{stage\_sz\_bytes}$）
- local_buffer、multicast_buffer、epoch_buffer 指针必须有效（非空）
- 算子内部通过 Lamport 时钟机制保证分布式操作顺序一致性

### 调用示例

```python
import torch
import mcoplib.op as op

# 定义运行设备
device = "cuda"

# 注意：以下示例为概念演示，实际使用需要配合 CustomAllreduce 上下文
# fa 和缓冲区指针通常由分布式框架初始化后传入

# 定义参数
world_size = 4  # 假设 4 个进程
local_size = 1024

# 创建输入张量
inp = torch.randn(local_size, dtype=torch.bfloat16, device=device)

# 创建输出张量（大小为输入的 world_size 倍）
out = torch.empty(local_size * world_size, dtype=torch.bfloat16, device=device)

# 缓冲区大小
stage_sz_bytes = local_size * inp.element_size() * world_size
# local_buffer, multicast_buffer, epoch_buffer = ...  # 由框架提供

# 调用 mnnvl_lamport_all_gather 算子（示例，实际调用需有效指针）
# op.mnnvl_lamport_all_gather(fa, inp, out, local_buffer, multicast_buffer, epoch_buffer, stage_sz_bytes)

print("mnnvl_lamport_all_gather: Requires CustomAllreduce context with MNNVL support")
print(f"inp shape: {inp.shape}, dtype: {inp.dtype}")
print(f"out shape: {out.shape}, dtype: {out.dtype}")
print(f"stage_sz_bytes: {stage_sz_bytes}")
```
## 172. mnnvl_lamport_reduce_scatter

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```python
def mnnvl_lamport_reduce_scatter(
    fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    local_buffer: int,
    epoch_buffer: int,
    stage_sz_bytes: int
) -> None
```

### 功能描述

mnnvl_lamport_reduce_scatter 算子是基于 Lamport 时钟同步机制与多节点 NVLink（MNNVL）优化的 Reduce-Scatter 集合通信算子。该算子将所有参与进程（rank）的输入张量进行规约求和，并将结果按 rank 分片分发到各进程，利用本地缓冲区（local_buffer）与纪元缓冲区（epoch_buffer）实现跨节点的高效数据规约与分发，通过 Lamport 时钟保证分布式系统中的操作顺序一致性，支持大规模多 GPU 集群场景下的数据聚合，提升大模型推理/训练中的通信效率与可扩展性。

- 计算公式：

Reduce-Scatter 操作将所有进程的输入张量规约求和，并按 rank 分片：

$$
\text{sum} = \sum_{r=0}^{N-1} \text{inp}_r
$$

$$
\text{out} = \text{sum}[\text{rank} \times \frac{\text{total}}{N} : (\text{rank}+1) \times \frac{\text{total}}{N}]
$$

其中：

- $N$ ：参与通信的进程总数（world_size）
- $\text{inp}_r$ ：第 $r$ 个进程的输入张量
- $\text{sum}$ ：所有进程输入的逐元素求和结果
- $\text{out}$ ：当前进程分到的输出张量，长度为 $\text{inp.numel()} / N$

数据流：

1. 将输入数据写入本地缓冲区（local_buffer）
2. 跨节点规约求和数据
3. 使用纪元缓冲区（epoch_buffer）的 Lamport 时钟同步操作顺序
4. 按 rank 分片结果写入输出张量 out

### 参数说明

- **fa** (int, 入参): CustomAllreduce 对象的指针地址（由外部管理），用于访问通信上下文
- **inp** (torch.Tensor, 入参): 输入张量，位于 CUDA 设备上，数据类型支持 float32、float16、bfloat16，存储待规约的本地数据
- **out** (torch.Tensor, 出参): 输出张量，位于 CUDA 设备上，数据类型与 inp 一致，形状为 inp 形状的 1/world_size，存储规约分片后的结果
- **local_buffer** (int, 入参): 本地缓冲区的指针地址，用于节点内数据暂存
- **epoch_buffer** (int, 入参): 纪元缓冲区的指针地址，存储 Lamport 时钟计数器（uint32 类型）
- **stage_sz_bytes** (int, 入参): 单个阶段缓冲区的大小（字节），必须足够容纳输入数据

### 返回值

无返回值，计算结果直接写入出参张量 out 中。

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 输入张量 inp 支持的数据类型：float32、float16、bfloat16
- 输出张量 out 的数据类型必须与 inp 一致
- 输入输出张量必须满足弱连续性要求（_is_weak_contiguous）
- 输入张量元素数量必须等于输出张量元素数量乘以 world_size（$\text{out.numel()} \times \text{world\_size} = \text{inp.numel()}$）
- 输入数据大小（字节）不得超过阶段缓冲区大小（$\text{inp.numel()} \times \text{element\_size} \leq \text{stage\_sz\_bytes}$）
- local_buffer、epoch_buffer 指针必须有效（非空）
- 算子内部通过 Lamport 时钟机制保证分布式操作顺序一致性

### 调用示例

```python
import torch
import mcoplib.op as op

# 定义运行设备
device = "cuda"

# 注意：以下示例为概念演示，实际使用需要配合 CustomAllreduce 上下文
# fa 和缓冲区指针通常由分布式框架初始化后传入

# 定义参数
world_size = 4  # 假设 4 个进程
local_size = 1024

# 创建输入张量
inp = torch.randn(local_size * world_size, dtype=torch.bfloat16, device=device)

# 创建输出张量（大小为输入的 1/world_size）
out = torch.empty(local_size, dtype=torch.bfloat16, device=device)

# 缓冲区大小
stage_sz_bytes = inp.numel() * inp.element_size()
# local_buffer, epoch_buffer = ...  # 由框架提供

# 调用 mnnvl_lamport_reduce_scatter 算子（示例，实际调用需有效指针）
# op.mnnvl_lamport_reduce_scatter(fa, inp, out, local_buffer, epoch_buffer, stage_sz_bytes)

print("mnnvl_lamport_reduce_scatter: Requires CustomAllreduce context with MNNVL support")
print(f"inp shape: {inp.shape}, dtype: {inp.dtype}")
print(f"out shape: {out.shape}, dtype: {out.dtype}")
print(f"stage_sz_bytes: {stage_sz_bytes}")
```
## 173. per_token_group_quant_8bit_packed

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```python
def per_token_group_quant_8bit_packed(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s_packed: torch.Tensor,
    group_size: int,
    eps: float,
    min_8bit: float,
    max_8bit: float
) -> None
```

### 功能描述

per_token_group_quant_8bit_packed 算子实现逐 Token 分组 8-bit 动态量化功能，支持缩放因子的打包存储（UE8M0 格式）。该算子将输入张量沿特征维度按固定分组大小（group_size=128）分组，对每组计算动态缩放因子，并将输入值量化到 8-bit 数据类型（FP8 或 INT8），同时将缩放因子以 UE8M0 格式打包存储到 int32 张量中，提升存储效率，常用于大模型推理中的权重量化或激活量化。

- 计算公式：

分组缩放因子计算，对输入张量的每组计算动态缩放因子：

$$
\text{scale}_{t,g} = \max_{j \in \text{group}_g} |\text{input}_{t,j}|
$$

8-bit 量化，使用计算出的缩放因子对每组进行量化：

$$
\text{output\_q}_{t,j} = \text{clamp}\left(\frac{\text{input}_{t,j}}{\text{scale}_{t,g}}, \text{min\_8bit}, \text{max\_8bit}\right), \quad j \in \text{group}_g
$$

缩放因子打包，将每组缩放因子转换为 UE8M0 格式（8 位无符号指数），并将 4 组打包到一个 int32 元素中：

$$
\text{output\_s\_packed}[t, p] = \text{pack4}\left(\text{UE8M0}(\text{scale}_{t,4p}), \text{UE8M0}(\text{scale}_{t,4p+1}), \text{UE8M0}(\text{scale}_{t,4p+2}), \text{UE8M0}(\text{scale}_{t,4p+3})\right)
$$

其中：

- $t \in [0, T)$ ：token 索引，$T$ 为 token 总数
- $j \in [0, H)$ ：特征维度索引，$H$ 为隐藏层维度
- $g \in [0, G)$ ：组索引，$G = H / 128$ 为组数（group_size 固定为 128）
- $p \in [0, \lceil G/4 \rceil)$ ：打包索引，每 4 组打包到一个 int32
- $\text{input} \in \mathbb{R}^{T \times H}$ ：输入张量，bf16/fp16
- $\text{output\_q} \in \mathbb{F}^{T \times H}$ ：8-bit 量化输出张量，FP8 或 INT8
- $\text{output\_s\_packed} \in \mathbb{Z}^{T \times \lceil G/4 \rceil}$ ：打包缩放因子张量，int32
- $\text{min\_8bit}, \text{max\_8bit}$ ：8-bit 量化范围约束

### 参数说明

- **input** (torch.Tensor, 入参): 原始输入张量，形状为 [T, H]，数据类型为 bfloat16 或 float16，存储待量化的数据，需为连续张量
- **output_q** (torch.Tensor, 出参): 8-bit 量化输出张量，形状与 input 一致（[T, H]），数据类型为 FP8 或 INT8，存储量化后的结果，需为连续张量
- **output_s_packed** (torch.Tensor, 出参): 打包缩放因子张量，形状为 [T, ceil(H/128/4)]，数据类型为 int32，存储 UE8M0 格式打包的缩放因子，要求 stride 为 [1, tma_aligned_mn]
- **group_size** (int, 入参): 分组量化大小，仅支持 128
- **eps** (float, 入参): 数值稳定小量，用于防止缩放因子计算中除零
- **min_8bit** (float, 入参): 8-bit 量化下界，用于约束量化值范围
- **max_8bit** (float, 入参): 8-bit 量化上界，用于约束量化值范围

### 返回值

无返回值，计算结果直接写入出参张量 output_q 与 output_s_packed 中。

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 输入张量 input 支持的数据类型：bfloat16、float16
- 输出张量 output_q 支持的数据类型：FP8（float8_e4m3fn）或 INT8
- 打包缩放因子张量 output_s_packed 的数据类型必须为 int32
- group_size 仅支持 128
- 输入张量必须连续（is_contiguous()），hidden_size 必须能被 128 整除
- output_s_packed 形状必须为 [mn, k_num_packed_sfk]，其中 k_num_packed_sfk = ceil(groups_per_row / 4)
- output_s_packed 的 stride 必须为 [1, tma_aligned_mn]，其中 tma_aligned_mn = ceil(mn/4)*4
- 算子内部通过 PDL（Programmatic Dependent Launch）机制优化 kernel 启动延迟

### 调用示例

```python
import torch
import mcoplib.op as op

# 定义运行设备
device = "cuda"

# 定义算子所需的参数
num_tokens = 8          # T (mn)
hidden_size = 512       # H (k)
group_size = 128        # 固定为 128
num_groups = hidden_size // group_size  # G
num_packed = (num_groups + 3) // 4      # 打包后的组数

# 创建输入张量
input_tensor = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)

# 创建输出张量
output_q = torch.empty(num_tokens, hidden_size, dtype=torch.float8_e4m3fn, device=device)

# 创建打包缩放因子张量（注意 stride 要求）
tma_aligned_mn = ((num_tokens + 3) // 4) * 4
output_s_packed = torch.empty(num_packed, tma_aligned_mn, dtype=torch.int32, device=device)
output_s_packed = output_s_packed.t()  # 转置以满足 stride [1, tma_aligned_mn]
output_s_packed = output_s_packed.contiguous()

# 定义 8-bit 范围（FP8 示例）
min_8bit = -448.0
max_8bit = 448.0
eps = 1e-10

# 调用 per_token_group_quant_8bit_packed 算子
op.per_token_group_quant_8bit_packed(
    input_tensor,
    output_q,
    output_s_packed,
    group_size,
    eps,
    min_8bit,
    max_8bit
)

print("per_token_group_quant_8bit_packed computation completed")
print(f"input shape: {input_tensor.shape}, dtype: {input_tensor.dtype}")
print(f"output_q shape: {output_q.shape}, dtype: {output_q.dtype}")
print(f"output_s_packed shape: {output_s_packed.shape}, dtype: {output_s_packed.dtype}")
```
## 174. per_token_group_quant_fp8

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```python
def per_token_group_quant_fp8(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    group_size: int,
    eps: float,
    fp8_min: float,
    fp8_max: float,
    scale_ue8m0: bool,
    dummy_is_scale_transposed: bool = False,
    dummy_is_tma_aligned: bool = False
) -> None
```

### 功能描述

per_token_group_quant_fp8 算子实现逐 Token 分组 FP8 动态量化功能。该算子将输入张量沿特征维度按固定分组大小（group_size）分组，对每组计算动态缩放因子，并将输入值量化到 FP8（float8_e4m3fn）数据类型，同时输出每组对应的缩放因子，支持 UE8M0 格式缩放因子，常用于大模型推理中的权重量化或激活量化。

- 计算公式：

分组缩放因子计算，对输入张量的每组计算动态缩放因子：

$$
\text{scale}_{t,g} = \max_{j \in \text{group}_g} |\text{input}_{t,j}|
$$

若 scale_ue8m0 为 True，则将缩放因子转换为 UE8M0 格式（8 位无符号指数，尾数固定为 0）。

FP8 量化，使用计算出的缩放因子对每组进行量化：

$$
\text{output\_q}_{t,j} = \text{clamp}\left(\frac{\text{input}_{t,j}}{\text{scale}_{t,g}}, \text{fp8\_min}, \text{fp8\_max}\right), \quad j \in \text{group}_g
$$

$$
\text{output\_s}_{t,g} = \text{scale}_{t,g}
$$

其中：

- $t \in [0, T)$ ：token 索引，$T$ 为 token 总数
- $j \in [0, H)$ ：特征维度索引，$H$ 为隐藏层维度
- $g \in [0, G)$ ：组索引，$G = H / \text{group\_size}$ 为组数
- $\text{input} \in \mathbb{R}^{T \times H}$ ：输入张量，bf16/fp16/fp32
- $\text{output\_q} \in \mathbb{F}^{T \times H}$ ：FP8 量化输出张量，float8_e4m3fn
- $\text{output\_s} \in \mathbb{R}^{T \times G}$ ：每组量化缩放因子，float32
- $\text{group\_size}$ ：分组大小，通常取 64 或 128
- $\text{fp8\_min}, \text{fp8\_max}$ ：FP8 量化范围约束
- $\text{scale\_ue8m0}$ ：是否使用 UE8M0 格式存储缩放因子

### 参数说明

- **input** (torch.Tensor, 入参): 原始输入张量，形状为 [T, H]，数据类型为 bfloat16、float16 或 float32，存储待量化的数据
- **output_q** (torch.Tensor, 出参): FP8 量化输出张量，形状与 input 一致（[T, H]），数据类型为 float8_e4m3fn，存储量化后的结果
- **output_s** (torch.Tensor, 出参): 分组量化缩放因子张量，形状为 [T, G]（G = H / group_size），数据类型为 float32，存储每组的动态缩放系数
- **group_size** (int, 入参): 分组量化大小，通常取 64 或 128，用于将特征维度分组
- **eps** (float, 入参): 数值稳定小量，用于防止缩放因子计算中除零
- **fp8_min** (float, 入参): FP8 量化下界，用于约束量化值范围
- **fp8_max** (float, 入参): FP8 量化上界，用于约束量化值范围
- **scale_ue8m0** (bool, 入参): 是否使用 UE8M0 格式存储缩放因子，True 表示使用 8 位无符号指数格式
- **dummy_is_scale_transposed** (bool, 入参): 占位参数，当前实现未使用，默认 False
- **dummy_is_tma_aligned** (bool, 入参): 占位参数，当前实现未使用，默认 False

### 返回值

无返回值，计算结果直接写入出参张量 output_q 与 output_s 中。

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 输入张量 input 支持的数据类型：bfloat16、float16、float32
- 输出张量 output_q 的数据类型必须为 float8_e4m3fn
- 缩放因子张量 output_s 的数据类型必须为 float32
- 输入张量最后一维必须连续（stride(-1) == 1），hidden_size 必须能被 group_size 整除
- group_size 通常取 64 或 128
- 算子内部通过 PDL（Programmatic Dependent Launch）机制优化 kernel 启动延迟

### 调用示例

```python
import torch
import mcoplib.op as op

# 定义运行设备
device = "cuda"

# 定义算子所需的参数
num_tokens = 8          # T
hidden_size = 512       # H
group_size = 128        # 分组大小
num_groups = hidden_size // group_size  # G

# 创建输入张量
input_tensor = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)

# 创建输出张量
output_q = torch.empty(num_tokens, hidden_size, dtype=torch.float8_e4m3fn, device=device)
output_s = torch.empty(num_tokens, num_groups, dtype=torch.float32, device=device)

# 定义 FP8 范围（float8_e4m3fn 典型值）
fp8_min = -448.0
fp8_max = 448.0
eps = 1e-10
scale_ue8m0 = False  # 是否使用 UE8M0 格式

# 调用 per_token_group_quant_fp8 算子
op.per_token_group_quant_fp8(
    input_tensor,
    output_q,
    output_s,
    group_size,
    eps,
    fp8_min,
    fp8_max,
    scale_ue8m0
)

print("per_token_group_quant_fp8 computation completed")
print(f"input shape: {input_tensor.shape}, dtype: {input_tensor.dtype}")
print(f"output_q shape: {output_q.shape}, dtype: {output_q.dtype}")
print(f"output_s shape: {output_s.shape}, dtype: {output_s.dtype}")
```
## 175. per_token_group_quant_int8

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```python
def per_token_group_quant_int8(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    group_size: int,
    eps: float,
    int8_min: float,
    int8_max: float
) -> None
```

### 功能描述

per_token_group_quant_int8 算子实现逐 Token 分组 INT8 动态量化功能。该算子将输入张量沿特征维度按固定分组大小（group_size）分组，对每组计算动态缩放因子，并将输入值量化到 INT8 数据类型，同时输出每组对应的缩放因子，常用于大模型推理中的权重量化或激活量化。

- 计算公式：

分组缩放因子计算，对输入张量的每组计算动态缩放因子：

$$
\text{scale}_{t,g} = \max_{j \in \text{group}_g} |\text{input}_{t,j}|
$$

INT8 量化，使用计算出的缩放因子对每组进行量化：

$$
\text{output\_q}_{t,j} = \text{clamp}\left(\text{round}\left(\frac{\text{input}_{t,j}}{\text{scale}_{t,g}} \times 127\right), \text{int8\_min}, \text{int8\_max}\right), \quad j \in \text{group}_g
$$

$$
\text{output\_s}_{t,g} = \frac{\text{scale}_{t,g}}{127}
$$

其中：

- $t \in [0, T)$ ：token 索引，$T$ 为 token 总数
- $j \in [0, H)$ ：特征维度索引，$H$ 为隐藏层维度
- $g \in [0, G)$ ：组索引，$G = H / \text{group\_size}$ 为组数
- $\text{input} \in \mathbb{R}^{T \times H}$ ：输入张量，bf16/fp16/fp32
- $\text{output\_q} \in \mathbb{Z}^{T \times H}$ ：INT8 量化输出张量，int8
- $\text{output\_s} \in \mathbb{R}^{T \times G}$ ：每组量化缩放因子，float32
- $\text{group\_size}$ ：分组大小，通常取 64 或 128
- $\text{int8\_min}, \text{int8\_max}$ ：INT8 量化范围约束（通常为 -128 和 127）

### 参数说明

- **input** (torch.Tensor, 入参): 原始输入张量，形状为 [T, H]，数据类型为 bfloat16、float16 或 float32，存储待量化的数据
- **output_q** (torch.Tensor, 出参): INT8 量化输出张量，形状与 input 一致（[T, H]），数据类型为 int8，存储量化后的结果
- **output_s** (torch.Tensor, 出参): 分组量化缩放因子张量，形状为 [T, G]（G = H / group_size），数据类型为 float32，存储每组的动态缩放系数
- **group_size** (int, 入参): 分组量化大小，通常取 64 或 128，用于将特征维度分组
- **eps** (float, 入参): 数值稳定小量，用于防止缩放因子计算中除零
- **int8_min** (float, 入参): INT8 量化下界，通常为 -128.0
- **int8_max** (float, 入参): INT8 量化上界，通常为 127.0

### 返回值

无返回值，计算结果直接写入出参张量 output_q 与 output_s 中。

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 输入张量 input 支持的数据类型：bfloat16、float16、float32
- 输出张量 output_q 的数据类型必须为 int8
- 缩放因子张量 output_s 的数据类型必须为 float32
- 输入张量最后一维必须连续（stride(-1) == 1），hidden_size 必须能被 group_size 整除
- group_size 通常取 64 或 128
- 算子内部通过 PDL（Programmatic Dependent Launch）机制优化 kernel 启动延迟

### 调用示例

```python
import torch
import mcoplib.op as op

# 定义运行设备
device = "cuda"

# 定义算子所需的参数
num_tokens = 8          # T
hidden_size = 512       # H
group_size = 128        # 分组大小
num_groups = hidden_size // group_size  # G

# 创建输入张量
input_tensor = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)

# 创建输出张量
output_q = torch.empty(num_tokens, hidden_size, dtype=torch.int8, device=device)
output_s = torch.empty(num_tokens, num_groups, dtype=torch.float32, device=device)

# 定义 INT8 范围
int8_min = -128.0
int8_max = 127.0
eps = 1e-10

# 调用 per_token_group_quant_int8 算子
op.per_token_group_quant_int8(
    input_tensor,
    output_q,
    output_s,
    group_size,
    eps,
    int8_min,
    int8_max
)

print("per_token_group_quant_int8 computation completed")
print(f"input shape: {input_tensor.shape}, dtype: {input_tensor.dtype}")
print(f"output_q shape: {output_q.shape}, dtype: {output_q.dtype}")
print(f"output_s shape: {output_s.shape}, dtype: {output_s.dtype}")
```
## 176.permute_cols

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```
def permute_cols(A: torch.Tensor, perm: torch.Tensor) -> torch.Tensor
```

### 功能描述

`permute_cols` 为 GPU 列置换融合算子。
将输入张量`A`视作二维（展平除最后一维之外全部维度），依据`perm`列索引数组对最后一维（列维度）做列重排置换，返回置换完成后的新张量，输出张量形状与输入`A`完全一致。算子底层使用`int4`向量化访问，要求列数必须是 8 的倍数，优化 GPU 内存读写吞吐量。

算子执行逻辑：

1. 将输入高维张量`A`展平为二维`A_2d = [-1, cols]`，cols 等于 A 最后一维大小；
2. 根据`perm`提供的列索引，对每一行执行列置换；\(\text{out}[*,j] = A_2d[*, \text{perm}[j]]\)；
3. 将输出二维结果恢复为原始输入`A`的 shape 并返回。

> 维度说明
>
>
> - 输入A可以是任意维度，仅最后一维参与置换；
> - \(\text{cols}=A.size(-1)\)，必须为 8 的倍数；
> - `perm`长度等于列数`cols`，为列置换索引表。

### 计算公式

$i$ 为展平后的行索引，$j$ 为输出列索引，$\text{perm}[j]$ 表示输出第 $j$ 列对应输入的原始列下标： $$ D_{i,j}= A_{i,\ \text{perm}[j]} $$ 输出张量恢复为输入 $A$ 的原始多维形状

### 参数说明

- **A** (torch.Tensor, 入参): 输入多维张量，只读；支持`float16 / bfloat16`；CUDA 连续张量；最后一维大小必须是 8 的倍数。
- **perm** (torch.Tensor, 入参): 列置换索引表，只读；一维 int32 CUDA 张量；长度等于`A.size(-1)`；索引取值范围 \(0 \le \text{perm}[j] < A.size(-1)\)。

### 返回值

`torch.Tensor`

- D：列置换完成后的张量，shape、dtype 与输入`A`完全一致，CUDA 设备。

### 约束与调用

- 全部张量必须分配在 CUDA 设备；
- A 仅支持`float16 / bfloat16`，必须`contiguous`；
- A 最后一维大小必须是 8 的倍数；
- perm 为一维 int32 张量，长度等于 A 最后一维；
- perm 索引必须合法，不能越界；
- 支持空输入。

### 调用示例

```
import torch
import mcoplib.op as op

device = "cuda"

# 参数配置
B = 2
S = 128
cols = 512  # 必须为8的倍数

A = torch.randn(B, S, cols, dtype=torch.bfloat16, device=device).contiguous()
# 构造列置换索引
perm = torch.randperm(cols, dtype=torch.int32, device=device)

# 算子调用
D = op.permute_cols(A, perm)

torch.cuda.synchronize()
print("permute_cols computation completed")
print(f"A shape: {A.shape}, dtype: {A.dtype}")
print(f"D shape: {D.shape}, dtype: {D.dtype}")
print(f"perm length: {perm.size(0)}")
```
## 177.persistent_masked_m_swiglu_mul_quant

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```
def persistent_masked_m_swiglu_mul_quant(
    input: torch.Tensor,
    counts: torch.Tensor,
    y_q: torch.Tensor,
    y_s: torch.Tensor,
    use_ue8m0: bool
) -> None
```

### 功能描述

`persistent_masked_m_swiglu_mul_quant` 为 MoE 持久化掩码 SwiGLU‑Mul 融合量化算子。
针对 MoE 专家内部输入，依据`counts(tokens_per_expert)`对每个专家做 token 掩码屏蔽，执行**输入拆分、掩码、SwiGLU 激活、逐元素相乘、分组量化**整套融合计算，合并多步 GPU 运算为单个 CUDA Kernel。

算子逻辑流程：

1. 将`input(E, T, 2*H)`在最后一维拆分为两路：`x_gate`、`x_up`，各占H维；
2. 使用`tokens_per_expert`做专家 token 掩码：每个专家只取有效 token，超出有效 token 范围的位置置 0 屏蔽；
3. `x_gate`执行 SiLU（SwiGLU）激活 \(\text{silu}(x)=x\cdot\sigma(x)\)，\(\sigma\) 为 sigmoid 函数；
4. 激活后 gate 分支与 up 分支逐元素相乘得到中间结果；
5. 乘法结果输出至`y_q`；同时对中间结果按分组求取 max 绝对值，输出分组缩放因子至`y_s`；
6. `use_ue8m0`控制缩放因子输出格式：`True`输出 ue8m0 (uint8)，`False`输出 fp32 浮点。

> 维度说明
>
>
> - E：专家数量；T：每个专家最大 token 容量；H：半隐藏维度；
> - `group_size`为内置固定分组大小，\(y\_s\)最后一维 \(= H / \text{group\_size}\)；
> - `tokens_per_expert[E]`记录每个专家实际有效 token 数目，超过该数目的 token 位置掩码清零。

### 计算公式

**输入拆分** 

​	将输入张量最后一维拆分为gate分支与up分支： $$ x_{\text{gate},e,t,h} = \text{input}_{e,t,h} $$ $$ x_{\text{up},e,t,h} = \text{input}_{e,t,H+h} $$ 

**掩码处理** 

​	对第$e$个专家，有效token数 $C_e = \text{tokens\_per\_expert}[e]$，当 $t \ge C_e$ 时掩码置零： $$ \begin{cases} \tilde{x}_{\text{gate},e,t,h}= \begin{cases} x_{\text{gate},e,t,h}, & t < C_e \\ 0, & t \ge C_e \end{cases} \\[6pt] \tilde{x}_{\text{up},e,t,h}= \begin{cases} x_{\text{up},e,t,h}, & t < C_e \\ 0, & t \ge C_e \end{cases} \end{cases} $$ 

**SiLU / SwiGLU gate激活** 

​	$$ \sigma(z) = \frac{1}{1+e^{-z}} $$ $$ x_{\text{silu},e,t,h}= \tilde{x}_{\text{gate},e,t,h} \cdot \sigma\big(\tilde{x}_{\text{gate},e,t,h}\big) $$ 

**Gate‑Up逐元素相乘（SwiGLU输出）**

​	 $$ y_{\text{raw},e,t,h}= x_{\text{silu},e,t,h} \odot \tilde{x}_{\text{up},e,t,h} $$ 

**输出y_q** 

​	$$ \text{y\_q}_{e,t,h}= y_{\text{raw},e,t,h} $$ 

**分组求最大绝对值（用于量化缩放因子）**

​	 设第$g$组覆盖维度区间 $[g\cdot G,\ (g+1)\cdot G -1]$，$G=\text{group\_size}$： $$ \text{y\_s}_{e,t,g}= \max_{h \in [gG,(g+1)G-1]} \big| y_{\text{raw},e,t,h} \big| $$ $\text{use\_ue8m0}=\text{True}$ 时将 $\text{y\_s}$ 浮点最大值转换为ue8m0格式；$\text{False}$ 保持浮点输出。

### 参数说明

- **input** (torch.Tensor, 入参): MoE 专家输入张量，只读；shape`[E, T, 2*H]`；支持 bfloat16/float16；CUDA 连续张量。E专家数，T单专家最大 token 数，H半隐藏维度。
- **counts** (torch.Tensor, 入参): 每个专家有效 token 计数张量（别名`tokens_per_expert`）；shape`[E]`；int32/int64；CUDA。每个元素代表对应专家的有效 token 数量，用于掩码。
- **y_q** (torch.Tensor, 入参 / 出参): SwiGLU‑Mul 计算结果输出张量；shape`[E, T, H]`；与 input 同 dtype；CUDA 连续，原地写入结果。
- **y_s** (torch.Tensor, 入参 / 出参): 分组量化缩放因子输出张量；shape`[E, T, H//group_size]`；`use_ue8m0=True`为 ue8m0 (uint8)，False 为 float32；CUDA 连续，原地写入分组 max 绝对值缩放因子。
- **use_ue8m0** (bool, 入参): 控制`y_s`输出格式；`True`输出 ue8m0 编码缩放；`False`输出原始浮点缩放。

### 返回值

无返回值 (`None`)

- y_q：输出掩码后 SwiGLU‑Mul 结果；
- y_s：输出分组 max 绝对值量化缩放因子（ue8m0 或者 fp32，由 use_ue8m0 控制）。

### 约束与调用

- 全部张量必须分配在 CUDA 设备；
- input、y_q 仅支持 bfloat16 /float16，必须 contiguous；
- counts 为 int32/int64 一维张量，长度等于专家数E；
- shape 约束：
	1. input：`[E, T, 2*H]`；
	2. y_q：`[E, T, H]`，与 input 前两维完全匹配；
	3. y_s：`[E, T, H // group_size]`；
	4. counts.size(0) == E；
- counts 中每个元素取值范围 \(0 \le C_e \le T\)；
- input、y_q、y_s 要求内存连续；
- group_size 为算子内置固定分组参数，决定 y_s 最后一维大小；
- 支持\(E=0\)或者\(T=0\)空输入直接返回。

### 调用示例

```
import torch
import mcoplib.op as op

device = "cuda"

# 参数配置
E = 8          # expert num
T = 256        # max token per expert
H = 1024       # half hidden dim
group_size = 128

# 输入张量
input_tensor = torch.randn(E, T, 2*H, dtype=torch.bfloat16, device=device).contiguous()
counts = torch.tensor([120, 200, 50, 256, 10, 88, 150, 30], dtype=torch.int32, device=device)

# 输出张量
y_q = torch.empty(E, T, H, dtype=torch.bfloat16, device=device).contiguous()
# use_ue8m0=True → uint8；False → float32
use_ue8m0 = False
if use_ue8m0:
    y_s = torch.empty(E, T, H//group_size, dtype=torch.uint8, device=device).contiguous()
else:
    y_s = torch.empty(E, T, H//group_size, dtype=torch.float32, device=device).contiguous()

# 算子调用
op.persistent_masked_m_swiglu_mul_quant(
    input=input_tensor,
    counts=counts,
    y_q=y_q,
    y_s=y_s,
    use_ue8m0=use_ue8m0
)

torch.cuda.synchronize()
print("persistent_masked_m_swiglu_mul_quant computation completed")
print(f"input shape: {input_tensor.shape}, dtype: {input_tensor.dtype}")
print(f"y_q shape: {y_q.shape}, dtype: {y_q.dtype}")
print(f"y_s shape: {y_s.shape}, dtype: {y_s.dtype}")
print(f"E={E}, T={T}, H={H}")
```

##
## 178.persistent_masked_m_silu_mul_quant

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```
def persistent_masked_m_silu_mul_quant(
    input: torch.Tensor,
    counts: torch.Tensor,
    y_q: torch.Tensor,
    y_s: torch.Tensor,
    use_ue8m0: bool
) -> None
```

### 功能描述

`persistent_masked_m_silu_mul_quant` 为 MoE 持久化掩码 Silu‑Mul 融合量化算子。
针对 MoE 专家内部输入，依据`counts(tokens_per_expert)`对每个专家做 token 掩码屏蔽，执行**输入拆分、掩码、SiLU 激活、逐元素相乘、分组量化**整套融合计算，合并多步 GPU 运算为单个 CUDA Kernel。

> 逻辑流程：
>
>
> 1. 将`input(E, T, 2*H)`在最后一维拆分为两路：`x_gate`、`x_up`，各占 H 维；
> 2. 使用`tokens_per_expert`做专家 token 掩码：每个专家只取有效 token，超出有效 token 范围的位置置 0 屏蔽；
> 3. `x_gate`执行 SiLU 激活：\(\text{silu}(x)=x\cdot\sigma(x)\)，\(\sigma\)为 sigmoid；
> 4. 激活后 gate 与 up 分支逐元素相乘得到中间结果；
> 5. 中间结果输出至`y_q`；同时对中间结果做分组求取 max 绝对值，输出分组缩放因子至`y_s`；
> 6. `use_ue8m0`控制缩放因子输出格式：true 输出 ue8m0，false 输出 fp32。

> 维度说明
>
>
> - E：专家数量；T：每个专家最大 token 容量；H：隐藏层半维度；
> - `group_size`为分组大小，\(y\_s\)最后一维 = \(H / \text{group\_size}\)；
> - `tokens_per_expert[E]`记录每个专家实际有效 token 数目，超过该数目的 token 位置做掩码清零。

### 计算公式

**输入拆分**

​	将输入张量最后一维拆分为gate分支与up分支： $$ x_{\text{gate},e,t,h} = \text{input}_{e,t,h} $$ $$ x_{\text{up},e,t,h} = \text{input}_{e,t,H+h} $$ 

**掩码处理** 

​	对第$e$个专家，有效token数 $C_e = \text{tokens\_per\_expert}[e]$，当 $t \ge C_e$ 时掩码置零：

​	 $$ \begin{cases} \tilde{x}_{\text{gate},e,t,h}= \begin{cases} x_{\text{gate},e,t,h}, & t < C_e \\ 0, & t \ge C_e \end{cases} \\[6pt] \tilde{x}_{\text{up},e,t,h}= \begin{cases} x_{\text{up},e,t,h}, & t < C_e \\ 0, & t \ge C_e \end{cases} \end{cases} $$ 

**SiLU激活** 

​	$$ \sigma(z) = \frac{1}{1+e^{-z}} $$ $$ x_{\text{silu},e,t,h}= \tilde{x}_{\text{gate},e,t,h} \cdot \sigma\big(\tilde{x}_{\text{gate},e,t,h}\big) $$ 

**Gate‑Up逐元素相乘**

​	 $$ y_{\text{raw},e,t,h}= x_{\text{silu},e,t,h} \odot \tilde{x}_{\text{up},e,t,h} $$ 

**输出y_q**

​	$$ \text{y\_q}_{e,t,h}= y_{\text{raw},e,t,h} $$

 **分组求最大绝对值（用于量化缩放因子）** 

​	设第$g$组覆盖维度区间 $[g\cdot G,\ (g+1)\cdot G -1]$，$G=\text{group\_size}$： $$ \text{y\_s}_{e,t,g}= \max_{h \in [gG,(g+1)G-1]} \big| y_{\text{raw},e,t,h} \big| $$ $\text{use\_ue8m0}=\text{True}$ 时将 $\text{y\_s}$ 浮点最大值转换为ue8m0格式；$\text{False}$ 保持浮点输出。

### 参数说明

- **input** (torch.Tensor, 入参): MoE 专家输入张量，只读；shape`[E, T, 2*H]`；支持 bfloat16/float16；CUDA 连续张量。E专家数，T单专家最大 token 数，H半隐藏维度。
- **counts** (torch.Tensor, 入参): 每个专家有效 token 计数张量（别名`tokens_per_expert`）；shape`[E]`；int32/int64；CUDA。每个元素代表对应专家的有效 token 数量，用于掩码。
- **y_q** (torch.Tensor, 入参 / 出参): silu‑mul 计算结果输出张量；shape`[E, T, H]`；与 input 同 dtype；CUDA 连续，原地写入结果。
- **y_s** (torch.Tensor, 入参 / 出参): 分组量化缩放因子输出张量；shape`[E, T, H//group_size]`；`use_ue8m0=True`为 ue8m0 (uint8)，False 为 float32；CUDA 连续，原地写入分组 max 绝对值缩放因子。
- **use_ue8m0** (bool, 入参): 控制`y_s`输出格式；`True`输出 ue8m0 编码缩放；`False`输出原始浮点缩放。

### 返回值

无返回值 (`None`)

- y_q：输出掩码后 silu‑mul 结果；
- y_s：输出分组 max 绝对值量化缩放因子（ue8m0 或者 fp32，由 use_ue8m0 控制）。

### 约束与调用

- 全部张量必须分配在 CUDA 设备；
- input、y_q 仅支持 bfloat16 /float16，必须 contiguous；
- counts 为 int32/int64 一维张量，长度等于专家数E；
- shape 约束：
	1. input：`[E, T, 2*H]`；
	2. y_q：`[E, T, H]`，与 input 前两维完全匹配；
	3. y_s：`[E, T, H // group_size]`；
	4. counts.size(0) == E；
- counts 中每个元素取值范围 \(0 \le C_e \le T\)；
- input、y_q、y_s 要求内存连续；
- group_size 为算子内置固定分组参数，决定 y_s 最后一维大小；
- 支持\(E=0\)或者\(T=0\)空输入直接返回。

### 调用示例

```
import torch
import mcoplib.op as op

device = "cuda"

# 参数配置
E = 8          # expert num
T = 256        # max token per expert
H = 1024       # half hidden dim
group_size = 128

# 输入张量
input_tensor = torch.randn(E, T, 2*H, dtype=torch.bfloat16, device=device).contiguous()
counts = torch.tensor([120, 200, 50, 256, 10, 88, 150, 30], dtype=torch.int32, device=device)

# 输出张量
y_q = torch.empty(E, T, H, dtype=torch.bfloat16, device=device).contiguous()
# use_ue8m0=True → uint8；False → float32
use_ue8m0 = False
if use_ue8m0:
    y_s = torch.empty(E, T, H//group_size, dtype=torch.uint8, device=device).contiguous()
else:
    y_s = torch.empty(E, T, H//group_size, dtype=torch.float32, device=device).contiguous()

# 算子调用
op.persistent_masked_m_silu_mul_quant(
    input=input_tensor,
    counts=counts,
    y_q=y_q,
    y_s=y_s,
    use_ue8m0=use_ue8m0
)

torch.cuda.synchronize()
print("persistent_masked_m_silu_mul_quant computation completed")
print(f"input shape: {input_tensor.shape}, dtype: {input_tensor.dtype}")
print(f"y_q shape: {y_q.shape}, dtype: {y_q.dtype}")
print(f"y_s shape: {y_s.shape}, dtype: {y_s.dtype}")
print(f"E={E}, T={T}, H={H}")
```
## 179. persistent_topk

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```python
def persistent_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    k: int,
    max_seq_len: int
) -> None
```

> 说明：该算子通过 `TORCH_LIBRARY` 注册到 `torch.ops`（CUDA 后端分发，`torch::kCUDA`），
> Python 侧通过 `torch.ops._C.persistent_topk(...)` 调用。`output` 与 `workspace` 由调用方预分配并传入，
> 算子无返回值，结果写入 `output`。

### 功能描述

persistent_topk 算子是基于 **CUDA Persistent Kernel**（持久化线程块）设计的 Top-K 筛选算子，面向变长序列批处理场景（如 MoE 路由打分、采样前候选筛选等）。与传统「先全量扫描、再全局归约」的多趟 kernel 不同，persistent kernel 启动固定数量的线程块常驻 SM，线程块通过外部传入的 `workspace` 进行跨块协同（如分块统计、分布式归约、候选归并），在单次 kernel 内完成 Top-K 计算，减少 kernel 启动与全局同步开销；`workspace` 由调用方预分配并可跨调用复用，算子内部不做动态显存分配，便于推理框架的显存池管理。

处理流程：

1. 按 `lengths` 确定每个序列的有效计算范围（变长序列仅处理有效位置，padding 位置跳过）；
2. 对每个有效位置，从其对应的 logits 行中筛选出得分最高的 $k$ 个元素（Top-K 值，以及实现约定的索引信息）；
3. 结果写入 `output` 的对应位置；中间归约状态使用 `workspace`，调用前后 `workspace` 内容无业务语义，可复用。

### 计算公式

符号约定：

- $B$ ：批内序列数；$L$ ：最大序列长度（ `max_seq_len` ）；$E$ ：类别数（logits 最后一维，如专家数 / 词表候选数）
- $\text{len}_b = \text{lengths}[b]$ ：第 $b$ 条序列的有效长度，满足 $0 \leq \text{len}_b \leq L$
- $k$ ：每个有效位置筛选的元素个数

对每个序列 $b$ 的有效位置 $t \in [0, \text{len}_b)$ ，令其 logits 行为 $x_{b,t} \in \mathbb{R}^{E}$ ，Top-K 筛选为：

$$
\mathcal{T}_{b,t} = \text{topk}\left( x_{b,t},\ k \right), \qquad
\text{topk\_values}_{b,t,j} = x_{b,t,\text{idx}_{b,t,j}}, \quad j \in [0, k)
$$

其中 $\text{idx}_{b,t,j}$ 为第 $j$ 大元素在 $x_{b,t}$ 中的下标。算子将 values（及实现约定的索引信息）写入 `output[b, t]` 对应位置；$t \geq \text{len}_b$ 的 padding 位置不参与计算。

> 注：若实现中带打分变换（如 sigmoid/softmax）或仅输出索引，以实际 kernel 语义为准，本节公式为 Top-K 的通用形式。

### 参数说明

- **logits** (torch.Tensor, 入参): 原始打分张量，CUDA 设备；形状为 [B, max_seq_len, E]（或调用方约定的等价扁平布局），最后一维 $E$ 为待筛选的类别维度
- **lengths** (torch.Tensor, 入参): 变长序列的有效长度张量，形状为 [B]，整数类型；用于界定每条序列的有效计算范围
- **output** (torch.Tensor, 出参): Top-K 结果张量，由调用方预分配；形状与数据类型按实现约定（典型为 [B, max_seq_len, k] 存放 topk 值，或打包存放值与索引），结果写入该张量
- **workspace** (torch.Tensor, 出参/工作区): 内部工作空间张量，由调用方预分配并传入；用于 persistent kernel 的跨块协同与中间归约状态存储；其所需最小尺寸由实现约定（通常与 B、max_seq_len、E、k 相关），调用前后内容无业务语义，可跨算子调用复用
- **k** (int, 入参): 每个有效位置筛选的元素个数，需满足 $0 < k \leq E$
- **max_seq_len** (int, 入参): 最大序列长度，需与 logits 的序列维一致

### 返回值

无返回值（None）。Top-K 结果写入出参 `output`，中间计算使用 `workspace`。

### 约束与调用

- logits、lengths、output、workspace 必须位于同一 CUDA 设备上；输入张量需满足连续内存布局（contiguous，以实际实现检查为准）
- `k > 0` 且 `k <= E`（类别维度），否则无法选出 k 个元素
- `max_seq_len > 0` 且与 logits 序列维一致；`lengths[b] <= max_seq_len` 对所有序列成立
- `lengths` 的元素必须为非负整数
- `workspace` 容量必须满足实现约定的最小尺寸要求，否则 persistent kernel 的跨块协同将越界
- 由于是 persistent kernel，算子对 GPU 占用模式（常驻线程块数量）有特定假设，不建议与其他 kernel 并发混跑
- 典型适用场景：变长 MoE 路由（E=num_experts）或采样候选筛选；若用于 softmax/sigmoid 路由，打分变换与归一化由调用方或实现内部约定

### 调用示例

```python
import torch
import torch.ops._C as ops  # vLLM 自定义算子库

device = "cuda"
# ---- 变长序列批配置 ----
B = 8                 # 批内序列数
max_seq_len = 4096    # 最大序列长度
E = 256               # 类别数（如 MoE 专家数）
k = 8                 # Top-K
lengths_list = [4096, 2048, 1024, 512, 3072, 128, 256, 64]

# ---- 创建输入张量 ----
logits = torch.randn(B, max_seq_len, E, dtype=torch.bfloat16, device=device)
lengths = torch.tensor(lengths_list, dtype=torch.int32, device=device)

# ---- 预分配输出与工作区（尺寸按实现约定）----
# 示例：output 存放 topk 值，[B, max_seq_len, k]，与 logits 同精度
output = torch.empty(B, max_seq_len, k, dtype=torch.bfloat16, device=device)
# workspace：persistent kernel 跨块协同缓冲，尺寸公式以实际实现要求为准
workspace = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=device)

# ---- 调用 persistent_topk 算子 ----
ops.persistent_topk(
    logits,
    lengths,
    output,
    workspace,
    k,
    max_seq_len
)
torch.cuda.synchronize()

print("persistent_topk computation completed")
print(f"logits shape: {logits.shape}, dtype: {logits.dtype}")
print(f"output shape: {output.shape}, dtype: {output.dtype}")
print(f"lengths: {lengths_list}")
```
## 180. register_buffer

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列

### 接口原型

```python
def register_buffer(
    fa: int,
    ipc_tensors: List[int]
) -> None
```

### 功能描述

register_buffer 算子用于向 CustomAllreduce 通信上下文注册 IPC（Inter-Process Communication）缓冲区。该算子将一组跨进程共享的内存缓冲区指针注册到 CustomAllreduce 实例中，使后续集合通信算子（如 custom_all_gather、custom_reduce_scatter 等）能够利用这些预注册的缓冲区进行高效的设备间数据交换，避免每次通信时的缓冲区分配与地址解析开销，提升分布式计算的整体性能。

- 功能说明：

缓冲区注册，将各进程的 IPC 缓冲区指针注册到 CustomAllreduce 实例：

$$
\text{fa.register\_buffer}([\text{ptr}_0, \text{ptr}_1, ..., \text{ptr}_{N-1}])
$$

其中：

- $N$ ：参与通信的进程总数（world_size）
- $\text{ptr}_r$ ：第 $r$ 个进程的 IPC 缓冲区指针
- $\text{fa}$ ：CustomAllreduce 实例指针

### 参数说明

- **fa** (int, 入参): CustomAllreduce 对象的指针地址（由外部管理），用于访问通信上下文
- **ipc_tensors** (List[int], 入参): IPC 缓冲区指针列表，长度为 world_size，每个元素为一个进程对应的共享内存缓冲区地址（int64 类型）

### 返回值

无返回值，缓冲区注册到 CustomAllreduce 实例内部状态中。

### 约束与调用

- ipc_tensors 列表长度必须等于 world_size（$\text{ipc\_tensors.size()} = \text{fa.world\_size}$）
- 每个 IPC 指针必须有效（非空），指向 CUDA 设备上的可共享内存区域
- 缓冲区大小必须足够容纳后续通信操作的数据量
- 算子内部通过 PDL（Programmatic Dependent Launch）机制优化 kernel 启动延迟
- 通常在分布式初始化阶段调用一次，后续通信算子复用已注册的缓冲区

### 调用示例

```python
import torch
import mcoplib.op as op

# 定义运行设备
device = "cuda"

# 注意：以下示例为概念演示，实际使用需要配合 CustomAllreduce 上下文
# fa 通常由分布式框架初始化后传入

# 定义参数
world_size = 4  # 假设 4 个进程
buffer_size = 1024 * 1024  # 1MB 缓冲区

# 创建 IPC 缓冲区（实际由框架分配并跨进程共享）
ipc_tensors = []
for _ in range(world_size):
    # 分配 CUDA 缓冲区并获取指针（示例）
    buffer = torch.empty(buffer_size, dtype=torch.uint8, device=device)
    ipc_tensors.append(buffer.data_ptr())

# 调用 register_buffer 算子（示例，实际调用需有效 fa 指针）
# op.register_buffer(fa, ipc_tensors)

print("register_buffer: Registers IPC buffers for CustomAllreduce")
print(f"Number of IPC tensors: {len(ipc_tensors)}")
print(f"Buffer size per rank: {buffer_size} bytes")
```
