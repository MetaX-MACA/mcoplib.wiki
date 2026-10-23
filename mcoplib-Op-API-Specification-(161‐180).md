## 161. fused_kimi_k3_mla_decode_q_concat_kv_cache_insert

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

$$ \text{mqaq}[b, h, :] = \text{concat}(\text{qlnope}[b, h, :], \text{qpe}[b, h, :]) $$

其中拼接后特征维度满足：

$$ d[\text{mqaq}] = d[\text{nope}] + d[\text{pe}] = 512 + 64 = 576 $$

KV 缓存插入，根据 slot_mapping 提供的缓存槽位索引，将 kv_c_normed 与 k_pe 拼接后写入分页 KV 缓存：

$$ \text{kcache}\left[\left\lfloor \frac{\text{slotmapping}[b]}{\text{cacheblocksize}} \right\rfloor, \text{slotmapping}[b] \bmod \text{cacheblocksize}, :\right] = \text{concat}(\text{kvcnormed}[b, :], \text{kpe}[b, :]) $$

其中：

- $b \in [0, B)$ ：batch 内 token 索引，$B$ 为 batch size（num_tokens）
- $h \in [0, H)$ ：注意力头索引，$H$ 为查询头数（num_heads）
- `qlnope` ：查询张量的 nope（非位置编码）分量，形状 $[B, H, 512]$
- `qpe` ：查询张量的 pe（位置编码）分量，形状 $[B, H, 64]$
- `kvcnormed` ：KV 缓存的压缩表示（已归一化），形状 $[B, 512]$
- `kpe` ：键张量的 pe 分量，形状 $[B, 64]$
- `mqaq` ：拼接重组后的 MQA 查询张量（出参），形状 $[B, H, 576]$
- `kcache` ：分页 KV 缓存张量（出参），形状 $[\text{nblk}, \text{cacheblocksize}, 576]$
- `slotmapping` ：缓存槽位映射张量，形状 $[B]$
- `cacheblocksize` ：单个缓存块的槽位数量（分页大小）

可选 RoPE 旋转位置编码，若传入 position_ids 与 cos_sin_cache，则对 q_pe 与 k_pe 分量先执行旋转位置编码变换，再执行上述拼接与缓存插入：

$$ \text{qpe}'[b, h, 2i] = \text{qpe}[b, h, 2i] \cdot \cos(\theta_i) - \text{qpe}[b, h, 2i+1] \cdot \sin(\theta_i) $$

$$ \text{qpe}'[b, h, 2i+1] = \text{qpe}[b, h, 2i] \cdot \sin(\theta_i) + \text{qpe}[b, h, 2i+1] \cdot \cos(\theta_i) $$

$$ \text{kpe}'[b, 2i] = \text{kpe}[b, 2i] \cdot \cos(\theta_i) - \text{kpe}[b, 2i+1] \cdot \sin(\theta_i) $$

$$ \text{kpe}'[b, 2i+1] = \text{kpe}[b, 2i] \cdot \sin(\theta_i) + \text{kpe}[b, 2i+1] \cdot \cos(\theta_i) $$

其中 $\theta_i$ 为旋转角度，由 position_ids 索引 cos_sin_cache 获取。

### 参数说明

- **ql_nope** (torch.Tensor, 入参): 查询张量的 nope 分量，形状为 [B, H, 512]，数据类型为 bfloat16
- **q_pe** (torch.Tensor, 入参): 查询张量的 pe 分量，形状为 [B, H, 64]，数据类型为 bfloat16
- **kv_c_normed** (torch.Tensor, 入参): KV 缓存的压缩表示（已归一化），形状为 [B, 512]，数据类型为 bfloat16
- **k_pe** (torch.Tensor, 入参): 键张量的 pe 分量，形状为 [B, 64]，数据类型为 bfloat16
- **mqa_q** (torch.Tensor, 出参): 拼接重组后的 MQA 查询张量，形状为 [B, H, 576]，数据类型为 bfloat16
- **k_cache** (torch.Tensor, 出参): 分页 KV 缓存张量，形状为 [nblk, cache_block_size, 576]，数据类型为 bfloat16
- **slot_mapping** (torch.Tensor, 入参): 缓存槽位映射张量，形状为 [B]，数据类型为 int64
- **cache_block_size** (int, 入参): 单个缓存块的槽位数量（分页大小）
- **position_ids** (Optional[torch.Tensor], 入参): 可选的序列位置索引张量，形状为 [B]，数据类型为 int64
- **cos_sin_cache** (Optional[torch.Tensor], 入参): 可选的旋转位置编码缓存张量，数据类型为 float32

### 返回值

无返回值，计算结果直接写入出参张量 mqa_q 与 k_cache 中。

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 支持的数据类型：bfloat16
- ql_nope 形状必须为 [B, H, 512]，q_pe 形状必须为 [B, H, 64]，kv_c_normed 形状必须为 [B, 512]，k_pe 形状必须为 [B, 64]
- mqa_q 形状必须为 [B, H, 576]
- k_cache 必须为 3 维连续张量，形状为 [nblk, cache_block_size, 576]
- slot_mapping 形状必须为 [B]，数据类型必须为 int64
- position_ids 与 cos_sin_cache 需同时传入或同时不传
- 当 num_tokens（B）为 0 时，算子直接返回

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
k_cache = torch.empty(num_blocks, cache_block_size, 576, dtype=torch.bfloat16, device=device)

slot_mapping = torch.randint(0, num_blocks * cache_block_size, (batch_size,), dtype=torch.int64, device=device)

position_ids = torch.arange(batch_size, dtype=torch.int64, device=device)
max_position = 2048
cos_sin_cache = torch.randn(max_position, 64, dtype=torch.float32, device=device)

op.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert(
    ql_nope, q_pe, kv_c_normed, k_pe, mqa_q, k_cache,
    slot_mapping, cache_block_size, position_ids, cos_sin_cache
)
print("computation completed")
```

## 162. fused_kimi_k3_mla_key_concat_kv_cache_insert

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

`fused_kimi_k3_mla_key_concat_kv_cache_insert` 为 Kimi-K3 MLA 架构专用融合算子。算子支持可选 RoPE 旋转位置编码，完成 **Q 的 RoPE（可选）、key 分量拼接组装、MLA K 输出写入、分页 KV-Cache K 缓存插入写入** 融合计算。

算子执行逻辑：

1. 若传入合法 `position_ids` 与 `cos_sin_cache`，开启 RoPE 分支，对 `q` 张量原地执行 RoPE 旋转位置编码；
2. 读取输入 `k_nope`、`k_pe` 完成 MLA latent-key 相关分量处理；
3. 组装 MLA 的 key 输出，结果写入输出张量 `k_out`；
4. 将 `kv_c_normed` 与组装后的 key 相关分量拼接，得到完整待缓存 key 数据；
5. 根据 `slot_mapping` 分页槽位索引，将拼接完成的 key 数据写入分页式 `k_cache` 缓存。

> 维度说明：
> - MLA 中：`k_nope` 为不带位置编码的 key 隐向量，单头维度 128；`k_pe` 为用于 RoPE 的位置相关 key 分量，维度 64；
> - 缓存拼接后单 token 总维度：`128 + 64 + 384 = 576`，对应 `k_cache` 最后一维 576。

### 计算公式

**可选 RoPE 旋转**（作用于 q，position_ids、cos_sin_cache 不为 None 时启用）

对位置 $m = \text{posids}[t]$，取 $\cos(\theta), \sin(\theta)$ 来自 $\text{cossincache}[m]$：

$$ q'[2i] = q[2i]\cos\theta - q[2i+1]\sin\theta $$

$$ q'[2i+1] = q[2i]\sin\theta + q[2i+1]\cos\theta $$

**MLA Key 组装输出 k_out**

$t$ 为 token 索引，$h$ 为 head 索引：

$$ \text{kout}[t, h, :] = f(\text{knope}[t, h, :], \text{kpe}[t, :]) $$

**缓存侧 key 拼接**

$$ \text{cachekey}[t, :] = \text{concat}(\text{knope}[t, h, :], \text{kpe}[t, :], \text{kvcnormed}[t, :]) $$

**分页 K-Cache 写入**

$$ \text{kcache}[\text{blockidx}, \text{offset}, :] = \text{cachekey}[t, :] $$

`blockidx`, `offset` 由 `slotmapping[t]` 解析得到；`cacheblocksize` 为每个 cache 块内可存放 token 数量。

### 参数说明

- **q** (torch.Tensor, 入参 / 出参): Q 张量，形状 `[Tp, H, 192]`，bfloat16/float16，CUDA 设备；**原地修改**，开启 RoPE 时会被 RoPE 旋转覆盖
- **k_nope** (torch.Tensor, 入参): MLA 不带位置编码的 key 隐向量，只读，形状 `[Tp, H, 128]`，bfloat16/float16
- **k_pe** (torch.Tensor, 入参): MLA 位置相关 key 分量，只读，形状 `[Tp, 64]`，bfloat16/float16；**要求最后一维 stride=1**
- **kv_c_normed** (torch.Tensor, 入参): MLA 归一化后的 latent kv 分量，只读，形状 `[Tp, 512]`，bfloat16/float16，CUDA 连续张量
- **k_out** (torch.Tensor, 入参 / 出参): MLA 组装完成的 key 输出张量，形状 `[Tp, H, 192]`
- **k_cache** (torch.Tensor, 入参 / 出参): 分页 K 缓存张量，bfloat16/float16；形状 `[nblk, cacheblocksize, 576]`
- **slot_mapping** (torch.Tensor, 入参): cache 槽位映射索引张量，形状 `[Tp]`，int64
- **cache_block_size** (int, 入参): K-Cache 分页块内 token 容量
- **position_ids** (Optional[torch.Tensor], 入参): 序列位置 id 张量，形状 `[Tp]`，int64
- **cos_sin_cache** (Optional[torch.Tensor], 入参): RoPE 预计算 cos/sin 缓存，float32，CUDA

### 返回值

无返回值 (`None`)

### 约束与调用

- 全部张量必须分配在 CUDA 设备
- q、k_nope、k_pe、kv_c_normed、k_out、k_cache 必须为同一 dtype
- kv_c_normed、k_out 必须连续；k_pe 仅要求最后一维 stride=1；k_cache 要求 `stride(2)==1`
- slot_mapping、position_ids 必须为 int64；cos_sin_cache 为 float32
- shape 强制约束：
	1. q: `[Tp, H, 192]` 3 维；
	2. k_nope: `[Tp, H, 128]` 3 维；
	3. k_pe: `[Tp, 64]` 2 维，`stride(1)==1`；
	4. kv_c_normed: `[Tp, 512]` 2 维；
	5. k_out: `[Tp, H, 192]` 3 维；
	6. k_cache: `[nblk, cacheblocksize, 576]` 3 维；
	7. slot_mapping.size(0) == Tp

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
Tp = 1024
H = 128
cache_block_size = 256
nblk = 2048
max_rope_pos = 8192
apply_rope = True

q = torch.randn(Tp, H, 192, dtype=torch.bfloat16, device=device).contiguous()
k_nope = torch.randn(Tp, H, 128, dtype=torch.bfloat16, device=device).contiguous()
k_pe = torch.randn(Tp, 64, dtype=torch.bfloat16, device=device)
kv_c_normed = torch.randn(Tp, 512, dtype=torch.bfloat16, device=device).contiguous()
k_out = torch.empty(Tp, H, 192, dtype=torch.bfloat16, device=device).contiguous()
k_cache = torch.empty(nblk, cache_block_size, 576, dtype=torch.bfloat16, device=device)
slot_mapping = torch.randint(0, nblk*cache_block_size, size=(Tp,), dtype=torch.long, device=device)

if apply_rope:
    position_ids = torch.randint(0, max_rope_pos, size=(Tp,), dtype=torch.long, device=device)
    cos_sin_cache = torch.randn(max_rope_pos, 96, dtype=torch.float32, device=device)
else:
    position_ids = None
    cos_sin_cache = None

op.fused_kimi_k3_mla_key_concat_kv_cache_insert(
    q, k_nope, k_pe, kv_c_normed, k_out, k_cache,
    slot_mapping, cache_block_size, position_ids, cos_sin_cache
)
print("computation completed")
```

## 163. fused_kimi_k3_mla_key_concat_ds_mla_insert

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

`fused_kimi_k3_mla_key_concat_ds_mla_insert` 为 Kimi-K3 MLA 架构 **DS-MLA 压缩缓存版本** 专用融合算子。算子支持可选 RoPE 旋转位置编码，完成 **Q 的 RoPE（可选）、key 分量拼接组装、MLA K 输出写入、DS-MLA 压缩分页 KV-Cache 插入写入** 融合计算。

- 维度说明：
	- MLA 中：`k_nope` 单头维度 128；`k_pe` 维度 64；
	- DS-MLA 压缩后每个 token 缓存条目占用 656 字节，`k_cache` 存储原始 uint8 字节流。

### 计算公式

**可选 RoPE 旋转**

对位置 $m = \text{posids}[t]$，取 $\cos(\theta), \sin(\theta)$ 来自 $\text{cossincache}[m]$：

$$ q'[2i] = q[2i]\cos\theta - q[2i+1]\sin\theta $$

$$ q'[2i+1] = q[2i]\sin\theta + q[2i+1]\cos\theta $$

**MLA Key 组装输出 k_out**

$$ \text{kout}[t, h, :] = f(\text{knope}[t, h, :], \text{kpe}[t, :]) $$

**DS-MLA 压缩缓存编码**

$$ \text{dsmlabyte}[t, :] = \text{dscompress}(\text{concat}(\text{knope}[t, h, :], \text{kpe}[t, :], \text{kvcnormed}[t, :])) $$

**分页 DS-MLA K-Cache 写入**

$$ \text{kcache}[\text{blockidx}, \text{offset}, :] = \text{dsmlabyte}[t, :] $$

### 参数说明

- **q** (torch.Tensor, 入参 / 出参): Q 张量，形状 `[Tp, H, 192]`，bfloat16/float16
- **k_nope** (torch.Tensor, 入参): 形状 `[Tp, H, 128]`，bfloat16/float16
- **k_pe** (torch.Tensor, 入参): 形状 `[Tp, 64]`，bfloat16/float16；最后一维 stride=1
- **kv_c_normed** (torch.Tensor, 入参): 形状 `[Tp, 512]`，bfloat16/float16
- **k_out** (torch.Tensor, 入参 / 出参): 形状 `[Tp, H, 192]`
- **k_cache** (torch.Tensor, 入参 / 出参): 形状 `[nblk, cacheblocksize, 656]`，uint8
- **slot_mapping** (torch.Tensor, 入参): 形状 `[Tp]`，int64
- **cache_block_size** (int, 入参): 分页块内 token 容量
- **position_ids** (Optional[torch.Tensor], 入参): 形状 `[Tp]`，int64
- **cos_sin_cache** (Optional[torch.Tensor], 入参): float32，CUDA

### 返回值

无返回值 (`None`)

### 约束与调用

- 全部张量必须分配在 CUDA 设备
- q、k_nope、k_pe、kv_c_normed、k_out 必须为同一 dtype；**k_cache 固定为 uint8**
- kv_c_normed、k_out 必须连续；k_pe 仅要求最后一维 stride=1；k_cache 要求 `stride(2)==1`
- shape：
	1. q: `[Tp, H, 192]`
	2. k_nope: `[Tp, H, 128]`
	3. k_pe: `[Tp, 64]`，`stride(1)==1`
	4. kv_c_normed: `[Tp, 512]`
	5. k_out: `[Tp, H, 192]`
	6. k_cache: `[nblk, cacheblocksize, 656]`，uint8
	7. slot_mapping.size(0) == Tp

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
Tp = 1024
H = 128
cache_block_size = 256
nblk = 2048
max_rope_pos = 8192
apply_rope = True

q = torch.randn(Tp, H, 192, dtype=torch.bfloat16, device=device).contiguous()
k_nope = torch.randn(Tp, H, 128, dtype=torch.bfloat16, device=device).contiguous()
k_pe = torch.randn(Tp, 64, dtype=torch.bfloat16, device=device)
kv_c_normed = torch.randn(Tp, 512, dtype=torch.bfloat16, device=device).contiguous()
k_out = torch.empty(Tp, H, 192, dtype=torch.bfloat16, device=device).contiguous()
k_cache = torch.empty(nblk, cache_block_size, 656, dtype=torch.uint8, device=device)
slot_mapping = torch.randint(0, nblk*cache_block_size, size=(Tp,), dtype=torch.long, device=device)

if apply_rope:
    position_ids = torch.randint(0, max_rope_pos, size=(Tp,), dtype=torch.long, device=device)
    cos_sin_cache = torch.randn(max_rope_pos, 96, dtype=torch.float32, device=device)
else:
    position_ids = None
    cos_sin_cache = None

op.fused_kimi_k3_mla_key_concat_ds_mla_insert(
    q, k_nope, k_pe, kv_c_normed, k_out, k_cache,
    slot_mapping, cache_block_size, position_ids, cos_sin_cache
)
print("computation completed")
```

## 164. fused_kimi_k3_mla_qkv_quant_kv_cache_fp8_insert

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

`fused_kimi_k3_mla_qkv_quant_kv_cache_fp8_insert` 为 Kimi-K3 MLA 架构 FP8 推理专用融合算子。

### 计算公式

**可选 RoPE 旋转**

对位置 $m = \text{posids}[t]$，取 $\cos(\theta), \sin(\theta)$ 来自 $\text{cossincache}[m]$：

$$ q'[2i] = q[2i]\cos\theta - q[2i+1]\sin\theta $$

$$ q'[2i+1] = q[2i]\sin\theta + q[2i+1]\cos\theta $$

**Q 侧 FP8-E4M3 量化**

$q'$ 为经过可选 RoPE 后的 Q 张量，`qscaleinv` 为 Q 量化逆缩放标量：

$$ \text{qfp8}[t, h, d] = \text{clamp}(\text{round}(q'[t, h, d] \cdot \text{qscaleinv}), -128, 127) $$

**MLA Key 组装输出**

$$ k'[t, h, :] = f(\text{knope}[t, h, :], \text{kpe}[t, :]) $$

**K 侧 FP8-E4M3 量化**

`kscaleinv` 为 K 量化逆缩放标量：

$$ \text{kfp8}[t, h, d] = \text{clamp}(\text{round}(k'[t, h, d] \cdot \text{kscaleinv}), -128, 127) $$

**V 侧 FP8-E4M3 量化**

`vscaleinv` 为 V 量化逆缩放标量：

$$ \text{vfp8}[t, h, d] = \text{clamp}(\text{round}(v[t, h, d] \cdot \text{vscaleinv}), -128, 127) $$

**缓存侧 key 拼接与 FP8 量化**

$$ \text{cachekeyraw}[t, :] = \text{concat}(\text{knope}[t, h, :], \text{kpe}[t, :], \text{kvcnormed}[t, :]) $$

$$ \text{cachekeyfp8}[t, :] = \text{clamp}(\text{round}(\text{cachekeyraw}[t, :] \cdot \text{cachescaleinv}), -128, 127) $$

**分页 FP8 K-Cache 写入**

$$ \text{kcache}[\text{blockidx}, \text{offset}, :] = \text{cachekeyfp8}[t, :] $$

### 参数说明

- **q** (torch.Tensor, 入参): Q 输入张量，只读，形状 `[Tp, H, 192]`，bfloat16/float16
- **k_nope** (torch.Tensor, 入参): 形状 `[Tp, H, 128]`
- **k_pe** (torch.Tensor, 入参): 形状 `[Tp, 64]`，最后一维 stride=1
- **kv_c_normed** (torch.Tensor, 入参): 形状 `[Tp, 512]`
- **v** (torch.Tensor, 入参): 形状 `[Tp, H, 128]`
- **q_fp8** (torch.Tensor, 入参 / 出参): Q FP8 输出，形状 `[Tp, H, 192]`
- **k_fp8** (torch.Tensor, 入参 / 出参): K FP8 输出，形状 `[Tp, H, 192]`
- **v_fp8** (torch.Tensor, 入参 / 出参): V FP8 输出，形状 `[Tp, H, 128]`
- **k_cache** (torch.Tensor, 入参 / 出参): 分页 K 缓存，FP8；形状 `[nblk, cacheblocksize, 576]`
- **slot_mapping** (torch.Tensor, 入参): 形状 `[Tp]`，int64
- **q_scale_inv** (torch.Tensor, 入参): Q 侧 FP8 量化逆缩放标量，float32，形状 `[1]`
- **k_scale_inv** (torch.Tensor, 入参): K 侧 FP8 量化逆缩放标量，float32，形状 `[1]`
- **v_scale_inv** (torch.Tensor, 入参): V 侧 FP8 量化逆缩放标量，float32，形状 `[1]`
- **cache_scale_inv** (torch.Tensor, 入参): 缓存 FP8 量化逆缩放标量，float32，形状 `[1]`
- **cache_block_size** (int, 入参): 分页块内 token 容量
- **position_ids** (Optional[torch.Tensor], 入参): 形状 `[Tp]`，int64
- **cos_sin_cache** (Optional[torch.Tensor], 入参): float32，CUDA

### 返回值

无返回值 (`None`)

### 约束与调用

- 全部张量必须分配在 CUDA 设备
- q、k_nope、k_pe、kv_c_normed、v 必须为同一 dtype；q_fp8、k_fp8、v_fp8、k_cache 仅支持 float8_e4m3fn
- q_scale_inv、k_scale_inv、v_scale_inv、cache_scale_inv 为 float32 一维标量张量
- shape：
	1. q: `[Tp, H, 192]`
	2. k_nope: `[Tp, H, 128]`
	3. k_pe: `[Tp, 64]`，`stride(1)==1`
	4. kv_c_normed: `[Tp, 512]`
	5. v: `[Tp, H, 128]`
	6. q_fp8: `[Tp, H, 192]`
	7. k_fp8: `[Tp, H, 192]`
	8. v_fp8: `[Tp, H, 128]`
	9. k_cache: `[nblk, cacheblocksize, 576]`
	10. slot_mapping.size(0) == Tp

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
Tp = 1024
H = 128
cache_block_size = 256
nblk = 2048
max_rope_pos = 8192
apply_rope = True

q = torch.randn(Tp, H, 192, dtype=torch.bfloat16, device=device).contiguous()
k_nope = torch.randn(Tp, H, 128, dtype=torch.bfloat16, device=device).contiguous()
k_pe = torch.randn(Tp, 64, dtype=torch.bfloat16, device=device)
kv_c_normed = torch.randn(Tp, 512, dtype=torch.bfloat16, device=device).contiguous()
v = torch.randn(Tp, H, 128, dtype=torch.bfloat16, device=device).contiguous()

q_fp8 = torch.empty(Tp, H, 192, dtype=torch.float8_e4m3fn, device=device).contiguous()
k_fp8 = torch.empty(Tp, H, 192, dtype=torch.float8_e4m3fn, device=device).contiguous()
v_fp8 = torch.empty(Tp, H, 128, dtype=torch.float8_e4m3fn, device=device).contiguous()
k_cache = torch.empty(nblk, cache_block_size, 576, dtype=torch.float8_e4m3fn, device=device)

slot_mapping = torch.randint(0, nblk*cache_block_size, size=(Tp,), dtype=torch.long, device=device)

q_scale_inv = torch.tensor([1.0], dtype=torch.float32, device=device)
k_scale_inv = torch.tensor([1.0], dtype=torch.float32, device=device)
v_scale_inv = torch.tensor([1.0], dtype=torch.float32, device=device)
cache_scale_inv = torch.tensor([1.0], dtype=torch.float32, device=device)

if apply_rope:
    position_ids = torch.randint(0, max_rope_pos, size=(Tp,), dtype=torch.long, device=device)
    cos_sin_cache = torch.randn(max_rope_pos, 96, dtype=torch.float32, device=device)
else:
    position_ids = None
    cos_sin_cache = None

op.fused_kimi_k3_mla_qkv_quant_kv_cache_fp8_insert(
    q, k_nope, k_pe, kv_c_normed, v,
    q_fp8, k_fp8, v_fp8, k_cache, slot_mapping,
    q_scale_inv, k_scale_inv, v_scale_inv, cache_scale_inv,
    cache_block_size, position_ids, cos_sin_cache
)
print("computation completed")
```

## 165. fused_minimax_m3_qknorm_rope_kv_insert

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

`fused_minimax_m3_qknorm_rope_kv_insert` 为 Minimax-M3 稀疏索引注意力专用融合算子。算子将 **Q/K RMS-Norm、RoPE 旋转位置编码、可选 Index 分支、可选 FP8-E4M3 Q 输出、分页 KV-Cache 插入、Index-Cache 插入** 融合为单个 CUDA Kernel。

### 计算公式

**主分支 Q RMS-Norm**

$t$ 为 token 索引，$h$ 为 head 索引，$d$ 为 head 内维度索引：

$$ \text{rms}[t, h] = \sqrt{\frac{1}{128}\sum_{d=0}^{127} q[t, h, d]^2 + \epsilon} $$

$$ \text{qnorm}[t, h, d] = \frac{q[t, h, d]}{\text{rms}[t, h]} \cdot \text{qnormweight}[d] $$

**主分支 K RMS-Norm**

$$ \text{rmsk}[t, h] = \sqrt{\frac{1}{128}\sum_{d=0}^{127} k[t, h, d]^2 + \epsilon} $$

$$ \text{knorm}[t, h, d] = \frac{k[t, h, d]}{\text{rmsk}[t, h]} \cdot \text{knormweight}[d] $$

**RoPE 旋转（主分支 Q、K，Index-Q、Index-K 共用同一套 cos/sin）**

对位置 $m = \text{positions}[t]$，取 $\cos(\theta), \sin(\theta)$ 来自 $\text{cossincache}[m]$：

$$ x'[2i] = x[2i]\cos\theta - x[2i+1]\sin\theta $$

$$ x'[2i+1] = x[2i]\sin\theta + x[2i+1]\cos\theta $$

**Index 分支 Q RMS-Norm（仅 numindexheads>0 且不 skipindexbranch）**

$$ \text{rmsiq}[t, h] = \sqrt{\frac{1}{128}\sum_{d=0}^{127} \text{iq}[t, h, d]^2 + \epsilon} $$

$$ \text{iqnorm}[t, h, d] = \frac{\text{iq}[t, h, d]}{\text{rmsiq}[t, h]} \cdot \text{indexqnormweight}[d] $$

**Index 分支 K RMS-Norm**

$$ \text{rmsik}[t] = \sqrt{\frac{1}{128}\sum_{d=0}^{127} \text{ik}[t, d]^2 + \epsilon} $$

$$ \text{iknorm}[t, d] = \frac{\text{ik}[t, d]}{\text{rmsik}[t]} \cdot \text{indexknormweight}[d] $$

**Q FP8-E4M3 可选量化（qfp8out 有效时）**

$q'$ 为主分支经过 Norm+RoPE 后的 Q 张量：

$$ \text{qfp8}[t, h, d] = \text{clamp}(\text{round}(q'[t, h, d] \cdot \text{qfp8scale}), -128, 127) $$

**分页 KV-Cache 写入**

$$ \text{kvcache}[\text{blockidx}, \text{headidx}, \text{offset}, :] = \text{concat}(k'[t, h, :], v[t, h, :]) $$

**分页 Index-Cache 写入**

$$ \text{indexcache}[\text{blockidx}, \text{offset}, :] = \text{ik}'[t, :] $$

### 参数说明

- **qkv** (torch.Tensor, 入参 / 出参): 打包 QKV 输入张量，形状 `[N, qkvrow]`，fp16/bf16
- **q_norm_weight** (torch.Tensor, 入参): Q 归一化权重，形状 `[128]`
- **k_norm_weight** (torch.Tensor, 入参): K 归一化权重，形状 `[128]`
- **cos_sin_cache** (torch.Tensor, 入参): RoPE 预计算 cos/sin 缓存，形状 `[maxpos, rotarydim]`
- **positions** (torch.Tensor, 入参): token 序列位置索引，形状 `[N]`，int64
- **num_heads** (int, 入参): 主分支 Q 注意力头数
- **num_kv_heads** (int, 入参): 主分支 KV 头数
- **rotary_dim** (int, 入参): RoPE 旋转维度，8 的倍数，0 < rotarydim <= 128
- **eps** (float, 入参): RMS-Norm 数值稳定小量
- **index_q_norm_weight** (Optional[torch.Tensor], 入参): Index-Q 归一化权重，形状 `[128]`
- **index_k_norm_weight** (Optional[torch.Tensor], 入参): Index-K 归一化权重，形状 `[128]`
- **num_index_heads** (int, 入参): Index-Q 头数；等于 0 代表 dense 模式
- **slot_mapping** (Optional[torch.Tensor], 入参): KV-Cache 槽位映射，形状 `[N]`，int64
- **index_slot_mapping** (Optional[torch.Tensor], 入参): Index-Cache 槽位映射
- **kv_cache** (Optional[torch.Tensor], 入参 / 出参): 分页主 KV 缓存
- **index_cache** (Optional[torch.Tensor], 入参 / 出参): Index 分支分页缓存
- **block_size** (int, 入参): cache 块内 token 容量
- **q_out** (Optional[torch.Tensor], 入参 / 出参): 主分支输出 Q 张量，形状 `[N, numheads*128]`
- **index_q_out** (Optional[torch.Tensor], 入参 / 出参): Index-Q 输出张量
- **kv_cache_dtype** (str, 入参): KV 缓存数据类型字符串
- **skip_index_branch** (bool, 入参): 是否跳过 Index 分支计算
- **q_fp8_out** (Optional[torch.Tensor], 入参 / 出参): FP8-E4M3 Q 输出张量，形状 `[N, numheads*128]`
- **q_fp8_scale** (float, 入参): Q 做 FP8 量化的缩放系数

### 返回值

无返回值 (`None`)

### 约束与调用

- 全部张量必须位于 CUDA 设备
- qkv、q_norm_weight、k_norm_weight 仅支持 float16/bfloat16
- positions、slot_mapping 必须为 int64
- qkv：dense 模式最后一维为 `(numheads + 2*numkvheads)*128`；sparse 模式为 `(numheads + 2*numkvheads + numindexheads + 1)*128`
- rotarydim 必须 > 0、是 8 的倍数、<= 128
- numindexheads > 0 为 sparse 模式；kv_cache 插入仅允许 sparse 模式
- N 可以等于 0；block_size 为正整数

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"

N = 1024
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

kHeadDim = 128
has_index = num_index_heads > 0
if has_index:
    qkv_row = (num_heads + 2*num_kv_heads + num_index_heads + 1) * kHeadDim
else:
    qkv_row = (num_heads + 2*num_kv_heads) * kHeadDim

qkv = torch.randn(N, qkv_row, dtype=torch.bfloat16, device=device).contiguous()
q_norm_weight = torch.randn(kHeadDim, dtype=torch.bfloat16, device=device)
k_norm_weight = torch.randn(kHeadDim, dtype=torch.bfloat16, device=device)
cos_sin_cache = torch.randn(max_pos, rotary_dim, dtype=torch.bfloat16, device=device).contiguous()
positions = torch.randint(0, max_pos, size=(N,), dtype=torch.long, device=device)

index_q_norm_weight = torch.randn(kHeadDim, dtype=torch.bfloat16, device=device) if has_index else None
index_k_norm_weight = torch.randn(kHeadDim, dtype=torch.bfloat16, device=device) if has_index else None

slot_mapping = torch.randint(0, nb*block_size, size=(N,), dtype=torch.long, device=device) if has_index else None
index_slot_mapping = None

kv_cache = torch.empty(nb, num_kv_heads, block_size, 2*kHeadDim, dtype=torch.bfloat16, device=device) if has_index else None
index_cache = torch.empty(nb, block_size, kHeadDim, dtype=torch.bfloat16, device=device) if (has_index and not skip_index_branch) else None

q_out = torch.empty(N, num_heads*kHeadDim, dtype=torch.bfloat16, device=device).contiguous()
index_q_out = torch.empty(N, num_index_heads*kHeadDim, dtype=torch.bfloat16, device=device).contiguous() if (has_index and not skip_index_branch) else None
q_fp8_out = torch.empty(N, num_heads*kHeadDim, dtype=torch.float8_e4m3fn, device=device).contiguous()

op.fused_minimax_m3_qknorm_rope_kv_insert(
    qkv=qkv, q_norm_weight=q_norm_weight, k_norm_weight=k_norm_weight,
    cos_sin_cache=cos_sin_cache, positions=positions,
    num_heads=num_heads, num_kv_heads=num_kv_heads,
    rotary_dim=rotary_dim, eps=eps,
    index_q_norm_weight=index_q_norm_weight, index_k_norm_weight=index_k_norm_weight,
    num_index_heads=num_index_heads, slot_mapping=slot_mapping,
    index_slot_mapping=index_slot_mapping, kv_cache=kv_cache, index_cache=index_cache,
    block_size=block_size, q_out=q_out, index_q_out=index_q_out,
    kv_cache_dtype=kv_cache_dtype, skip_index_branch=skip_index_branch,
    q_fp8_out=q_fp8_out, q_fp8_scale=q_fp8_scale
)
print("computation completed")
```

## 166. fused_unpack

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

### 功能描述

fused_unpack 算子是 MoE（混合专家）量化路由链路中的 **解包（unpack）算子**：将上游算子以紧凑格式 **打包存放** 的路由结果，一次性拆解为三个独立的输出张量——专家权重 `topk_weights`、专家索引 `topk_ids` 与量化缩放因子 `scale`。

### 计算公式

符号约定：

- $n$ ：token 数（入参 `n` ）；$K$ ：每 token 选择的专家数（入参 `topk` ）

对 $i \in [0, n)$ 、 $j \in [0, K)$ ：

$$ \text{topkweights}[i, j] = \text{decodew}(\text{packed}, i, j) $$

$$ \text{topkids}[i, j] = \text{decodeid}(\text{packed}, i, j) $$

$$ \text{scale}[i] = \text{decodescale}(\text{packed}, i, j) $$

### 参数说明

- **packed** (torch.Tensor, 入参): 打包输入张量
- **topk** (int, 入参): 每个 token 选择的专家数 K
- **n** (int, 入参): 处理的 token 数
- **topk_weights** (torch.Tensor, 出参): 路由权重张量，典型形状 `[n, topk]`
- **topk_ids** (torch.Tensor, 出参): 专家索引张量，典型形状 `[n, topk]`
- **scale** (torch.Tensor, 出参): 量化缩放因子张量

### 返回值

无返回值（None）。

### 约束与调用

- packed、topk_weights、topk_ids、scale 必须位于同一 CUDA 设备上
- topk > 0、n > 0

### 调用示例

```python
import torch
import torch.ops._C as ops

device = "cuda"
n = 4096
topk = 8
num_experts = 256

packed = torch.randint(0, 256, (n, topk * 4,), dtype=torch.uint8, device=device)
topk_weights = torch.empty(n, topk, dtype=torch.float32, device=device)
topk_ids = torch.empty(n, topk, dtype=torch.int32, device=device)
scale = torch.empty(n, dtype=torch.float32, device=device)

ops.fused_unpack(packed, topk, n, topk_weights, topk_ids, scale)
print("computation completed")
```

## 167. ggml_moe_a8

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

GGML 量化 MoE CUDA 算子，输入特征先执行 q8_1 量化，再按专家路由信息，调用对应 GGML 量化矩阵核完成 MoE 加权计算。

$$ Y[i, :] = X[i, :] \cdot W[e(i)] $$

- $X$：`X`，原始输入 token 特征，形状 $[Ntoken, Hdim]$
- $W_{e(i)}$：`W`，第 $e(i)$ 个专家的 GGML 量化权重
- $Y$：输出张量，形状 $[Ntoken \times topk, row]$
- $e(i)$：由 `sorted_token_ids`、`expert_ids` 指定每个 token 分配的专家编号

## 张量约束

- 维度要求：`X` 为二维张量；`W` 为 GGML 量化权重存储张量；`sorted_token_ids`、`expert_ids`、`num_tokens_post_padded` 为一维 int32 张量
- 形状要求：`X` 形状为 $[tokens, col]$；输出 Y 形状自动推导为 $[tokens \times topk, row]$
- 内存布局：输入张量需为 CUDA 连续张量
- 设备要求：全部张量必须在同一 CUDA 设备

## 参数表

| 参数 | 方向 | 形状 | 布局 | dtype | 说明 |
|---|---|---|---|---|---|
| X | IN | $[tokens, col]$ | contiguous | float / bfloat16 | Token 原始输入特征 |
| W | IN | 量化打包权重 | contiguous | uint8 | GGML 专家量化权重 |
| sorted_token_ids | IN | $[Nactive]$ | contiguous | int32 | 路由排序后的 token 索引 |
| expert_ids | IN | $[Nactive]$ | contiguous | int32 | 每个 token 对应的专家 ID |
| num_tokens_post_padded | IN | $[1]$ | contiguous | int32 | Padding 之后有效 token 数量 |
| type | IN | — | — | int64 | GGML 量化类型编号 |
| row | IN | — | — | int64 | 权重矩阵输出维度大小 |
| top_k | IN | — | — | int64 | MoE 每个 token 选取专家数量 |
| tokens | IN | — | — | int64 | 输入 token 总数 |
| 返回值 Y | OUT | $[tokens \times topk, row]$ | contiguous | 同 X | MoE 矩阵乘结果 |

## Python 调用示例

```python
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
### 层次组织
- vLLM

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

### 功能描述

grouped_topk 算子实现混合专家（MoE）架构中 DeepSeek-V3 风格的 **分组 Top-K 专家路由**。

### 计算公式

符号约定：

- $N$ ：token 数，$E$ ：专家总数
- $G$ ：分组数 n_group，$Gk$ ：选择的组数 topk_group，$K$ ：选择的专家数 topk

**第 1 步：评分变换**

$$ s'[i, e] = \text{sigmoid}(s[i, e]) = \frac{1}{1 + e^{-s[i, e]}} \quad (\text{若 scoringfunc} = 1) $$

$$ s'[i, e] = s[i, e] \quad (\text{若 scoringfunc} = 0) $$

**第 2 步：组得分**

$$ g[i, m] = \max_{e \in \text{groupm}} (s'[i, e] + \text{bias}[e]) $$

**第 3 步：组选择**

$$ M[i, m] = \mathbb{I}(\text{rank}(g[i, m]) < Gk) $$

**第 4 步：专家选择**

$$ \text{topkindices}[i, j] = \text{idx}[i, j], \quad w[i, j] = s'[i, \text{idx}[i, j]] $$

**第 5 步：权重归一化与路由缩放**

$$ \text{wbar}[i, j] = \frac{w[i, j]}{\sum_{j'=0}^{K-1} w[i, j']} \quad (\text{若 renormalize} = \text{True}) $$

$$ \text{topkvalues}[i, j] = \text{wbar}[i, j] \times \text{routedscalingfactor} $$

### 参数说明

- **scores** (torch.Tensor, 入参): gating 网络输出的原始得分张量，形状 `[numtokens, numexperts]`
- **n_group** (int, 入参): 专家分组数 G
- **topk_group** (int, 入参): 参与专家选择的组数 Gk
- **topk** (int, 入参): 每个 token 最终选择的专家数 K
- **renormalize** (bool, 入参): 是否对选出的 topk 权重做归一化
- **routed_scaling_factor** (float, 入参): 路由权重缩放因子
- **bias** (torch.Tensor, 入参): 专家偏置张量，形状 `[numexperts]`
- **scoring_func** (int, 入参): 评分变换方式，0 或 1

### 返回值

二元组 `(topk_values, topk_indices)`

- **topk_values**：路由权重张量，形状 `[numtokens, topk]`，float32
- **topk_indices**：专家索引张量，形状 `[numtokens, topk]`，int32

### 约束与调用

- scores 必须为 CUDA 设备上的 2 维张量
- n_group > 0、topk > 0、topk_group > 0，且 topk_group <= n_group
- num_experts % n_group == 0
- topk <= topk_group * (num_experts / n_group)
- scoring_func 必须为 0 或 1

### 调用示例

```python
import torch
import torch.ops._C as ops

device = "cuda"
num_tokens = 4096
num_experts = 256
n_group = 8
topk_group = 4
topk = 8
renormalize = True
routed_scaling_factor = 2.5
SCORING_SIGMOID = 1

scores = torch.randn(num_tokens, num_experts, dtype=torch.float32, device=device)
bias = torch.randn(num_experts, dtype=torch.float32, device=device)

topk_values, topk_indices = ops.grouped_topk(
    scores, n_group, topk_group, topk, renormalize,
    routed_scaling_factor, bias, SCORING_SIGMOID
)
print("computation completed")
```

## 169. minimax_allreduce_rms

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

minimax_allreduce_rms 算子是融合 All-Reduce 集合通信与 RMS 归一化的自定义算子。

### 计算公式

All-Reduce 求和：

$$ \text{allreduceout}[i] = \sum_{r=0}^{N-1} \text{input}[r, i] $$

RMS 归一化：

$$ \text{rms}[t] = \sqrt{\frac{1}{H} \sum_{h=0}^{H-1} \text{allreduceout}[t, h]^2 + \text{eps}} $$

$$ \text{output}[t, h] = \frac{\text{allreduceout}[t, h]}{\text{rms}[t]} \cdot \text{normweight}[h] $$

### 参数说明

- **input** (torch.Tensor, 入参): 形状 `[T, H]`，bfloat16 或 float16
- **norm_weight** (torch.Tensor, 入参): 形状 `[H]`，dtype 与 input 一致
- **workspace** (torch.Tensor, 入参): 通信工作区缓冲区
- **rank** (int, 入参): 当前进程索引
- **nranks** (int, 入参): 参与通信的进程总数
- **eps** (float, 入参): 数值稳定小量

### 返回值

torch.Tensor: 归一化后的输出张量

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- input 支持 bfloat16、float16
- norm_weight 形状必须为 `[H]`

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
num_tokens = 8
hidden_size = 4096
rank = 0
nranks = 4

input_tensor = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
norm_weight = torch.randn(hidden_size, dtype=torch.bfloat16, device=device)
workspace = torch.empty(1024 * 1024, dtype=torch.uint8, device=device)
eps = 1e-6

output = op.minimax_allreduce_rms(
    input_tensor, norm_weight, workspace, rank, nranks, eps
)
print("computation completed")
```

## 170. minimax_allreduce_rms_qk

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

minimax_allreduce_rms_qk 算子是融合 All-Reduce 集合通信与 RMS 归一化的自定义算子。

### 计算公式

QKV 拆分：

$$ Q = \text{qkv}[:, :qsize], \quad K = \text{qkv}[:, qsize : qsize + kvsize] $$

All-Reduce 求和：

$$ \text{Qallreduce}[i] = \sum_{r=0}^{N-1} Q[r, i], \quad \text{Kallreduce}[i] = \sum_{r=0}^{N-1} K[r, i] $$

RMS 归一化：

$$ \text{rmsq}[t] = \sqrt{\frac{1}{qsize} \sum_{h=0}^{qsize-1} \text{Qallreduce}[t, h]^2 + \text{eps}} $$

$$ \text{qout}[t, h] = \frac{\text{Qallreduce}[t, h]}{\text{rmsq}[t]} \cdot \text{normweightq}[h] $$

$$ \text{rmsk}[t] = \sqrt{\frac{1}{kvsize} \sum_{h=0}^{kvsize-1} \text{Kallreduce}[t, h]^2 + \text{eps}} $$

$$ \text{kout}[t, h] = \frac{\text{Kallreduce}[t, h]}{\text{rmsk}[t]} \cdot \text{normweightk}[h] $$

### 参数说明

- **qkv** (torch.Tensor, 入参): 形状 `[T, qsize + 2*kvsize]`，bfloat16 或 float16
- **norm_weight_q** (torch.Tensor, 入参): 形状 `[qsize]`
- **norm_weight_k** (torch.Tensor, 入参): 形状 `[kvsize]`
- **workspace** (torch.Tensor, 入参): 通信工作区缓冲区
- **q_size** (int, 入参): Q 分量特征维度
- **kv_size** (int, 入参): K/V 分量特征维度
- **rank** (int, 入参): 当前进程索引
- **nranks** (int, 入参): 参与通信的进程总数
- **eps** (float, 入参): 数值稳定小量

### 返回值

Tuple[torch.Tensor, torch.Tensor]: q_out 和 k_out

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- qkv 必须为 2 维连续张量

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
num_tokens = 8
q_size = 4096
kv_size = 1024
rank = 0
nranks = 4

qkv = torch.randn(num_tokens, q_size + 2 * kv_size, dtype=torch.bfloat16, device=device)
norm_weight_q = torch.randn(q_size, dtype=torch.bfloat16, device=device)
norm_weight_k = torch.randn(kv_size, dtype=torch.bfloat16, device=device)
workspace = torch.empty(1024 * 1024, dtype=torch.uint8, device=device)
eps = 1e-6

q_out, k_out = op.minimax_allreduce_rms_qk(
    qkv, norm_weight_q, norm_weight_k, workspace,
    q_size, kv_size, rank, nranks, eps
)
print("computation completed")
```

## 171. mnnvl_lamport_all_gather

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

mnnvl_lamport_all_gather 算子是基于 Lamport 时钟同步机制与多节点 NVLink（MNNVL）优化的 All-Gather 集合通信算子。

### 计算公式

All-Gather 操作将每个进程的输入数据收集到所有进程：

$$ \text{out} = \text{concat}[\text{inp}[0], \text{inp}[1], ..., \text{inp}[N-1]] $$

其中：

- $N$ ：参与通信的进程总数（worldsize）
- `inp[r]` ：第 r 个进程的输入张量
- `out` ：输出张量

### 参数说明

- **fa** (int, 入参): CustomAllreduce 对象指针
- **inp** (torch.Tensor, 入参): 输入张量
- **out** (torch.Tensor, 出参): 输出张量
- **local_buffer** (int, 入参): 本地缓冲区指针
- **multicast_buffer** (int, 入参): 多播缓冲区指针
- **epoch_buffer** (int, 入参): 纪元缓冲区指针
- **stage_sz_bytes** (int, 入参): 阶段缓冲区大小

### 返回值

无返回值

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 输入张量支持 float32、float16、bfloat16
- 输出张量元素数量必须等于输入张量元素数量乘以 worldsize
- 输入数据大小乘以 worldsize 不得超过阶段缓冲区大小

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
world_size = 4
local_size = 1024

inp = torch.randn(local_size, dtype=torch.bfloat16, device=device)
out = torch.empty(local_size * world_size, dtype=torch.bfloat16, device=device)
stage_sz_bytes = local_size * inp.element_size() * world_size

print("mnnvl_lamport_all_gather: Requires CustomAllreduce context")
```

## 172. mnnvl_lamport_reduce_scatter

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

mnnvl_lamport_reduce_scatter 算子是基于 Lamport 时钟同步机制与多节点 NVLink（MNNVL）优化的 Reduce-Scatter 集合通信算子。

### 计算公式

Reduce-Scatter 操作将所有进程的输入张量规约求和，并按 rank 分片：

$$ \text{sum} = \sum_{r=0}^{N-1} \text{inp}[r] $$

$$ \text{out} = \text{sum}[\text{rank} \times \frac{\text{total}}{N} : (\text{rank}+1) \times \frac{\text{total}}{N}] $$

### 参数说明

- **fa** (int, 入参): CustomAllreduce 对象指针
- **inp** (torch.Tensor, 入参): 输入张量
- **out** (torch.Tensor, 出参): 输出张量
- **local_buffer** (int, 入参): 本地缓冲区指针
- **epoch_buffer** (int, 入参): 纪元缓冲区指针
- **stage_sz_bytes** (int, 入参): 阶段缓冲区大小

### 返回值

无返回值

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 输入张量支持 float32、float16、bfloat16- 输入张量元素数量必须等于输出张量元素数量乘以 worldsize

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
world_size = 4
local_size = 1024

inp = torch.randn(local_size * world_size, dtype=torch.bfloat16, device=device)
out = torch.empty(local_size, dtype=torch.bfloat16, device=device)
stage_sz_bytes = inp.numel() * inp.element_size()

print("mnnvl_lamport_reduce_scatter: Requires CustomAllreduce context")
```

## 173. per_token_group_quant_8bit_packed

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

per_token_group_quant_8bit_packed 算子实现逐 Token 分组 8-bit 动态量化功能，支持缩放因子的打包存储（UE8M0 格式）。

### 计算公式

分组缩放因子计算：

$$ \text{scale}[t, g] = \max_{j \in \text{groupg}} |\text{input}[t, j]| $$

8-bit 量化：

$$ \text{outputq}[t, j] = \text{clamp}\left(\frac{\text{input}[t, j]}{\text{scale}[t, g]}, \text{min8bit}, \text{max8bit}\right) $$

缩放因子打包：

$$ \text{outputspacked}[t, p] = \text{pack4}(\text{UE8M0}(\text{scale}[t, 4p]), \text{UE8M0}(\text{scale}[t, 4p+1]), \text{UE8M0}(\text{scale}[t, 4p+2]), \text{UE8M0}(\text{scale}[t, 4p+3])) $$

### 参数说明

- **input** (torch.Tensor, 入参): 形状 `[T, H]`，bfloat16 或 float16
- **output_q** (torch.Tensor, 出参): 形状 `[T, H]`，FP8 或 INT8
- **output_s_packed** (torch.Tensor, 出参): 形状 `[T, ceil(H/128/4)]`，int32
- **group_size** (int, 入参): 分组量化大小，仅支持 128
- **eps** (float, 入参): 数值稳定小量
- **min_8bit** (float, 入参): 8-bit 量化下界
- **max_8bit** (float, 入参): 8-bit 量化上界

### 返回值

无返回值

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 输入张量必须连续，hidden_size 必须能被 128 整除

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
num_tokens = 8
hidden_size = 512
group_size = 128
num_groups = hidden_size // group_size
num_packed = (num_groups + 3) // 4

input_tensor = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
output_q = torch.empty(num_tokens, hidden_size, dtype=torch.float8_e4m3fn, device=device)

tma_aligned_mn = ((num_tokens + 3) // 4) * 4
output_s_packed = torch.empty(num_packed, tma_aligned_mn, dtype=torch.int32, device=device)
output_s_packed = output_s_packed.t().contiguous()

op.per_token_group_quant_8bit_packed(
    input_tensor, output_q, output_s_packed,
    group_size, 1e-10, -448.0, 448.0
)
print("computation completed")
```

## 174. per_token_group_quant_fp8

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

per_token_group_quant_fp8 算子实现逐 Token 分组 FP8 动态量化功能。

### 计算公式

分组缩放因子计算：

$$ \text{scale}[t, g] = \max_{j \in \text{groupg}} |\text{input}[t, j]| $$

FP8 量化：

$$ \text{outputq}[t, j] = \text{clamp}\left(\frac{\text{input}[t, j]}{\text{scale}[t, g]}, \text{fp8min}, \text{fp8max}\right) $$

$$ \text{outputs}[t, g] = \text{scale}[t, g] $$

### 参数说明

- **input** (torch.Tensor, 入参): 形状 `[T, H]`，bfloat16/float16/float32
- **output_q** (torch.Tensor, 出参): 形状 `[T, H]`，float8_e4m3fn
- **output_s** (torch.Tensor, 出参): 形状 `[T, G]`，float32
- **group_size** (int, 入参): 分组量化大小
- **eps** (float, 入参): 数值稳定小量
- **fp8_min** (float, 入参): FP8 量化下界
- **fp8_max** (float, 入参): FP8 量化上界
- **scale_ue8m0** (bool, 入参): 是否使用 UE8M0 格式
- **dummy_is_scale_transposed** (bool, 入参): 占位参数，默认 False
- **dummy_is_tma_aligned** (bool, 入参): 占位参数，默认 False

### 返回值

无返回值

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 输入张量最后一维必须连续，hidden_size 必须能被 group_size 整除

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
output_q = torch.empty(num_tokens, hidden_size, dtype=torch.float8_e4m3fn, device=device)
output_s = torch.empty(num_tokens, num_groups, dtype=torch.float32, device=device)

op.per_token_group_quant_fp8(
    input_tensor, output_q, output_s,
    group_size, 1e-10, -448.0, 448.0, False
)
print("computation completed")
```

## 175. per_token_group_quant_int8

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

per_token_group_quant_int8 算子实现逐 Token 分组 INT8 动态量化功能。

### 计算公式

分组缩放因子计算：

$$ \text{scale}[t, g] = \max_{j \in \text{groupg}} |\text{input}[t, j]| $$

INT8 量化：

$$ \text{outputq}[t, j] = \text{clamp}\left(\text{round}\left(\frac{\text{input}[t, j]}{\text{scale}[t, g]} \times 127\right), \text{int8min}, \text{int8max}\right) $$

$$ \text{outputs}[t, g] = \frac{\text{scale}[t, g]}{127} $$

### 参数说明

- **input** (torch.Tensor, 入参): 形状 `[T, H]`，bfloat16/float16/float32
- **output_q** (torch.Tensor, 出参): 形状 `[T, H]`，int8
- **output_s** (torch.Tensor, 出参): 形状 `[T, G]`，float32
- **group_size** (int, 入参): 分组量化大小
- **eps** (float, 入参): 数值稳定小量
- **int8_min** (float, 入参): INT8 量化下界
- **int8_max** (float, 入参): INT8 量化上界

### 返回值

无返回值

### 约束与调用

- 所有输入/输出张量必须位于 CUDA 设备上
- 输入张量最后一维必须连续，hidden_size 必须能被 group_size 整除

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
output_q = torch.empty(num_tokens, hidden_size, dtype=torch.int8, device=device)
output_s = torch.empty(num_tokens, num_groups, dtype=torch.float32, device=device)

op.per_token_group_quant_int8(
    input_tensor, output_q, output_s,
    group_size, 1e-10, -128.0, 127.0
)
print("computation completed")
```

## 176. permute_cols

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```
def permute_cols(A: torch.Tensor, perm: torch.Tensor) -> torch.Tensor
```

### 功能描述

`permute_cols` 为 GPU 列置换融合算子。

### 计算公式

$i$ 为展平后的行索引，$j$ 为输出列索引，`perm[j]` 表示输出第 j 列对应输入的原始列下标：

$$ D[i, j] = A[i, \text{perm}[j]] $$

### 参数说明

- **A** (torch.Tensor, 入参): 输入多维张量，只读；支持 float16/bfloat16
- **perm** (torch.Tensor, 入参): 列置换索引表，只读；一维 int32

### 返回值

torch.Tensor: 列置换完成后的张量

### 约束与调用

- 全部张量必须分配在 CUDA 设备
- A 必须为 contiguous，最后一维大小必须是 8 的倍数
- perm 索引必须合法，不能越界

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
B = 2
S = 128
cols = 512

A = torch.randn(B, S, cols, dtype=torch.bfloat16, device=device).contiguous()
perm = torch.randperm(cols, dtype=torch.int32, device=device)

D = op.permute_cols(A, perm)
print("computation completed")
```

## 177. persistent_masked_m_swiglu_mul_quant

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

`persistent_masked_m_swiglu_mul_quant` 为 MoE 持久化掩码 SwiGLU-Mul 融合量化算子。

### 计算公式

**输入拆分**

$$ \text{xgate}[e, t, h] = \text{input}[e, t, h] $$

$$ \text{xup}[e, t, h] = \text{input}[e, t, H+h] $$

**掩码处理**

$$ \text{xgatetilde}[e, t, h] = \text{xgate}[e, t, h] \quad (\text{若} \ t < C_e) $$

$$ \text{xgatetilde}[e, t, h] = 0 \quad (\text{若} \ t \geq C_e) $$

$$ \text{xuptilde}[e, t, h] = \text{xup}[e, t, h] \quad (\text{若} \ t < C_e) $$

$$ \text{xuptilde}[e, t, h] = 0 \quad (\text{若} \ t \geq C_e) $$

**SiLU / SwiGLU gate 激活**

$$ \sigma(z) = \frac{1}{1+e^{-z}} $$

$$ \text{xsilu}[e, t, h] = \text{xgatetilde}[e, t, h] \cdot \sigma(\text{xgatetilde}[e, t, h]) $$

**Gate-Up 逐元素相乘**

$$ \text{yraw}[e, t, h] = \text{xsilu}[e, t, h] \odot \text{xuptilde}[e, t, h] $$

**输出 y_q**

$$ \text{yq}[e, t, h] = \text{yraw}[e, t, h] $$

**分组求最大绝对值**

$$ \text{ys}[e, t, g] = \max_{h \in [gG, (g+1)G-1]} |\text{yraw}[e, t, h]| $$

### 参数说明

- **input** (torch.Tensor, 入参): 形状 `[E, T, 2*H]`，bfloat16/float16
- **counts** (torch.Tensor, 入参): 形状 `[E]`，int32/int64
- **y_q** (torch.Tensor, 入参 / 出参): 形状 `[E, T, H]`
- **y_s** (torch.Tensor, 入参 / 出参): 形状 `[E, T, H // groupsize]`
- **use_ue8m0** (bool, 入参): 控制 y_s 输出格式

### 返回值

无返回值

### 约束与调用

- 全部张量必须分配在 CUDA 设备
- input、y_q 仅支持 bfloat16/float16，必须 contiguous

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
E = 8
T = 256
H = 1024
group_size = 128

input_tensor = torch.randn(E, T, 2*H, dtype=torch.bfloat16, device=device).contiguous()
counts = torch.tensor([120, 200, 50, 256, 10, 88, 150, 30], dtype=torch.int32, device=device)
y_q = torch.empty(E, T, H, dtype=torch.bfloat16, device=device).contiguous()
y_s = torch.empty(E, T, H//group_size, dtype=torch.float32, device=device).contiguous()

op.persistent_masked_m_swiglu_mul_quant(
    input=input_tensor, counts=counts, y_q=y_q, y_s=y_s, use_ue8m0=False
)
print("computation completed")
```

## 178. persistent_masked_m_silu_mul_quant

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

`persistent_masked_m_silu_mul_quant` 为 MoE 持久化掩码 Silu-Mul 融合量化算子。

### 计算公式

**输入拆分**

$$ \text{xgate}[e, t, h] = \text{input}[e, t, h] $$

$$ \text{xup}[e, t, h] = \text{input}[e, t, H+h] $$

**掩码处理**

$$ \text{xgatetilde}[e, t, h] = \text{xgate}[e, t, h] \quad (\text{若} \ t < C_e) $$

$$ \text{xgatetilde}[e, t, h] = 0 \quad (\text{若} \ t \geq C_e) $$

$$ \text{xuptilde}[e, t, h] = \text{xup}[e, t, h] \quad (\text{若} \ t < C_e) $$

$$ \text{xuptilde}[e, t, h] = 0 \quad (\text{若} \ t \geq C_e) $$

**SiLU 激活**

$$ \sigma(z) = \frac{1}{1+e^{-z}} $$

$$ \text{xsilu}[e, t, h] = \text{xgatetilde}[e, t, h] \cdot \sigma(\text{xgatetilde}[e, t, h]) $$

**Gate-Up 逐元素相乘**

$$ \text{yraw}[e, t, h] = \text{xsilu}[e, t, h] \odot \text{xuptilde}[e, t, h] $$

**输出 y_q**

$$ \text{yq}[e, t, h] = \text{yraw}[e, t, h] $$

**分组求最大绝对值**

$$ \text{ys}[e, t, g] = \max_{h \in [gG, (g+1)G-1]} |\text{yraw}[e, t, h]| $$

### 参数说明

- **input** (torch.Tensor, 入参): 形状 `[E, T, 2*H]`，bfloat16/float16
- **counts** (torch.Tensor, 入参): 形状 `[E]`，int32/int64
- **y_q** (torch.Tensor, 入参 / 出参): 形状 `[E, T, H]`
- **y_s** (torch.Tensor, 入参 / 出参): 形状 `[E, T, H // groupsize]`
- **use_ue8m0** (bool, 入参): 控制 y_s 输出格式

### 返回值

无返回值

### 约束与调用

- 全部张量必须分配在 CUDA 设备
- input、y_q 仅支持 bfloat16/float16，必须 contiguous

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
E = 8
T = 256
H = 1024
group_size = 128

input_tensor = torch.randn(E, T, 2*H, dtype=torch.bfloat16, device=device).contiguous()
counts = torch.tensor([120, 200, 50, 256, 10, 88, 150, 30], dtype=torch.int32, device=device)
y_q = torch.empty(E, T, H, dtype=torch.bfloat16, device=device).contiguous()
y_s = torch.empty(E, T, H//group_size, dtype=torch.float32, device=device).contiguous()

op.persistent_masked_m_silu_mul_quant(
    input=input_tensor, counts=counts, y_q=y_q, y_s=y_s, use_ue8m0=False
)
print("computation completed")
```

## 179. persistent_topk

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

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

### 功能描述

persistent_topk 算子是基于 CUDA Persistent Kernel（持久化线程块）设计的 Top-K 筛选算子，面向变长序列批处理场景。

### 计算公式

符号约定：

- $B$ ：批内序列数；$L$ ：最大序列长度；$E$ ：类别数
- `len[b] = lengths[b]` ：第 b 条序列的有效长度
- $k$ ：每个有效位置筛选的元素个数

对每个序列 $b$ 的有效位置 $t \in [0, \text{len}[b])$ ，令其 logits 行为 $x[b, t] \in \mathbb{R}^{E}$ ，Top-K 筛选为：

$$ \text{topkvalues}[b, t, j] = x[b, t, \text{idx}[b, t, j]], \quad j \in [0, k) $$

### 参数说明

- **logits** (torch.Tensor, 入参): 形状 `[B, maxseqlen, E]`
- **lengths** (torch.Tensor, 入参): 形状 `[B]`，整数类型
- **output** (torch.Tensor, 出参): Top-K 结果张量
- **workspace** (torch.Tensor, 出参/工作区): 内部工作空间张量
- **k** (int, 入参): 每个有效位置筛选的元素个数
- **max_seq_len** (int, 入参): 最大序列长度

### 返回值

无返回值

### 约束与调用

- logits、lengths、output、workspace 必须位于同一 CUDA 设备上
- k > 0 且 k <= E

### 调用示例

```python
import torch
import torch.ops._C as ops

device = "cuda"
B = 8
max_seq_len = 4096
E = 256
k = 8
lengths_list = [4096, 2048, 1024, 512, 3072, 128, 256, 64]

logits = torch.randn(B, max_seq_len, E, dtype=torch.bfloat16, device=device)
lengths = torch.tensor(lengths_list, dtype=torch.int32, device=device)
output = torch.empty(B, max_seq_len, k, dtype=torch.bfloat16, device=device)
workspace = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=device)

ops.persistent_topk(logits, lengths, output, workspace, k, max_seq_len)
print("computation completed")
```

## 180. register_buffer

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```python
def register_buffer(
    fa: int,
    ipc_tensors: List[int]
) -> None
```

### 功能描述

register_buffer 算子用于向 CustomAllreduce 通信上下文注册 IPC（Inter-Process Communication）缓冲区。

### 计算公式

缓冲区注册：

$$ \text{fa.registerbuffer}([\text{ptr}[0], \text{ptr}[1], ..., \text{ptr}[N-1]]) $$

其中：

- $N$ ：参与通信的进程总数（worldsize）
- `ptr[r]` ：第 r 个进程的 IPC 缓冲区指针
- `fa` ：CustomAllreduce 实例指针

### 参数说明

- **fa** (int, 入参): CustomAllreduce 对象指针
- **ipc_tensors** (List[int], 入参): IPC 缓冲区指针列表，长度为 worldsize

### 返回值

无返回值

### 约束与调用

- ipc_tensors 列表长度必须等于 worldsize
- 每个 IPC 指针必须有效

### 调用示例

```python
import torch
import mcoplib.op as op

device = "cuda"
world_size = 4
buffer_size = 1024 * 1024

ipc_tensors = []
for _ in range(world_size):
    buffer = torch.empty(buffer_size, dtype=torch.uint8, device=device)
    ipc_tensors.append(buffer.data_ptr())

print("register_buffer: Registers IPC buffers for CustomAllreduce")
print(f"Number of IPC tensors: {len(ipc_tensors)}")
```