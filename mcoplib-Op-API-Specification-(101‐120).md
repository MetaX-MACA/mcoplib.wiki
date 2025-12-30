## 101. apply_rope_pos_ids_cos_sin_cache
### 支持的产品型号
- Metax C500/C550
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
## 102. fused_mla_absorb_rotary_emb
### 支持的产品型号
- Metax C500/C550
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
# 维度设置
BS = 4
Q_LEN = 4
NUM_LOCAL_HEADS = 128
KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
QK_NOPE_HEAD_DIM = 128
MAX_POS = 4096
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建数据流张量 (BFloat16)
q = torch.randn((BS, NUM_LOCAL_HEADS, QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM), dtype=torch.bfloat16)
latent_cache = torch.randn((BS, KV_LORA_RANK + QK_ROPE_HEAD_DIM), dtype=torch.bfloat16)
cos_sin_cache = torch.randn((MAX_POS, QK_ROPE_HEAD_DIM), dtype=torch.bfloat16)
# 2. 创建权重张量 (Float32)
w_kc = torch.randn((NUM_LOCAL_HEADS, QK_NOPE_HEAD_DIM, KV_LORA_RANK), dtype=torch.float32)
norm_weight = torch.randn((KV_LORA_RANK,), dtype=torch.float32)
# 3. 创建索引张量 (Int64)
positions = torch.randint(0, MAX_POS, (BS,), dtype=torch.int64)
# 4. 创建输出张量 (BFloat16)
q_input = torch.empty((BS, QK_NOPE_HEAD_DIM, KV_LORA_RANK + QK_ROPE_HEAD_DIM), dtype=torch.bfloat16)
k_input = torch.empty((BS, 1, KV_LORA_RANK + QK_ROPE_HEAD_DIM), dtype=torch.bfloat16)
v_input = torch.empty((BS, 1, KV_LORA_RANK), dtype=torch.bfloat16)
# 算子执行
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
# 验证结果
print("执行成功。")
print(f"q_input mean: {q_input.float().abs().mean().item()}")
```
## 103. copy_to_gpu_no_ce
### 支持的产品型号
- Metax C500/C550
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
## 104. concat_mla_k
### 支持的产品型号
- Metax C500/C550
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
## 105. concat_mla_absorb_q
### 支持的产品型号
- Metax C500/C550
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
## 106. fast_topk
### 支持的产品型号
- Metax C500/C550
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
DTYPE = torch.float16
# 维度设置
BATCH_SIZE = 4
VOCAB_SIZE = 10000
K = 5
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建分数 Tensor
score = torch.randn(BATCH_SIZE, VOCAB_SIZE, dtype=DTYPE, device=DEVICE).contiguous()
# 2. 创建输出 Indices Tensor (必须为 Int32 且连续)
indices = torch.zeros(BATCH_SIZE, K, dtype=torch.int32, device=DEVICE).contiguous()
# 3. 创建 Lengths Tensor (Scheme A: 使用标量/单元素 Tensor)
lengths = torch.tensor([K], dtype=torch.int32, device=DEVICE).contiguous()
# 算子执行
print(f"Running fast_topk with K={K}...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops.sgl_kernel.fast_topk(
    score,
    indices,
    lengths
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
print("执行成功。")
# 验证前将结果转为 int64 以便与 PyTorch 原生算子比较
ref_values, ref_indices = torch.topk(score, K, dim=1)
print(f"Output Indices (Batch 0): {indices[0].tolist()}")
print(f"Reference Indices (Batch 0): {ref_indices[0].tolist()}")
```
## 107. fast_topk_transform_fused
### 支持的产品型号
- Metax C500/C550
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
NUM_ALL_BLOCKS = 16
TOPK = 4
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 准备输入数据
score = torch.randn(NUM_TOKENS, NUM_ALL_BLOCKS, dtype=torch.float32)
# src_page_table: [NUM_TOKENS, NUM_ALL_BLOCKS]
src_page_table = torch.arange(NUM_TOKENS * NUM_ALL_BLOCKS, dtype=torch.int32).reshape(NUM_TOKENS, NUM_ALL_BLOCKS)
# dst_page_table: [NUM_TOKENS, TOPK]
dst_page_table = torch.zeros(NUM_TOKENS, TOPK, dtype=torch.int32)
# lengths: [NUM_TOKENS]
lengths = torch.full((NUM_TOKENS,), TOPK, dtype=torch.int32)
# cu_seqlens_q: [NUM_TOKENS + 1]
cu_seqlens_q = torch.arange(NUM_TOKENS + 1, dtype=torch.int32)
# 2. 算子执行
print(f"Running fast_topk_transform_fused...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops.sgl_kernel.fast_topk_transform_fused(
    score,
    lengths,
    dst_page_table,
    src_page_table,
    cu_seqlens_q,
    None  # row_starts
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
```
## 108. fast_topk_transform_ragged_fused
### 支持的产品型号
- Metax C500/C550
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
NUM_BLOCKS = 16
TOPK = 2
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 准备输入数据
# score: [NUM_TOKENS, NUM_BLOCKS]
score = torch.randn(NUM_TOKENS, NUM_BLOCKS, dtype=torch.float32)
# lengths: [NUM_TOKENS], 每个 token 选 TOPK 个块
lengths = torch.full((NUM_TOKENS,), TOPK, dtype=torch.int32)
# topk_indices_offset: [NUM_TOKENS]
# 假设每个 token 选出的块在输出中紧密排列
topk_indices_offset = torch.arange(0, NUM_TOKENS * TOPK, TOPK, dtype=torch.int32)
# output_indices: [NUM_TOKENS * TOPK] -> 必须预先分配
total_topk = lengths.sum().item()
output_indices = torch.empty(total_topk, dtype=torch.int32)
# 2. 算子执行
print(f"Running fast_topk_transform_ragged_fused...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops.sgl_kernel.fast_topk_transform_ragged_fused(
    score,
    lengths,
    output_indices,       # 第3个参数：预分配的输出 Tensor
    topk_indices_offset,  # 第4个参数：偏移量 Tensor
    None                  # 第5个参数：row_starts (Dense 输入设为 None)
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
print("执行成功。")
print(f"Output Indices Shape: {output_indices.shape}")
print(f"Sample Indices: {output_indices.tolist()}")
```
## 109. moe_sum_reduce
### 支持的产品型号
- Metax C500/C550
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
## 110. moe_fused_gate
### 支持的产品型号
- Metax C500/C550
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
## 111. prepare_moe_input
### 支持的产品型号
- Metax C500/C550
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
## 112. apply_shuffle_mul_sum
### 支持的产品型号
- Metax C500/C550/C588/C600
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
## 113. fused_moe_gate_opt
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def fused_moe_gate_opt(
    gating_outputs: torch.Tensor,
    correction_bias: torch.Tensor,
    out_routing_weights: torch.Tensor,
    out_selected_experts: torch.Tensor,
    topk: int,
    renormalize: bool,
    num_expert_group: int,
    topk_group: int,
    num_fused_shared_experts: Optional[int] = None,
    routed_scaling_factor: Optional[float] = None
) -> int
```
### 功能描述
fused_moe_gate_opt 算子实现了专家混合模型（MoE）中门控网络（Gating Network）的核心逻辑融合。该算子接收门控原始输出，在应用偏置校正（Correction Bias）后，执行 Top-K 专家选择（支持分组 Top-K 逻辑），并计算最终的路由权重（Routing Weights）。通过在单个 Kernel 中完成排序、索引提取、权重计算和可选的重正规化（Renormalize），显著提升了混合专家模型在推理阶段的路由效率。
- 计算公式：

$$
  \begin{aligned}
  \text{score}[i, e] &= \text{input0}[i \times \text{num\\_experts} + e] + \text{input1}[e] \\
  (\text{dst\\_w}[i, k], \text{dst\\_idx}[i, k]) &= \text{TopK}(\{\text{score}[i, e]\}_{e=0}^{\text{num\\_experts}-1}, \text{topk}) \\
  \text{dst\\_w}[i, k] &= 
  \begin{cases} 
  \text{dst\\_w}[i, k] \times \text{scale}, & \text{当 renormalize} = \text{False} \\
  \text{Softmax}(\{\text{dst\\_w}[i, k]\}_{k=0}^{\text{topk}-1}) \times \text{scale}, & \text{当 renormalize} = \text{True}
  \end{cases}
  \end{aligned}
$$

  其中元素的线性索引与二维位置的映射关系为（以输出张量为例）：

$$
  n = i \times \text{topk} + k
$$

  各变量的维度与含义：
- $\text{input0} \in \mathbb{T}^{\text{bs} \times \text{num\\_experts}}$ ：门控网络（Gating）原始输出张量，数据类型为 $\mathbb{T}$ （ $\text{bfloat16}$ ）
- $\text{input1} \in \mathbb{T}^{\text{num\\_experts}}$ ：专家偏置校正张量（Correction Bias），数据类型与 $\text{input0}$ 一致
- $\text{dst\\_w} \in \mathbb{D}^{\text{bs} \times \text{topk}}$ ：路由权重输出张量，存储计算并可选重正规化后的权重，数据类型为 $\mathbb{D}$ （ $\text{float32}$ ）
- $\text{dst\\_idx} \in \mathbb{I}^{\text{bs} \times \text{topk}}$ ：专家索引输出张量，存储选中的专家编号，数据类型为 $\mathbb{I}$ （ $\text{int32}$ ）
- $\text{scale} \in \mathbb{R}$ ：路由权重的缩放因子，计算方式为 $\text{scale} = 1.0 / \text{routed\\_scaling\\_factor}$
- $n$ ：输出张量元素的线性索引，范围为 $0 \leq n < \text{bs} \times \text{topk}$
- $i$ ：Batch 维度的行索引（Token 索引），范围为 $0 \leq i < \text{bs}$
- $k$ ：选中的专家位索引，范围为 $0 \leq k < \text{topk}$
- $e$ ：原始专家维度的索引，范围为 $0 \leq e < \text{num\\_experts}$
- $\text{bs}$ ：输入张量的第一维大小（Batch Size）
- $\text{num\\_experts}$ ：专家的总数量
- $\text{topk}$ ：每个 Token 最终选取的专家数量，目前仅支持 $8$ 或 $9$
- $\text{Softmax}$ ：若 $\text{renormalize}$ 参数为 $\text{True}$ ，则对选出的 Top-K 分数执行归一化操作
- $\text{TopK}$ ：选取分数最高的 $\text{topk}$ 个专家，返回对应权重和索引
- $\text{renormalize}$ ：布尔型参数，控制是否对 Top-K 权重执行 Softmax 归一化
### 参数说明
- **gating_outputs** (torch.Tensor, 入参): 门控网络的原始输出张量，维度通常为 [batch_size, num_experts]，要求数据类型为 bfloat16
- **correction_bias** (torch.Tensor, 入参): 专家偏置校正张量，维度为 [num_experts]，要求数据类型为 bfloat16
- **out_routing_weights** (torch.Tensor, 出参): 存储计算出的路由权重，维度为 [batch_size, topk]，要求数据类型为 float32
- **out_selected_experts** (torch.Tensor, 出参): 存储选中的专家索引，维度为 [batch_size, topk]，要求数据类型为 int32
- **topk** (int, 入参): 每个 Token 选择的专家数量，目前仅支持 8 或 9
- **renormalize** (bool, 入参): 是否对路由权重进行重正规化处理
- **num_expert_group** (int, 入参): 专家分组的数量
- **topk_group** (int, 入参): 每一组内选择的 Top-K 数量
- **num_fused_shared_experts** (int, 可选, 入参): 融合的共享专家数量
- **routed_scaling_factor** (float, 可选, 入参): 路由权重的缩放因子
### 返回值
返回 int 类型的状态码，0 表示执行成功，1 表示因参数不匹配导致的执行失败
### 约束与调用
- 所有张量必须位于 CUDA 设备上；输入必须为 bfloat16，索引输出必须为 int32
- Top-K 限制：若无共享专家，topk 必须为 8；若有共享专家，topk 必须为 9
- 固定参数组合限制：该算子采用了静态分发（Dispatching），仅支持以下特定的专家配置方案，否则会报 "Invalid arguments" 错误：
- 专家总数 (NUM_EXPERTS)：仅支持 256, 320, 384, 448
- 典型组合 1 (DeepSeek-V3 风格)：num_experts ∈ {320, 384, 448}, num_expert_group=1, topk_group=1
- 典型组合 2 (分组风格)：num_experts=256, num_expert_group=8, topk_group=4
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
device = "cuda"
# 修改为算子支持的参数组合（例如 DeepSeek-V3 风格的配置）
num_experts = 320          # 必须是 256, 320, 384 或 448
num_expert_group = 1       # 分组数
topk_group = 1             # 对于 320 专家，组内 Top-K 必须为 1
topk = 8                   # 总 Top-K
# 重新构造符合维度的张量
gating_outputs = torch.randn(4, num_experts, dtype=torch.bfloat16, device=device)
correction_bias = torch.randn(num_experts, dtype=torch.bfloat16, device=device)
out_routing_weights = torch.empty(4, topk, dtype=torch.float32, device=device)
out_selected_experts = torch.empty(4, topk, dtype=torch.int32, device=device)
# 调用算子
status = torch.ops.sgl_kernel.fused_moe_gate_opt(
    gating_outputs=gating_outputs,
    correction_bias=correction_bias,
    out_routing_weights=out_routing_weights,
    out_selected_experts=out_selected_experts,
    topk=topk,
    renormalize=True,
    num_expert_group=num_expert_group,
    topk_group=topk_group,
    num_fused_shared_experts=0,
    routed_scaling_factor=1.0
)
print("fused_moe_gate_opt computation completed with supported parameters")
print(f"Routing weights shape: {out_routing_weights.shape}")
print(f"Selected experts shape: {out_selected_experts.shape}")
```
## 114. fused_silu_mul_dq_quant_interface
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def fused_silu_mul_dq_quant_interface(
    out: torch.Tensor,
    scale: torch.Tensor,
    input: torch.Tensor
) -> None
```
### 功能描述
fused_silu_mul_dq_quant_interface 算子实现了 SiLU 激活、元素级乘法以及动态量化的融合操作。该算子通常用于 Transformer 架构中的门控线性单元（GLU），它对输入张量进行 SiLU 激活与内部乘法处理，随后直接将结果量化为 **INT8** 格式，并计算相应的动态量化比例因子（Scaling Factor）。这种融合方式大幅减少了高精度中间变量的显存读写，提升了模型推理的吞吐量。
- 计算公式：

$$
  \begin{aligned}
  \text{gate}[i, j] &= \text{input}[i \times 2 \times \text{width} + j] \\
  \text{up}[i, j] &= \text{input}[i \times 2 \times \text{width} + \text{width} + j] \\
  \text{tmp}[i, j] &= \text{SiLU}(\text{gate}[i, j]) \times \text{up}[i, j] \\
  \text{dst}[i \times \text{stride} + j] &= \text{round}\left(\frac{\text{tmp}[i, j]}{\text{scale}[i]}\right)
  \end{aligned}
$$

  其中 $\text{SiLU}(x) = \frac{x}{1 + e^{-x}}$ ，元素的线性索引与二维位置的映射关系为（以输出张量为例）：

$$
  n = i \times \text{stride} + j
$$

  各变量的维度与含义：
- $\text{input} \in \mathbb{T}^{\text{height} \times (2 \times \text{width})}$ ：输入激活张量，包含 Gate（前一半宽度）和 Up（后一半宽度）的数据，数据类型为 $\mathbb{T}$ （ $\text{float16}$ 或 $\text{bfloat16}$ ）
- $\text{dst} \in \mathbb{D}^{\text{height} \times \text{stride}}$ ：输出张量，存储处理并量化后的结果，数据类型为 $\mathbb{D}$ （ $\text{int8}$ ），有效列范围为 $0 \leq j < \text{width}$
- $\text{scale} \in \mathbb{R}^{\text{height}}$ ：输出的动态量化比例因子，存储每一行（每 Token）的缩放系数，数据类型为 $\text{float32}$
- $\text{SiLU}(x)$ ：激活函数，其公式为 $\text{SiLU}(x) = \frac{x}{1 + e^{-x}}$
- $n$ ：输出张量元素的线性索引，范围为 $0 \leq n < \text{height} \times \text{stride}$
- $i$ ：张量的行索引（Token 索引），范围为 $0 \leq i < \text{height}$
- $j$ ：张量的列索引（隐藏层维度索引），范围为 $0 \leq j < \text{width}$
- $\text{width}$ ：输出张量的有效宽度，对应模型隐藏层维度，满足 $2 \times \text{width} = \text{input.size}(-1)$
- $\text{height}$ ：张量的高度，对应输入序列的 Token 数量 $\text{num\\_tokens}$
- $\text{stride}$ ：输出张量的内存步长，用于保证内存对齐（ $\text{stride} \geq \text{width}$ ）
- $\text{round}(\cdot)$ ：四舍五入取整操作，将量化后的浮点值转换为 $\text{int8}$ 整数
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，用于存储量化后的结果，数据类型固定为 **int8**
- **scale** (torch.Tensor, 出参): 比例因子张量，存储每行的量化缩放系数，数据类型固定为 **float32**
- **input** (torch.Tensor, 入参): 输入激活张量，数据类型为浮点型（如 float16 或 bfloat16）
### 返回值
无返回值，计算结果直接写入 `out` 和 `scale` 张量中
### 约束与调用
- 内存连续性：`input`、`scale` 和 `out` 张量都必须是连续的（Contiguous）
- 设备一致性：所有张量必须位于同一个 CUDA/MACA 设备上
- 维度计算：算子内部根据 `input.size(-1)` 计算隐藏层维度 `hidden_size`，并基于总元素数推导 `num_tokens`
- 支持的数据类型：
- 输入张量支持 `float16` 和 `bfloat16`
- 输出张量必须为 `int8`
- Scale 张量必须为 `float32`
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
# 设置计算设备
device = "cuda"
# 核心参数
num_tokens = 4       # Token 数量
hidden_size = 1024   # 隐藏层维度
# 1. 构造输入张量
# input: 通常为前向传播中的激活值，支持浮点类型（如 float16 或 bfloat16）
input_tensor = torch.randn(
    num_tokens, hidden_size, 
    dtype=torch.bfloat16, device=device, requires_grad=False
)
# 2. 构造输出张量
# out: 量化后的输出，根据源码 data_ptr<int8_t>() 可知需要 int8 类型
out = torch.empty(
    num_tokens, hidden_size, 
    dtype=torch.int8, device=device
)
# scale: 动态量化比例因子，根据源码 data_ptr<float>() 可知需要 float32 类型
# 形状通常对应 num_tokens (per-token quantization)
scale = torch.empty(
    num_tokens, 
    dtype=torch.float32, device=device
)
# 3. 调用算子
# 算子定义顺序为 (Tensor! out, Tensor! scale, Tensor input)
torch.ops.sgl_kernel.fused_silu_mul_dq_quant_interface(
    out=out,
    scale=scale,
    input=input_tensor
)
# 输出结果
print("fused_silu_mul_dq_quant_interface computation completed")
print(f"Output (INT8) shape: {out.shape}")
print(f"Quantization scales shape: {scale.shape}")
```
## 115. mx_awq_dequantize
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def mx_awq_dequantize(
    out: torch.Tensor,
    _scaling_factors: torch.Tensor,
    _zeros: torch.Tensor,
    split_k_iter: int,
    thx: int,
    thy: int
) -> torch.Tensor
```
### 功能描述
mx_awq_dequantize 算子实现了针对 AWQ（Activation-aware Weight Quantization）算法量化权重的反量化操作。该算子接收打包存储的低比特量化权重内核、缩放因子以及打包的零点数据，通过内部解压逻辑将其还原为高精度浮点张量。这种融合操作常用于大语言模型（LLM）的量化推理，旨在降低显存占用并提升访存效率。
- 计算公式：

$$
  \begin{aligned}
  g &= \lfloor j / G \rfloor \\
  p &= j \% P \\
  \text{packed\\_idx} &= i \times \text{stride} + \lfloor j / P \rfloor \\
  \text{q\\_weight} &= \text{unpack}(\text{input0}[\text{packed\\_idx}], p) \\
  \text{q\\_zero} &= \text{unpack}(\text{input2}[i \times (\text{stride}/G) + g], p) \\
  \text{dst}[i \times \text{width} + j] &= (\text{q\\_weight} - \text{q\\_zero}) \times \text{input1}[i \times (\text{width}/G) + g]
  \end{aligned}
$$

  其中 $\text{unpack}(X, k)$ 函数表示从打包的整数 $X$ 中提取第 $k$ 个低比特量化值（如 4-bit），元素的线性索引与二维位置的映射关系为：

$$
  n = i \times \text{stride} + \lfloor j / P \rfloor
$$

  对于打包的输入张量（如 $\text{input0}$ ），其线性索引映射为：

$$
  \text{packed\\_n} = i \times \text{stride} + \lfloor j / P \rfloor
$$

  各变量的维度与含义：
- $\text{input0} \in \mathbb{I}^{\text{height} \times \text{stride}}$ ：打包后的量化权重张量（Kernel），数据类型为 $\mathbb{I}$ （ $\text{int32}$ ），有效列范围为 $0 \leq \lfloor j / P \rfloor < \text{width}/P$
- $\text{input1} \in \mathbb{T}^{\text{height} \times (\text{width}/G)}$ ：量化缩放因子张量（Scaling Factors），数据类型为 $\mathbb{T}$ （ $\text{float16}$ 或 $\text{bfloat16}$ ）
- $\text{input2} \in \mathbb{I}^{\text{height} \times (\text{stride}/G)}$ ：打包后的量化零点张量（Zeros），数据类型与 $\text{input0}$ 一致（ $\text{int32}$ ）
- $\text{dst} \in \mathbb{T}^{\text{height} \times \text{width}}$ ：输出张量，存储反量化后的浮点权重，数据类型为 $\mathbb{T}$
- $n$ ：张量元素的线性索引，范围为 $0 \leq n < \text{height} \times \text{stride}$ （输入张量）或 $0 \leq n < \text{height} \times \text{width}$ （输出张量）
- $i$ ：输出张量的行索引（对应输出维度 $N$ ），范围为 $0 \leq i < \text{height}$
- $j$ ：输出张量的列索引（对应输入维度 $K$ ），范围为 $0 \leq j < \text{width}$
- $P$ ：打包因子（Pack Factor），对于 4-bit 量化， $P = 8$ （即一个 $\text{int32}$ 存储 8 个元素）
- $G$ ：量化分组大小（Group Size），如 $G = 128$
- $\text{width}$ ：反量化后的矩阵有效宽度（输入特征维度 $K$ ）
- $\text{height}$ ：反量化后的矩阵高度（输出特征维度 $N$ ）
- $\text{stride}$ ：输入打包张量的内存步长，满足 $\text{stride} = \text{width} / P$
- $\text{unpack}(X, k)$ ：从打包整数 $X$ 中提取第 $k$ 个低比特量化值的解包函数
- $\text{split\\_k\\_iter}$ ：K 维度并行切分优化参数，用于在硬件层面平衡访存与计算开销
### 参数说明
- **out** (torch.Tensor, 入参): 打包后的量化权重张量（Kernel），通常存储 4-bit 量化后的原始权重
- **_scaling_factors** (torch.Tensor, 入参): 权重的缩放因子张量，用于线性还原浮点数值
- **_zeros** (torch.Tensor, 入参): 打包后的量化零点（Zeros）张量，用于偏移还原
- **split_k_iter** (int, 入参): 内部并行计算的 K 维度切分迭代次数，用于优化计算负载
- **thx** (int, 入参): 算子内部 CUDA 线程配置参数 X
- **thy** (int, 入参): 算子内部 CUDA 线程配置参数 Y
### 返回值
返回一个 `torch.Tensor`，即反量化后的高精度浮点权重张量
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- 数据类型限制：
- out (Kernel) 必须为 **int32** (`Int`) 类型，传入 `Half` (float16) 会导致运行时错误
- zeros 必须为 **int32** (`Int`) 类型，传入 `Half` (float16) 会导致运行时错误
- scaling_factors 通常支持 `float16` 或 `bfloat16`
- 算子内部会根据输入张量的维度计算专家数量（experts）和每组专家数等信息进行任务分发
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
device = "cuda"
# 1. 构造输入张量
N, K = 4096, 4096
group_size = 128
pack_factor = 8  # 4-bit -> int32
# 权重 Kernel 必须是 int32
kernel = torch.randint(0, 2**31, (N, K // pack_factor), dtype=torch.int32, device=device)
# 缩放因子通常是 float16
scaling_factors = torch.randn(N, K // group_size, dtype=torch.float16, device=device)
# 关键修改：zeros 在此算子中也必须是打包好的 int32 (不能是 Half)
zeros = torch.randint(0, 2**31, (N, K // (group_size * pack_factor)), dtype=torch.int32, device=device)
# 2. 调用算子
output = torch.ops.sgl_kernel.mx_awq_dequantize(
    out=kernel, 
    _scaling_factors=scaling_factors,
    _zeros=zeros,  # 确保传入的是 int32
    split_k_iter=1,
    thx=128,
    thy=8
)
print("mx_awq_dequantize computation completed successfully")
print(f"Output shape: {output.shape}")
```
## 116. tree_speculative_sampling_target_only
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def tree_speculative_sampling_target_only(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    threshold_single: float,
    threshold_acc: float,
    deterministic: bool
) -> None
```
### 功能描述
tree_speculative_sampling_target_only 算子实现了树状投机采样（Tree-based Speculative Sampling）中的目标模型验证逻辑。该算子在 GPU 上并行执行接受/拒绝判定，通过比对草稿模型生成的候选 Token 及其概率分布与目标模型的输出分布，确定最终被接受的 Token 序列。它利用树状结构辅助索引进行路径检索，并能根据采样阈值和随机样本在拒绝发生时进行修正采样，显著提升了大语言模型（LLM）的生成效率。
- 计算公式：

$$
  \begin{aligned}
  \text{idx} &= \text{candidates}[i, j] \\
  \text{accept\\_bit}[i, j] &= 
  \begin{cases} 
  1, & \text{若 } \text{Uniform}(0,1) \leq \frac{\text{target\\_probs}[i, j, \text{idx}]}{\text{draft\\_probs}[i, j, \text{idx}]} \\
  0, & \text{否则}
  \end{cases} \\
  \text{accept\\_token\\_num}[i] &= \max\left\{ j \mid \forall 0 \leq t < j, \text{accept\\_bit}[i, t] = 1, j \leq \text{steps} \right\} \\
  \text{predicts}[i] &= 
  \begin{cases} 
  \text{candidates}[i, \text{accept\\_token\\_num}[i]], & \text{若 } \text{accept\\_token\\_num}[i] < \text{steps} \\
  \text{Sample}(\text{Residue Distribution}(\text{target\\_probs}[i, \cdot])), & \text{若拒绝则根据剩余分布采样}
  \end{cases}
  \end{aligned}
$$

  其中元素的线性索引与二维位置的映射关系为：

$$
  n = i \times \text{steps} + j
$$

  各变量的维度与含义：
- $\text{target\\_probs} \in \mathbb{T}^{\text{bs} \times \text{steps} \times \text{vocab}}$ ：目标模型输出的概率分布张量，数据类型为 $\mathbb{T}$ （ $\text{float32}$ ）
- $\text{draft\\_probs} \in \mathbb{T}^{\text{bs} \times \text{steps} \times \text{vocab}}$ ：草稿模型生成的概率分布张量，数据类型与 $\text{target\\_probs}$ 一致
- $\text{candidates} \in \mathbb{I}^{\text{bs} \times \text{steps}}$ ：草稿模型生成的候选 Token 张量，数据类型为 $\mathbb{I}$ （ $\text{int64}$ ）
- $\text{predicts} \in \mathbb{D}^{\text{bs}}$ ：输出张量，存储最终决定的下一个 Token 结果，数据类型为 $\mathbb{D}$ （ $\text{int32}$ ）
- $\text{accept\\_token\\_num} \in \mathbb{D}^{\text{bs}}$ ：输出张量，存储每条序列被接受的有效 Token 数量，数据类型为 $\mathbb{D}$ （ $\text{int32}$ ）
- $n$ ：中间计算张量元素的线性索引，范围为 $0 \leq n < \text{bs} \times \text{steps}$
- $i$ ：Batch 维度的索引，范围为 $0 \leq i < \text{bs}$
- $j$ ：投机步骤的索引，范围为 $0 \leq j < \text{steps}$
- $\text{bs}$ ：Batch Size 大小（ $\text{batch\\_size}$ ）
- $\text{steps}$ ：投机生成的步骤数（ $\text{num\\_draft\\_tokens}$ ）
- $\text{vocab}$ ：词表大小（Vocab Size）
- $\text{Uniform}(0,1)$ ：服从 $[0,1]$ 区间均匀分布的随机采样函数
- $\text{Sample}(\cdot)$ ：基于概率分布的 Token 采样函数
- $\text{Residue Distribution}(\cdot)$ ：拒绝后剩余概率分布，用于最终 Token 采样
### 参数说明
- **predicts** (torch.Tensor, 出参): 存储最终选定的 Token，数据类型必须为 **int32**
- **accept_index** (torch.Tensor, 出参): 存储被接受 Token 的原始索引位置，数据类型为 **int32**
- **accept_token_num** (torch.Tensor, 出参): 每个 Batch 被接受的 Token 数量，数据类型为 **int32**
- **candidates** (torch.Tensor, 入参): 草稿模型生成的候选 Token 张量，数据类型为 **int64**
- **retrive_index** (torch.Tensor, 入参): 用于树状路径检索的辅助索引张量，数据类型为 **int64**
- **retrive_next_token** (torch.Tensor, 入参): 用于树状路径检索的辅助索引张量，数据类型为 **int64**
- **retrive_next_sibling** (torch.Tensor, 入参): 用于树状路径检索的辅助索引张量，数据类型为 **int64**
- **uniform_samples** (torch.Tensor, 入参): 用于随机判定的均匀分布样本，数据类型为 **float32**
- **uniform_samples_for_final_sampling** (torch.Tensor, 入参): 用于随机判定的均匀分布样本，数据类型为 **float32**
- **target_probs** (torch.Tensor, 入参): 目标模型输出的概率分布张量，数据类型为 **float32**
- **draft_probs** (torch.Tensor, 入参): 草稿模型输出的概率分布张量，数据类型为 **float32**
- **threshold_single** (float, 入参): 控制采样的阈值参数
- **threshold_acc** (float, 入参): 控制采样的阈值参数
- **deterministic** (bool, 入参): 是否开启确定性采样模式
### 返回值
无返回值，计算结果直接写入 `predicts`、`accept_index` 和 `accept_token_num` 张量中
### 约束与调用
- 数据类型限制：
- 预测与接受索引类张量（predicts、accept_index、accept_token_num）必须为 **int32**
- 候选 Token 及检索路径张量（candidates、retrive_index、retrive_next_token、retrive_next_sibling）必须为 **int64**
- 概率与随机样本张量（uniform_samples、uniform_samples_for_final_sampling、target_probs、draft_probs）必须为 **float32**
- `target_probs` 的第二维（Step 维）大小必须严格等于 `num_draft_tokens`，否则会触发维度校验报错
- 所有输入输出张量必须位于同一个 CUDA 设备上
- Python 接口注册定义了 14 个参数，不支持在调用时直接传入 `cuda_stream`
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
# Set computing device
device = "cuda"
# Core parameters
batch_size = 2
num_spec_step = 4
num_draft_tokens = 5  # num_draft_tokens = 5
vocab_size = 128
# 1. Construct input tensors
# predicts: [batch_size], dtype=int32
predicts = torch.zeros(batch_size, dtype=torch.int32, device=device)
# accept_index: [batch_size, num_spec_step], dtype=int32
accept_index = torch.zeros((batch_size, num_spec_step), dtype=torch.int32, device=device)
# accept_token_num: [batch_size], dtype=int32
accept_token_num = torch.zeros(batch_size, dtype=torch.int32, device=device)
# candidates: [batch_size, num_draft_tokens], dtype=int64
candidates = torch.randint(0, vocab_size, (batch_size, num_draft_tokens), dtype=torch.int64, device=device)
# retrieve indices: [bs, num_draft_tokens], dtype=int64
retrive_index = torch.zeros((batch_size, num_draft_tokens), dtype=torch.int64, device=device)
retrive_next_token = torch.zeros((batch_size, num_draft_tokens), dtype=torch.int64, device=device)
retrive_next_sibling = torch.zeros((batch_size, num_draft_tokens), dtype=torch.int64, device=device)
# uniform_samples: [batch_size, num_draft_tokens], dtype=float32
uniform_samples = torch.rand((batch_size, num_draft_tokens), dtype=torch.float32, device=device)
# uniform_samples_for_final_sampling: [batch_size], dtype=float32
uniform_samples_for_final_sampling = torch.rand(batch_size, dtype=torch.float32, device=device)
#  关键修正点 
# target_probs: [batch_size, num_draft_tokens, vocab_size]
# 根据报错信息和源码 CHECK_EQ，第二维必须等于 num_draft_tokens (5)，不能是 6
target_probs = torch.rand((batch_size, num_draft_tokens, vocab_size), dtype=torch.float32, device=device)
# draft_probs: [batch_size, num_draft_tokens, vocab_size], dtype=float32
draft_probs = torch.rand((batch_size, num_draft_tokens, vocab_size), dtype=torch.float32, device=device)
# 2. Scalar parameters
threshold_single = 1.0
threshold_acc = 1.0
deterministic = True
# 3. Call the operator
torch.ops.sgl_kernel.tree_speculative_sampling_target_only(
    predicts=predicts,
    accept_index=accept_index,
    accept_token_num=accept_token_num,
    candidates=candidates,
    retrive_index=retrive_index,
    retrive_next_token=retrive_next_token,
    retrive_next_sibling=retrive_next_sibling,
    uniform_samples=uniform_samples,
    uniform_samples_for_final_sampling=uniform_samples_for_final_sampling,
    target_probs=target_probs,
    draft_probs=draft_probs,
    threshold_single=threshold_single,
    threshold_acc=threshold_acc,
    deterministic=deterministic
)
# Output results
print("tree_speculative_sampling_target_only computation completed successfully")
print(f"Updated predicts: {predicts}")
print(f"Accepted token count: {accept_token_num}")
```
## 117. verify_tree_greedy
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def verify_tree_greedy(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    target_predict: torch.Tensor
) -> None
```
### 功能描述
verify_tree_greedy 算子实现了基于树状结构的贪婪投机采样（Greedy Speculative Sampling）验证逻辑。该算子在 GPU 上并行比对目标模型生成的贪婪预测结果（`target_predict`）与草稿模型提供的树状候选序列（`candidates`）。利用提供的路径检索索引（`retrive_index` 等），算子能够快速确定每条序列中被接受的最长路径，并更新最终预测的 Token 及接受数量。该算子专门用于贪婪解码场景，旨在通过一次目标模型前向传播验证多个草稿 Token，显著降低推理延迟。
- 计算公式：

$$
  \begin{aligned}
  \text{cand} &= \text{candidates}[i, j] \\
  \text{accept\\_bit}[i, j] &= 
  \begin{cases} 
  1, & \text{若候选 Token 满足验证条件（基于目标/草稿模型概率分布）} \\
  0, & \text{否则}
  \end{cases} \\
  \text{accept\\_token\\_num}[i] &= \max\left\{ j \mid \forall 0 \leq t < j, \text{accept\\_bit}[i, t] = 1, j \leq \text{steps} \right\} \\
  \text{predicts}[i] &= 
  \begin{cases} 
  \text{candidates}[i, \text{accept\\_token\\_num}[i]-1], & \text{若 } \text{accept\\_token\\_num}[i] > 0 \\
  \text{基于目标模型分布重新采样}, & \text{若 } \text{accept\\_token\\_num}[i] = 0
  \end{cases}
  \end{aligned}
$$

  其中元素的线性索引与二维位置（Batch 与 Step）的映射关系为：

$$
  n = i \times \text{steps} + j
$$

  各变量的维度与含义：
- $\text{target\\_probs} \in \mathbb{T}^{\text{bs} \times \text{steps} \times \text{vocab}}$ ：目标模型输出的概率分布张量，数据类型为 $\mathbb{T}$ （ $\text{float32}$ ）
- $\text{draft\\_probs} \in \mathbb{T}^{\text{bs} \times \text{steps} \times \text{vocab}}$ ：草稿模型生成的概率分布张量，数据类型与 $\text{target\\_probs}$ 一致
- $\text{candidates} \in \mathbb{I}^{\text{bs} \times \text{steps}}$ ：草稿生成的候选 Token 序列，数据类型为 $\mathbb{I}$ （ $\text{int64}$ ）
- $\text{predicts} \in \mathbb{D}^{\text{bs}}$ ：输出张量，存储最终决定的下一个 Token，数据类型为 $\mathbb{D}$ （ $\text{int32}$ ）
- $\text{accept\\_token\\_num} \in \mathbb{D}^{\text{bs}}$ ：输出张量，存储每条序列被验证接受的 Token 总数，数据类型为 $\mathbb{D}$ （ $\text{int32}$ ）
- $n$ ：中间计算时采样张量的线性索引，范围为 $0 \leq n < \text{bs} \times \text{steps}$
- $i$ ：张量的 Batch 索引，范围为 $0 \leq i < \text{bs}$
- $j$ ：投机采样步骤的索引，范围为 $0 \leq j < \text{steps}$
- $\text{bs}$ ：Batch Size，对应输入张量的第 0 维
- $\text{steps}$ ：投机生成的候选长度（ $\text{num\\_draft\\_tokens}$ ）， $\text{target\\_probs}$ 的第 1 维必须与此相等
- $\text{vocab}$ ：词表大小（Vocab Size）
- $\text{cand}$ ：单步候选 Token， $\text{cand} = \text{candidates}[i, j]$
- $\text{accept\\_bit}[i, j]$ ：单步验证结果标识（1 为接受，0 为拒绝）
### 参数说明
- **predicts** (torch.Tensor, 出参): 存储最终选定的下一个有效 Token，形状通常为 `[batch_size]`，数据类型必须为 **int32**
- **accept_index** (torch.Tensor, 出参): 存储被接受 Token 在草稿树中的原始索引，形状为 `[batch_size, num_spec_step]`，数据类型必须为 **int32**
- **accept_token_num** (torch.Tensor, 出参): 每个 Batch 序列中实际被接受的有效 Token 数量，形状为 `[batch_size]`，数据类型必须为 **int32**
- **candidates** (torch.Tensor, 入参): 草稿模型生成的候选 Token 张量，数据类型为 **int64**
- **retrive_index** (torch.Tensor, 入参): 用于在树结构中检索路径和兄弟节点的辅助索引张量，数据类型为 **int64**
- **retrive_next_token** (torch.Tensor, 入参): 用于在树结构中检索路径和兄弟节点的辅助索引张量，数据类型为 **int64**
- **retrive_next_sibling** (torch.Tensor, 入参): 用于在树结构中检索路径和兄弟节点的辅助索引张量，数据类型为 **int64**
- **target_predict** (torch.Tensor, 入参): 目标模型对所有草稿位置生成的贪婪预测 Token 张量，数据类型为 **int64**。其第二维大小必须与 `candidates` 严格一致
### 返回值
无返回值，计算结果直接写入 `predicts`、`accept_index` 和 `accept_token_num` 等出参张量中
### 约束与调用
- 所有输入输出张量必须位于同一个 CUDA/MACA 设备上
- 数据类型校验：
- 出参张量（`predicts`, `accept_index`, `accept_token_num`）必须为 **int32**
- 入参张量（`candidates`, `target_predict` 及索引类张量）必须为 **int64**
- 维度限制：目标预测张量（`target_predict`）与候选张量（`candidates`）的第二维（投机步数维度）必须相等
- 调用限制：尽管 C++ 底层支持 `cuda_stream` 参数，但由于 Python 接口注册定义了 8 个参数，调用时不支持传入 `cuda_stream`
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
# Set computing device
device = "cuda"
# Core parameters
batch_size = 2
num_spec_step = 4
num_draft_tokens = 5
vocab_size = 128
# 1. Construct input tensors
# predicts: [batch_size], dtype=int32 (mutable output)
predicts = torch.zeros(batch_size, dtype=torch.int32, device=device)
# accept_index: [batch_size, num_spec_step], dtype=int32 (mutable output)
accept_index = torch.zeros((batch_size, num_spec_step), dtype=torch.int32, device=device)
# accept_token_num: [batch_size], dtype=int32 (mutable output)
accept_token_num = torch.zeros(batch_size, dtype=torch.int32, device=device)
# candidates: [batch_size, num_draft_tokens], dtype=int64
candidates = torch.randint(0, vocab_size, (batch_size, num_draft_tokens), dtype=torch.int64, device=device)
# retrieve indices: [batch_size, num_draft_tokens], dtype=int64
retrive_index = torch.zeros((batch_size, num_draft_tokens), dtype=torch.int64, device=device)
retrive_next_token = torch.zeros((batch_size, num_draft_tokens), dtype=torch.int64, device=device)
retrive_next_sibling = torch.zeros((batch_size, num_draft_tokens), dtype=torch.int64, device=device)
# target_predict: [batch_size, num_draft_tokens], dtype=int64
target_predict = torch.randint(0, vocab_size, (batch_size, num_draft_tokens), dtype=torch.int64, device=device)
# 2. Call the operator
# Removed 'cuda_stream' to match the 8-argument registration
torch.ops.sgl_kernel.verify_tree_greedy(
    predicts=predicts,
    accept_index=accept_index,
    accept_token_num=accept_token_num,
    candidates=candidates,
    retrive_index=retrive_index,
    retrive_next_token=retrive_next_token,
    retrive_next_sibling=retrive_next_sibling,
    target_predict=target_predict
)
# Output results
print("verify_tree_greedy computation completed successfully")
print(f"Updated predicts: {predicts}")
print(f"Updated accept_token_num: {accept_token_num}")
```
## 118. reconstruct_indices_from_tree_mask
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def reconstruct_indices_from_tree_mask(
    tree_mask: torch.Tensor,
    verified_seq_len: torch.Tensor,
    positions: torch.Tensor,
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    batch_size: int,
    draft_token_num: int
) -> None
```
### 功能描述
reconstruct_indices_from_tree_mask 算子用于在树状投机采样（Tree-based Speculative Decoding）中，根据给定的布尔遮罩（tree_mask）重建 Token 的位置信息和索引元数据。该算子在 CUDA 内核中并行处理，根据遮罩关系计算每个草稿 Token 的树深度（Depth），并将其与已验证序列长度相加得到绝对位置。同时，它会识别每个 Token 在树结构中的检索索引、下一个 Token 索引以及下一个兄弟节点索引，这些元数据对于后续的投机验证至关重要。
- 计算公式：

$$
  \begin{aligned}
  \text{positions}[n] &= \text{tree\\_depth}[i, t] + \text{verified\\_seq\\_len}[i] \\
  \text{retrive\\_index}[n] &= n \\
  \text{retrive\\_next\\_token}[n] &= 
  \begin{cases} 
  \text{first\\_child\\_idx}(i, t), & \text{若 Token } t \text{ 存在子节点} \\
-1, & \text{若无子节点}
  \end{cases} \\
  \text{retrive\\_next\\_sibling}[n] &= 
  \begin{cases} 
  \text{next\\_sibling\\_idx}(i, t), & \text{若 Token } t \text{ 存在兄弟节点} \\
-1, & \text{若无兄弟节点}
  \end{cases}
  \end{aligned}
$$

  其中 $\text{first\\_child\\_idx}(i, t) = \arg\min_{k}\{k \mid \text{tree\\_mask}[i, t, k] = \text{True}\}$ ， $\text{next\\_sibling\\_idx}(i, t) = \arg\min_{k>t}\{k \mid \text{tree\\_mask}[i, \text{parent}(t), k] = \text{True}\}$ ；元素的线性索引与多维位置的映射关系为：

$$
  n = i \times \text{draft\\_token\\_num} + t
$$

  对于三维遮罩张量，其内部线性寻址关系为：

$$
  \text{mask\\_n} = i \times \text{draft\\_token\\_num} \times \text{draft\\_token\\_num} + j \times \text{draft\\_token\\_num} + k
$$

  各变量的维度与含义：
- $\text{tree\\_mask} \in \mathbb{B}^{\text{batch\\_size} \times \text{draft\\_token\\_num} \times \text{draft\\_token\\_num}}$ ：输入树结构关系遮罩，数据类型为 $\mathbb{B}$ （ $\text{bool}$ ）； $\text{tree\\_mask}[i, j, k] = \text{True}$ 表示在第 $i$ 个 Batch 中，Token $k$ 是 Token $j$ 的后代
- $\text{verified\\_seq\\_len} \in \mathbb{I}^{\text{batch\\_size}}$ ：输入张量，记录每个 Batch 已验证的序列长度，数据类型为 $\mathbb{I}$ （ $\text{int64}$ ）
- $\text{positions} \in \mathbb{I}^{\text{batch\\_size} \times \text{draft\\_token\\_num}}$ ：输出张量，存储重建后的 Token 绝对位置，计算方式为树深度加上已验证长度，数据类型为 $\mathbb{I}$ （ $\text{int64}$ ）
- $\text{retrive\\_index} \in \mathbb{I}^{\text{batch\\_size} \times \text{draft\\_token\\_num}}$ ：输出张量，存储 Token 的扁平化检索索引，直接映射为当前线性索引 $n$ ，数据类型为 $\mathbb{I}$ （ $\text{int64}$ ）
- $\text{retrive\\_next\\_token} \in \mathbb{I}^{\text{batch\\_size} \times \text{draft\\_token\\_num}}$ ：输出张量，存储每个 Token 的第一个子节点索引，若无子节点则为 $-1$ ，数据类型为 $\mathbb{I}$ （ $\text{int64}$ ）
- $\text{retrive\\_next\\_sibling} \in \mathbb{I}^{\text{batch\\_size} \times \text{draft\\_token\\_num}}$ ：输出张量，存储每个 Token 的下一个兄弟节点索引，若无兄弟节点则为 $-1$ ，数据类型为 $\mathbb{I}$ （ $\text{int64}$ ）
- $n$ ：输出张量元素的线性索引，范围为 $0 \leq n < \text{batch\\_size} \times \text{draft\\_token\\_num}$
- $i$ ：Batch 索引，范围为 $0 \leq i < \text{batch\\_size}$
- $t$ ：当前 Batch 内的 Token 偏移索引，范围为 $0 \leq t < \text{draft\\_token\\_num}$
- $j, k$ ：三维遮罩张量的 Token 索引，范围为 $0 \leq j, k < \text{draft\\_token\\_num}$
- $\text{draft\\_token\\_num}$ ：树中草稿 Token 的有效宽度
- $\text{batch\\_size}$ ：批处理的高度（行数）
- $\text{tree\\_depth}[i, t]$ ：第 $i$ 个 Batch 中 Token $t$ 在树结构中的深度
- $\text{parent}(t)$ ：Token $t$ 在树结构中的父节点索引
### 参数说明
- **tree_mask** (torch.Tensor, 入参): 树结构关系的布尔遮罩张量，形状为 `[batch_size, draft_token_num, draft_token_num]`，数据类型为 **bool**
- **verified_seq_len** (torch.Tensor, 入参): 存储每个 batch 当前已验证序列长度的张量，数据类型为 **int64**
- **positions** (torch.Tensor, 出参): 输出张量，存储重建后的 Token 绝对位置信息，数据类型为 **int64**
- **retrive_index** (torch.Tensor, 出参): 输出张量，存储每个 Token 的检索索引，数据类型为 **int64**
- **retrive_next_token** (torch.Tensor, 出参): 输出张量，存储对应的下一个 Token 索引，若无则为 -1，数据类型为 **int64**
- **retrive_next_sibling** (torch.Tensor, 出参): 输出张量，存储对应的下一个兄弟节点索引，若无则为 -1，数据类型为 **int64**
- **batch_size** (int, 入参): 批处理大小
- **draft_token_num** (int, 入参): 每个 batch 中的草稿 Token 数量
### 返回值
无返回值，计算结果直接写入 `positions`、`retrive_index`、`retrive_next_token` 和 `retrive_next_sibling` 张量中
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- 数据类型约束：
- `tree_mask` 必须为 **bool**
- 其余所有张量（入参及出参）必须为 **int64**
- 维度一致性：`tree_mask` 在内存中被视为大小为 `batch_size * draft_token_num * draft_token_num` 的连续数组进行访问
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
# 设置计算设备
device = "cuda"
# 核心参数
bs = 2                  # Batch Size
draft_token_num = 16    # 树中草稿 Token 的数量
# 1. 构造输入张量
# tree_mask: [bs, draft_token_num, draft_token_num]，实现中强制转换为 bool*
tree_mask = torch.randint(
    0, 2, (bs, draft_token_num, draft_token_num), 
    dtype=torch.bool, device=device
)
# verified_seq_len: [bs]，存储每个 batch 已验证的序列长度，类型为 int64
verified_seq_len = torch.tensor([10, 20], dtype=torch.int64, device=device)
# 2. 构造输出/修改张量 (这些张量在 C++ 中被标记为 mutable/Tensor!)
# 数据类型均为 int64 (Long)
positions = torch.zeros((bs, draft_token_num), dtype=torch.int64, device=device)
retrive_index = torch.zeros((bs, draft_token_num), dtype=torch.int64, device=device)
retrive_next_token = torch.zeros((bs, draft_token_num), dtype=torch.int64, device=device)
retrive_next_sibling = torch.zeros((bs, draft_token_num), dtype=torch.int64, device=device)
# 3. 调用算子
# 注意参数顺序需匹配注册信息
torch.ops.sgl_kernel.reconstruct_indices_from_tree_mask(
    tree_mask,
    verified_seq_len,
    positions,
    retrive_index,
    retrive_next_token,
    retrive_next_sibling,
    bs,                 # batch_size
    draft_token_num     # draft_token_num
)
# 输出结果
print("reconstruct_indices_from_tree_mask computation completed")
print(f"Positions shape: {positions.shape}")
print(f"Retrieve Index shape: {retrive_index.shape}")
print(f"Next Token Index shape: {retrive_next_token.shape}")
print(f"Next Sibling Index shape: {retrive_next_sibling.shape}")
```
## 119. build_tree_kernel_efficient
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def build_tree_kernel_efficient(
    parent_list: torch.Tensor,
    selected_index: torch.Tensor,
    verified_seq_len: torch.Tensor,
    tree_mask: torch.Tensor,
    positions: torch.Tensor,
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    topk: int,
    depth: int,
    draft_token_num: int,
    tree_mask_mode: int
) -> None
```
### 功能描述
build_tree_kernel_efficient 算子用于在树状投机采样（Speculative Decoding）中高效构建树结构元数据。该算子根据输入的父节点列表，在 GPU 上并行计算每个草稿 Token 的树深度，并结合已验证序列长度生成绝对位置信息。同时，它负责生成树结构注意力掩码（tree_mask）以及用于验证阶段的路径检索索引（下一个 Token 索引和兄弟节点索引），从而减少树结构在 CPU 与 GPU 之间的频繁同步开销。
- 计算公式：

$$
  \text{depth}[i, t] = 
  \begin{cases} 
  0, & \text{根节点（无父节点）} \\
  \text{depth}[i, \text{parent\\_list}[i, t]] + 1, & \text{子节点（深度为父节点深度+1）}
  \end{cases}
$$

  该算子通过遍历 parent_list 重建投机采样的树状拓扑结构。其中 $\text{depth}$ 代表节点在树中的层级（根节点深度为 0），用于计算 Token 的绝对位置。
  其中元素的线性索引与多维位置的映射关系为：

$$
  n = i \times \text{draft\\_token\\_num} + t
$$

  对于三维遮罩张量 tree_mask，其内部线性寻址关系为：

$$
  \text{mask\\_n} = i \times \text{draft\\_token\\_num} \times \text{draft\\_token\\_num} + j \times \text{draft\\_token\\_num} + k
$$

  各变量的维度与含义：
- $\text{parent\\_list} \in \mathbb{I}^{\text{batch\\_size} \times \text{draft\\_token\\_num}}$ ：输入张量，记录树中每个节点的父节点索引偏移，数据类型为 $\mathbb{I}$ （ $\text{int64}$ ）
- $\text{verified\\_seq\\_len} \in \mathbb{I}^{\text{batch\\_size}}$ ：输入张量，记录每个 Batch 已验证的序列长度，用于计算绝对位置偏移，数据类型为 $\mathbb{I}$ （ $\text{int64}$ ）
- $\text{tree\\_mask} \in \mathbb{B}^{\text{batch\\_size} \times \text{draft\\_token\\_num} \times \text{draft\\_token\\_num}}$ ：输出张量，树结构注意力掩码，数据类型为 $\mathbb{B}$ （ $\text{bool}$ ）
- $\text{positions} \in \mathbb{I}^{\text{batch\\_size} \times \text{draft\\_token\\_num}}$ ：输出张量，存储重建后的 Token 绝对位置信息，数据类型为 $\mathbb{I}$ （ $\text{int64}$ ）
- $\text{retrive\\_next\\_token} \in \mathbb{I}^{\text{batch\\_size} \times \text{draft\\_token\\_num}}$ ：输出张量，存储每个 Token 对应的第一个子节点索引，数据类型为 $\mathbb{I}$ （ $\text{int64}$ ）
- $\text{retrive\\_next\\_sibling} \in \mathbb{I}^{\text{batch\\_size} \times \text{draft\\_token\\_num}}$ ：输出张量，存储每个 Token 对应的下一个兄弟节点索引，数据类型为 $\mathbb{I}$ （ $\text{int64}$ ）
- $n$ ：输出张量元素的线性索引，范围为 $0 \leq n < \text{batch\\_size} \times \text{draft\\_token\\_num}$
- $i$ ：Batch 索引，范围为 $0 \leq i < \text{batch\\_size}$
- $t$ ：当前 Batch 内的 Token 偏移索引，范围为 $0 \leq t < \text{draft\\_token\\_num}$
- $\text{draft\\_token\\_num}$ ：树中草稿 Token 的有效宽度
- $\text{batch\\_size}$ ：批处理的高度（行数）
### 参数说明
- **parent_list** (torch.Tensor, 入参): 树中每个节点的父节点偏移列表，形状通常为 `[batch_size, draft_token_num]`
- **selected_index** (torch.Tensor, 入参): 存储被选中的候选 Token 索引
- **verified_seq_len** (torch.Tensor, 入参): 每个 batch 当前已通过验证的序列长度
- **tree_mask** (torch.Tensor, 出参): 输出的树结构注意力掩码，用于后续 Self-Attention 计算
- **positions** (torch.Tensor, 出参): 输出的绝对位置编码信息
- **retrive_index** (torch.Tensor, 出参): 输出的 Token 检索索引
- **retrive_next_token** (torch.Tensor, 出参): 输出的当前节点第一个子节点的检索索引
- **retrive_next_sibling** (torch.Tensor, 出参): 输出的当前节点下一个兄弟节点的检索索引
- **topk** (int, 入参): 采样时每层的 top-k 候选数量
- **depth** (int, 入参): 树的最大深度
- **draft_token_num** (int, 入参): 树中包含的草稿 Token 总数
- **tree_mask_mode** (int, 入参): 掩码生成模式选择
### 返回值
无返回值，计算出的树掩码、位置信息和各类检索索引直接写入对应的出参张量中
### 约束与调用
- 所有输入及输出张量必须位于 **CUDA** 设备上
- 数据类型支持：
- `tree_mask` 必须为 **bool** 类型
- 索引与位置相关张量（`parent_list`, `positions`, `retrive_index` 等）必须为 **int64** (Long) 类型
- 内存布局：所有传入的张量应当是连续的（Contiguous），因为内核直接通过 `data_ptr()` 访问底层物理地址
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
# Set computing device
device = "cuda"
# Core parameters
bs = 2                  # Batch size
topk = 4                # Top-k selection per branch
tree_depth = 5          # Depth of the speculative tree
draft_token_num = 16    # Total number of draft tokens in the tree
tree_mask_mode = 0      # Mode for tree mask generation
# 1. Construct input tensors
# Note: Dtypes must match C++ static_cast expectations (mostly int64 and bool)
# parent_list: Indices of parent nodes for each node in the tree
parent_list = torch.zeros((bs, draft_token_num), dtype=torch.int64, device=device)
# selected_index: Indices of selected tokens
selected_index = torch.zeros((bs, draft_token_num), dtype=torch.int64, device=device)
# verified_seq_len: Current verified sequence length per batch
verified_seq_len = torch.tensor([10, 20], dtype=torch.int64, device=device)
# 2. Construct output/mutable tensors (marked with ! in registration)
# tree_mask: [bs, draft_token_num, draft_token_num]
tree_mask = torch.empty((bs, draft_token_num, draft_token_num), dtype=torch.bool, device=device)
# positions and indices: [bs, draft_token_num]
positions = torch.empty((bs, draft_token_num), dtype=torch.int64, device=device)
retrive_index = torch.empty((bs, draft_token_num), dtype=torch.int64, device=device)
retrive_next_token = torch.empty((bs, draft_token_num), dtype=torch.int64, device=device)
retrive_next_sibling = torch.empty((bs, draft_token_num), dtype=torch.int64, device=device)
# 3. Call the operator
# Registered in sgl_kernel namespace
torch.ops.sgl_kernel.build_tree_kernel_efficient(
    parent_list=parent_list,
    selected_index=selected_index,
    verified_seq_len=verified_seq_len,
    tree_mask=tree_mask,
    positions=positions,
    retrive_index=retrive_index,
    retrive_next_token=retrive_next_token,
    retrive_next_sibling=retrive_next_sibling,
    topk=topk,
    depth=tree_depth,
    draft_token_num=draft_token_num,
    tree_mask_mode=tree_mask_mode
)
# Output results
print("build_tree_kernel_efficient computation completed")
print(f"tree_mask shape: {tree_mask.shape}")
print(f"positions shape: {positions.shape}")
print(f"retrive_index sample: {retrive_index[0, :5]}")
```