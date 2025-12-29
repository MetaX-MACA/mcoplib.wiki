## 61. cutlass_moe_mm_w8a8
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```C++
def cutlass_moe_mm_w8a8(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    moe_weight: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    N: int,
    K: int,
    EM: int,
    num_valid_tokens: int,
    topk: int,
    mul_routed_weight: bool
) -> None:
    pass
```
### 功能描述
cutlass_moe_mm_w8a8 算子实现了基于 CUTLASS 的混合专家（MoE）矩阵乘法，专门针对 W8A8（8-bit 权重和 8-bit 激活）量化场景进行了优化。该算子利用 mctlass 库在 GPU 上执行高效的 INT8 GEMM 计算，适用于大语言模型中 MoE 层的推理加速。
它根据路由信息（token_ids 和 expert_ids），计算激活张量 a 与专家权重张量 b 之间的矩阵乘法，并将结果存储在 c 中。算子内部处理了量化缩放（通过 a_scales 和 b_scales）以及可选的路由权重乘法。
- 计算逻辑：
    算子执行的核心计算可以概括为量化矩阵乘法，并根据 mul_routed_weight 决定是否应用路由权重：

$$
    C = \text{Convert}((A \times B) \times S_a \times S_b)
$$

    如果 mul_routed_weight 为 True：

$$
    C_{final} = C \times W_{route}
$$

    其中：
- $A$ 是 INT8 类型的激活输入 (`a`)
- $B$ 是 INT8 类型的专家权重 (`b`)
- $S_a, S_b$ 分别是输入和权重的量化缩放因子 (`a_scales`, `b_scales`)
- $W_{route}$ 是路由门控权重 (`moe_weight`)
- $C$ 是输出矩阵 (`c`)，通常为 BFloat16 格式
- 主要特性：
- 混合精度计算：输入为 INT8，内部缩放及路由权重计算采用 FP32，输出为 BFloat16，兼顾性能与精度。
- MoE 路由支持：原生支持 MoE 架构的稀疏计算特性，通过 `token_ids` 和 `expert_ids` 索引特定的专家进行计算，避免了对所有专家进行无效计算。
- 高效内核：底层使用针对 SM80 架构优化的 `gemm_kernel_mnk`，支持 `RowMajor` (A) 和 `ColumnMajor` (B) 布局。
**主要功能包括：**
- 执行 MoE 层的核心 GEMM 计算。
- 支持 W8A8 量化，大幅降低显存带宽需求并提高计算吞吐量。
- 自动处理 Token 到 Expert 的映射及计算。
- 支持 Top-K 路由逻辑（通过 `topk` 参数）。
- 可选的路由权重融合乘法，减少显存访问。
### 参数说明
- **a** (torch.Tensor, 入参): 激活值输入张量，数据类型为 `int8`，通常为经过重排后的 Token 序列。
- **b** (torch.Tensor, 入参): 专家权重张量，数据类型为 `int8`，包含了所有专家的权重矩阵。
- **c** (torch.Tensor, 出参): 输出张量，数据类型通常为 `bfloat16`，用于存储计算结果。
- **a_scales** (torch.Tensor, 入参): 激活值张量的量化缩放因子，数据类型必须为 `float32`。
- **b_scales** (torch.Tensor, 入参): 权重张量的量化缩放因子，数据类型必须为 `float32`。
- **moe_weight** (torch.Tensor, 入参): 路由权重张量（Softmax output of router），表示每个 Token 分配给对应专家的权重，数据类型必须为 `float32`。
- **token_ids** (torch.Tensor, 入参): 参与计算的 Token 索引数组，用于定位有效的输入行，数据类型必须为 `int32`。
- **expert_ids** (torch.Tensor, 入参): 对应的专家索引数组，指示每个 Token 应该由哪个专家处理，数据类型必须为 `int32`。
- **num_tokens_post_padded** (torch.Tensor, 入参): 填充后的 Token 总数张量，数据类型必须为 `int32`。
- **N** (int64_t, 入参): 矩阵乘法的 N 维度（输出特征维度）。
- **K** (int64_t, 入参): 矩阵乘法的 K 维度（输入特征维度/归约维度）。
- **EM** (int64_t, 入参): 专家数量或专家乘数因子（Number of Experts）。
- **num_valid_tokens** (int64_t, 入参): 当前批次中实际参与计算的有效 Token 数量（M 维度）。
- **topk** (int64_t, 入参): 每个 Token 选择的专家数量（Top-K）。
- **mul_routed_weight** (bool, 入参): 是否将结果乘以路由权重 `moe_weight`。
### 返回值
无返回值，计算结果直接写入输出张量 c 中。如果是底层 C++ 接口调用失败，可能会返回错误码（如 -1），但在 Python 封装层通常无返回值。
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上。
- 输入张量 `a` 和 `b` 的数据类型必须为 `int8`。
- 输出张量 `c` 的数据类型应为 `bfloat16`。
- 缩放因子 `a_scales`、`b_scales` 及路由权重 `moe_weight` 的数据类型必须为 `float32`。
- 索引张量 `token_ids`、`expert_ids`、`num_tokens_post_padded` 的数据类型必须为 `int32`。
- `num_valid_tokens` 必须大于 0。
- 输入布局通常要求 A 为 RowMajor，B 为 ColumnMajor。
- 输出张量 `c` 在调用前建议进行零初始化（`torch.zeros`），以避免累加未初始化内存中的 NaN 值。
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
SEED = 42
DEVICE = "cuda"
DTYPE_INT8 = torch.int8
DTYPE_BF16 = torch.bfloat16
DTYPE_FLOAT = torch.float32
DTYPE_INT32 = torch.int32
# 维度设置
NUM_TOKENS = 128  # num_valid_tokens (M)
N = 4096          # Output features
K = 2048          # Input features
NUM_EXPERTS = 8   # EM
TOPK = 2
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
# 激活输入 a (M, K)
a = torch.randint(-127, 127, (NUM_TOKENS, K), dtype=DTYPE_INT8)
# 权重输入 b (E, N, K)
b = torch.randint(-127, 127, (NUM_EXPERTS, N, K), dtype=DTYPE_INT8)
# 2. 输出张量 c
# 注意：必须使用 torch.zeros 初始化，避免累加垃圾值导致 NaN
c = torch.zeros((NUM_TOKENS, N), dtype=DTYPE_BF16)
# 3. 量化 Scales (必须为 float32)
a_scales = torch.ones((NUM_TOKENS, 1), dtype=DTYPE_FLOAT)
b_scales = torch.ones((NUM_EXPERTS, N, 1), dtype=DTYPE_FLOAT)
# 4. MoE 路由信息 (必须为 float32)
# 模拟权重，保证数值范围合理
moe_weight = torch.rand((NUM_TOKENS, TOPK), dtype=DTYPE_FLOAT)
# 5. 索引张量 (必须为 int32)
# 模拟 Token 和 Expert IDs
token_ids = torch.arange(NUM_TOKENS, dtype=DTYPE_INT32)
expert_ids = torch.randint(0, NUM_EXPERTS, (NUM_TOKENS,), dtype=DTYPE_INT32)
num_tokens_post_padded = torch.tensor([NUM_TOKENS], dtype=DTYPE_INT32)
# 其他参数
mul_routed_weight = True
# ================= 算子执行 =================
print(f"Running cutlass_moe_mm_w8a8...")
print(f"A shape: {a.shape}, B shape: {b.shape}, N={N}, K={K}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.cutlass_moe_mm_w8a8(
    a,
    b,
    c,
    a_scales,
    b_scales,
    moe_weight,
    token_ids,
    expert_ids,
    num_tokens_post_padded,
    N,
    K,
    NUM_EXPERTS,
    NUM_TOKENS,
    TOPK,
    mul_routed_weight
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
# 检查是否有 NaN
if torch.isnan(c).any():
    print("Warning: Output contains NaN!")
else:
    print(f"Output Mean: {c.mean().item():.4f}")
    print(f"Output Max: {c.max().item():.4f}")
```
## 62. cutlass_moe_bf16_mm
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```C++
def cutlass_moe_bf16_mm(
    out: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    moe_weight: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_valid_tokens: int,
    topk: int,
    mul_routed_weight: bool
) -> None:
    pass
```
### 功能描述
cutlass_moe_bf16_mm 算子实现了基于 CUTLASS 的混合专家（MoE）矩阵乘法，专门针对 BF16（BFloat16）高精度推理场景。与量化版本不同，该算子直接接受 BF16 格式的激活值和权重，利用 GPU 的 Tensor Core 执行高效的 GEMM 运算。
它根据路由信息（token_ids 和 expert_ids），计算激活张量 a 与专家权重张量 b 之间的矩阵乘法，并将结果存储在 c 中。算子支持可选的路由权重乘法，适用于对精度要求较高的大语言模型 MoE 层。
- 计算逻辑：
    算子执行的核心计算为标准的 BF16 矩阵乘法，并根据 mul_routed_weight 决定是否应用路由权重：

$$
    C = (A \times B)
$$

    如果 mul_routed_weight 为 True：

$$
    C_{final} = C \times W_{route}
$$

    其中：
- $A$ 是 BF16 类型的激活输入 (`a`)
- $B$ 是 BF16 类型的专家权重 (`b`)
- $W_{route}$ 是路由门控权重 (`moe_weight`)
- $C$ 是输出矩阵 (`out`)，为 BF16 格式
- 内部累加计算采用 FP32 (`ElementCompute = float`) 以保证数值稳定性
- 主要特性：
- 高精度计算：全链路支持 BFloat16 数据类型，避免了量化带来的精度损失。
- MoE 路由支持：原生支持 MoE 架构的稀疏计算特性，通过 `token_ids` 和 `expert_ids` 索引特定的专家进行计算。
- 高效内核：底层使用针对 SM80 架构优化的 `gemm_kernel_mnk`，支持 `RowMajor` (A) 和 `ColumnMajor` (B) 布局，充分发挥硬件性能。
**主要功能包括：**
- 执行 MoE 层的核心 BF16 GEMM 计算。
- 自动处理 Token 到 Expert 的映射及计算。
- 支持 Top-K 路由逻辑（通过 `topk` 参数）。
- 可选的路由权重融合乘法。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，数据类型为 `bfloat16`，用于存储计算结果。
- **a** (torch.Tensor, 入参): 激活值输入张量，数据类型为 `bfloat16`，通常为经过重排后的 Token 序列，形状通常为 `[M, K]`。
- **b** (torch.Tensor, 入参): 专家权重张量，数据类型为 `bfloat16`，形状通常为 `[E, N, K]`（假设 LayoutB 为 ColumnMajor，视具体物理布局而定）。
- **moe_weight** (torch.Tensor, 入参): 路由权重张量，表示每个 Token 分配给对应专家的权重，数据类型必须为 `float32`。
- **token_ids** (torch.Tensor, 入参): 参与计算的 Token 索引数组，用于定位有效的输入行，数据类型必须为 `int32`。
- **expert_ids** (torch.Tensor, 入参): 对应的专家索引数组，指示每个 Token 应该由哪个专家处理，数据类型必须为 `int32`。
- **num_tokens_post_padded** (torch.Tensor, 入参): 填充后的 Token 总数张量，数据类型必须为 `int32`。
- **num_valid_tokens** (int64_t, 入参): 当前批次中实际参与计算的有效 Token 数量（M 维度）。
- **topk** (int64_t, 入参): 每个 Token 选择的专家数量（Top-K）。
- **mul_routed_weight** (bool, 入参): 是否将结果乘以路由权重 `moe_weight`。
### 返回值
无返回值，计算结果直接写入输出张量 out 中。如果是底层 C++ 接口调用失败，可能会返回错误码，但在 Python 封装层通常无返回值。
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上。
- 输入张量 `a`、`b` 和输出张量 `out` 的数据类型必须为 `bfloat16` (`torch.bfloat16`)。
- 路由权重 `moe_weight` 的数据类型必须为 `float32` (`torch.float32`)。
- 索引张量 `token_ids`、`expert_ids`、`num_tokens_post_padded` 的数据类型必须为 `int32` (`torch.int32`)。
- `num_valid_tokens` 必须大于 0。
- 输入布局要求 A 为 RowMajor，B 为 ColumnMajor。
- `ArchTag` 为 `sm80`，意味着该算子针对特定的计算能力架构进行了优化。
- 输出张量 `out` 在调用前建议进行零初始化（`torch.zeros`），以避免在 TopK > 1 累加场景下引入未初始化内存中的随机值。
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
SEED = 42
DEVICE = "cuda"
DTYPE_BF16 = torch.bfloat16
DTYPE_FLOAT = torch.float32
DTYPE_INT32 = torch.int32
# 维度设置
NUM_TOKENS = 128  # num_valid_tokens (M)
N = 4096          # Output features
K = 2048          # Input features
NUM_EXPERTS = 8   # E
TOPK = 2
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
# 激活输入 a (M, K)
a = torch.randn((NUM_TOKENS, K), dtype=DTYPE_BF16)
# 权重输入 b (E, N, K)
# 注意：C++代码中 b.size(1) 映射为 N，b.size(2) 映射为 K (或相反取决于物理布局，此处假设常见形状)
b = torch.randn((NUM_EXPERTS, N, K), dtype=DTYPE_BF16)
# 2. 输出张量 out
# 必须使用 torch.zeros 初始化
out = torch.zeros((NUM_TOKENS, N), dtype=DTYPE_BF16)
# 3. MoE 路由信息 (必须为 float32)
moe_weight = torch.rand((NUM_TOKENS, TOPK), dtype=DTYPE_FLOAT)
# 4. 索引张量 (必须为 int32)
token_ids = torch.arange(NUM_TOKENS, dtype=DTYPE_INT32)
expert_ids = torch.randint(0, NUM_EXPERTS, (NUM_TOKENS,), dtype=DTYPE_INT32)
num_tokens_post_padded = torch.tensor([NUM_TOKENS], dtype=DTYPE_INT32)
# 其他参数
mul_routed_weight = True
# ================= 算子执行 =================
print(f"Running cutlass_moe_bf16_mm...")
print(f"A shape: {a.shape}, B shape: {b.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.cutlass_moe_bf16_mm(
    out,
    a,
    b,
    moe_weight,
    token_ids,
    expert_ids,
    num_tokens_post_padded,
    NUM_TOKENS,
    TOPK,
    mul_routed_weight
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
if torch.isnan(out).any():
    print("Warning: Output contains NaN!")
else:
    print(f"Output Mean: {out.mean().item():.4f}")
```
## 63. cutlass_scaled_mm
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```C++
def cutlass_scaled_mm(
    out: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    bias: Optional[torch.Tensor]
) -> None:
    pass
```
### 功能描述
cutlass_scaled_mm 算子实现了基于 CUTLASS 库的高效缩放矩阵乘法（Scaled GEMM）。该算子专为 INT8 量化推理设计，能够利用 GPU 的 Tensor Core 进行高速的低精度计算，同时保持高精度的累加和输出。
它计算两个 INT8 张量 a 和 b 的乘积，应用 FP32 类型的量化缩放因子，并可选地加上偏置项，最终将结果输出为 BFloat16 格式。
此实现支持 2D 矩阵乘法以及 3D 批量矩阵乘法（Batch GEMM），并针对 SM80 架构进行了特定优化。
- 计算公式：
    该算子执行以下计算：

$$
    \text{Out} = \text{Convert}\left ( (A \times B) \odot S_a \odot S_b + \text{Bias} \right)
$$

    其中：
- $A \in \mathbb{Z}^{M \times K}$ 是输入张量 (`a`)，数据类型为 `int8`。
- $B \in \mathbb{Z}^{K \times N}$ 是权重张量 (`b`)，数据类型为 `int8`。
- $S_a$ 是输入 `a` 的缩放因子 (`a_scales`)，数据类型为 `float32`。
- $S_b$ 是权重 `b` 的缩放因子 (`b_scales`)，数据类型为 `float32`。
- $\text{Bias}$ 是可选的偏置张量 (`bias`)，数据类型为 `bfloat16`。
- $\text{Out}$ 是输出张量 (`out`)，数据类型为 `bfloat16`。
- $\odot$ 表示广播乘法。
- 内部累加计算使用 FP32 (`ElementCompute = float`) 以确保精度。
**主要功能包括：**
- 高性能 INT8 GEMM：利用底层 CUTLASS/MCTLAS 库，针对 INT8 输入和 BFloat16 输出进行了高度优化。
- 缩放机制：支持输入和权重的独立缩放（反量化），缩放因子保持在 FP32 精度。
- 偏置融合：支持在 GEMM 计算后直接融合偏置加法（Epilogue Fusion），减少显存访问开销。
- 批量计算支持：能够自动识别输入维度，支持 `[Batch, M, K]` 和 `[Batch, K, N]` 形状的批量矩阵乘法。
- 混合精度：输入 Int8 -> 累加 Float32 -> 输出 BFloat16。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，数据类型为 `bfloat16`，形状为 `[M, N]` 或 `[Batch, M, N]`。
- **a** (torch.Tensor, 入参): 激活值输入张量，数据类型为 `int8`，形状为 `[M, K]` 或 `[Batch, M, K]`。
- **b** (torch.Tensor, 入参): 权重输入张量，数据类型为 `int8`，形状为 `[K, N]` 或 `[Batch, K, N]`。
- **a_scales** (torch.Tensor, 入参): 激活值的缩放因子，数据类型为 `float32`。
- **b_scales** (torch.Tensor, 入参): 权重的缩放因子，数据类型为 `float32`。
- **bias** (Optional[torch.Tensor], 入参): 可选的偏置张量，数据类型为 `bfloat16`。如果提供，其形状应支持广播到输出形状（通常为 `[N]`）。
### 返回值
无返回值，计算结果直接写入输出张量 out 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- 输入张量 `a`和 `b` 的数据类型必须为 `int8`
- 输出张量 `out` 和偏置 `bias`（如果存在）的数据类型必须为 `bfloat16`
- 缩放因子 `a_scales` 和 `b_scales` 的数据类型必须为 `float32`
- `a` 和 `b` 的维度必须满足矩阵乘法规则（K 维度匹配）
- 如果输入是 3D 张量，`a` 和 `b` 的 Batch 维度必须一致
- 内存布局：代码中指定 LayoutA 为 `RowMajor`，LayoutB 为 `ColumnMajor`，调用时需确保数据布局符合预期
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE_INT8 = torch.int8
DTYPE_BF16 = torch.bfloat16
DTYPE_FLOAT = torch.float32
# 维度设置
M = 128
N = 4096
K = 2048
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
# 输入 A: [M, K]
a = torch.randint(-127, 127, (M, K), dtype=DTYPE_INT8)
# 权重 B: [K, N]
b = torch.randint(-127, 127, (K, N), dtype=DTYPE_INT8)
# 输出 Out: [M, N]
out = torch.empty((M, N), dtype=DTYPE_BF16)
# 2. Scales
# 假设 A 是 Per-Token 缩放, B 是 Per-Channel 缩放
a_scales = torch.randn(M, 1, dtype=DTYPE_FLOAT)
b_scales = torch.randn(1, N, dtype=DTYPE_FLOAT)
# 3. Bias (可选)
bias = torch.randn(N, dtype=DTYPE_BF16)
# ================= 算子执行 =================
print(f"Running cutlass_scaled_mm...")
print(f"A: {a.shape}, B: {b.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 调用算子
torch.ops._C.cutlass_scaled_mm(
    out,
    a,
    b,
    a_scales,
    b_scales,
    bias
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Mean: {out.mean().item():.4f}")
```
## 64. cutlass_scaled_mm_azp
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```C++
def cutlass_scaled_mm_azp(
    out: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    azp_adj: torch.Tensor,
    azp: Optional[torch.Tensor],
    bias: Optional[torch.Tensor]
) -> None:
    pass
```
### 功能描述
`cutlass_scaled_mm_azp` 算子基于 Cutlass 库实现带非对称零点（Asymmetric Zero Point, AZP）校正的 INT8 矩阵乘法。该算子用于量化推理场景，支持 per-token 和 per-channel 的动态缩放及零点偏移校正。
- 计算逻辑：
    算子计算 $C = \alpha (A \times B) + \beta$ ，并在此基础上应用 AZP 修正项。

$$
    \text{Out} = \text{ScaledMM}(A, B, \text{scales}) + \text{AZP\\_Correction} + \text{Bias}
$$

    其中包含针对输入 $A$ （Per-Token）和权重 $B$ （Per-Channel）的零点调整。
- 主要特性：
- 输入矩阵为 INT8 类型。
- 支持 FP32 类型的缩放因子以保证精度。
- 支持 Int32 类型的零点调整项。
- 针对 NVIDIA GPU 架构（SM80+）及国产异构卡进行了底层优化。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，形状为 `[M, N]`，通常为 FP16 或 BF16。
- **a** (torch.Tensor, 入参): 输入矩阵 A，形状为 `[M, K]`，INT8 类型，行主序。
- **b** (torch.Tensor, 入参): 输入矩阵 B，形状为 `[K, N]`，INT8 类型，列主序。
- **a_scales** (torch.Tensor, 入参): A 的缩放因子，形状为 `[M]`，必须为 **Float32**。
- **b_scales** (torch.Tensor, 入参): B 的缩放因子，形状为 `[N]`，必须为 **Float32**。
- **azp_adj** (torch.Tensor, 入参): 零点调整项（Per-Channel），形状为 `[N]`，Int32 类型。
- **azp** (Optional[torch.Tensor], 入参): 零点项（Per-Token），形状为 `[M]`，Int32 类型，可选。
- **bias** (Optional[torch.Tensor], 入参): 偏置，形状为 `[N]`，类型与 `out` 一致，可选。
### 返回值
无返回值，计算结果写入 `out` 张量。
### 约束与调用
- 设备限制: 所有 Tensor 必须在 CUDA 设备上。
- 形状限制:
- $A$ : `[M, K]`
- $B$ : `[K, N]`
- $K$ 维度通常要求 16 字节对齐。
- 类型限制:
- `a`, `b`: torch.int8
- `a_scales`, `b_scales`: torch.float32
- `azp`, `azp_adj`: torch.int32
- 内存布局: `b` 矩阵建议为列主序（Column Major），即转置后的连续内存。
### 调用示例
```Python
import torch
import mcoplib._C
# 配置
DEVICE = "cuda"
M, N, K = 128, 64, 256
torch.set_default_device(DEVICE)
# 1. 数据准备
# A: [M, K], Int8
a = torch.randint(-128, 127, (M, K), dtype=torch.int8)
# B: [K, N], Int8, Column Major
# 先创建 [N, K] 再转置，以满足底层对内存布局的要求
b_raw = torch.randint(-128, 127, (N, K), dtype=torch.int8)
b = b_raw.t()
# 2. Scales (必须是 Float32)
a_scales = torch.rand(M, dtype=torch.float32) / 100.0
b_scales = torch.rand(N, dtype=torch.float32) / 100.0
# 3. AZP 参数 (Int32)
# azp_adj 对应维度 N
azp_adj = torch.randint(0, 10, (N,), dtype=torch.int32)
# azp 对应维度 M
azp = torch.randint(0, 10, (M,), dtype=torch.int32)
# 4. Bias & Output
bias = torch.randn(N, dtype=torch.float16)
out = torch.zeros((M, N), dtype=torch.float16)
# 5. 执行
print(f"Running cutlass_scaled_mm_azp...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.cutlass_scaled_mm_azp(
    out,
    a,
    b,
    a_scales,
    b_scales,
    azp_adj,
    azp,
    bias
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print(f"Output Mean: {out.mean().item():.4f}")
```
## 65. cutlass_scaled_mm_supports_fp8
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```C++
bool cutlass_scaled_mm_supports_fp8(int64_t cuda_device_capability);
```
### 功能描述
cutlass_scaled_mm_supports_fp8 是一个用于运行时特性检测的辅助函数。该函数用于判断当前 CUDA 设备的计算能力（Compute Capability）与编译该库时的 CUDA Toolkit 版本组合，是否满足执行 CUTLASS FP8 缩放矩阵乘法（Scaled Matrix Multiplication）内核的最低要求。
它是调用 cutlass_scaled_mm 进行 FP8 推理或训练的前置检查接口，旨在确保后续的矩阵乘法调用能够安全地调度到对应的硬件加速单元上。
- 判定逻辑：
    该函数根据传入的设备计算能力值和编译时的 CUDA_VERSION 宏进行如下判断：
- Hopper 架构 (SM90, capability >= 90)：要求 CUDA 版本至少为 12.0 (`CUDA_VERSION >= 12000`)。
- Ada Lovelace 架构 (SM89, capability >= 89)：要求 CUDA 版本至少为 12.4 (`CUDA_VERSION >= 12040`)。
- 其他架构：对于计算能力低于 89 的设备（如 Ampere SM80 或 Turing SM75），函数直接返回 false，表明不支持此路径的 FP8 缩放矩阵乘法。
        主要功能包括：
- 针对不同硬件架构（Hopper vs Lovelace）执行差异化的 CUDA 版本依赖检查。
- 作为功能门控（Feature Gate），允许上层框架根据返回值动态选择执行 FP8 路径还是回退到 BF16/FP16 路径。
### 参数说明
- **cuda_device_capability** (int64_t, 入参): 当前 CUDA 设备的计算能力数值表示。计算公式为 `major * 10 + minor`。例如：
- NVIDIA H100 (Hopper) 为 9.0，参数应传入 `90`。
- NVIDIA L40S (Ada Lovelace) 为 8.9，参数应传入 `89`。
- NVIDIA A100 (Ampere) 为 8.0，参数应传入 `80`。
### 返回值
- **bool**:
- `true`: 表示当前硬件和软件环境支持运行 CUTLASS FP8 缩放矩阵乘法内核。
- `false`: 表示不支持，调用对应的 GEMM 算子可能会抛出异常或未定义行为。
### 约束与调用
- 该函数仅检查标准的 FP8 缩放矩阵乘法支持情况。对于 Block-wise 量化 (`cutlass_scaled_mm_supports_block_fp8`) 或 Grouped GEMM (`cutlass_group_gemm_supported`)，需调用其对应的独立检查函数。
- 函数内部依赖编译时的宏 `CUDA_VERSION`，因此它反映的是编译该算子库时的环境能力，而非运行时的动态驱动版本（尽管通常二者需兼容）。
- 调用者需确保传入的 `cuda_device_capability` 准确对应当前上下文中的 GPU 设备。
### 调用示例
```Python
import torch
import mcoplib._C 
# ================= 环境准备 =================
if not torch.cuda.is_available():
    print("CUDA不可用")
    exit()
# 获取当前设备的属性
device = torch.device("cuda")
device_props = torch.cuda.get_device_properties(device)
# 计算 capability 整数值，例如 9.0 -> 90
capability_int = device_props.major * 10 + device_props.minor
print(f"检测设备: {device_props.name}")
print(f"计算能力: {device_props.major}.{device_props.minor} (Int: {capability_int})")
# ================= 算子检查 =================
# 调用 C++ 接口检查 FP8 支持情况
is_fp8_supported = torch.ops._C.cutlass_scaled_mm_supports_fp8(capability_int)
print(f"是否支持 CUTLASS Scaled MM FP8: {is_fp8_supported}")
# 逻辑分支示例
if is_fp8_supported:
    print(">> 准备执行 FP8 矩阵乘法优化路径...")
    # 此处可安全调用 cutlass_scaled_mm 配合 fp8 类型输入
else:
    print(">> 当前设备或 CUDA 版本不支持 FP8 加速，回退到 BF16/FP16 路径...")
```
## 66. cutlass_scaled_mm_supports_block_fp8
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```C++
bool cutlass_scaled_mm_supports_block_fp8(int64_t cuda_device_capability);
```
### 功能描述
cutlass_scaled_mm_supports_block_fp8 函数用于检查当前硬件和软件环境是否支持基于 CUTLASS 的块级量化（Block-wise quantization）FP8 矩阵乘法运算。
该函数根据传入的 CUDA 设备计算能力（Compute Capability）和编译时的 CUDA 版本（CUDA_VERSION）进行判断。块级 FP8 运算通常比标准 FP8 运算对硬件和软件版本有更严格的要求。
- 判断逻辑：
- 对于计算能力 $\ge 100$ 的设备（如 Blackwell 架构 SM100），要求 CUDA 版本至少为 12.8（12080）。
- 对于计算能力 $\ge 90$ 的设备（如 Hopper 架构 SM90），要求 CUDA 版本至少为 12.0（12000）。
- 对于计算能力 $< 90$ 的设备（包括 SM89 Ada Lovelace），不支持块级 FP8 运算，返回 `false`。
**主要功能包括：**
- 验证硬件架构是否满足 SM90 或更高版本的要求。
- 验证 CUDA Toolkit 版本是否满足对应架构的最低要求。
- 作为启动块级 FP8 Kernel 前的前置检查条件，防止在不支持的环境下调用导致运行时错误。
### 参数说明
- **cuda_device_capability** (int64_t, 入参): CUDA 设备的计算能力数值。通常表示为 `major * 10 + minor`，例如 SM90 应传入 `90`，SM100 应传入 `100`。
### 返回值
- **bool**:
- `true`: 表示当前环境支持 CUTLASS 块级 FP8 矩阵乘法。
- `false`: 表示当前环境不支持。
### 约束与调用
- 必须在定义了 `CUDA_VERSION` 宏的环境中编译，否则默认返回 `false`。
- 该函数仅检查库层面的支持情况，不检查显存大小或其他运行时资源。
- 即使返回 `true`，实际调用 Kernel 时仍需确保输入数据的对齐和格式符合 CUTLASS 要求。
- 相比于标准 FP8 支持（`cutlass_scaled_mm_supports_fp8`），此函数对 SM89 架构返回 `false`，因为 Block FP8 仅在 SM90+ 上启用。
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
device_cap_tuple = torch.cuda.get_device_capability()
cuda_device_capability = device_cap_tuple[0] * 10 + device_cap_tuple[1]
print(f"Device Capability: {cuda_device_capability}")
# ================= 算子执行 =================
# 调用 C++ 绑定的检查函数
is_supported = torch.ops._C.cutlass_scaled_mm_supports_block_fp8(cuda_device_capability)
print(f"Checking support for Block FP8 Scaled MM...")
if is_supported:
    print("Result: Supported (True)")
    print("You can proceed with calling cutlass_scaled_mm with block scaling.")
else:
    print("Result: Not Supported (False)")
    print("Current hardware or CUDA version does not meet requirements (SM90+ and CUDA 12.0+).")
```
## 67. cutlass_group_gemm_supported
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```C++
bool cutlass_group_gemm_supported(int64_t cuda_device_capability);
```
### 功能描述
cutlass_group_gemm_supported 是一个辅助函数，用于在运行时检查当前硬件环境和 CUDA 版本是否支持 CUTLASS Grouped GEMM（分组通用矩阵乘法）内核，特别是针对 FP8 数据类型的分组 GEMM 操作。
该函数根据输入的 CUDA 设备计算能力（Compute Capability）和编译时的 CUDA 版本（CUDA_VERSION）进行判断。
- 判定逻辑：
- 对于 Compute Capability >= 100 (如 SM100 Blackwell 架构)，需要 CUDA 版本 >= 12.8 (12080)。
- 对于 Compute Capability >= 90 (如 SM90 Hopper 架构)，需要 CUDA 版本 >= 12.3 (12030)。
- 对于其他架构（如 SM89 Ada Lovelace 或 SM80 Ampere），目前该函数返回 `false`，表示默认不支持该特定的分组 GEMM 内核配置。
**主要功能包括：**
- 验证当前 GPU 架构是否满足运行特定 CUTLASS Grouped GEMM 内核的最低硬件要求。
- 验证当前 CUDA Toolkit 版本是否满足编译和运行这些内核的最低软件要求。
- 作为算子分发前的守卫逻辑，防止在不支持的软硬件环境下调用相关内核导致错误。
### 参数说明
- **cuda_device_capability** (int64_t, 入参): 设备的计算能力数值。通常由 `major * 10 + minor` 计算得出（例如 SM90 对应 90，SM100 对应 100）。
### 返回值
- **bool**: 返回 `true` 表示当前环境支持 CUTLASS Grouped GEMM 内核；返回 `false` 表示不支持。
### 约束与调用
- 该函数的判断依赖于编译时定义的 `CUDA_VERSION` 宏。
- 仅针对代码中定义的特定版本依赖关系（CUDA 12.3+ on SM90, CUDA 12.8+ on SM100）。
- 输入的 `cuda_device_capability` 必须准确反映当前设备的计算能力（Major version * 10 + Minor version）。
### 调用示例
```Python
import torch
import mcoplib._C
# ================= 环境准备 =================
# 获取当前设备的计算能力
if torch.cuda.is_available():
    device_props = torch.cuda.get_device_properties(torch.cuda.current_device())
    # 将计算能力转换为整数格式 (e.g., 9.0 -> 90)
    cuda_capability = device_props.major * 10 + device_props.minor
    print(f"当前设备: {device_props.name}")
    print(f"计算能力 (SM): {cuda_capability}")
    # ================= 算子检查 =================
    # 调用 C++ 绑定的检查函数
    is_supported = torch.ops._C.cutlass_group_gemm_supported(cuda_capability)
    print(f"CUTLASS Group GEMM 支持状态: {'支持' if is_supported else '不支持'}")
    if is_supported:
        print("可以安全调用 Grouped GEMM 相关算子。")
    else:
        print("当前环境不满足 Grouped GEMM 的运行要求 (需 SM90+且CUDA12.3+ 或 SM100+且CUDA12.8+)。")
else:
    print("未检测到 CUDA 设备。")
```
## 71. cutlass_scaled_mm_supports_fp4
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```Python
def cutlass_scaled_mm_supports_fp4(
    cuda_device_capability: int
) -> bool:
    pass
```
### 功能描述
cutlass_scaled_mm_supports_fp4 算子用于检测当前运行时环境及硬件设备是否支持 CUTLASS 实现的 FP4 缩放矩阵乘法（Scaled Matrix Multiplication）。该函数是 vLLM 等推理框架中用于调度 FP4 内核的前置检查逻辑。
该算子通过验证 CUDA 设备计算能力（Compute Capability）和 CUDA 运行时版本来确定是否可以安全调用 cutlass_scaled_fp4_mm 系列函数（如 cutlass_scaled_fp4_mm_sm100a 或 cutlass_scaled_fp4_mm_sm120a）。
- 判定逻辑：
    支持 FP4 的条件需同时满足以下两点：

$$
    \text{Supported} = (\text{cuda\\_device\\_capability} \ge 100) \land (\text{runtimeVersion} \ge 12080)
$$

    其中：
- `cuda_device_capability` 表示设备的计算能力数值（例如 100 代表 SM 10.0 架构，即 Blackwell 架构）。
- `runtimeVersion` 通过 `cudaRuntimeGetVersion` 获取，`12080` 对应 CUDA 12.8 版本。
**主要功能包括：**
- 检查硬件架构是否满足最低要求（需 Compute Capability 100 及以上）。
- 检查软件环境是否满足最低要求（需 CUDA Runtime 12.8 及以上）。
- 为上层应用提供布尔值标识，用于决定是否启用 FP4 量化路径或回退到其他精度。
### 参数说明
- **cuda_device_capability** (int, 入参): CUDA 设备的计算能力整数值。通常计算方式为 `major * 10 + minor`（例如 SM 9.0 为 90，SM 10.0 为 100）。
### 返回值
- **bool**: 如果环境同时满足硬件架构（>= SM100）和 CUDA 运行时版本（>= 12.8）的要求，返回 `True`；否则返回 `False`。
### 约束与调用
- 输入参数 `cuda_device_capability` 必须为非负整数。
- 该函数依赖于底层的 `cudaRuntimeGetVersion` API，调用时需确保 CUDA 驱动及运行时环境已正确安装。
- 该函数仅进行环境检查，不执行实际的计算任务，也不会分配 GPU 显存。
- 如果返回 `False`，调用方不应尝试调用 `cutlass_scaled_fp4_mm`，否则会触发 `TORCH_CHECK_NOT_IMPLEMENTED` 异常。
### 调用示例
```Python
import torch
import mcoplib._C
# ================= 环境准备 =================
# 假设当前设备支持 CUDA，获取设备属性
# 在实际场景中，通常通过 torch.cuda.get_device_capability() 获取
# 这里模拟传入参数
device_capability_sm100 = 100  # 模拟 Blackwell 架构
device_capability_sm90 = 90    # 模拟 Hopper 架构
# ================= 算子执行 =================
print("Checking FP4 support for SM 10.0 (Blackwell)...")
is_supported_sm100 = torch.ops._C.cutlass_scaled_mm_supports_fp4(device_capability_sm100)
print(f"Result for SM 10.0: {is_supported_sm100}")
print("Checking FP4 support for SM 9.0 (Hopper)...")
is_supported_sm90 = torch.ops._C.cutlass_scaled_mm_supports_fp4(device_capability_sm90)
print(f"Result for SM 9.0: {is_supported_sm90}")
# ================= 逻辑判断示例 =================
if is_supported_sm100:
    print("FP4 acceleration is enabled.")
else:
    print("FP4 acceleration is not supported on this device/runtime combination.")
```
## 72. gptq_gemm
### 支持的产品型号
- Metax C500/C550/C588/C600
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
## 73. gptq_shuffle
### 支持的产品型号
- Metax C500/C550/C588/C600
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
## 74. static_scaled_fp8_quant
### 支持的产品型号
- Metax C500/C550/C588/C600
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
## 75. dynamic_scaled_fp8_quant
### 支持的产品型号
- Metax C500/C550/C588/C600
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
## 76. dynamic_per_token_scaled_fp8_quant
### 支持的产品型号
- Metax C500/C550/C588/C600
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
## 77. static_scaled_int8_quant
### 支持的产品型号
- Metax C500/C550/C588/C600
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
## 78. dynamic_scaled_int8_quant
### 支持的产品型号
- Metax C500/C550/C588/C600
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
## 79. selective_scan_fwd
### 支持的产品型号
- Metax C500/C550/C588/C600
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
## 80. swap_blocks
### 支持的产品型号
- Metax C500/C550/C588/C600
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