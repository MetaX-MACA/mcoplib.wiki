## 104. fast_hadamard_transform
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```Python
def fast_hadamard_transform(
    input: torch.Tensor,
    scale: float = 1.0
) -> torch.Tensor:
    pass
```
### 功能描述
fast_hadamard_transform 算子用于对输入张量执行快速沃尔什-阿达玛变换（Fast Walsh-Hadamard Transform, FWHT）。这是一种正交、对称且对合的线性变换，通常用于深度学习中的特征混合、随机投影或压缩传感等场景。
此算子利用分治算法将计算复杂度从 $O (N^2)$ 降低到 $O (N \log N)$ 。
- 操作逻辑：
    算子接收输入张量 input 和缩放因子 scale。
    对于输入向量 $x$ ，阿达玛变换 $H_n$ 定义为递归结构：

$$
    H_n = \begin{pmatrix} H_{n-1} & H_{n-1} \\ H_{n-1} & -H_{n-1} \end{pmatrix}, \quad H_0 = 1
$$

    计算过程实际上执行了蝴蝶运算（Butterfly Operations）。
**主要功能包括**：
- 对输入张量的最后一个维度进行阿达玛变换。
- 支持通过 `scale` 参数对输出结果进行缩放。
- 针对不同维度的输入（ $N=2^k$ ）使用了特定的 CUDA 模板优化，以利用共享内存和 Warp 级并行加速。
- 支持 FP32、FP16 和 BF16 数据类型。
### 参数说明
- **input** (torch.Tensor, 入参): 输入张量，形状通常为 `[batch_size, dim]` 或 `[..., dim]`。数据类型支持 float32, float16, bfloat16。其中 `dim` 必须是 2 的幂次。
- **scale** (float, 入参, 可选): 输出结果的缩放因子，默认值为 1.0。通常用于归一化操作。
### 返回值
返回变换后的张量，形状和数据类型与 `input` 相同。
### 约束与调用
- `input` 的最后一个维度（dim）必须是 2 的幂次，且指数范围限制在 $3 \le \log_2 (dim) \le 15$ 之间（即 dim 取值范围为 8 到 32768）。
- `input` 必须在 GPU 设备上。
- `input` 的内存布局建议是连续的，以获得最佳性能。
### 调用示例
```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
DIM = 1024  # 必须是 2 的幂次，范围 [8, 32768]
BATCH = 4
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入 Tensor
input_tensor = torch.randn((BATCH, DIM), dtype=DTYPE)
# 2. 算子执行
# 执行 FHT，scale=1.0
print(f"Running fast_hadamard_transform...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
output = torch.ops.sgl_kernel.fast_hadamard_transform(
    input_tensor,
    1.0
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
# 阿达玛变换的性质：H(H(x)) = N * x
# 因此再次变换并除以 N 应该还原输入
output_inverse = torch.ops.sgl_kernel.fast_hadamard_transform(
    output,
    1.0 / DIM
)
diff = (input_tensor - output_inverse).abs().max()
print("执行成功。")
print(f"Input shape: {input_tensor.shape}")
print(f"Reconstruction Max Diff: {diff.item()}")
```
## 105. fast_hadamard_transform_12N
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```Python
def fast_hadamard_transform_12N(
    input: torch.Tensor,
    scale: float = 1.0
) -> torch.Tensor:
    pass
```
### 功能描述
fast_hadamard_transform_12N 算子是快速沃尔什-阿达玛变换（Fast Walsh-Hadamard Transform, FWHT）的一个特定变体，专门针对维度为 $12 \times 2^k$ 的输入张量进行了优化。
该算子利用分治算法和专用 CUDA 内核，将计算复杂度从 $O (N^2)$ 降低到 $O (N \log N)$ 。与标准的 FHT 不同，此算子专门处理非 2 的纯幂次维度，将其分解为 12 的倍数与 2 的幂次的组合，适用于某些特定的模型架构（如 Hyena Hierarchy 或特定的注意力机制），这些架构的隐藏层维度通常是 12 的倍数（例如 768, 3072 等）。
- 操作逻辑：
    算子接收输入张量 input 和缩放因子 scale。
    它将输入向量视为 $12$ 个大小为 $2^k$ 的块的组合，结合了针对 12 路混合的特定逻辑和针对 $2^k$ 的标准蝴蝶运算。
    主要功能包括：
- 对输入张量的最后一个维度执行 specialized 12N 阿达玛变换。
- 支持通过 `scale` 参数对输出结果进行缩放（通常用于归一化，例如乘以 $1/N$ ）。
- 利用共享内存交换（Smem Exchange）和 Warp Shuffle 原语最大化内存带宽利用率。
- 支持 FP32、FP16 和 BF16 数据类型。
### 参数说明
- **input** (torch.Tensor, 入参): 输入张量，形状通常为 `[batch_size, dim]` 或 `[..., dim]`。数据类型支持 float32, float16, bfloat16。其中 `dim` 必须满足 $12 \times 2^k$ 的形式。
- **scale** (float, 入参, 可选): 输出结果的缩放因子，默认值为 1.0。
### 返回值
返回变换后的张量，形状和数据类型与 `input` 相同。
### 约束与调用
- `input` 的最后一个维度（dim）必须满足公式 $dim = 12 \times 2^k$ ，其中 $k$ 的取值范围为 $[2, 10]$ 。
- 支持的具体维度包括：48, 96, 192, 384, 768, 1536, 3072, 6144, 12288。
- 不支持超过 12288 的维度。
- `input` 必须位于 GPU 设备上。
- 内存布局要求：建议输入张量是连续存储的。
### 调用示例
```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
# 维度设置: 必须满足 12 * 2^k
# 例如 768 = 12 * 64 (k=6)
DIM = 768 
BATCH = 4
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入 Tensor
# 形状 [BATCH, DIM]
input_tensor = torch.randn((BATCH, DIM), dtype=DTYPE)
# 2. 算子执行
print(f"Running fast_hadamard_transform_12N...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 执行正向变换
output = torch.ops.sgl_kernel.fast_hadamard_transform_12N(
    input_tensor,
    1.0
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
# 阿达玛变换性质: H(H(x)) = N * x
# 因此再次变换并乘以 1/N 应该还原输入
output_inverse = torch.ops.sgl_kernel.fast_hadamard_transform_12N(
    output,
    1.0 / DIM
)
# 计算重构误差
diff = (input_tensor - output_inverse).abs().max()
print("执行成功。")
print(f"Input shape: {input_tensor.shape}")
print(f"Reconstruction Max Diff: {diff.item()}")
```
## 106. fast_hadamard_transform_20N
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```Python
def fast_hadamard_transform_20N(
    input: torch.Tensor,
    scale: float = 1.0
) -> torch.Tensor:
    pass
```
### 功能描述
fast_hadamard_transform_20N 算子是快速沃尔什-阿达玛变换（Fast Walsh-Hadamard Transform, FWHT）的一个特定变体，专门针对维度为 $20 \times 2^k$ 的输入张量进行了优化。
该算子利用分治算法和专用 CUDA 内核，将计算复杂度从 $O (N^2)$ 降低到 $O (N \log N)$ 。此算子是为了处理特定模型架构中出现的非 2 的纯幂次维度（例如 1280, 5120 等），通过将维度分解为 20 的倍数与 2 的幂次的组合来执行高效变换。
- 操作逻辑：
    算子接收输入张量 input 和缩放因子 scale。
    它将输入向量视为 $20$ 个大小为 $2^k$ 的块的组合，结合了针对 20 路混合的特定逻辑和针对 $2^k$ 的标准蝴蝶运算。
    主要功能包括：
- 对输入张量的最后一个维度执行 specialized 20N 阿达玛变换。
- 支持通过 `scale` 参数对输出结果进行缩放（通常用于归一化，例如乘以 $1/N$ ）。
- 利用共享内存交换（Smem Exchange）和 Warp Shuffle 原语最大化内存带宽利用率。
- 支持 FP32、FP16 和 BF16 数据类型。
### 参数说明
- **input** (torch.Tensor, 入参): 输入张量，形状通常为 `[batch_size, dim]` 或 `[..., dim]`。数据类型支持 float32, float16, bfloat16。其中 `dim` 必须满足 $20 \times 2^k$ 的形式。
- **scale** (float, 入参, 可选): 输出结果的缩放因子，默认值为 1.0。
### 返回值
返回变换后的张量，形状和数据类型与 `input` 相同。
### 约束与调用
- `input` 的最后一个维度（dim）必须满足公式 $dim = 20 \times 2^k$ ，其中 $k$ 的取值范围为 $[2, 10]$ 。
- 支持的维度范围为 80 到 20480。
- 具体支持的维度包括：80, 160, 320, 640, 1280, 2560, 5120, 10240, 20480。
- 不支持超过 20480 的维度。
- `input` 必须位于 GPU 设备上。
- 内存布局要求：建议输入张量是连续存储的。
### 调用示例
```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
# 维度设置: 必须满足 20 * 2^k
# 例如 1280 = 20 * 64 (k=6)
DIM = 1280
BATCH = 4
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入 Tensor
# 形状 [BATCH, DIM]
input_tensor = torch.randn((BATCH, DIM), dtype=DTYPE)
# 2. 算子执行
print(f"Running fast_hadamard_transform_20N...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 执行正向变换
output = torch.ops.sgl_kernel.fast_hadamard_transform_20N(
    input_tensor,
    1.0
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
# 阿达玛变换性质: H(H(x)) = N * x
# 因此再次变换并乘以 1/N 应该还原输入
output_inverse = torch.ops.sgl_kernel.fast_hadamard_transform_20N(
    output,
    1.0 / DIM
)
# 计算重构误差
diff = (input_tensor - output_inverse).abs().max()
print("执行成功。")
print(f"Input shape: {input_tensor.shape}")
print(f"Reconstruction Max Diff: {diff.item()}")
```
## 107. fast_hadamard_transform_28N
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```Python
def fast_hadamard_transform_28N(
    input: torch.Tensor,
    scale: float = 1.0
) -> torch.Tensor:
    pass
```
### 功能描述
fast_hadamard_transform_28N 算子是快速沃尔什-阿达玛变换（Fast Walsh-Hadamard Transform, FWHT）的一个特定变体，专门针对维度为 $28 \times 2^k$ 的输入张量进行了优化。
该算子利用分治算法和专用 CUDA 内核，将计算复杂度从 $O (N^2)$ 降低到 $O (N \log N)$ 。此算子是为了处理特定模型架构中出现的非 2 的纯幂次维度（例如 1792, 3584, 7168 等），通过将维度分解为 28 的倍数与 2 的幂次的组合来执行高效变换。
- 操作逻辑：
    算子接收输入张量 input 和缩放因子 scale。
    它将输入向量视为 $28$ 个大小为 $2^k$ 的块的组合，结合了针对 28 路混合的特定逻辑和针对 $2^k$ 的标准蝴蝶运算。
**主要功能包括**：
- 对输入张量的最后一个维度执行 specialized 28N 阿达玛变换。
- 支持通过 `scale` 参数对输出结果进行缩放（通常用于归一化，例如乘以 $1/N$ ）。
- 利用共享内存交换（Smem Exchange）和 Warp Shuffle 原语最大化内存带宽利用率。
- 支持 FP32、FP16 和 BF16 数据类型。
### 参数说明
- **input** (torch.Tensor, 入参): 输入张量，形状通常为 `[batch_size, dim]` 或 `[..., dim]`。数据类型支持 float32, float16, bfloat16。其中 `dim` 必须满足 $28 \times 2^k$ 的形式。
- **scale** (float, 入参, 可选): 输出结果的缩放因子，默认值为 1.0。
### 返回值
返回变换后的张量，形状和数据类型与 `input` 相同。
### 约束与调用
- `input` 的最后一个维度（dim）必须满足公式 $dim = 28 \times 2^k$ ，其中 $k$ 的取值范围为 $[2, 10]$ 。
- 支持的维度范围为 112 到 28672。
- 具体支持的维度包括：112, 224, 448, 896, 1792, 3584, 7168, 14336, 28672。
- 不支持超过 28672 的维度。
- `input` 必须位于 GPU 设备上。
- 内存布局要求：建议输入张量是连续存储的。
### 调用示例
```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
# 维度设置: 必须满足 28 * 2^k
# 例如 1792 = 28 * 64 (k=6)
DIM = 1792
BATCH = 4
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入 Tensor
# 形状 [BATCH, DIM]
input_tensor = torch.randn((BATCH, DIM), dtype=DTYPE)
# 2. 算子执行
print(f"Running fast_hadamard_transform_28N...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 执行正向变换
output = torch.ops.sgl_kernel.fast_hadamard_transform_28N(
    input_tensor,
    1.0
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果
# 阿达玛变换性质: H(H(x)) = N * x
# 因此再次变换并乘以 1/N 应该还原输入
output_inverse = torch.ops.sgl_kernel.fast_hadamard_transform_28N(
    output,
    1.0 / DIM
)
# 计算重构误差
diff = (input_tensor - output_inverse).abs().max()
print("执行成功。")
print(f"Input shape: {input_tensor.shape}")
print(f"Reconstruction Max Diff: {diff.item()}")
```
## 108. fast_hadamard_transform_40N
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```Python
def fast_hadamard_transform_40N(
    input: torch.Tensor,
    scale: float = 1.0
) -> torch.Tensor:
    pass
```
### 功能描述
fast_hadamard_transform_40N 算子用于对最后一个维度大小为 $40 \times 2^k$ 的输入张量执行快速 Hadamard 变换（Fast Hadamard Transform, FHT）。该算子是针对非 2 的幂次维度的优化实现，专门处理基础块大小为 40 的情况。
此功能主要应用于以下场景：
1. 随机投影：在大模型或机器学习算法中进行降维或特征混合。
2. FlashAttention 变体：某些 Attention 机制使用 Hadamard 变换来近似 Hessian 或旋转特征空间。
- 操作逻辑：
    算子接收输入张量 input，对最后一个维度进行 Hadamard 变换，并应用缩放因子 scale。
    数学上，Hadamard 变换 $H_N$ 定义为递归结构，该算子特别处理 $N = 40 \times 2^k$ 的情况，利用共享内存交换和特定步幅的各种 Kernel Traits 进行加速。
**主要功能包括**：
- 针对维度 $D \in \{160, 320, \dots, 40960\}$ 的高效 FHT 计算。
- 支持 float16, bfloat16 和 float32 数据类型。
- 利用 GPU 共享内存（Shared Memory）进行高效的数据交换和蝶形运算。
### 参数说明
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[..., dim]`。其中最后一个维度 `dim` 必须满足 $dim = 40 \times 2^k$ ，且 $2 \le k \le 10$ （即 dim 范围为 160 到 40960），数据类型为 float16, bfloat16 或 float32
- **scale** (float, 入参): 输出结果的缩放因子，默认为 1.0
### 返回值
返回变换后的张量，形状和数据类型与 `input` 相同
### 约束与调用
- `input` 的最后一个维度大小必须在支持的列表中：160, 320, 640, 1280, 2560, 5120, 10240, 20480, 40960
- `input` 必须位于 GPU 设备上
- 算子针对特定维度进行了模板特化优化，性能远高于通用的矩阵乘法实现
### 调用示例
```Python
import torch
import mcoplib.sgl_kernel
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
# 维度设置 (必须是 40 * 2^k, 这里取 40 * 2^2 = 160)
BATCH = 8
SEQ_LEN = 128
DIM = 160 
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入 Tensor
input_tensor = torch.randn(BATCH, SEQ_LEN, DIM, dtype=DTYPE)
scale = 1.0 / (DIM ** 0.5)
# 算子执行
print(f"Running fast_hadamard_transform_40N...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
output = torch.ops.sgl_kernel.fast_hadamard_transform_40N(
    input_tensor,
    scale
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Input shape: {input_tensor.shape}")
print(f"Output shape: {output.shape}")
print(f"Output sample (first 5 elements): {output[0, 0, :5]}")
```
## 110. mctlass_moe_w4a16_gemm_kernel_mnk
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def mctlass_moe_w4a16_gemm_kernel_mnk(
    num_valid_tokens: int,
    N: int,
    K: int,
    group: int
) -> int
```
### 功能描述
该算子用于计算 **W4A16**（权重 4bit，激活值 16bit）混合精度 MoE GEMM 操作所需的 Kernel M 维度大小（`kernel_size.m`）。它并不执行实际的矩阵乘法运算，而是根据输入的问题规模（Token 数、矩阵维度、专家组数），在 `mctlass` 库中查找匹配的 GEMM Kernel 配置，并返回该配置对应的 M 维度大小，用于后续的资源分配或 Grid 设置。
- 计算公式：
  先对 4bit 量化权重执行反量化，再执行矩阵乘法（仅计算有效 token）：

$$
  \begin{align*}
  &b_{\text{dequant}}[k, m] = \left( b[k, m] - \text{zp}_b[k, m] \right) \times \text{scale}_b[k, m] \\
  &\text{dst}[i, m] = \sum_{k=0}^{K-1} \text{a}[i, k] \times b_{\text{dequant}}[k, m] \quad (0 \leq i < \text{num\\_valid\\_tokens})
  \end{align*}
$$

  若 $i \geq \text{num\\_valid\\_tokens}$ （填充行），则 $\text{dst}[i, :] = 0$ 。
  其中各张量的线性索引与二维位置的映射关系为：
- 激活张量 $\text{a}$ ：

$$
    n_a = i \times K + k
$$

- 权重张量 $b$ ：

$$
    n_b = k \times M + m
$$

- 输出张量 $\text{dst}$ ：

$$
    n_{\text{dst}} = i \times M + m
$$

    各变量的维度与含义：
- $\text{a} \in \mathbb{T}^{N \times K}$ ：16bit 激活输入张量，数据类型为 $\mathbb{T}$ （如 fp16），有效行范围 $0 \leq i < \text{num\\_valid\\_tokens}$
- $b \in \mathbb{U}^{K \times M}$ ：4bit 量化的权重张量，数据类型为 $\mathbb{U}$ （如 uint4）
- $\text{zp}_b \in \mathbb{U}^{K \times M}$ ：权重量化的零点张量，数据类型与 $b$ 一致
- $\text{scale}_b \in \mathbb{R}^{K \times M}$ ：权重量化的缩放因子张量
- $\text{dst} \in \mathbb{D}^{N \times M}$ ：输出张量，存储矩阵乘结果，数据类型与 $\text{a}$ 一致
- $\text{num\\_valid\\_tokens}$ ：实际参与计算的有效激活行数（ $0 \leq \text{num\\_valid\\_tokens} \leq N$ ）
- $N$ ：激活张量的行数（含填充，用于内存对齐）
- $K$ ：激活与权重的输入特征维度
- $M$ ：权重与输出的输出特征维度（由业务场景或 group 参数推导）
- $\text{group}$ ：权重的分组维度（用于分组 GEMM 并行优化，将 $K$ 划分为 $\text{group}$ 个子维度）
- $i$ ：激活/输出的行索引，范围 $0 \leq i < N$
- $k$ ：输入特征维度的索引，范围 $0 \leq k < K$
- $m$ ：输出特征维度的索引，范围 $0 \leq m < M$
### 参数说明
- **num_valid_tokens** (int, 入参): 有效 Token 的数量（对应 GEMM 中的 M 维度）
- **N** (int, 入参): 权重矩阵的输出维度 N
- **K** (int, 入参): 权重矩阵的输入维度 K
- **group** (int, 入参): 组数量（对应 BatchedGemm 中的 Batch 维度，通常指 Expert 数量）
### 返回值
- **kernel_m** (int): 返回计算得到的 Kernel M 维度大小。如果未找到支持的 Kernel，代码会在 C++ 层打印错误信息，但返回值依赖于 `kernel_size.m()` 的默认状态
### 约束与调用
- 数据类型配置：底层固定配置为 `ElementA=maca_bfloat16` (BF16), `ElementB=uint8_t` (4-bit 权重打包), `ElementC=maca_bfloat16` (BF16)
- 布局约束：固定配置为 LayoutA=RowMajor, LayoutB=ColumnMajor, LayoutC=RowMajor
- 内部参数：算子内部硬编码了 `pack_factor = 2` 和 `group_size = 64`
- 错误处理：输入的参数组合需要在 `mctlass` 中找到对应的 Kernel 实现
### 调用示例
```python
import torch
import mcoplib.sgl_moe_fused_w4a16
# 1. 核心参数设置 (对应 C++ 签名中的四个 int64_t 参数)
# int64_t num_valid_tokens, int64_t N, int64_t K, int64_t group
num_valid_tokens = 1024   # 有效 token 数量
N = 4096                  # 输出维度 N
K = 2048                  # 输入维度 K
group = 64                # 组大小 (Group Size)
# 2. 调用算子
result = mcoplib.sgl_moe_fused_w4a16.mctlass_moe_w4a16_gemm_kernel_mnk(
    num_valid_tokens,
    N,
    K,
    group
)
# 3. 输出结果
print("mctlass_moe_w4a16_gemm_kernel_mnk called successfully")
print(f"Input Params -> Tokens: {num_valid_tokens}, N: {N}, K: {K}, Group: {group}")
print(f"Output Result (Kernel m size): {result}")
```
## 111. lightning_attention_decode
### 支持的产品型号
- Metax C500/C550/C588/C600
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
- $\text{concat}([T_1,T_2], dim)$ 表示沿 $dim$ 维度拼接张量 $T_1$ 和 $T_2$
- $\text{softmax}(\cdot)$ 表示沿序列维度（第 2 维）的 softmax 归一化操作
- $\text{len}(\cdot)$ 表示张量沿序列维度的长度计算， $\text{len}(\text{K}_{\text{total}}) = L_{\text{past}} + 1$
- $\text{bs}$ 是 batch 大小， $H$ 是查询注意力头数， $H_k$ 是键值注意力头数（GQA/MQA 配置下 $H_k \leq H$ ）
- $d_k$ 是键/查询头维度（head size）， $d_v$ 是值头维度， $L_{\text{past}}$ 是历史序列长度
- $\cdot^T$ 表示张量在最后两个维度的转置操作， $\cdot$ 表示矩阵乘法（最后两个维度）
- $\exp(\cdot)$ 表示逐元素指数运算， $\sqrt{\cdot}$ 表示开平方运算
- $+$ 表示逐元素加法， $\cdot$ （缩放因子与分数的相乘）表示逐元素乘法
- $[:,a:b]$ 表示张量沿指定维度取 $a$ 到 $b$ 的切片（CUDA 内核中共享内存加载/存储时的索引操作）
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
## 117. meta_size
### 支持的产品型号
- Metax C500/C550/C588/C600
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
## 119. init_custom_ar
### 支持的产品型号
- Metax C500/C550/C588/C600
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
## 120. all_reduce
### 支持的产品型号
- Metax C500/C550/C588/C600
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
rank_state_ptr = 123456789
device = "cuda"
inp = torch.randn(1024, 1024, dtype=torch.float16, device=device)
out = torch.empty_like(inp)
required_size = inp.numel() * inp.element_size()
temp_buffer = torch.empty(required_size, dtype=torch.uint8, device=device)
real_buffer_ptr = temp_buffer.data_ptr()
real_buffer_size = temp_buffer.numel()
print(f"输入形状: {inp.shape}")
print(f"缓冲区真实地址 (buffer_ptr): {real_buffer_ptr}")
print(f"缓冲区大小 (buffer_size): {real_buffer_size}")
print("Running all_reduce...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops.sgl_kernel.all_reduce(
    rank_state_ptr,
    inp,
    out,
    real_buffer_ptr,
    real_buffer_size
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("All-Reduce 完成。")
```