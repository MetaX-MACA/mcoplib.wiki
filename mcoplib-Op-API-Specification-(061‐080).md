## 61. cutlass_scaled_mm_supports_fp8
### 支持的产品型号
- Metax C500/C550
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
## 62. cutlass_scaled_mm_supports_block_fp8
### 支持的产品型号
- Metax C500/C550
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
## 63. cutlass_group_gemm_supported
### 支持的产品型号
- Metax C500/C550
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
## 64. cutlass_scaled_mm_supports_fp4
### 支持的产品型号
- Metax C500/C550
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
## 65. gptq_gemm
### 支持的产品型号
- Metax C500/C550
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
## 66. gptq_shuffle
### 支持的产品型号
- Metax C500/C550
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
## 67. static_scaled_fp8_quant
### 支持的产品型号
- Metax C500/C550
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
## 68. dynamic_scaled_fp8_quant
### 支持的产品型号
- Metax C500/C550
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
## 69. dynamic_per_token_scaled_fp8_quant
### 支持的产品型号
- Metax C500/C550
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
## 70. static_scaled_int8_quant
### 支持的产品型号
- Metax C500/C550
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
## 71. dynamic_scaled_int8_quant
### 支持的产品型号
- Metax C500/C550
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
## 72. selective_scan_fwd
### 支持的产品型号
- Metax C500/C550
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
## 73. swap_blocks
### 支持的产品型号
- Metax C500/C550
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
## 74. copy_blocks
### 支持的产品型号 
- Metax C500/C550 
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
## 75. copy_blocks_mla
### 支持的产品型号
- Metax C500/C550
### 接口原型
```Python
def copy_blocks_mla(
    kv_caches: List[torch.Tensor],
    block_mapping: torch.Tensor
) -> None:
    pass
```
### 功能描述
copy_blocks_mla 算子用于在多层潜在注意力 (MLA) 架构的 KV 缓存中高效复制内存块。
该算子直接调用底层的 copy_blocks_mla_kernel CUDA 内核。它接收一个 KV Cache 列表（对应多层），并根据 block_mapping 提供的索引映射，在 GPU 显存内直接执行 Block-to-Block 的数据复制。
算子使用输入 Tensor 的 stride (0) 作为每个块的内存占用大小（mem_footprint_per_block），因此它不感知具体的 head_size 或 hidden_dim，只要数据在块级别是连续的即可。
### 参数说明
- **kv_caches** (List[torch.Tensor], 入参): 包含多层 KV 缓存的列表。每个元素必须是位于 CUDA 上的 Tensor。通常形状为 `[num_blocks, block_size, hidden_dim]`。注意： 输入 Tensor 必须在内存中连续，以确保 `stride (0)` 正确表示单个块的大小。
- **block_mapping** (torch.Tensor, 入参): 块索引映射表，形状为 `[num_pairs, 2]`。数据类型必须为 `int64` (Long)。每一行 `[src, dst]` 指定将源块复制到目标块。该 Tensor 必须位于 CUDA 设备上。
### 返回值
无返回值。直接修改 `kv_caches` 中的显存内容。
### 约束与调用
- 设备一致性：`kv_caches` 中的所有 Tensor 和 `block_mapping` 必须位于同一个 CUDA 设备上。
- 类型要求：`block_mapping` 必须是 `torch.int64` 类型。
- 内存连续性：`kv_caches` 中的 Tensor 必须是 contiguous 的（或至少 `stride (0)` 能覆盖整个块的数据），否则会导致数据拷贝错误。
- 底层限制：内核线程块维度限制为 `min (1024, mem_footprint_per_block)`。
### 调用示例
```Python
import torch
import mcoplib._C
# ================= 配置参数 =================
NUM_LAYERS = 2
NUM_BLOCKS = 16
BLOCK_SIZE = 16
HIDDEN_DIM = 576  # 典型 MLA 维度
DEVICE = "cuda"
DTYPE = torch.float16
# ================= 数据准备 =================
# 1. 创建 KV Caches (List[Tensor])
# 必须确保内存连续，以便 stride(0) 正确计算 block 大小
kv_caches = []
for _ in range(NUM_LAYERS):
    # 形状: [num_blocks, block_size, hidden_dim]
    cache = torch.randn(NUM_BLOCKS, BLOCK_SIZE, HIDDEN_DIM, dtype=DTYPE, device=DEVICE).contiguous()
    kv_caches.append(cache)
# 2. 创建 Mapping
# 必须在 GPU 上，且为 int64 类型。这里演示将 Block 0 复制到 Block 5
block_mapping = torch.tensor([
    [0, 5],
    [1, 6]
], dtype=torch.int64, device=DEVICE)
# ================= 算子执行 =================
# 假设算子已注册在 torch.ops._C_cache_ops 命名空间下
torch.ops._C_cache_ops.copy_blocks_mla(kv_caches, block_mapping)
# ================= 结果验证 =================
# 验证 Layer 0 的 Block 0 是否成功复制到 Block 5
diff = (kv_caches[0][0] - kv_caches[0][5]).abs().sum().item()
if diff < 1e-3:
    print("测试通过：数据块复制正确。")
else:
    print(f"测试失败：差异值为 {diff}")
```
## 76. reshape_and_cache
### 支持的产品型号
- Metax C500/C550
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
## 77. reshape_and_cache_flash
### 支持的产品型号
- Metax C500/C550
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
## 78. concat_and_cache_mla
### 支持的产品型号
- Metax C500/C550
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
## 79. convert_fp8
### 支持的产品型号
- Metax C500/C550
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
## 80. gather_and_maybe_dequant_cache
### 支持的产品型号
- Metax C500/C550
### 接口原型
```Python
def gather_and_maybe_dequant_cache(
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    batch_size: int,
    kv_cache_dtype: str,
    scale: torch.Tensor,
    seq_starts: Optional[torch.Tensor] = None
) -> None:
    pass
```
### 功能描述
`gather_and_maybe_dequant_cache` 算子用于将分散在不同物理显存块（Paged Block）中的 KV Cache 数据聚合（Gather）到连续的显存空间中。在聚合过程中，它支持根据配置将低精度（如 FP8）的缓存数据反量化为高精度（如 FP16/BF16/Float32）数据。
该算子通常用于大语言模型推理的 Decoding 阶段，将非连续的 Paged KV Cache 重组为连续的 Tensor，以便于后续注意力层（Attention Layer）的高效计算。
核心逻辑：
假设当前处理第 $i$ 个序列（Sequence）的第 $j$ 个 Token。
设 $L$ 为块大小（block_size）， $\gamma$ 为量化缩放因子（scale）。
1. 目标位置映射：
    根据累积序列长度 cu_seq_lens，计算该 Token 在目标张量 dst 中的全局线性索引 $pos$ ：

$$
    pos = \text{cu\\_seq\\_lens}[i] + j
$$

2. 源物理地址计算：
    根据 block_table 查找该 Token 所在的物理块 ID ($B_{id}$) 和块内偏移 ($B_{off}$)：

$$
    B_{id} = \text{block\\_table}[i][\lfloor j / L \rfloor]
$$



$$
    B_{off} = j \pmod L
$$

3. 数据搬运与反量化：
    读取源数据并根据 kv_cache_dtype 进行反量化（若需要），写入目标位置：

$$
    \text{dst}[pos] = \text{Dequant}(\text{src\\_cache}[B_{id}][B_{off}], \gamma)
$$

**主要功能包括：**
- Paged Gather：解析 Block Table，将离散显存映射为连续逻辑视图。
- Online Dequantization：支持 "auto", "fp8", "fp8_e4m3" 模式，在搬运时完成数据类型转换。
- Layout Agnostic：通过 stride 机制支持 `[num_blocks, block_size, num_heads, head_size]` 等多种内存布局。
### 参数说明
- **src_cache** (torch.Tensor, 入参): 源 KV Cache 张量，形状通常为 `[num_blocks, block_size, num_kv_heads, head_size]`。包含所有分散的物理块数据。
- **dst** (torch.Tensor, 出参): 目标 KV Cache 张量，形状为 `[total_tokens, num_kv_heads, head_size]`。用于存储聚合后的连续数据。
- **block_table** (torch.Tensor, 入参): 块索引映射表，形状为 `[batch_size, max_blocks_per_seq]`，类型必须为 `int32`。记录了逻辑序列块到物理显存块的映射。
- **cu_seq_lens** (torch.Tensor, 入参): 累积序列长度张量，形状为 `[batch_size + 1]`，类型必须为 `int32`。`cu_seq_lens[i]` 表示第 $i$ 个序列在 `dst` 中的起始 Offset。
- **batch_size** (int, 入参): 批次大小，用于计算 Kernel 的 Grid 维度。
- **kv_cache_dtype** (str, 入参): 指定 KV Cache 的原始存储数据类型。
- `"auto"`: 根据 Tensor 类型自动决定。
- `"fp8"` / `"fp8_e4m3"`: 强制视为 FP8 E4M3 类型进行处理。
- **scale** (torch.Tensor, 入参): 反量化缩放因子。通常为标量，用于将量化数据恢复为高精度数据（`dst = src * scale`）。
- **seq_starts** (Optional[torch.Tensor], 入参): 可选参数，类型为 `int32`。若提供，表示每个序列在逻辑视图中的起始偏移量（单位为 Token 数），通常用于处理 Sliding Window 或被截断的序列。若不使用，需传入 `None`。
### 返回值
无返回值。计算结果直接写入 `dst` 张量。
### 约束与调用
- 数据类型：`block_table`, `cu_seq_lens`, `seq_starts` 必须为 `torch.int32`。
- 设备一致性：所有输入 Tensor 必须位于同一个 CUDA 设备上。
- 形状匹配：`dst` 的第一维（Token 总数）必须匹配 `cu_seq_lens` 计算出的总长度。`src_cache` 的块容量必须足以覆盖 `block_table` 中的索引。
- 参数传递：若不使用 `seq_starts`，务必显式传递 `None`，以匹配底层 C++ 签名 `std::optional`。
### 调用示例
```Python
import torch
import mcoplib._C
# ================= 配置参数 =================
BATCH_SIZE = 2
NUM_BLOCKS = 32
BLOCK_SIZE = 16
NUM_KV_HEADS = 8
HEAD_SIZE = 128
DEVICE = "cuda"
DTYPE = torch.float16
# 初始化环境
torch.manual_seed(42)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 构造源 Paged KV Cache
# 形状: [NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE]
src_cache = torch.randn((NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE), dtype=DTYPE)
# 2. 构造 Block Table (Int32)
# 假设每个序列使用 2 个 Block
# Seq 0 -> Block [0, 1], Seq 1 -> Block [2, 3]
block_table = torch.zeros((BATCH_SIZE, 4), dtype=torch.int32)
block_table[0, :2] = torch.tensor([0, 1], dtype=torch.int32)
block_table[1, :2] = torch.tensor([2, 3], dtype=torch.int32)
# 3. 构造累积序列长度 cu_seq_lens (Int32)
# Seq 0 长度 20, Seq 1 长度 20 -> 总 Token 数 40
cu_seq_lens = torch.tensor([0, 20, 40], dtype=torch.int32)
# 4. 构造目标连续 Tensor
total_tokens = 40
dst = torch.zeros((total_tokens, NUM_KV_HEADS, HEAD_SIZE), dtype=DTYPE)
# 5. 准备其他参数
scale = torch.tensor([1.0], dtype=torch.float32) # 缩放因子
kv_type = "auto" # 自动推断类型
# ================= 算子执行 =================
print("Running gather_and_maybe_dequant_cache...")
# 假设算子已注册在 torch.ops._C_cache_ops 命名空间下
torch.ops._C_cache_ops.gather_and_maybe_dequant_cache(
    src_cache,
    dst,
    block_table,
    cu_seq_lens,
    BATCH_SIZE,
    kv_type,
    scale,
    None  # seq_starts 为空时必须传 None
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print(">>> 算子执行完毕 <<<")
# ================= 结果验证 (部分) =================
# 验证 Seq 0 的第 0 个 Token (位于 Block 0 的 offset 0)
# Src: Block 0, offset 0 -> Dst: index 0
diff = (dst[0] - src_cache[0, 0]).abs().sum().item()
print(f"Token 0 Difference: {diff:.6f}")
```