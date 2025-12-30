## 41. gelu_and_mul
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def gelu_and_mul(
    out: torch.Tensor,
    input: torch.Tensor
) -> None:
    pass
```
### 功能描述
gelu_and_mul 算子实现了一种门控激活函数机制，常用于 Transformer 模型的 MLP 层（如 GeGLU 变体）。该算子将输入张量在最后一个维度上切分为两半，对前半部分应用 GELU 激活函数，然后将其与后半部分进行逐元素相乘。
此实现通过 CUDA 内核 act_and_mul_kernel 高效执行，融合了切分、激活和乘法操作，减少了显存读写次数。
- 计算逻辑：
    输入张量 input 被视为由两个部分 $x$ 和 $y$ 拼接而成。假设输入张量的最后一个维度大小为 $2d$ ，则前 $d$ 个元素为 $x$ ，后 $d$ 个元素为 $y$ 。

$$
    \text{input} = [x, y], \quad x, y \in \mathbb{R}^{\dots \times d}
$$

    算子计算输出：

$$
    \text{out} = \text{GELU}(x) \odot y
$$

    其中 $\odot$ 表示逐元素乘法。
- GELU 激活函数：
    代码中使用的是标准的 GELU 实现（无近似或 exact 版本），公式如下：

$$
    \text{GELU}(x) = x \cdot \frac{1}{2} \cdot \left (1 + \text{erf}\left (\frac{x}{\sqrt{2}}\right)\right)
$$

    在 CUDA 内核中， $\frac{1}{\sqrt{2}}$ 对应常量 M_SQRT1_2。
**主要功能包括：**
- 对输入进行隐式的 split 操作，无需额外的内存拷贝。
- 计算 GELU 激活值。
- 执行逐元素门控乘法。
- 支持多种浮点数据类型（FP16, BF16, FP32）。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，形状为 `[..., d]`，其中 `d` 是输入张量最后一维大小的一半。
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[..., 2 * d]`。
### 返回值
无返回值，计算结果直接写入输出张量 out 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- 输入张量的最后一个维度大小必须是偶数
- out 张量的最后一个维度大小必须等于 input 张量最后一个维度大小的一半
- 支持的数据类型：float16, bfloat16, float32
- 内存布局要求：建议使用连续内存布局以获得最佳性能
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
# 维度设置
BATCH_SIZE = 16
SEQ_LEN = 128
HIDDEN_DIM = 256  # 输出维度 d
INPUT_DIM = HIDDEN_DIM * 2  # 输入维度 2*d
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 创建 Tensor
input_tensor = torch.randn(BATCH_SIZE, SEQ_LEN, INPUT_DIM, dtype=DTYPE)
output_tensor = torch.empty(BATCH_SIZE, SEQ_LEN, HIDDEN_DIM, dtype=DTYPE)
# ================= 算子执行 =================
print(f"Running gelu_and_mul...")
print(f"Input shape: {input_tensor.shape}")
print(f"Output shape: {output_tensor.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.gelu_and_mul(
    output_tensor,
    input_tensor
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Mean: {output_tensor.mean().item():.4f}")
# ================= 结果验证 (可选) =================
# 模拟 Python 侧计算进行对比
x, y = input_tensor.chunk(2, dim=-1)
expected = torch.nn.functional.gelu(x, approximate='none') * y
diff = (output_tensor - expected).abs().max()
print(f"Max difference: {diff.item():.6f}")
```
## 42. gelu_tanh_and_mul
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def gelu_tanh_and_mul(
    out: torch.Tensor,
    input: torch.Tensor
) -> None:
    pass
```
### 功能描述
gelu_tanh_and_mul 算子实现带有 Tanh 近似的 GELU 激活函数的门控机制（Gated Activation Unit）。该算子通常用于现代大语言模型（如 GeGLU 变体）的前馈神经网络（FFN）层中，结合了激活函数与线性门控机制。
该算子接收一个输入张量，将其在最后一个维度上平分为两部分，对第一部分应用 GELU (Tanh approximation) 激活函数，然后与第二部分进行逐元素相乘。
- 计算公式：

$$
    \text{out} = \text{GELU}_{\text{tanh}}(x) \odot y
$$

    其中：
- 输入 $\text{input}$ 被切分为 $x$ 和 $y$ 两部分，形状均为 $[\dots, d]$
- $x$ 为输入的前半部分 ($\text{input}[\dots, : d]$)
- $y$ 为输入的后半部分 ($\text{input}[\dots, d:]$)
- $\text{GELU}_{\text{tanh}}$ 的近似计算公式参考 PyTorch 实现：

$$
        \text{GELU}_{\text{tanh}}(x) = 0.5 x \left ( 1 + \tanh\left ( \sqrt{\frac{2}{\pi}} (x + 0.044715 x^3) \right) \right)
$$

- $\odot$ 表示逐元素乘法
**主要功能包括：**
- 对输入张量进行切分、激活和门控乘法的融合操作。
- 使用 Tanh 近似实现 GELU，相比标准 ERF 实现具有更好的计算性能，同时保持数值精度。
- 通过 CUDA Kernel (`act_and_mul_kernel`) 高效并行执行，减少显存读写次数。
- 支持多种浮点数据类型（float16, bfloat16, float32）。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，形状为 `[..., d]`，存储计算结果
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[..., 2 * d]`，包含待激活部分和门控部分
### 返回值
无返回值，计算结果直接写入输出张量 out 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- 输入张量 `input` 的最后一个维度必须是偶数
- 输出张量 `out` 的最后一个维度必须等于输入张量 `input` 最后一个维度的一半
- `out` 和 `input` 的其他维度必须完全一致
- 支持的数据类型：float16, bfloat16, float32
- 内存布局要求：输入张量应是连续存储的，以获得最佳性能
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.bfloat16
# 维度设置
BATCH_SIZE = 8
SEQ_LEN = 128
HIDDEN_SIZE = 4096  # output dim (d)
INPUT_DIM = HIDDEN_SIZE * 2  # input dim (2*d)
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
# input shape: [BATCH_SIZE, SEQ_LEN, 2 * HIDDEN_SIZE]
input_tensor = torch.randn(BATCH_SIZE, SEQ_LEN, INPUT_DIM, dtype=DTYPE)
# output shape: [BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE]
output = torch.empty(BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE, dtype=DTYPE)
# ================= 算子执行 =================
print(f"Running gelu_tanh_and_mul...")
print(f"Input: {input_tensor.shape}, Output: {output.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.gelu_tanh_and_mul(
    output,
    input_tensor
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Mean: {output.mean().item():.4f}")
```
## 43. fatrelu_and_mul
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def fatrelu_and_mul(
    out: torch.Tensor,
    input: torch.Tensor,
    threshold: float
) -> None:
    pass
```
### 功能描述
fatrelu_and_mul 算子实现一种基于阈值的激活门控机制（Thresholded ReLU Gating）。该算子通常用于神经网络中的门控前馈网络（Gated FFN）层，通过结合带有阈值的 ReLU 激活函数与逐元素乘法来实现非线性变换。
该算子将输入张量沿最后一个维度一分为二，对前半部分应用 FatReLU 激活（即带有阈值的 ReLU），然后与后半部分进行逐元素乘法。
- 计算公式：

$$
    \text{FatReLU}(x, \theta) = \begin{cases} x & \text{if } x > \theta \\ 0 & \text{otherwise} \end{cases}
$$



$$
    \text{out} = \text{FatReLU}(x_{\text{gate}}, \text{threshold}) \odot x_{\text{up}}
$$

    其中：
- $\theta$ 是阈值 (`threshold`)
- Input 被分割为两部分： $x_{\text{gate}}$ 为输入的前半部分， $x_{\text{up}}$ 为输入的后半部分
- $\odot$ 表示逐元素乘法
- 输入张量 `input` 的形状为 $[..., 2 \times d]$
- 输出张量 `out` 的形状为 $[..., d]$
**主要功能包括：**
- 对输入张量的前半部分执行高效的阈值过滤（FatReLU）。
- 将激活后的结果与输入张量的后半部分进行融合（乘法）。
- 通过 `LAUNCH_ACTIVATION_GATE_KERNEL_WITH_PARAM` 宏自动处理 CUDA 内核的调度与分发。
- 支持多种浮点数据类型（Float, Half, BFloat16），利用 CUDA 模板进行实例化。
- 针对最后维度 `d` 的大小自动选择合适的 block 维度（最大 1024）。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，形状为 `[..., d]`，存储计算结果
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[..., 2 * d]`，包含门控部分和信号部分
- **threshold** (float, 入参): FatReLU 的激活阈值，输入值需大于该阈值才会被保留，否则置为 0.0
### 返回值
无返回值，计算结果直接写入输出张量 out 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- 输入张量 `input` 的最后一个维度必须是偶数
- 输出张量 `out` 的最后一个维度必须等于 `input` 最后一个维度的一半
- 支持的数据类型：float16, bfloat16, float32
- 内存布局要求：输入张量通常建议是连续存储的，以获得最佳内存访问性能
### 调用示例
```Python
import torch
import random
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
# 维度设置
BATCH_SIZE = 16
SEQ_LEN = 128
HIDDEN_SIZE = 1024  # d
INPUT_DIM = HIDDEN_SIZE * 2  # 2 * d
THRESHOLD = 0.05
# 初始化环境
torch.manual_seed(SEED)
random.seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
# input shape: [BATCH_SIZE, SEQ_LEN, 2 * HIDDEN_SIZE]
input_tensor = torch.randn(BATCH_SIZE, SEQ_LEN, INPUT_DIM, dtype=DTYPE)
# out shape: [BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE]
output = torch.empty(BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE, dtype=DTYPE)
# ================= 算子执行 =================
print(f"Running fatrelu_and_mul...")
print(f"Input: {input_tensor.shape}, Output: {output.shape}, Threshold: {THRESHOLD}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 假设绑定在 mcoplib._C 下
torch.ops._C.fatrelu_and_mul(
    output,
    input_tensor,
    THRESHOLD
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
# ================= 结果验证 (可选) =================
# 模拟 PyTorch 计算进行对比
x, y = input_tensor.chunk(2, dim=-1)
expected = torch.where(x > THRESHOLD, x, torch.tensor(0.0, dtype=DTYPE)) * y
diff = (output - expected).abs().max()
print(f"Max Diff: {diff.item():.6f}")
print(f"Output Mean: {output.mean().item():.4f}")
```
## 44. swigluoai_and_mul
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def swigluoai_and_mul(
    out: torch.Tensor,
    input: torch.Tensor,
    alpha: float = 1.702,
    limit: float = 7.0
) -> None:
    pass
```
### 功能描述
`swigluoai_and_mul` 算子实现了一种变体的 SwiGLU 激活函数，结合了特定的截断（Clamping）和缩放逻辑。该算子通常用于特定的深度学习模型（如 OpenAI 的某些模型架构）中的前馈神经网络层。它将输入张量在最后一个维度上分割为两部分（Gate 和 Up），分别进行处理后相乘。
- 计算逻辑：
    输入张量 input 的最后一个维度大小为 $2d$ ，算子将其分割为两个维度为 $d$ 的部分： $x_{gate}$ 和 $x_{up}$ 。
    1. 分割输入：

$$
        x_{gate} = \text{input}[\dots, 0:: 2] \quad (\text{偶数索引})
$$



$$
        x_{up} = \text{input}[\dots, 1:: 2] \quad (\text{奇数索引})
$$

    2. 截断处理 (Clamping)：
        对 $x_{gate}$ 进行上限截断，对 $x_{up}$ 进行双向截断。

$$
        \tilde{x}_{gate} = \min (x_{gate}, \text{limit})
$$



$$
        \tilde{x}_{up} = \text{clamp}(x_{up}, -\text{limit}, \text{limit})
$$

    3. 激活与组合：
        计算带缩放参数 $\alpha$ 的 Swish 激活值，并与调整后的 $x_{up}$ 相乘。

$$
        \text{glu} = \tilde{x}_{gate} \cdot \sigma (\tilde{x}_{gate} \cdot \alpha)
$$



$$
        \text{out} = (\tilde{x}_{up} + 1.0) \cdot \text{glu}
$$

        其中 $\sigma (z) = \frac{1}{1 + e^{-z}}$ 是 Sigmoid 函数。
**主要功能包括：**
- 对输入进行 GLU 风格的切分（Split）。
- 对切分后的分量进行数值截断，增强数值稳定性。
- 计算参数化的 Swish 激活。
- 高效的 CUDA 内核实现，支持向量化加载和计算。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，形状为 `[..., d]`，存储计算结果
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[..., 2 * d]`，包含 Gate 和 Up 两部分数据
- **alpha** (float, 入参, 可选): Sigmoid 函数内部的缩放因子，默认值为 1.702
- **limit** (float, 入参, 可选): 截断阈值，用于限制 Gate 的上限和 Up 的绝对值，默认值为 7.0
### 返回值
无返回值，计算结果直接写入输出张量 out 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- 输入张量 `input` 的最后一个维度必须能被 2 整除
- `out` 张量的最后一个维度必须是 `input` 张量最后一个维度的一半
- 支持的数据类型：float16, bfloat16, float32
- 内存布局要求：输入张量必须是连续存储的
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.bfloat16
# 维度设置
BATCH_SIZE = 16
SEQ_LEN = 128
HIDDEN_DIM = 4096  # 输出维度 d
INPUT_DIM = HIDDEN_DIM * 2  # 输入维度 2*d
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
input_tensor = torch.randn(BATCH_SIZE, SEQ_LEN, INPUT_DIM, dtype=DTYPE)
output_tensor = torch.empty(BATCH_SIZE, SEQ_LEN, HIDDEN_DIM, dtype=DTYPE)
# 参数设置
alpha = 1.702
limit = 7.0
# ================= 算子执行 =================
print(f"Running swigluoai_and_mul...")
print(f"Input: {input_tensor.shape}, Output: {output_tensor.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 调用底层算子
torch.ops._C.swigluoai_and_mul(
    output_tensor,
    input_tensor,
    alpha,
    limit
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Mean: {output_tensor.mean().item():.4f}")
```
## 45. gelu_new
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
void gelu_new(
    torch::Tensor& out,
    torch::Tensor& input
);
```
### 功能描述
gelu_new 算子实现基于 Tanh 近似的 GeLU (Gaussian Error Linear Unit) 激活函数。该算子是 vLLM 中用于高效执行逐元素激活计算的 CUDA 内核启动器。它通过 LAUNCH_ACTIVATION_KERNEL 宏调度 gelu_new_kernel，根据输入张量计算激活后的输出。
此实现采用 "New GeLU" 近似方案，通过多项式拟合与双曲正切函数组合来替代标准的误差函数 (ERF) 实现，在保持精度的同时提高了计算效率。
- 计算公式：
    该算子实现了 GeLU 的 Tanh 近似版本：

$$
    \text{GeLU}(x) = 0.5 x \left (1 + \tanh\left[\sqrt{\frac{2}{\pi}} \left (x + 0.044715 x^3\right)\right]\right)
$$

    代码中常数 $0.79788456$ 对应于 $\sqrt{2/\pi}$ 的近似值。
    具体计算逻辑如下：

$$
    \begin{aligned} x^3 &= x \cdot x \cdot x \\ \text{inner} &= 0.79788456 \cdot (x + 0.044715 \cdot x^3) \\ \text{out} &= 0.5 \cdot x \cdot (1 + \tanh (\text{inner})) \end{aligned}
$$

- 核心特性：
    算子使用 element-wise（逐元素）方式并行处理数据。通过 activation_kernel 模板和 LAUNCH_ACTIVATION_KERNEL 宏，算子能够自动处理 CUDA 网格（Grid）和块（Block）的维度配置，并支持通过 VLLM_DISPATCH_FLOATING_TYPES 分发多种浮点数据类型。
**主要功能包括：**
- 基于 Tanh 近似的 New GeLU 实现：采用多项式拟合 ($x + 0.044715 x^3$) 结合双曲正切函数 ($\tanh$) 替代标准误差函数，在保持激活精度的同时大幅降低计算开销。
- 高效的逐元素并行计算：利用 CUDA 核心执行 Element-wise 并行处理，通过 `LAUNCH_ACTIVATION_KERNEL` 宏自动管理网格与线程块配置，实现高吞吐量的激活运算。
- 多精度数据类型动态分发：借助 `VLLM_DISPATCH_FLOATING_TYPES` 机制，原生支持 FP16、BF16 和 FP32 数据类型，灵活适配不同混合精度模型的推理需求。
- 精确的数学常数定义：内置 $\sqrt{2/\pi}$ 的高精度近似值 ($0.79788456$)，严格遵循 GeLU 理论公式进行前向计算，保证数值输出的稳定性与准确性。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，形状与输入张量 `input` 相同，存储激活计算结果
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[..., d]` 或任意维度的张量
### 返回值
无返回值，计算结果直接写入输出张量 out 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- 输入张量 `input` 和输出张量 `out` 的形状必须一致
- 支持的数据类型：float16, bfloat16, float32（依赖于 `VLLM_DISPATCH_FLOATING_TYPES` 的支持范围）
- 内存布局要求：张量数据在内存中应是连续的，以便内核能够正确地通过线性索引访问
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16 # 或 torch.bfloat16, torch.float32
# 维度设置
BATCH_SIZE = 16
SEQ_LEN = 128
HIDDEN_DIM = 1024
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
input_tensor = torch.randn(BATCH_SIZE, SEQ_LEN, HIDDEN_DIM, dtype=DTYPE)
output_tensor = torch.empty_like(input_tensor)
# ================= 算子执行 =================
print(f"Running gelu_new...")
print(f"Input shape: {input_tensor.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 调用底层 C++ 绑定的接口
torch.ops._C.gelu_new(
    output_tensor,
    input_tensor
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Mean: {output_tensor.mean().item():.4f}")
```
## 46. gelu_fast
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
void gelu_fast(
    torch::Tensor& out,
    torch::Tensor& input
);
```
### 功能描述
gelu_fast 算子实现高斯误差线性单元（Gaussian Error Linear Unit, GELU）激活函数的快速近似版本。该算子是 vLLM 中用于神经网络激活层的核心 CUDA 内核之一，采用元素级（Element-wise）并行计算方式。
该实现采用了基于 tanh 函数的近似公式（通常被称为 GeLU Tanh 或 GeLU Fast），相比于基于标准误差函数（erf）的精确实现，它在保持极高精度的前提下提供了更好的计算性能。该近似方法被广泛应用于 BERT、GPT 等 Transformer 架构的大语言模型中。
- 计算公式：
    使用如下近似公式进行计算：

$$
    \text{GELU}(x) = 0.5x \left ( 1 + \tanh \left[ \sqrt{\frac{2}{\pi}} \left ( x + 0.044715 x^3 \right) \right] \right)
$$

    其中：
- $x$ 是输入张量中的元素
- $\sqrt{2/\pi} \approx 0.79788456$
- $0.044715$ 是用于拟合误差函数的常数系数
**主要功能包括：**
- 对输入张量进行元素级的 GELU 激活计算。
- 利用 CUDA 架构进行高度并行的浮点运算。
- 支持多种浮点数据类型（FP16, BF16, FP32），通过 `VLLM_DISPATCH_FLOATING_TYPES` 宏进行自动分发。
- 直接在 GPU 上操作，无需数据回传主机。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，形状与 `input` 相同，存储激活计算结果
- **input** (torch.Tensor, 入参): 输入张量，可以是任意形状的张量
### 返回值
无返回值，计算结果直接写入输出张量 out 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- `out` 张量必须预先分配，且形状必须与 `input` 张量完全一致
- 支持的数据类型：float16, bfloat16, float32
- 内存布局要求：输入张量通常建议是连续存储的（Contiguous），以获得最佳内存访问性能
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16 # 或 torch.bfloat16, torch.float32
# 维度设置
BATCH_SIZE = 4
SEQ_LEN = 128
HIDDEN_DIM = 768
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
input_tensor = torch.randn(BATCH_SIZE, SEQ_LEN, HIDDEN_DIM, dtype=DTYPE)
output_tensor = torch.empty_like(input_tensor)
# ================= 算子执行 =================
print(f"Running gelu_fast...")
print(f"Input shape: {input_tensor.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 调用 C++ 扩展绑定的接口
torch.ops._C.gelu_fast(
    output_tensor,
    input_tensor
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Mean: {output_tensor.mean().item():.4f}")
# 验证计算结果（与 PyTorch 原生 GELU tanh 模式对比）
ref_output = torch.nn.functional.gelu(input_tensor, approximate='tanh')
diff = (output_tensor - ref_output).abs().max()
print(f"Max difference from torch.nn.functional.gelu(tanh): {diff.item():.6e}")
```
## 47. gelu_quick
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
void gelu_quick(
    torch::Tensor& out,
    torch::Tensor& input
);
```
### 功能描述
gelu_quick 算子实现了高斯误差线性单元（GELU）的一种快速近似计算版本。该算子是 vLLM 中用于神经网络激活层的 CUDA 内核启动器。它通过调用 gelu_quick_kernel，对输入张量进行逐元素（Element-wise）计算。
此实现采用 Sigmoid 函数近似 GELU，相比标准的误差函数（erf）实现或 Tanh 近似实现，该版本计算速度更快，但精度略低。适用于对计算性能要求较高且对精度略微不敏感的场景。
- 计算公式：
    使用 Sigmoid 函数进行近似，系数为 1.702：

$$
    \text{GELU}_{\text{quick}}(x) = x \cdot \sigma (1.702 \cdot x) = \frac{x}{1 + e^{-1.702x}}
$$

    其中：
- $x$ 是输入元素
- $1.702$ 是经验系数，用于匹配标准正态分布累积分布函数
**主要功能包括：**
- 对输入张量进行逐元素的快速 GELU 激活计算。
- 利用 CUDA 模板 `activation_kernel` 进行并行加速。
- 支持多种浮点数据类型（通过 `VLLM_DISPATCH_FLOATING_TYPES` 分发），通常包括 float16, bfloat16, float32。
- 自动处理 CUDA 流和设备守卫（Device Guard）。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，形状与 `input` 相同，存储激活计算结果
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[..., d]`，包含需要激活的数据
### 返回值
无返回值，计算结果直接写入输出张量 out 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- `out` 和 `input` 张量的形状（Shape）必须完全一致
- `out` 和 `input` 张量的数据类型必须一致且为浮点类型（如 half, bfloat16, float）
- 内存布局要求：支持标准布局，内核通过线性索引访问
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.bfloat16
# 维度设置
BATCH_SIZE = 8
SEQ_LEN = 128
HIDDEN_SIZE = 4096
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 创建输入 Tensor
input_tensor = torch.randn(BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE, dtype=DTYPE)
# 创建输出 Tensor (需与输入形状一致)
output_tensor = torch.empty_like(input_tensor)
# ================= 算子执行 =================
print(f"Running gelu_quick...")
print(f"Input shape: {input_tensor.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 调用 C++ 扩展接口
torch.ops._C.gelu_quick(
    output_tensor,
    input_tensor
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Input Mean: {input_tensor.mean().item():.4f}")
print(f"Output Mean: {output_tensor.mean().item():.4f}")
```
## 48. fused_add_rms_norm
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def fused_add_rms_norm(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float
) -> None:
    pass
```
### 功能描述
fused_add_rms_norm 算子实现了残差连接相加与 Root Mean Square Layer Normalization (RMS Norm) 的融合操作。该算子是 vLLM 及现代 Transformer 架构中用于加速层归一化计算的关键组件。它将输入的特征张量与残差张量相加，更新残差，并对相加后的结果进行 RMS 归一化。
此实现针对 GPU 内存延迟进行了优化，特别是在处理 FP16/BF16 数据类型时，通过向量化读写（Vectorized Load/Store）减少全局内存访问次数。算子内部使用 cub:: BlockReduce 进行高效的并行归约计算。
- 计算逻辑与公式：
    算子按顺序执行以下步骤：
    1. 残差相加（Residual Add）：
        将输入 input 与残差 residual 相加，结果作为新的去归一化激活值。同时更新 residual 张量以存储此中间结果（用于后续的反向传播或推理中的跳跃连接）。

$$
        x_{\text{new}} = x_{\text{input}} + x_{\text{residual}}
$$



$$
        \text{residual} \leftarrow x_{\text{new}}
$$

    2. RMS 归一化（RMS Norm）：
        计算 $x_{\text{new}}$ 的均方根，并进行归一化和缩放。

$$
        \text{RMS}(x) = \sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2 + \epsilon}
$$



$$
        \bar{x}_i = \frac{x_i}{\text{RMS}(x)}
$$



$$
        y_i = \bar{x}_i \cdot w_i
$$



$$
        \text{input} \leftarrow y
$$

        其中：
- $x$ 是 hidden_size 维度的输入向量
- $w$ 是权重向量 (`weight`)
- $\epsilon$ 是防止除零的小常数 (`epsilon`)
- $n$ 是 `hidden_size`
**主要功能包括：**
- 算子融合：将 Add 和 RMS Norm 两个操作融合为一个 CUDA Kernel，减少显存读写带宽占用和内核启动开销。
- 原地更新（In-place Update）：直接修改传入的 `input` 张量存储归一化结果，修改 `residual` 张量存储相加后的非归一化结果。
- 向量化优化：针对 `float16` 和 `bfloat16` 类型，当数据地址对齐（16 字节）且维度满足条件时，自动启用 8 元素宽度的向量化加载和存储（128 位），大幅提升内存吞吐量。
- 通用性支持：对于不满足向量化条件的场景或 float32 类型，回退到通用的 CUDA 实现，确保功能正确性。
- 高并发设计：根据 `num_tokens` 动态调整 Block Size（256 或 1024），在处理长序列或大 Batch 时最大化 SM 占用率。
### 参数说明
- **input** (torch.Tensor, 入参/出参): 输入张量，形状为 `[..., hidden_size]`。计算开始时作为当前层的激活输入，计算结束后存储归一化后的结果
- **residual** (torch.Tensor, 入参/出参): 残差张量，形状为 `[..., hidden_size]`。计算开始时作为前一层的残差，计算结束后存储 `input + residual` 的结果
- **weight** (torch.Tensor, 入参): 归一化权重（Scale/Gamma），形状为 `[hidden_size]`
- **epsilon** (float, 入参): 数值稳定性常数，防止分母为 0
### 返回值
无返回值，计算结果原地更新至 `input` 和 `residual` 张量中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- `input`、`residual` 和 `weight` 的数据类型必须一致
- `residual` 和 `weight` 必须在内存中连续存储 (`is_contiguous`)
- `input` 和 `residual` 的形状必须一致
- 为了触发高性能向量化路径，建议 `hidden_size` 为 8 的倍数，且张量首地址满足 16 字节对齐
- 支持的数据类型：float16, bfloat16, float32
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
SEED = 42
DEVICE = "cuda"
DTYPE = torch.float16 # 推荐使用 fp16 或 bf16 以触发向量化优化
BATCH_SIZE = 4
SEQ_LEN = 1024
HIDDEN_SIZE = 4096
EPSILON = 1e-5
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 创建输入 Tensor
input_tensor = torch.randn(BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE, dtype=DTYPE)
residual_tensor = torch.randn(BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE, dtype=DTYPE)
weight = torch.ones(HIDDEN_SIZE, dtype=DTYPE)
# 确保张量连续，以满足算子约束
if not input_tensor.is_contiguous():
    input_tensor = input_tensor.contiguous()
if not residual_tensor.is_contiguous():
    residual_tensor = residual_tensor.contiguous()
if not weight.is_contiguous():
    weight = weight.contiguous()
# 打印原始值用于对比（可选）
print(f"Input Mean (Pre): {input_tensor.mean().item():.4f}")
print(f"Residual Mean (Pre): {residual_tensor.mean().item():.4f}")
# ================= 算子执行 =================
print(f"Running fused_add_rms_norm...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 注意：这是一个 In-place 操作
torch.ops._C.fused_add_rms_norm(
    input_tensor,
    residual_tensor,
    weight,
    EPSILON
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Input Mean (Post - Normalized): {input_tensor.mean().item():.4f}")
print(f"Residual Mean (Post - Summed): {residual_tensor.mean().item():.4f}")
# 验证基本性质 (RMS Norm 输出的 RMS 应接近 1，如果 weight 全为 1)
rms_value = torch.sqrt(input_tensor.pow(2).mean(dim=-1) + EPSILON)
print(f"Output RMS mean (should be approx 1.0): {rms_value.mean().item():.4f}")
```
## 49. apply_repetition_penalties_
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def apply_repetition_penalties_(
    logits: torch.Tensor,
    prompt_mask: torch.Tensor,
    output_mask: torch.Tensor,
    repetition_penalties: torch.Tensor
) -> None:
    pass
```
### 功能描述
apply_repetition_penalties_ 算子实现对 logits 的重复惩罚（Repetition Penalty）机制。该算子是 vLLM 推理采样阶段的关键组件，用于根据序列中已出现的 token（包括输入的 prompt 和已生成的 output）对当前的 logits 分数进行惩罚，从而降低模型重复生成相同内容的概率。
该算子通过自定义 CUDA 内核 apply_repetition_penalties_kernel 并行执行，支持对批次内的每个序列独立应用不同的惩罚系数。操作直接在 logits 张量上进行原地（in-place）修改。
- 计算逻辑：
    对于序列 $i$ 中的第 $j$ 个词表词汇，算子首先检查其是否在历史序列中出现过。判定依据是 prompt_mask 或 output_mask 在对应位置是否为真。如果该词汇已出现，则根据 logits 的正负情况应用惩罚系数 $p_i$ ：

$$
    \text{logits}_{i, j} = \begin{cases} \frac{\text{logits}_{i, j}}{p_i} & \text{if } \text{logits}_{i, j} > 0 \\ \text{logits}_{i, j} \times p_i & \text{if } \text{logits}_{i, j} \le 0 \end{cases}
$$

    其中：
- $\text{logits}_{i, j}$ 是第 $i$ 个序列中第 $j$ 个 token 的原始分数
- $p_i$ 是第 $i$ 个序列对应的重复惩罚系数 (`repetition_penalties`)
- 惩罚通常设置 $p_i > 1.0$ 。对于正数 logit，除以 $p_i$ 使其变小（概率降低）；对于负数 logit，乘以 $p_i$ 使其更小（负得更多，概率降低）。
**主要功能包括：**
- 高效的 CUDA 并行计算，每个线程块处理一个序列及一部分词表 tile，极大提升处理大词表（Vocab Size）时的吞吐量。
- 支持 Prompt 阶段和 Decoding 阶段的混合掩码检查，通过 `prompt_mask` 和 `output_mask` 共同决定是否惩罚。
- 原地修改 logits，避免额外的内存分配和拷贝开销。
- 能够处理批次中不同序列长度和不同惩罚系数的动态情况。
### 参数说明
- **logits** (torch.Tensor, 入参/出参): 输入的 logits 张量，将被原地修改。形状为 `[num_seqs, vocab_size]`
- **prompt_mask** (torch.Tensor, 入参): 提示词掩码，标记 prompt 中出现过的 token。形状为 `[num_seqs, vocab_size]`，类型通常为 bool 或 int
- **output_mask** (torch.Tensor, 入参): 输出掩码，标记生成过程中出现过的 token。形状为 `[num_seqs, vocab_size]`，类型通常为 bool 或 int
- **repetition_penalties** (torch.Tensor, 入参): 每个序列的重复惩罚系数。形状为 `[num_seqs]`，类型需与 logits 保持一致
### 返回值
无返回值，计算结果直接更新在输入张量 logits 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- 所有输入张量必须是内存连续的（Contiguous）
- `logits`、`prompt_mask` 和 `output_mask` 的维度 `[num_seqs, vocab_size]` 必须严格匹配
- `repetition_penalties` 的维度必须为 `[num_seqs]`
- `num_seqs` 必须大于 0
- 支持的数据类型：float16, bfloat16, float32
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
# 维度设置
NUM_SEQS = 4
VOCAB_SIZE = 32000
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Logits
logits = torch.randn(NUM_SEQS, VOCAB_SIZE, dtype=DTYPE)
# 2. 创建 Masks (模拟部分 token 已出现)
# 随机生成 mask，约 10% 的 token 被标记为已出现
prompt_mask = torch.rand(NUM_SEQS, VOCAB_SIZE, device=DEVICE) > 0.9
output_mask = torch.rand(NUM_SEQS, VOCAB_SIZE, device=DEVICE) > 0.9
# 3. 创建惩罚系数
# 设置惩罚系数为 1.2
repetition_penalties = torch.full((NUM_SEQS,), 1.2, dtype=DTYPE)
# ================= 算子执行 =================
print(f"Running apply_repetition_penalties_...")
print(f"Logits shape: {logits.shape}")
print(f"Sample logit before (Sequence 0, Token 100): {logits[0, 100].item():.4f}")
print(f"Is repeated: {prompt_mask[0, 100] or output_mask[0, 100]}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 注意：Mask 需要确保是 contiguous 的，通常在传入前处理
if not prompt_mask.is_contiguous():
    prompt_mask = prompt_mask.contiguous()
if not output_mask.is_contiguous():
    output_mask = output_mask.contiguous()
torch.ops._C.apply_repetition_penalties_(
    logits,
    prompt_mask,
    output_mask,
    repetition_penalties
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Sample logit after (Sequence 0, Token 100): {logits[0, 100].item():.4f}")
```
## 50. rms_norm_static_fp8_quant
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def rms_norm_static_fp8_quant(
    out: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float
) -> None:
    pass
```
### 功能描述
rms_norm_static_fp8_quant 算子实现融合了静态 FP8 量化的均方根层归一化（RMSNorm）。该算子通常用于大模型推理阶段，旨在将层归一化（Layer Normalization）与后续的激活值量化操作融合，减少内存访问次数并提升计算吞吐量。
此实现直接读取输入张量，计算其均方根（RMS），应用归一化和权重缩放，然后利用给定的静态缩放因子（scale）将结果量化为 FP8 格式并存入输出张量。
- 计算公式：
    首先计算输入向量 $x$ 的均方根：

$$
    \text{RMS}(x) = \sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}
$$

    然后进行归一化并乘以权重 $w$ ：

$$
    y_i = \frac{x_i}{\text{RMS}(x)} \cdot w_i
$$

    最后进行静态 FP8 量化：

$$
    \text{out}_i = \text{scaled\\_fp8\\_conversion}(y_i, \text{scale}^{-1})
$$

    其中：
- $x \in \mathbb{R}^{N \times D}$ 是输入张量 (`input`)
- $w \in \mathbb{R}^{D}$ 是权重张量 (`weight`)
- $d$ 是隐藏层维度 (`hidden_size`)
- $\epsilon$ 是数值稳定性常数 (`epsilon`)
- $\text{scale}$ 是量化缩放因子，张量形状为 `[1]`
- $\text{scaled\\_fp8\\_conversion}$ 表示将浮点数转换为 FP8 格式的操作
**主要功能包括：**
- 高效计算 RMSNorm，核心算法通过 `BlockReduce` 优化方差规约求和。
- 融合了 FP8 量化操作，直接输出量化后的张量，避免了中间 FP16/BF16 结果的显存回写。
- 使用向量化读写（Vectorized Operations）优化内存带宽利用率。
- 支持 FP16 和 BF16 输入类型，输出为 FP8 类型。
- 针对不同的隐藏层维度（hidden_size）和对齐方式，自动分发到最优的向量化内核实现。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，FP8 类型，形状为 `[..., hidden_size]`，存储归一化并量化后的结果
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[..., hidden_size]`
- **weight** (torch.Tensor, 入参): 归一化权重（gamma），形状为 `[hidden_size]`
- **scale** (torch.Tensor, 入参): 静态量化缩放因子，形状为 `[1]`，包含一个浮点数值
- **epsilon** (float, 入参): 用于数值稳定性的极小值，防止除零错误
### 返回值
无返回值，计算结果直接写入输出张量 out 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- 输出张量 `out` 必须是内存连续的（Contiguous）
- `input` 和 `weight` 的数据类型必须一致（通常为 FP16 或 BF16）
- `scale` 必须是一个包含单个浮点数的 Tensor
- 算子内部会根据 `input` 的数据类型和 `out` 的 FP8 具体类型（如 E4M3 或 E5M2）进行模板分发
- 针对大 Token 数场景（`num_tokens`），算子会自动调整 Grid 和 Block 大小以优化 SM 占用率
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
FP8_DTYPE = torch.float8_e4m3fn  # 假设环境支持该 FP8 类型，或者使用 uint8 代替
# 维度设置
BATCH_SIZE = 16
SEQ_LEN = 512
HIDDEN_SIZE = 4096
EPSILON = 1e-6
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
input_tensor = torch.randn(BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE, dtype=DTYPE)
weight = torch.ones(HIDDEN_SIZE, dtype=DTYPE)
scale = torch.tensor([1.0], dtype=torch.float32)
# 2. 准备输出 Tensor (FP8)
# 注意：输出形状需与输入一致
out = torch.empty_like(input_tensor, dtype=FP8_DTYPE)
# ================= 算子执行 =================
print(f"Running rms_norm_static_fp8_quant...")
print(f"Input: {input_tensor.shape}, Type: {input_tensor.dtype}")
print(f"Output: {out.shape}, Type: {out.dtype}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.rms_norm_static_fp8_quant(
    out,
    input_tensor,
    weight,
    scale,
    EPSILON
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
# 简单验证输出不全为0
print(f"Output non-zero count: {out.count_nonzero().item()}")
```
## 51. fused_add_rms_norm_static_fp8_quant
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def fused_add_rms_norm_static_fp8_quant(
    out: torch.Tensor,
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float
) -> None:
    pass
```
### 功能描述
fused_add_rms_norm_static_fp8_quant 算子实现了融合的残差相加（Residual Add）、RMS 归一化（Root Mean Square Layer Normalization）以及静态 FP8 量化功能。
该算子旨在优化 Transformer 类模型中常见的 "Add + RMSNorm" 结构，并直接输出量化后的 FP8 数据，从而减少内存读写带宽占用并加速后续计算。算子首先将输入张量 input 与残差张量 residual 相加，更新 residual，然后对相加后的结果进行 RMS 归一化，最后利用给定的静态缩放因子 scale 将结果量化为 FP8 格式写入 out。
- 计算公式：
    1. 残差更新 (Residual Add):

$$
        x_{sum} = input + residual
$$

        同时更新显存中的 residual 张量： $residual \leftarrow x_{sum}$
    2. RMS 归一化 (RMS Normalization):

$$
        y = \frac{x_{sum}}{\sqrt{\frac{1}{n} \sum_{i=1}^{n} x_{sum, i}^2 + \epsilon}} \times weight
$$

        其中 $n$ 是隐藏层维度 (hidden_size)， $\epsilon$ 是防止除零的微小常数。
    3. 静态 FP8 量化 (Static FP8 Quantization):

$$
        out = \text{cast\\_to\\_fp8}\left (y \times \frac{1}{scale}\right)
$$

        此处使用给定的静态 scale 对归一化后的结果进行缩放，并转换为 FP8 数据类型。
**主要功能包括：**
- 算子融合：将元素级相加、归一化统计量计算、元素级乘法和类型转换融合在单个 CUDA 内核中执行，显著降低显存访问延迟。
- 原地更新：直接在显存中更新 `residual` 张量，避免了中间显存分配。
- 向量化读取：针对满足对齐条件（16 字节对齐）和特定维度（hidden_size 可被 8 整除）的输入，利用 CUDA 的向量化加载指令（如 `ld.global.v4` 等）提升内存带宽利用率。
- FP8 支持：直接生成 FP8 格式的输出张量，支持后续的 FP8 矩阵乘法（GEMM）操作。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，存储量化后的 FP8 数据，形状为 `[..., hidden_size]`。
- **input** (torch.Tensor, 入参): 输入张量，通常为上一层的输出，形状为 `[..., hidden_size]`。
- **residual** (torch.Tensor, 入参/出参): 残差张量，形状与 `input` 相同。算子会读取该张量并原地更新相加后的结果。
- **weight** (torch.Tensor, 入参): RMS 归一化的权重（Gamma），形状为 `[hidden_size]`。
- **scale** (torch.Tensor, 入参): 静态量化缩放因子，标量张量（包含 1 个 float 元素），用于将归一化后的结果缩放到 FP8 表示范围。
- **epsilon** (float, 入参): 归一化计算中的数值稳定常数。
### 返回值
无返回值，计算结果直接写入输出张量 `out` 中，并原地更新 `residual`。
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上。
- `out` 和 `residual` 张量必须在内存中连续存储 (`is_contiguous`)。
- `input`、`residual` 和 `weight` 的数据类型必须一致（通常为 Float16 或 BFloat16）。
- `out` 的数据类型应为 FP8 类型（如 `torch.float8_e4m3fn` 或 `torch.float8_e5m2`）。
- 输入张量的最后一维大小必须等于 `hidden_size`。
### 调用示例
```Python
import torch
import mcoplib._C 
# 配置参数
SEED = 42
DEVICE = "cuda"
DTYPE = torch.bfloat16
HIDDEN_SIZE = 4096
NUM_TOKENS = 128
EPSILON = 1e-6
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 创建输入数据
input_tensor = torch.randn(NUM_TOKENS, HIDDEN_SIZE, dtype=DTYPE)
residual_tensor = torch.randn(NUM_TOKENS, HIDDEN_SIZE, dtype=DTYPE)
weight = torch.ones(HIDDEN_SIZE, dtype=DTYPE)
# 创建 FP8 输出张量 (模拟 FP8 类型，具体取决于 PyTorch 版本支持)
# 假设使用 E4M3 格式
out_tensor = torch.empty(NUM_TOKENS, HIDDEN_SIZE, dtype=torch.float8_e4m3fn)
# 量化 Scale (标量)
scale = torch.tensor([1.0], dtype=torch.float32)
# ================= 算子执行 =================
print(f"Running fused_add_rms_norm_static_fp8_quant...")
print(f"Input: {input_tensor.shape}, Residual: {residual_tensor.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 注意：residual_tensor 会被原地修改
torch.ops._C.fused_add_rms_norm_static_fp8_quant(
    out_tensor,
    input_tensor,
    residual_tensor,
    weight,
    scale,
    EPSILON
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output type: {out_tensor.dtype}")
print(f"Output shape: {out_tensor.shape}")
```
## 52. batched_rotary_embedding
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def batched_rotary_embedding(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    rot_dim: int,
    cos_sin_cache_offsets: torch.Tensor
) -> None:
    pass
```
### 功能描述
batched_rotary_embedding 算子用于对查询（Query）和键（Key）张量应用批量旋转位置编码（Batched Rotary Positional Embeddings）。该算子是 vLLM 中处理多 LoRA 或多模态场景下的核心 CUDA 内核，它允许不同的 token 根据 cos_sin_cache_offsets 索引到 cos_sin_cache 的不同区域，从而灵活地支持异构的位置编码检索。
算子在原地（In-place）修改输入张量，支持 GPT-NeoX 和 GPT-J 两种主流的旋转策略。
- 计算公式：
    对于特征向量中的每一对元素 $(x, y)$ ，根据其对应的旋转角度 $\theta$ ，旋转后的值 $(x', y')$ 计算如下：

$$
    \begin{pmatrix} x' \\ y' \end{pmatrix} = \begin{pmatrix} \cos \theta & -\sin \theta \\ \sin \theta & \cos \theta \end{pmatrix} \begin{pmatrix} x \\ y \end{pmatrix}
$$

- 缓存检索机制：
    不同于普通 RoPE，该算子引入了 cos_sin_cache_offsets。对于第 $i$ 个 token，其位置为 pos，对应的旋转参数（cos/sin）在缓存中的地址计算如下：

$$
    \text{cache\\_ptr} = \text{cos\\_sin\\_cache} + (\text{cos\\_sin\\_cache\\_offsets}[i] + \text{positions}[i]) \times \text{rot\\_dim}
$$

    这使得批次中的不同序列可以使用缓存中不同的段。
- 旋转维度配对策略（根据 `is_neox` 参数）：
- GPT-NeoX 模式 (is_neox=True)：
        将特征维度分为前半部分和后半部分进行配对。对于偏移量 $j$ ，配对索引为 $j$ 和 $j + D/2$ （其中 $D$ 为旋转维度 rot_dim）。

$$
        \text{Pair: } (v[j], v[j + D/2])
$$

- GPT-J 模式 (is_neox=False)：
        将相邻的两个元素进行配对。对于偏移量 $j$ ，配对索引为 $2j$ 和 $2j+1$ 。

$$
        \text{Pair: } (v[2j], v[2j+1])
$$

**主要功能包括：**
- 支持批量处理不同偏移量的位置编码缓存读取，适用于复杂服务场景。
- 高效的 CUDA 内核实现，每个线程块处理一个 token，原地修改 Query 和 Key。
- 支持 Query 和 Key 具有不同数量的头（如 GQA/MQA 场景）。
- 支持 `positions` 和 `cos_sin_cache_offsets` 为 1D（扁平化 tokens）或 2D（[batch, seq]）格式。
- 自动处理张量步长（Stride），支持非连续内存布局。
- 兼容多种浮点数据类型（通过 `VLLM_DISPATCH_FLOATING_TYPES` 分发）。
### 参数说明
- **positions** (torch.Tensor, 入参): 位置索引张量，形状为 `[batch_size, seq_len]` 或 `[num_tokens]`
- **query** (torch.Tensor, 入参/出参): 查询张量，计算后会被原地修改。形状支持 `[batch_size, seq_len, num_heads * head_size]` 或其扁平化/解包变体
- **key** (torch.Tensor, 入参/出参): 键张量，计算后会被原地修改。形状逻辑同 query，支持 GQA/MQA
- **head_size** (int, 入参): 注意力头的维度大小
- **cos_sin_cache** (torch.Tensor, 入参): 预计算的 RoPE 缓存，形状为 `[max_position, rot_dim]` 或等效的扁平结构
- **is_neox** (bool, 入参): 标志位，True 表示使用 GPT-NeoX 风格，False 表示使用 GPT-J 风格
- **rot_dim** (int, 入参): 实际参与旋转的维度大小（通常等于 head_size 或其一部分）
- **cos_sin_cache_offsets** (torch.Tensor, 入参): 缓存偏移量张量，形状与 `positions` 相同，用于指示每个 token 在 cos_sin_cache 中的起始偏移
### 返回值
无返回值，计算结果直接原地更新到 query 和 key 张量中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- `positions` 和 `cos_sin_cache_offsets` 的元素数量必须一致，且等于 `query` 和 `key` 中的 token 总数
- `rot_dim` 必须是偶数，且 `cos_sin_cache` 的第二维必须能容纳 `rot_dim`
- `query` 的头数必须是 `key` 头数的整数倍
- 支持的数据类型：float16, bfloat16, float32
- 算子内部会根据 token 索引自动计算 query 和 key 的内存偏移，要求输入张量步长信息正确
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.bfloat16
# 维度设置
BATCH_SIZE = 2
SEQ_LEN = 128
NUM_HEADS = 32
NUM_KV_HEADS = 32
HEAD_SIZE = 128
ROT_DIM = 128
MAX_POS = 4096
IS_NEOX = True
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
num_tokens = BATCH_SIZE * SEQ_LEN
positions = torch.arange(SEQ_LEN, device=DEVICE).repeat(BATCH_SIZE, 1)
# Query 和 Key
query = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_HEADS, HEAD_SIZE, dtype=DTYPE)
key = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_KV_HEADS, HEAD_SIZE, dtype=DTYPE)
# Cos/Sin Cache 和 Offsets
# 假设所有 sequences 使用相同的 cache 区域，offsets 设为 0
cos_sin_cache = torch.randn(MAX_POS, ROT_DIM, dtype=DTYPE)
cos_sin_cache_offsets = torch.zeros_like(positions, dtype=torch.int64)
# ================= 算子执行 =================
print(f"Running batched_rotary_embedding...")
print(f"Query: {query.shape}, Key: {key.shape}, Rot Dim: {ROT_DIM}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.batched_rotary_embedding(
    positions,
    query,
    key,
    HEAD_SIZE,
    cos_sin_cache,
    IS_NEOX,
    ROT_DIM,
    cos_sin_cache_offsets
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Query Output Mean: {query.mean().item():.4f}")
```
## 53. awq_gemm
### 支持的产品型号
- Metax C500/C550
### 接口原型
```Python
def awq_gemm(
    input: torch.Tensor,
    kernel: torch.Tensor,
    scaling_factors: torch.Tensor,
    zeros: torch.Tensor,
    split_k_iters: int,
    temp_space: torch.Tensor,
    dtype_bf16: bool
) -> torch.Tensor:
    pass
```
### 功能描述
`awq_gemm` 算子实现基于 AWQ (Activation-aware Weight Quantization) 的高效矩阵乘法。该算子是 vLLM 中用于加速量化模型推理的核心 CUDA 内核启动器。它接收激活值（输入）、量化后的权重（内核）、缩放因子和零点，通过 `vllm::awq::launch_gemm` 接口在计算过程中动态反量化权重并执行矩阵乘法运算。此实现支持 Split-K 策略，通过 `split_k_iters` 和 `_temp_space` 参数允许将计算分解为多个部分并行执行，最后归约结果，从而在不同负载下优化性能。它原生支持 FP16 和 BF16 数据类型的输入与计算。
- 计算公式： AWQ 矩阵乘法执行以下计算：
    Y=X⋅WT
    其中权重矩阵 W 由量化参数重建：
    Wij​=(Wijpacked​−Zg​)⋅Sg​
    其中：
- X 是输入激活张量 (`input`)
- Wpacked 是压缩存储的整数权重 (`kernel`)
- Zg​ 是对应分组的零点 (`zeros`)
- Sg​ 是对应分组的缩放因子 (`scaling_factors`)
- g 是基于 `group_size` 计算的组索引，通常 g=⌊j/group_size⌋
- 动态反量化与计算： 算子在 GPU 内核中融合了反量化和 GEMM 操作。它不显式存储完整的 W 矩阵，而是直接从 `kernel` 读取压缩的 4-bit 权重数据，结合 `scaling_factors` 和 `zeros` 将其恢复为 FP16/BF16 精度，并立即与输入 `input` 进行乘法累加运算。
- 精度与类型支持： 算子通过 `dtype_bf16` 参数动态选择计算精度。
- 当 `dtype_bf16=True` 时，使用 `__maca_bfloat16` 类型进行计算。
- 当 `dtype_bf16=False` 时，使用 `half` (FP16) 类型进行计算。
**主要功能包括：**
- 实现 AWQ 算法的量化矩阵乘法，支持 4-bit 权重压缩。
- 支持 Split-K 并行策略，利用临时缓冲区 `temp_space` 提升大矩阵乘法的并行度。
- 自动计算 `group_size`（组大小），基于输入通道数和缩放因子尺寸推断。
- 支持多种混合精度模式（BF16/FP16），适配不同的模型精度需求。
- 输出张量根据 `kernel` 的维度自动创建，无需外部预分配输出内存。
### 参数说明
- **input** (torch.Tensor, 入参): 输入激活张量，形状通常为 `[num_in_feats, num_in_channels]`
- **kernel** (torch.Tensor, 入参): 量化权重张量，存储压缩后的权重数据
- **scaling_factors** (torch.Tensor, 入参): 反量化缩放因子，形状与权重分组对应
- **zeros** (torch.Tensor, 入参): 反量化零点张量，形状与权重分组对应，通常为压缩存储的整数
- **split_k_iters** (int, 入参): Split-K 迭代次数，控制 GEMM 的并行切分粒度
- **temp_space** (torch.Tensor, 入参): 临时缓冲区，用于 Split-K 计算时的中间结果存储
- **dtype_bf16** (bool, 入参): 数据类型标志，`True` 表示使用 BFloat16，`False` 表示使用 Float16
### 返回值
返回计算结果张量 (torch.Tensor)，形状为 `[num_in_feats, num_out_channels]`
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- 输入 `input` 的数据类型必须与 `dtype_bf16` 指示的精度一致
- `kernel`、`scaling_factors` 和 `zeros` 的维度必须满足 AWQ 的打包格式要求
- `group_size` 必须由 `num_in_channels / scaling_factors.size (0)` 正确整除
- `temp_space` 的大小必须足够容纳 Split-K 的中间结果（如果 `split_k_iters > 1`）
- 内存布局要求：输入张量通常建议是连续存储的
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
DEVICE = "cuda"
DTYPE = torch.float16
# 维度设置
M = 16      # num_in_feats
K = 4096    # num_in_channels
N = 4096    # num_out_channels
GROUP_SIZE = 128
PACK_FACTOR = 8  # 假设 4-bit 权重 packed 到 int32 (32/4=8)
# 初始化环境
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
# Input features
input_feats = torch.randn(M, K, dtype=DTYPE)
# Quantized Weights (模拟 packed data)
# Kernel layout dependency usually [N, K // PACK_FACTOR] or [K, N // PACK_FACTOR]
# 这里假设 shape 符合算子内部推导 num_out_channels = kernel.size(0)
kernel = torch.randint(0, 2**31, (N, K // PACK_FACTOR), dtype=torch.int32)
# Scaling factors
scaling_factors = torch.randn(K // GROUP_SIZE, N, dtype=DTYPE)
# Zeros (模拟 packed zeros)
zeros = torch.randint(0, 2**31, (K // GROUP_SIZE, N // PACK_FACTOR), dtype=torch.int32)
# Split-K 临时空间
split_k_iters = 1
temp_space = torch.empty(M * N * split_k_iters, dtype=torch.float32)
# 类型标志
is_bf16 = (DTYPE == torch.bfloat16)
# ================= 算子执行 =================
print(f"Running awq_gemm...")
print(f"Input: {input_feats.shape}, Kernel: {kernel.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 调用 C++ 扩展绑定的接口
output = torch.ops._C.awq_gemm(
    input_feats,
    kernel,
    scaling_factors,
    zeros,
    split_k_iters,
    temp_space,
    is_bf16
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Shape: {output.shape}")
print(f"Output Mean: {output.mean().item():.4f}")
```
## 54. awq_dequantize
### 支持的产品型号
- Metax C500/C550
### 接口原型
```Python
def awq_dequantize(
    _kernel: torch.Tensor,
    _scaling_factors: torch.Tensor,
    _zeros: torch.Tensor,
    split_k_iters: int,
    thx: int,
    thy: int
) -> torch.Tensor:
    pass
```
### 功能描述
awq_dequantize 算子用于实现 AWQ (Activation-aware Weight Quantization) 算法中的反量化过程。该算子是 vLLM 等大模型推理框架中用于权重恢复或调试分析的核心工具。它将经过 4-bit 量化并打包存储的权重张量，结合缩放因子（Scaling Factors）和零点（Zeros），还原为 float16 精度的高精度权重。
此实现利用 CUDA 内核 dequantize_weights 并行地对打包的 int32 数据进行解包、反量化计算，支持按组（Group）量化策略，能够高效地处理大语言模型的权重矩阵。
- 计算公式：
    反量化过程遵循标准的线性量化公式：

$$
    W = (W_{int} - Z) \times S
$$

    其中：
- $W \in \mathbb{R}^{IC \times OC}$ 是输出的解量化权重 (`_de_kernel`)
- $W_{int}$ 是从 `_kernel` 中解包出的 4-bit 整数权重
- $Z$ 是从 `_zeros` 中解包出的 4-bit 零点
- $S$ 是缩放因子 (`_scaling_factors`)
- $IC$ 是输入通道数 (Input Channels)
- $OC$ 是输出通道数 (Output Channels)
- 权重打包与布局：
- 权重 (`_kernel`): 存储为 `int32` 类型。每个 `int32` 包含 8 个 4-bit 的权重参数。逻辑形状为 `[IC, OC]`，物理存储形状为 `[IC, OC / 8]`。
- 零点 (`_zeros`): 同样存储为 `int32` 类型，采用与权重相同的打包方式。形状受组大小 $G$ 影响，为 `[IC / G, OC / 8]`。
- 缩放因子 (`_scaling_factors`): 存储为 `float16` 类型，未打包。形状为 `[IC / G, OC]`。
**主要功能包括：**
- 将 4-bit Packed Int32 格式的量化权重解包并转换为 FP16 格式。
- 应用零点偏移（Zero Point）和缩放因子（Scale）进行数值恢复。
- 支持分组量化（Groupwise Quantization），通过 $G = IC / \text{scales.size}(0)$ 自动推导组大小。
- 允许通过 `thx` 和 `thy` 参数自定义 CUDA kernel 的线程块配置，以适应不同的硬件特性（若设为 0 则使用默认启发式配置）。
### 参数说明
- `_kernel` (torch.Tensor, 入参): 量化的权重张量，数据类型为 `int32`。形状为 `[in_c, qout_c]`，其中 `qout_c = out_c / 8`。
- `_scaling_factors` (torch.Tensor, 入参): 缩放因子张量，数据类型通常为 `float16`。形状为 `[in_c / G, out_c]`，其中 $G$ 为量化组大小。
- `_zeros` (torch.Tensor, 入参): 零点张量，数据类型为 `int32`。形状为 `[in_c / G, qout_c]`。
- split_k_iters (int, 入参): Split-K 迭代次数。在此反量化算子中主要作为接口预留参数，实际核心计算逻辑主要依赖权重维度，但在部分上下文可能用于控制流。
- thx (int, 入参): CUDA 线程块在 X 维度（对应输出通道方向）的大小。若为 0，则自动根据 `qout_c` 设定。
- thy (int, 入参): CUDA 线程块在 Y 维度（对应输入通道方向）的大小。若为 0，则自动根据 `in_c` 设定。
### 返回值
返回反量化后的权重张量，类型与 `_scaling_factors` 相同（通常为 `float16`），形状为 `[in_c, out_c]`。
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上。
- `out_c` 必须是 8 的倍数（因为使用 int32 打包 8 个 4-bit 权重）。
- `in_c` 必须能被组大小 $G$ 整除。
- `_zeros` 的维度必须与 `_scaling_factors` 在组维度上匹配，在通道维度上与 `_kernel` 匹配。
- 仅支持 4-bit 量化权重的解包。
### 调用示例
```Python
import torch
import random
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
# 维度设置
IN_C = 128
OUT_C = 64
GROUP_SIZE = 64
SPLIT_K_ITERS = 0
THX = 0
THY = 0
# 初始化环境
torch.manual_seed(SEED)
random.seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
num_groups = IN_C // GROUP_SIZE
qout_c = OUT_C // 8
kernel = torch.randint(-2000000000, 2000000000, (IN_C, qout_c), dtype=torch.int32)
scaling_factors = torch.randn(num_groups, OUT_C, dtype=DTYPE)
zeros = torch.randint(-2000000000, 2000000000, (num_groups, qout_c), dtype=torch.int32)
# ================= 算子执行 =================
print(f"Running awq_dequantize...")
print(f"Kernel: {kernel.shape}, Scales: {scaling_factors.shape}, Zeros: {zeros.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
output = torch.ops._C.awq_dequantize(
    kernel,
    scaling_factors,
    zeros,
    SPLIT_K_ITERS,
    THX,
    THY
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Mean: {output.mean().item():.4f}")
```
## 55. awq_to_gptq_4bit
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
torch::Tensor awq_to_gptq_4bit(torch::Tensor qweight);
```
### 功能描述
`awq_to_gptq_4bit` 算子用于将 AWQ（Activation-aware Weight Quantization）格式的 4-bit 量化权重转换为 GPTQ（Marlin）格式。该算子是 vLLM 中用于权重重排和格式转换的核心工具，旨在适配 Marlin Kernel 的计算需求。它通过 CUDA 内核重新打包权重数据，使其符合 Marlin GEMM 的内存布局要求，从而加速推理过程。
此实现通过重新计算输出维度并调用特定的 CUDA 核函数 `awq_to_gptq_4bit_kernel`，将原本按 AWQ 格式排列的权重数据转换为紧凑的 Marlin 格式。
- 维度计算与转换逻辑：
    算子首先解析输入张量 qweight 的维度，并根据 Marlin 的打包比率（PACK_RATIO）计算输出张量的形状。

$$
    \text{num\\_in\\_channels} = \text{qweight.size}(0)
$$



$$
    \text{num\\_out\\_channels} = \text{qweight.size}(1) \times 8
$$

    为了适应 Marlin 的内存布局，输出张量的维度 compact_n 和 compact_output_k 计算如下（其中 $R$ 为 PACK_RATIO_4BITS）：

$$
    \text{compact\\_n} = \frac{\text{num\\_out\\_channels} + R - 1}{R}
$$



$$
    \text{compact\\_output\\_k} = \frac{\text{num\\_in\\_channels} + R - 1}{R}
$$

- 网格与块配置：
    算子使用固定的 block_size = 256。
    计算总的 tile 数量：

$$
    \text{tile\\_all\\_num} = \text{compact\\_n} \times \text{compact\\_output\\_k}
$$

    计算 CUDA 网格大小：

$$
    \text{grid\\_size} = \frac{\text{tile\\_all\\_num} + 255}{256}
$$

**主要功能包括：**
- 解析 AWQ 格式的输入权重维度。
- 计算转换后的 GPTQ/Marlin 格式所需的紧凑维度。
- 在 CUDA 设备上分配全零的输出张量。
- 启动 CUDA 内核，并行地将数据从 AWQ 布局重排为 GPTQ Marlin 布局。
### 参数说明
- **qweight** (torch.Tensor, 入参): 输入的 AWQ 量化权重张量。通常为 `int32` 类型，形状为 `[num_in_channels, num_out_channels / 8]`。数据存储在 CUDA 设备上。
### 返回值
- **out** (torch.Tensor): 转换后的 GPTQ 格式权重张量。形状为 `[num_out_channels, compact_output_k]`，数据类型与输入 `qweight` 相同，存储在 CUDA 设备上。
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上。
- 输入 `qweight` 必须是连续存储的。
- 算子内部假设打包比率（PACK_RATIO_4BITS）固定，这通常取决于底层 Marlin 实现（例如 32/4-bit = 8 或其他特定硬件配置）。
- `block_size` 固定为 256。
- 输出张量的第一维是 `num_out_channels`，这意味着在转换过程中发生了逻辑上的转置或重排。
### 调用示例
```Python
import torch
import torch.nn as nn
# 配置参数
SEED = 0
DEVICE = "cuda"
# 维度设置
# 假设 in_channels=128, out_channels=256
# AWQ 4-bit 打包通常将 8 个 4-bit 元素打包进一个 int32
# 因此 qweight 的第二维是 out_channels / 8 = 32
NUM_IN_CHANNELS = 128
NUM_OUT_CHANNELS = 256
PACK_FACTOR = 8 
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 qweight Tensor (模拟 AWQ 格式权重)
qweight = torch.randint(
    low=0, 
    high=2**31-1, 
    size=(NUM_IN_CHANNELS, NUM_OUT_CHANNELS // PACK_FACTOR), 
    dtype=torch.int32,
    device=DEVICE
)
print(f"Running awq_to_gptq_4bit...")
print(f"Input qweight shape: {qweight.shape}")
# ================= 算子执行 =================
if torch.cuda.is_available():
    torch.cuda.synchronize()
output = torch.ops._C.awq_to_gptq_4bit(qweight)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output shape: {output.shape}")
```
## 56. cutlass_moe_mm_gemm_kernel_m_w8a8
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
int64_t cutlass_moe_mm_gemm_kernel_m_w8a8(
    int64_t num_valid_tokens,
    int64_t N,
    int64_t K,
    int64_t group
);
```
### 功能描述
cutlass_moe_mm_gemm_kernel_m_w8a8 算子是一个用于混合专家模型（MoE）的高效 GEMM（通用矩阵乘法）计算接口。该函数作为封装层，内部保持调用 cutlass_moe_mm_gemm_kernel_m_w8a8_sm75，旨在利用 CUTLASS 库在 GPU 上执行优化的 INT8 矩阵乘法并输出 BFloat16 结果。
此算子通过 mctlassMoeGemm 模板类配置了特定的数据类型和布局，实现了针对大语言模型推理场景的低精度高性能计算。
- 计算公式：

$$
    C = \text{convert}_{\text{BF16}}(A \times B)
$$

    其中：
- $A$ 是输入矩阵（激活值），数据类型为 `int8_t`，布局为 `RowMajor`。
- $B$ 是权重矩阵，数据类型为 `int8_t`，布局为 `ColumnMajor`。
- $C$ 是输出矩阵，数据类型为 `maca_bfloat16`，布局为 `RowMajor`。
- 内部累加计算使用 `float` 类型。
- 核心执行逻辑：
    1. 问题规模定义：根据输入的 `num_valid_tokens` (M)、`N`、`K` 和 `group` 构建 `BatchedGemmCoord` 对象。
    2. 内核选择：调用 `gemm_kernel_selector` 根据问题规模、计算类型、布局类型等参数选择最合适的 GEMM 内核配置。
    3. 分块计算：通过 `get_gemm_kernel_tile` 获取内核的切片（Tile）大小。
    4. 状态检查：验证所选内核是否支持当前配置（`GEMM_NOT_SUPPORTED`），若不支持则返回错误状态。
    5. 返回值：执行成功后，返回内核配置中的 M 维度大小 (`kernel_size.m()`)。
**主要功能包括：**
- 混合精度计算：支持 INT8 输入（权重和激活）与 BFloat16 输出，兼顾显存效率与数值范围。
- MoE 支持：通过 `group` 参数支持分组 GEMM 操作，适用于 MoE 结构中的专家并行计算。
- 自动调优：内部集成 `mctlass` 的内核选择机制，自动匹配最佳计算瓦片配置。
- SM80 架构优化：虽然函数名后缀为 `_sm75`，但内部配置使用了 `ArchTag = mctlass::arch::Sm80`，针对安培架构及兼容硬件进行了优化。
### 参数说明
- **num_valid_tokens** (int64_t, 入参): 有效 Token 数量，对应 GEMM 运算的 M 维度
- **N** (int64_t, 入参): 输出特征维度，对应 GEMM 运算的 N 维度
- **K** (int64_t, 入参): 输入特征维度，对应 GEMM 运算的 K 维度
- **group** (int64_t, 入参): 组数量，用于 MoE 场景下的 Expert 数量或 Batch 分组
### 返回值
- **int64_t**: 成功时返回所选内核的 M 维度切片大小 (`kernel_size.m()`)；若初始化或执行失败（如状态不为 `kSuccess`），则返回 -1。
### 约束与调用
- 输入张量数据类型必须为 `int8_t`，输出张量必须为 `maca_bfloat16`。
- A 矩阵（激活）必须是行主序（RowMajor）。
- B 矩阵（权重）必须是列主序（ColumnMajor）。
- 必须在支持 SM80 或兼容指令集的 GPU 设备上运行。
- `mctlass` 上下文必须正确初始化，且 `gemm_kernel_selector` 能找到匹配的内核。
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
# 维度设置
NUM_VALID_TOKENS = 1024  # M
N_DIM = 4096             # N
K_DIM = 2048             # K
GROUP_SIZE = 8           # Group
# ================= 算子执行 =================
print(f"Running cutlass_moe_mm_gemm_kernel_m_w8a8...")
print(f"M: {NUM_VALID_TOKENS}, N: {N_DIM}, K: {K_DIM}, Group: {GROUP_SIZE}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 调用 C++ 扩展接口
# 注意：该接口直接返回内核配置的 M 维度大小，不涉及 Tensor 传递，主要用于内核选择或预计算
kernel_m_size = torch.ops._C.cutlass_moe_mm_gemm_kernel_m_w8a8(
    NUM_VALID_TOKENS,
    N_DIM,
    K_DIM,
    GROUP_SIZE
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
if kernel_m_size == -1:
    print("执行失败：不支持的配置或内核错误。")
else:
    print("执行成功。")
    print(f"Kernel M Size: {kernel_m_size}")
```
## 57. cutlass_moe_mm_w8a8
### 支持的产品型号
- Metax C500/C550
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
## 58. cutlass_moe_bf16_mm
### 支持的产品型号
- Metax C500/C550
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
## 59. cutlass_scaled_mm
### 支持的产品型号
- Metax C500/C550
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
## 60. cutlass_scaled_mm_azp
### 支持的产品型号
- Metax C500/C550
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