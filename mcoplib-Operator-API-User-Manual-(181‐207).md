## 186. per_token_cast_to_fp8
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def per_token_cast_to_fp8(
    out: torch.Tensor,
    scale: torch.Tensor,
    input: torch.Tensor
) -> None
```
### 功能描述
per_token_cast_to_fp8 算子实现了按 Token（行）进行的动态 FP8 量化转换。该算子首先计算输入张量每一行（Token 维度）元素的绝对最大值（abs_max），根据 FP8 (E4M3) 的表示范围计算出对应的缩放因子（scale），然后将输入数据缩放并原地或异地转换为 FP8 格式。这种逐 Token 量化的方式能有效保留异常值信息，减少量化误差，提高 FP8 推理时的精度。
- 计算公式：
  首先逐 token 计算缩放因子（将输入缩放到 FP8 动态范围内）：

$$
  \text{scale}[i] = \frac{\max_{j \in [0, \text{dim}-1]} \left| \text{input}[i, j] \right|}{\text{max\\_fp8}}
$$

  （注： $\text{max\\_fp8}$ 为目标 FP8 格式的最大可表示正值，如 E4M3 格式对应 $65504.0$ ，E5M2 格式对应 $57344.0$ ）
  再逐元素执行缩放与 FP8 量化：

$$
  \text{out}[i, j] = \text{quantize}_{\text{fp8}} \left( \frac{\text{input}[i, j]}{\text{scale}[i]} \right)
$$

  其中 $\text{quantize}_{\text{fp8}}(\cdot)$ 是将浮点值映射为目标 FP8 格式（E4M3/E5M2）的量化操作。
  其中元素的线性索引与二维位置的映射关系为：

$$
  n = i \times \text{stride} + j
$$

  各变量的维度与含义：
- $\text{input} \in \mathbb{T}^{\text{num\\_tokens} \times \text{dim}}$ ：输入张量，数据类型为 $\mathbb{T}$ （如 fp16/fp32），每行对应一个 token 的特征
- $\text{out} \in \text{FP8}^{\text{num\\_tokens} \times \text{dim}}$ ：输出张量，数据类型为 FP8（E4M3/E5M2），维度与 $\text{input}$ 一致
- $\text{scale} \in \mathbb{R}^{\text{num\\_tokens}}$ ：逐 token 的缩放因子张量，每个元素对应一个 token 的缩放系数
- $\text{num\\_tokens}$ ：输入张量的 token 数量（行数）
- $\text{dim}$ ：每个 token 的特征维度（列数）
- $\text{max\\_fp8}$ ：目标 FP8 格式的最大可表示正值（由 FP8 子类型决定）
- $\text{stride}$ ：输入/输出张量的内存步长（每行元素的实际内存间隔，满足 $\text{stride} \geq \text{dim}$ 以保证内存对齐）
- $i$ ：token 的行索引，范围为 $0 \leq i < \text{num\\_tokens}$
- $j$ ：token 的特征列索引，范围为 $0 \leq j < \text{dim}$
- $n$ ：张量元素的线性索引，范围为 $0 \leq n < \text{num\\_elems}$ （ $\text{num\\_elems} = \text{num\\_tokens} \times \text{stride}$ ）
### 参数说明
- **out** (torch.Tensor, 出参): 转换后的 FP8 张量，类型为 torch.float8_e4m3fn
- **scale** (torch.Tensor, 出参): 存储每一行计算得出的缩放因子张量，通常为 torch.float32 类型
- **input** (torch.Tensor, 入参): 待转换的输入张量，通常为 bfloat16 类型
### 返回值
无返回值，计算结果直接写入 out 和 scale 张量中
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- input、scale 和 out 张量必须是内存连续的（contiguous）
- 输入张量的最后一维（hidden_size）必须是 128 的整数倍
- 算子内部采用 FP8 E4M3 标准，缩放因子计算逻辑中包含针对 448.0（E4M3 最大可表示值）的归一化处理
- 支持的数据类型：输入目前仅支持 bfloat16，输出支持 float8_e4m3fn
### 调用示例
```python
import torch
# 1. 基础配置
device = "cuda"  # 环境中可能是 MACA 设备，但 PyTorch 接口通常映射为 cuda
num_tokens = 8
hidden_size = 512  # 必须是 128 的倍数
dtype_in = torch.bfloat16
dtype_out = torch.float8_e4m3fn  # 对应源码中的 maca_fp8_e4m3
# 2. 准备张量
# 输入张量 (BF16)
input_tensor = torch.randn(num_tokens, hidden_size, dtype=dtype_in, device=device)
# 输出张量 (FP8) - 必须是连续的 (contiguous)
out_tensor = torch.empty(num_tokens, hidden_size, dtype=dtype_out, device=device)
# Scale 张量 (FP32) 
# 源码逻辑：每 128 个元素计算一个 scale
# 因此 scale 长度为 总元素量 / 128
scale_size = (num_tokens * hidden_size) // 128
scale_tensor = torch.empty(scale_size, dtype=torch.float32, device=device)
# 3. 调用算子
import mcoplib.sgl_kernel
print("="*40)
print(f"Input shape:  {input_tensor.shape} ({input_tensor.dtype})")
print(f"Output shape: {out_tensor.shape} ({out_tensor.dtype})")
print(f"Scale shape:  {scale_tensor.shape} ({scale_tensor.dtype})")
print("-" * 40)
try:
    # 算子注册签名: (out, scale, input)
    torch.ops.sgl_kernel.per_token_cast_to_fp8(out_tensor, scale_tensor, input_tensor)
    print("Execution Status: SUCCESS")
    # 打印部分结果
    print(f"Scale snippet: {scale_tensor[:4].tolist()}")
except Exception as e:
    print(f"Execution Status: FAILED")
    print(f"Error Detail: {e}")
print("="*40)
```
## 201. CalSumOp
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
template<typename T, typename D>
void CalSumOp(
    const T* __restrict input,
    const unsigned char* __restrict mask,
    D* __restrict dst,
    int width,
    int height,
    int stride,
    cudaStream_t stream
);
```
### 功能描述
CalSumOp 是基于 CUDA 并行实现的**带掩码筛选的张量求和算子**。该算子先通过`unsigned char`类型的 mask 筛选输入张量中的有效元素，再对有效元素进行求和计算，最终将结果写入输出张量。同时利用`cudaStream_t`管理异步执行，减少内存访问开销，提升计算效率，适用于需要按掩码过滤后求和的张量处理场景（如特征筛选后的聚合计算）。
- 计算公式：

$$
  \text{dst}[0] = \sum_{i=0}^{\text{height}-1} \sum_{j=0}^{\text{width}-1} \left( \text{input}[i \times \text{stride} + j] \times \mathbb{I}\{\text{mask}[i \times \text{stride} + j] \neq 0\} \right)
$$

  其中：
- $\text{input} \in \mathbb{R}^{\text{height} \times \text{width}}$ 是二维输入张量（实际内存布局由 stride 决定，支持非连续存储）
- $\text{mask} \in \{0, 1\}^{\text{height} \times \text{width}}$ 是二进制掩码张量，与 input 的维度和内存布局完全对齐
- $\text{dst} \in \mathbb{R}^1$ 是标量输出张量，唯一元素存储掩码筛选后的求和结果
- $\text{width} \in \mathbb{N}^+$ 是输入张量的宽度维度（列数），表示每行的元素数量
- $\text{height} \in \mathbb{N}^+$ 是输入张量的高度维度（行数），表示张量的总行数
- $\text{stride} \in \mathbb{N}^+$ 是输入/掩码张量的内存步长，即相邻行首元素的内存偏移量（以元素个数为单位）
- $\mathbb{I}\{\cdot\}$ 是指示函数，满足 $\mathbb{I}\{P\}=1$ （当条件 $P$ 为真）， $\mathbb{I}\{P\}=0$ （当条件 $P$ 为假）
- $i \times \text{stride} + j$ 是张量中位置 $(i,j)$ 对应的一维内存偏移索引（ $i$ 为行索引， $j$ 为列索引）
  CUDA 并行计算的线程映射规则：

$$
  \text{global\\_tid} = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}
$$



$$
  i = \lfloor \text{global\\_tid} / \text{width} \rfloor, \quad j = \text{global\\_tid} \bmod \text{width}
$$



$$
  \text{partial\\_sum}[\text{global\\_tid}] = \text{input}[i \times \text{stride} + j] \times \mathbb{I}\{\text{mask}[i \times \text{stride} + j] \neq 0\}
$$



$$
  \text{dst}[0] = \text{blockReduceSum}(\text{partial\\_sum}, \text{stream})
$$

  其中：
- $\text{global\\_tid} \in \mathbb{N}$ 是 CUDA 线程的全局唯一索引
- $\text{blockIdx.x} \in \mathbb{N}$ 是 CUDA 线程块的一维索引
- $\text{blockDim.x} \in \mathbb{N}^+$ 是每个 CUDA 线程块的线程数量
- $\text{threadIdx.x} \in \mathbb{N}$ 是线程块内的线程索引
- $\text{partial\\_sum}$ 是线程级局部求和缓存张量
- $\text{blockReduceSum}(\cdot, \cdot)$ 是 CUDA 块级归约求和函数，基于指定的`stream`异步执行全局求和
### 参数说明
- **input** (const T* __restrict, 入参): 输入张量（模板类型 T），存储待求和的原始数据。
- **mask** (const unsigned char* __restrict, 入参): 掩码张量，通过元素值标记`input`中参与求和的有效元素（通常非 0 为有效）。
- **dst** (D* __restrict, 出参): 输出张量（模板类型 D），存储掩码筛选后的求和结果。
- **width** (int, 入参): 输入张量的宽度维度，用于确定维度范围。
- **height** (int, 入参): 输入张量的高度维度，用于确定维度范围。
- **stride** (int, 入参): 输入张量的步长，用于计算元素的内存偏移地址。
- **stream** (cudaStream_t, 入参): CUDA 流，用于管理算子的异步执行流程。
### 约束与调用
- 所有张量（`input`/`mask`/`dst`）必须存储在 CUDA 设备内存中。
- 支持的模板类型：`T`（输入类型）包括`char`、`short`、`float`等；`D`（输出类型）包括`double`等（以实际模板实例化为准）。
- `mask`的元素类型固定为`unsigned char`，有效元素的标记规则需与业务逻辑一致。
- `width`/`height`/`stride`的取值需匹配输入张量的实际维度布局，避免内存越界。
- 需依赖 CUDA 运行时环境，支持 CUDA 流操作及并行核函数执行。
### 调用示例
```C++
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"
#include "calsum.h"  
// 封装CUDA错误检查宏（避免隐藏bug）
#define CHECK_CUDA_ERR(err) \
    do { \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                      << " at line " << __LINE__ << std::endl; \
            exit(1); \
        } \
    } while (0)
int main() {
    // 1. 定义输入参数（示例：3x2的矩阵，连续存储，stride=宽度）
    const int width = 2;     // 每行元素个数
    const int height = 3;    // 总行数
    const int stride = width;// 行步长（连续存储时等于width）
    const int num_elems = stride * height; // 总元素数（内存维度）
    // 2. 构造Host端输入数据
    // input: [1,2, 3,4, 5,6] → 3行2列的矩阵
    std::vector<float> input_h = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    // mask: [1,0, 1,1, 0,1] → 仅标记部分元素参与求和
    std::vector<unsigned char> mask_h = {1, 0, 1, 1, 0, 1};
    std::vector<double> dst_h(1, 0.0); // 输出为标量（仅1个元素）
    // 3. 分配Device端内存（带错误检查）
    float* input_d = nullptr;
    unsigned char* mask_d = nullptr;
    double* dst_d = nullptr;
    CHECK_CUDA_ERR(cudaMalloc(&input_d, num_elems * sizeof(float)));
    CHECK_CUDA_ERR(cudaMalloc(&mask_d, num_elems * sizeof(unsigned char)));
    CHECK_CUDA_ERR(cudaMalloc(&dst_d, dst_h.size() * sizeof(double)));
    // 4. Host → Device 拷贝数据（带错误检查）
    CHECK_CUDA_ERR(cudaMemcpy(input_d, input_h.data(), num_elems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERR(cudaMemcpy(mask_d, mask_h.data(), num_elems * sizeof(unsigned char), cudaMemcpyHostToDevice));
    // 初始化输出显存为0（可选，确保初始值干净）
    CHECK_CUDA_ERR(cudaMemset(dst_d, 0, dst_h.size() * sizeof(double)));
    // 5. 调用CalSumOp<float, double>算子（指定输入float，输出double，使用默认流）
    CalSumOp<float, double>(
        input_d,
        mask_d,
        dst_d,
        width,
        height,
        stride,
        (cudaStream_t)0  // 使用CUDA默认流
    );
    // 等待CUDA核函数执行完成（必须加，避免结果未计算完成就读取）
    CHECK_CUDA_ERR(cudaDeviceSynchronize());
    // 6. Device → Host 拷贝结果（带错误检查）
    CHECK_CUDA_ERR(cudaMemcpy(dst_h.data(), dst_d, dst_h.size() * sizeof(double), cudaMemcpyDeviceToHost));
    // 7. 验证结果（预期求和：1 + 3 + 4 + 6 = 14）
    std::cout << "CalSumOp<float, double> 运算结果：" << std::endl;
    std::cout << "掩码筛选后的求和值 = " << dst_h[0] << std::endl;
    // 8. 释放Device内存
    cudaFree(input_d);
    cudaFree(mask_d);
    cudaFree(dst_d);
    return 0;
}
```
## 202. CountNoZeroOp
### 支持的产品型号
- - Metax C500/C550/C588/C600
### 接口原型
```cpp
template<typename T, typename D>
void CountNoZeroOp(
    const T* __restrict input,
    const unsigned char* __restrict mask,
    D* __restrict dst,
    int width,
    int height,
    int stride,
    cudaStream_t stream
);
```
### 功能描述
CountNoZeroOp 算子实现了输入张量中非零元素的并行统计功能，支持结合掩码（mask）筛选特定位置后统计对应区域的非零元素数量。算子通过双版本 CUDA 核函数（带 mask/不带 mask）、共享内存缓存、线程同步与归约等优化手段，减少全局内存访问开销，提升并行计算效率，适用于张量有效元素计数的场景。
- 计算公式：

$$
  \text{count}_{\text{non-zero}} = \sum_{i=0}^{\text{height}-1} \sum_{j=0}^{\text{width}-1} \mathbb{I}\left( \text{input}[i \times \text{stride} + j] \neq 0 \right)
$$

  若启用掩码（mask）筛选统计区域，计算公式为：

$$
  \text{count}_{\text{non-zero}}^{\text{masked}} = \sum_{i=0}^{\text{height}-1} \sum_{j=0}^{\text{width}-1} \mathbb{I}\left( \text{mask}[i \times \text{stride} + j] = 1 \land \text{input}[i \times \text{stride} + j] \neq 0 \right)
$$

  其中：
- $\mathbb{I}(\cdot)$ 是指示函数，满足条件时取值为 $1$ ，否则为 $0$
- $\text{input}[i \times \text{stride} + j] \in \mathbb{T}$ 是输入张量在 $(i,j)$ 位置的元素， $\mathbb{T}$ 为支持的数值类型（int、short、float、double、unsigned char 等）
- $\text{mask}[i \times \text{stride} + j] \in \{0,1\}$ 是掩码张量在 $(i,j)$ 位置的元素， $1$ 表示统计该位置， $0$ 表示跳过
- $\text{count}_{\text{non-zero}} \in \mathbb{D}$ 是无掩码时的非零元素总数， $\mathbb{D}$ 为整数类型（如 int32、int64）
- $\text{count}_{\text{non-zero}}^{\text{masked}} \in \mathbb{D}$ 是带掩码时的非零元素总数
- $\text{height} \in \mathbb{N}^+$ 是输入张量的高度维度大小
- $\text{width} \in \mathbb{N}^+$ 是输入张量的宽度维度大小
- $\text{stride} \in \mathbb{N}^+$ 是输入张量的内存步长（单行列数对应的内存偏移量，满足 $\text{stride} \geq \text{width}$ ）
  并行计算时，算子将二维统计任务拆分到线程块/线程中，单线程负责的子区域计数归约公式为：

$$
  \text{count}_{\text{thread}} = \sum_{(i,j) \in \Omega_{\text{thread}}} \mathbb{I}\left( \text{cond}(i,j) \right)
$$



$$
  \text{count}_{\text{non-zero}} = \sum_{\text{thread} \in \text{all\\_threads}} \text{count}_{\text{thread}}
$$

  其中：
- $\Omega_{\text{thread}}$ 是单个线程负责统计的 $(i,j)$ 位置集合
- $\text{cond}(i,j)$ 是统计条件（无掩码时为 $\text{input}[i \times \text{stride} + j] \neq 0$ ，带掩码时为 $\text{mask}[i \times \text{stride} + j] = 1 \land \text{input}[i \times \text{stride} + j] \neq 0$ ）
- $\text{count}_{\text{thread}} \in \mathbb{D}$ 是单个线程统计得到的子区域非零元素数
### 参数说明
- **input** (const T* __restrict, 入参): 待统计的输入张量设备指针，存储原始数据
- **mask** (const unsigned char* __restrict, 入参): 掩码张量设备指针，用于指定需统计的元素位置（可选，未启用时执行全量非零统计）
- **dst** (D* __restrict, 出参): 输出张量设备指针，存储最终统计得到的非零元素总数
- **width** (int, 入参): 输入张量的宽度维度大小
- **height** (int, 入参): 输入张量的高度维度大小
- **stride** (int, 入参): 输入张量的内存步长（单行列数对应的内存偏移量）
- **stream** (cudaStream_t, 入参): CUDA 异步流，用于控制算子的执行流
### 返回值
无返回值，统计结果直接写入`dst`指针指向的设备存储区域
### 约束与调用
- 所有张量（input、mask、dst）必须分配在 CUDA 设备内存上
- 模板参数`T`支持的数据类型：int、short、float、double、unsigned char 等（需与输入数据类型匹配）
- 模板参数`D`需为整数类型（用于存储计数结果）
- 若使用 mask，mask 的元素数量需与 input 的统计区域维度匹配
- stride 需大于等于 width，确保张量内存布局的有效性
- 核函数线程配置需符合模板参数（如 NM_THREADS）的约束
### 调用示例
```C++
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"
#include "calsum.h"  
```
## 203. MeanStdevOp
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
template<typename T, typename D>
void MeanStdevOp(
    const T* __restrict input,
    D* __restrict mean,
    D* __restrict std,
    int width,
    int height,
    int stride,
    cudaStream_t stream
);
```
### 功能描述
MeanStdevOp 算子实现了输入张量的**均值与标准差**的 CUDA 并行计算。该算子分两步完成：
1. 对输入数据做并行求和，计算出张量的均值；
2. 基于均值计算每个元素与均值差的平方和，进一步得到标准差。
这种并行化实现减少了计算耗时，常用于数据预处理、模型特征归一化等需要统计量的场景。
- 计算公式：

$$
  \mu = \frac{1}{W \times H} \sum_{i=0}^{H-1} \sum_{j=0}^{W-1} x_{i,j}
$$



$$
  \sigma = \sqrt{\frac{1}{W \times H} \sum_{i=0}^{H-1} \sum_{j=0}^{W-1} (x_{i,j} - \mu)^2}
$$

  其中：
- $x_{i,j} \in \mathbb{R}$ 是输入张量 $\text{input}$ 中第 $i$ 行第 $j$ 列的有效元素，实际存储位置为 $\text{input}[i \times \text{stride} + j]$
- $\mu \in \mathbb{R}$ 是输入张量所有有效元素的均值，计算结果写入 $\text{mean}$ 指针指向的 CUDA 设备内存
- $\sigma \in \mathbb{R}$ 是输入张量所有有效元素的总体标准差，计算结果写入 $\text{std}$ 指针指向的 CUDA 设备内存
- $W \in \mathbb{N}^+$ 是输入张量的有效宽度（对应算子参数 $\text{width}$ ）
- $H \in \mathbb{N}^+$ 是输入张量的高度（对应算子参数 $\text{height}$ ）
- $\text{stride} \in \mathbb{N}^+$ 是输入张量的存储步长（每行实际存储的元素数，需满足 $\text{stride} \geq W$ ）
- $\mathbb{N}^+$ 表示正整数集合
  若需计算样本标准差（除以 $W \times H - 1$ ），算子可扩展为：

$$
  \sigma_{\text{sample}} = \sqrt{\frac{1}{W \times H - 1} \sum_{i=0}^{H-1} \sum_{j=0}^{W-1} (x_{i,j} - \mu)^2}
$$

  其中 $\sigma_{\text{sample}} \in \mathbb{R}$ 为样本标准差，适用于小批量数据统计场景。
### 参数说明
- **input** (const T* __restrict, 入参): 待计算统计量的设备端输入张量指针
- **mean** (D* __restrict, 出参): 存储计算结果的设备端均值指针
- **std** (D* __restrict, 出参): 存储计算结果的设备端标准差指针
- **width** (int, 入参): 输入张量的有效宽度（每行有效元素数）
- **height** (int, 入参): 输入张量的高度（行数）
- **stride** (int, 入参): 输入张量的存储步长（每行实际存储的元素数，含填充）
- **stream** (cudaStream_t, 入参): 执行计算的 CUDA 流（管理异步任务队列）
### 约束与调用
- 所有张量（input、mean、std）必须位于 CUDA 设备内存中
- 支持的数据类型：模板参数 T/D 兼容 float 等数值类型（代码包含 float 的特化实现）
- 需满足`stride ≥ width`（步长需不小于有效宽度，匹配存储布局）
- **stream**需为有效的 CUDA 流对象（可传`cudaStreamDefault`使用默认流）
### 调用示例
```C++
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"
#include "meanstdev.h"  
// 封装CUDA错误检查宏（避免隐藏bug）
#define CHECK_CUDA_ERR(err) \
    do { \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                      << " at line " << __LINE__ << std::endl; \
            exit(1); \
        } \
    } while (0)
int main() {
    // 1. 定义输入参数（2x2矩阵，连续存储无填充）
    const int width = 2;     // 有效宽度
    const int height = 2;    // 高度
    const int stride = width;// 存储步长（无填充，等于有效宽度）
    const int num_elems = stride * height; // 总存储元素数
    // 2. 构造Host端输入数据（2x2矩阵：[[1.0, 2.0], [3.0, 4.0]]）
    // 预期均值：(1+2+3+4)/4 = 2.5；预期总体标准差：sqrt(5/4) ≈ 1.11803
    std::vector<float> input_h = {1.0f, 2.0f, 3.0f, 4.0f};
    // Host端存储均值/标准差的变量
    float mean_h = 0.0f;
    float std_h = 0.0f;
    // 3. 分配Device端内存（带错误检查）
    float* input_d = nullptr;  // 输入张量设备内存
    float* mean_d = nullptr;   // 均值结果设备内存（单个值）
    float* std_d = nullptr;    // 标准差结果设备内存（单个值）
    CHECK_CUDA_ERR(cudaMalloc(&input_d, num_elems * sizeof(float)));
    CHECK_CUDA_ERR(cudaMalloc(&mean_d, sizeof(float)));
    CHECK_CUDA_ERR(cudaMalloc(&std_d, sizeof(float)));
    // 4. Host → Device 拷贝输入数据（带错误检查）
    CHECK_CUDA_ERR(cudaMemcpy(input_d, input_h.data(), num_elems * sizeof(float), cudaMemcpyHostToDevice));
    // 5. 调用MeanStdevOp算子（模板参数T=float, D=float；使用默认CUDA流）
    MeanStdevOp<float, float>(
        input_d, 
        mean_d, 
        std_d, 
        width, 
        height, 
        stride, 
        cudaStreamDefault  // 显式使用默认流，替代(0)更规范
    );
    // 等待CUDA核函数执行完成（必须加，确保结果就绪）
    CHECK_CUDA_ERR(cudaDeviceSynchronize());
    // 6. Device → Host 拷贝结果（均值+标准差）
    CHECK_CUDA_ERR(cudaMemcpy(&mean_h, mean_d, sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA_ERR(cudaMemcpy(&std_h, std_d, sizeof(float), cudaMemcpyDeviceToHost));
    // 7. 验证/打印结果
    std::cout << "MeanStdevOp<float, float> 运算结果：" << std::endl;
    std::cout << "输入矩阵：" << std::endl;
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            std::cout << input_h[i * stride + j] << " ";
        }
        std::cout << std::endl;
    }
    std::cout << "计算得到的均值：" << mean_h << "（预期：2.5）" << std::endl;
    std::cout << "计算得到的总体标准差：" << std_h << "（预期≈1.11803）" << std::endl;
    // 8. 释放Device内存
    CHECK_CUDA_ERR(cudaFree(input_d));
    CHECK_CUDA_ERR(cudaFree(mean_d));
    CHECK_CUDA_ERR(cudaFree(std_d));
    return 0;
}
```
## 204. fused_postprocess_yuv420
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```c
void fused_postprocess_yuv420(
    const float* __restrict inputData,
    uint8_t* __restrict yuv420Data,
    int width,
    int height,
    float scale,
    cudaStream_t stream
);
```
### 功能描述
fused_postprocess_yuv420 是融合式后处理算子，负责将输入的 float 类型数据转换为 YUV420 格式的图像数据。过程集成了颜色空间转换、数据缩放等步骤，通过融合操作减少内存访问次数，提升计算效率；基于 CUDA 执行，支持通过 CUDA 流实现异步计算。
- 计算公式：
  该算子实现 $float$ 类型 RGB 数据到 $uint8_t$ 类型 YUV420 格式的转换，包含数据缩放、颜色空间转换与格式排布：

$$
  R' = \text{round}(inputData_{(y,x,0)} \times scale),\ G' = \text{round}(inputData_{(y,x,1)} \times scale),\ B' = \text{round}(inputData_{(y,x,2)} \times scale)
$$



$$
  R' = \max(0, \min(255, R')),\ G' = \max(0, \min(255, G')),\ B' = \max(0, \min(255, B'))
$$



$$
  Y(x,y) = 0.299 \times R' + 0.587 \times G' + 0.114 \times B'
$$



$$
  U(x,y) = -0.147 \times R' - 0.289 \times G' + 0.436 \times B' + 128
$$



$$
  V(x,y) = 0.615 \times R' - 0.515 \times G' - 0.100 \times B' + 128
$$



$$
  \text{yuv420Data}[y \times width + x] = \text{round}(Y(x,y))
$$



$$
  \text{yuv420Data}[height \times width + (y//2) \times (width//2) + (x//2)] = \text{round}(\text{avg}_{2×2}U(x,y))
$$



$$
  \text{yuv420Data}[height \times width + \frac{height \times width}{4} + (y//2) \times (width//2) + (x//2)] = \text{round}(\text{avg}_{2×2}V(x,y))
$$

  其中：
- $inputData \in \mathbb{R}^{height \times width \times 3}$ ： $float$ 类型输入张量，存储每个像素的 $R、G、B$ 通道值（对应索引 $0、1、2$ ）
- $yuv420Data \in \mathbb{U}^{height \times width + \frac{height \times width}{2}}$ ： $uint8_t$ 类型输出张量，存储 YUV420 格式数据
- $width, height \in \mathbb{N}^+$ ：目标图像的宽度与高度
- $scale \in \mathbb{R}^+$ ：输入数据的缩放因子
- $R', G', B' \in \mathbb{N}$ ：缩放并裁剪后的 RGB 通道值，范围 $[0,255]$
- $Y(x,y), U(x,y), V(x,y) \in \mathbb{R}$ ：转换后的 YUV 分量值
- $\text{avg}_{2×2}U(x,y)$ ： $2×2$ 像素块内 $U$ 分量的均值
- $\text{avg}_{2×2}V(x,y)$ ： $2×2$ 像素块内 $V$ 分量的均值
### 参数说明
- **inputData** (const float* __restrict, 入参): 待处理的 float 类型输入张量，存储原始数据
- **yuv420Data** (uint8_t* __restrict, 出参): 输出缓冲区，存储转换后的 YUV420 格式图像数据（uint8_t 类型）
- **width** (int, 入参): 目标图像的宽度
- **height** (int, 入参): 目标图像的高度
- **scale** (float, 入参): 数据缩放因子，用于调整输入数据的数值范围
- **stream** (cudaStream_t, 入参): CUDA 流对象，指定算子异步执行的流
### 约束与调用
- 所有指针对应的内存必须位于 CUDA 设备上
- inputData 的维度需与 width、height 对应的图像数据量匹配
- 支持的输入类型：float；输出类型：uint8_t
### 调用示例
```cpp
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"
#include "process_interface.h"  
int main() {
    // 1. 定义输入参数（2x2 RGB图像，简化验证）
    const int width = 2;                 // 图像宽度
    const int height = 2;                // 图像高度
    const float scale = 255.0f;          // 缩放因子（将float[0,1]映射到uint8[0,255]）
    const int input_elems = height * width * 3;  // RGB输入元素数（2*2*3=12）
    // YUV420输出大小：Y(2*2) + U(1*1) + V(1*1) = 6字节
    const int yuv420_elems = height * width + (height/2)*(width/2) + (height/2)*(width/2);
    // 2. 构造Host端输入数据（RGB全1.0f，缩放后为255）
    std::vector<float> inputData_h(input_elems, 1.0f);  
    // 存储YUV420结果的Host数组
    std::vector<uint8_t> yuv420Data_h(yuv420_elems, 0);  
    // 3. 分配Device端内存（带错误检查）
    float* inputData_d = nullptr;
    uint8_t* yuv420Data_d = nullptr;
    CHECK_CUDA_ERR(cudaMalloc(&inputData_d, input_elems * sizeof(float)));
    CHECK_CUDA_ERR(cudaMalloc(&yuv420Data_d, yuv420_elems * sizeof(uint8_t)));
    // 4. Host → Device 拷贝数据
    CHECK_CUDA_ERR(cudaMemcpy(inputData_d, inputData_h.data(), input_elems * sizeof(float), cudaMemcpyHostToDevice));
    // 5. 创建CUDA流并调用算子
    cudaStream_t stream = nullptr;
    CHECK_CUDA_ERR(cudaStreamCreate(&stream));
    fused_postprocess_yuv420(inputData_d, yuv420Data_d, width, height, scale, stream);
    // 等待CUDA流执行完成
    CHECK_CUDA_ERR(cudaStreamSynchronize(stream));
    // 6. Device → Host 拷贝结果
    CHECK_CUDA_ERR(cudaMemcpy(yuv420Data_h.data(), yuv420Data_d, yuv420_elems * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    // 7. 验证结果（预期：Y全255，U/V均为128）
    std::cout << "fused_postprocess_yuv420 运算结果：" << std::endl;
    std::cout << "Y分量：";
    for (int i = 0; i < height*width; ++i) {
        std::cout << (int)yuv420Data_h[i] << " ";
    }
    std::cout << "\nU分量：" << (int)yuv420Data_h[height*width] << std::endl;
    std::cout << "V分量：" << (int)yuv420Data_h[height*width + 1] << std::endl;
    // 8. 释放资源
    cudaStreamDestroy(stream);
    cudaFree(inputData_d);
    cudaFree(yuv420Data_d);
    return 0;
}
```
## 205. fused_postprocess_nv12
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
void fused_postprocess_nv12(
    const float* __restrict inputData,
    uint8_t* __restrict nv12Data,
    int width,
    int height,
    float scale,
    cudaStream_t stream
);
```
### 功能描述
fused_postprocess_nv12 是融合式后处理算子，负责将输入的 float 类型数据转换为 NV12 格式的图像数据。集成了颜色空间转换、数据缩放等步骤，通过融合操作优化性能；基于 CUDA 执行，支持通过 CUDA 流实现异步计算。
- 计算公式：
  该算子实现 $float$ 类型 RGB 数据到 $uint8_t$ 类型 NV12 格式的转换，包含数据缩放、颜色空间转换与格式排布：

$$
  R' = \text{round}(inputData_{(y,x,0)} \times scale),\ G' = \text{round}(inputData_{(y,x,1)} \times scale),\ B' = \text{round}(inputData_{(y,x,2)} \times scale)
$$



$$
  R' = \max(0, \min(255, R')),\ G' = \max(0, \min(255, G')),\ B' = \max(0, \min(255, B'))
$$



$$
  Y(x,y) = 0.299 \times R' + 0.587 \times G' + 0.114 \times B'
$$



$$
  U(x,y) = -0.147 \times R' - 0.289 \times G' + 0.436 \times B' + 128
$$



$$
  V(x,y) = 0.615 \times R' - 0.515 \times G' - 0.100 \times B' + 128
$$



$$
  \text{nv12Data}[y \times width + x] = \text{round}(Y(x,y))
$$



$$
  \text{nv12Data}[height \times width + 2 \times [(y//2) \times (width//2) + (x//2)]] = \text{round}(\text{avg}_{2×2}U(x,y))
$$



$$
  \text{nv12Data}[height \times width + 2 \times [(y//2) \times (width//2) + (x//2)] + 1] = \text{round}(\text{avg}_{2×2}V(x,y))
$$

  其中：
- $inputData \in \mathbb{R}^{height \times width \times 3}$ ： $float$ 类型输入张量，存储每个像素的 $R、G、B$ 通道值（对应索引 $0、1、2$ ）
- $nv12Data \in \mathbb{U}^{height \times width + \frac{height \times width}{2}}$ ： $uint8_t$ 类型输出张量，存储 NV12 格式数据
- $width, height \in \mathbb{N}^+$ ：目标图像的宽度与高度
- $scale \in \mathbb{R}^+$ ：输入数据的缩放因子
- $R', G', B' \in \mathbb{N}$ ：缩放并裁剪后的 RGB 通道值，范围 $[0,255]$
- $Y(x,y), U(x,y), V(x,y) \in \mathbb{R}$ ：转换后的 YUV 分量值
- $\text{avg}_{2×2}U(x,y)$ ： $2×2$ 像素块内 $U$ 分量的均值
- $\text{avg}_{2×2}V(x,y)$ ： $2×2$ 像素块内 $V$ 分量的均值
### 参数说明
- **inputData** (const float* __restrict, 入参): 待处理的 float 类型输入张量，存储原始数据
- **nv12Data** (uint8_t* __restrict, 出参): 输出缓冲区，存储转换后的 NV12 格式图像数据（uint8_t 类型）
- **width** (int, 入参): 目标图像的宽度
- **height** (int, 入参): 目标图像的高度
- **scale** (float, 入参): 数据缩放因子，用于调整输入数据的数值范围
- **stream** (cudaStream_t, 入参): CUDA 流对象，指定算子异步执行的流
### 约束与调用
- 所有指针对应的内存必须位于 CUDA 设备上
- inputData 的维度需与 width、height 对应的图像数据量匹配
- 支持的输入类型：float；输出类型：uint8_t
### 调用示例
```cpp
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"
#include "process_interface.h"  
int main() {
    // 1. 定义输入参数（2x2 RGB图像，简化验证）
    const int width = 2;                 // 图像宽度
    const int height = 2;                // 图像高度
    const float scale = 255.0f;          // 缩放因子（将float[0,1]映射到uint8[0,255]）
    const int input_elems = height * width * 3;  // RGB输入元素数（2*2*3=12）
    // NV12输出大小：Y(2*2) + UV(1*1*2) = 6字节
    const int nv12_elems = height * width + (height/2)*(width/2)*2;
    // 2. 构造Host端输入数据（RGB全1.0f，缩放后为255）
    std::vector<float> inputData_h(input_elems, 1.0f);  
    // 存储NV12结果的Host数组
    std::vector<uint8_t> nv12Data_h(nv12_elems, 0);  
    // 3. 分配Device端内存（带错误检查）
    float* inputData_d = nullptr;
    uint8_t* nv12Data_d = nullptr;
    CHECK_CUDA_ERR(cudaMalloc(&inputData_d, input_elems * sizeof(float)));
    CHECK_CUDA_ERR(cudaMalloc(&nv12Data_d, nv12_elems * sizeof(uint8_t)));
    // 4. Host → Device 拷贝数据
    CHECK_CUDA_ERR(cudaMemcpy(inputData_d, inputData_h.data(), input_elems * sizeof(float), cudaMemcpyHostToDevice));
    // 5. 创建CUDA流并调用算子
    cudaStream_t stream = nullptr;
    CHECK_CUDA_ERR(cudaStreamCreate(&stream));
    fused_postprocess_nv12(inputData_d, nv12Data_d, width, height, scale, stream);
    // 等待CUDA流执行完成
    CHECK_CUDA_ERR(cudaStreamSynchronize(stream));
    // 6. Device → Host 拷贝结果
    CHECK_CUDA_ERR(cudaMemcpy(nv12Data_h.data(), nv12Data_d, nv12_elems * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    // 7. 验证结果（预期：Y全255，U=128、V=128）
    std::cout << "fused_postprocess_nv12 运算结果：" << std::endl;
    std::cout << "Y分量：";
    for (int i = 0; i < height*width; ++i) {
        std::cout << (int)nv12Data_h[i] << " ";
    }
    std::cout << "\nU分量：" << (int)nv12Data_h[height*width] << std::endl;
    std::cout << "V分量：" << (int)nv12Data_h[height*width + 1] << std::endl;
    // 8. 释放资源
    cudaStreamDestroy(stream);
    cudaFree(inputData_d);
    cudaFree(nv12Data_d);
    return 0;
}
```
## 206. fused_preprocess_yuv420
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
void fused_preprocess_yuv420(
    const uint8_t* __restrict yuv420Data,
    float* __restrict outputData,
    int width,
    int height,
    float scale,
    cudaStream_t stream
);
```
### 功能描述
fused_preprocess_yuv420 算子实现了 YUV420 格式图像数据的融合预处理操作，包含 YUV 颜色空间转换、数值归一化（偏移、范围裁剪）及缩放等步骤。通过融合多步操作降低内存访问开销，提升了图像预处理效率，适用于图像/视频类 AI 模型的输入预处理环节。
- 计算公式：

$$
  \begin{align*}
  &\text{Step 1: 提取YUV420格式Y/U/V分量} \\
  &Y(i,j) = \text{yuv420Data}[i \times \text{width} + j] \\
  &U(i,j) = \text{yuv420Data}\left[\text{width} \times \text{height} + \left\lfloor \frac{i}{2} \right\rfloor \times \frac{\text{width}}{2} + \left\lfloor \frac{j}{2} \right\rfloor\right] \\
  &V(i,j) = \text{yuv420Data}\left[\text{width} \times \text{height} \times 5/4 + \left\lfloor \frac{i}{2} \right\rfloor \times \frac{\text{width}}{2} + \left\lfloor \frac{j}{2} \right\rfloor\right] \\
  &\text{Step 2: YUV420转RGB（BT.601标准）} \\
  &R(i,j) = 1.164 \times (Y(i,j)-16) + 1.596 \times (V(i,j)-128) \\
  &G(i,j) = 1.164 \times (Y(i,j)-16) - 0.813 \times (V(i,j)-128) - 0.391 \times (U(i,j)-128) \\
  &B(i,j) = 1.164 \times (Y(i,j)-16) + 2.018 \times (U(i,j)-128) \\
  &\text{Step 3: 数值裁剪与缩放} \\
  &R_{\text{norm}}(i,j) = \text{clip}\left(R(i,j), 0, 255\right) \times \frac{\text{scale}}{255} \\
  &G_{\text{norm}}(i,j) = \text{clip}\left(G(i,j), 0, 255\right) \times \frac{\text{scale}}{255} \\
  &B_{\text{norm}}(i,j) = \text{clip}\left(B(i,j), 0, 255\right) \times \frac{\text{scale}}{255} \\
  &\text{Step 4: 输出赋值} \\
  &\text{outputData}[i \times \text{width} \times 3 + j \times 3 + c] = 
  \begin{cases}
  R_{\text{norm}}(i,j) & c=0 \\
  G_{\text{norm}}(i,j) & c=1 \\
  B_{\text{norm}}(i,j) & c=2
  \end{cases}
  \end{align*}
$$

  其中：
- $Y(i,j) \in \mathbb{Z}_{[0,255]}$ 是 YUV420 格式中位置 $(i,j)$ 的亮度分量
- $U(i,j) \in \mathbb{Z}_{[0,255]}$ 是 YUV420 格式中位置 $(i,j)$ 的蓝色色度分量（色度 U）
- $V(i,j) \in \mathbb{Z}_{[0,255]}$ 是 YUV420 格式中位置 $(i,j)$ 的红色色度分量（色度 V）
- $i \in [0, \text{height}-1]$ 是图像行索引， $j \in [0, \text{width}-1]$ 是图像列索引
- $\text{clip}(x, a, b) = \max\left(\min(x, b), a\right)$ 是数值裁剪函数，限制 $x$ 在 $[a,b]$ 范围内
- $c \in \{0,1,2\}$ 是输出通道索引（0=R、1=G、2=B）
- $\text{width} \in \mathbb{Z}_{>0}$ 是输入图像宽度， $\text{height} \in \mathbb{Z}_{>0}$ 是输入图像高度
- $\text{scale} \in \mathbb{R}$ 是输出数据的缩放系数
- $\text{yuv420Data} \in \mathbb{U8}^{(\text{width} \times \text{height} \times 3/2)}$ 是 YUV420 格式输入数据（CUDA 设备内存）
- $\text{outputData} \in \mathbb{R}^{(\text{width} \times \text{height} \times 3)}$ 是预处理后输出数据（CUDA 设备内存）
### 参数说明
- **yuv420Data** (const uint8_t* __restrict, 入参): YUV420 格式的输入图像数据指针，需位于 CUDA 设备内存
- **outputData** (float* __restrict, 出参): 预处理后的输出数据指针，结果写入该 CUDA 设备内存地址
- **width** (int, 入参): 输入图像的宽度
- **height** (int, 入参): 输入图像的高度
- **scale** (float, 入参): 预处理后数据的缩放系数
- **stream** (cudaStream_t, 入参): CUDA 流，用于指定算子的异步执行流
### 返回值
无返回值，预处理结果直接写入`outputData`指针指向的内存。
### 约束与调用
- 所有数据指针（`yuv420Data`、`outputData`）必须位于 CUDA 设备内存
- 输入数据需严格符合 YUV420 格式（Y 分量占`width×height`字节，U、V 分量各占`width×height/4`字节）
- `width`、`height`需为正偶数（符合 YUV420 分辨率要求）
- `stream`需为有效的`cudaStream_t`对象
- 支持输入类型：`uint8_t`；输出类型：`float`
### 调用示例
```cpp
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"
#include "process_interface.h"  
int main() {
    // 1. 定义输入参数（选偶数分辨率，符合YUV420格式要求）
    const int width = 32;          // 图像宽度（偶数）
    const int height = 32;         // 图像高度（偶数）
    const float scale = 1.0f / 255.0f;  // 归一化缩放系数
    // YUV420数据大小：Y(width*height) + U(width*height/4) + V(width*height/4)
    const size_t yuv420_data_size = width * height * 3 / 2;
    // 输出数据大小：RGB三通道，float类型
    const size_t output_data_size = width * height * 3 * sizeof(float);
    // 2. 构造Host端输入数据（简单初始化YUV420数据）
    std::vector<uint8_t> yuv420_data_h(yuv420_data_size, 128);  // 初始化为灰度值128
    // 输出Host数组（存储RGB结果）
    std::vector<float> output_data_h(width * height * 3, 0.0f);
    // 3. 分配Device端内存
    uint8_t* yuv420_data_d = nullptr;
    float* output_data_d = nullptr;
    CHECK_CUDA_ERR(cudaMalloc(&yuv420_data_d, yuv420_data_size));
    CHECK_CUDA_ERR(cudaMalloc(&output_data_d, output_data_size));
    // 4. Host → Device 拷贝数据
    CHECK_CUDA_ERR(cudaMemcpy(yuv420_data_d, yuv420_data_h.data(), yuv420_data_size, 
                              cudaMemcpyHostToDevice));
    // 5. 创建CUDA流（可选，也可传0使用默认流）
    cudaStream_t stream;
    CHECK_CUDA_ERR(cudaStreamCreate(&stream));
    // 6. 调用fused_preprocess_yuv420算子
    fused_preprocess_yuv420(yuv420_data_d, output_data_d, width, height, scale, stream);
    // 7. 等待CUDA流执行完成
    CHECK_CUDA_ERR(cudaStreamSynchronize(stream));
    // 8. Device → Host 拷贝结果
    CHECK_CUDA_ERR(cudaMemcpy(output_data_h.data(), output_data_d, output_data_size, 
                              cudaMemcpyDeviceToHost));
    // 9. 验证结果（打印前10个输出值）
    std::cout << "fused_preprocess_yuv420 运算结果（前10个RGB值）：" << std::endl;
    for (int i = 0; i < 10; ++i) {
        std::cout << output_data_h[i] << " ";
    }
    std::cout << std::endl;
    // 10. 释放资源
    CHECK_CUDA_ERR(cudaStreamDestroy(stream));
    cudaFree(yuv420_data_d);
    cudaFree(output_data_d);
    return 0;
}
```
## 207. fused_preprocess_nv12
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
void fused_preprocess_nv12(
    const uint8_t* __restrict nv12Data,
    float* __restrict outputData,
    int width,
    int height,
    float scale,
    cudaStream_t stream
);
```
### 功能描述
fused_preprocess_nv12 算子实现了 NV12 格式图像数据的融合预处理操作，包含 YUV 颜色空间转换、数值归一化（偏移、范围裁剪）及缩放等步骤。通过融合多步操作减少内存访问次数，提升了图像预处理的计算效率，常用于图像/视频类 AI 模型的输入预处理阶段。
- 计算公式：

$$
  \begin{align*}
  &\text{Step 1: 提取NV12格式Y/U/V分量} \\
  &Y(i,j) = \text{nv12Data}[i \times \text{width} + j] \\
  &\text{uv\\_idx} = \text{width} \times \text{height} + \left\lfloor \frac{i}{2} \right\rfloor \times \text{width} + \left\lfloor \frac{j}{2} \right\rfloor \times 2 \\
  &U(i,j) = \text{nv12Data}[\text{uv\\_idx}] \\
  &V(i,j) = \text{nv12Data}[\text{uv\\_idx}+1] \\
  &\text{Step 2: YUV420(NV12)转RGB（BT.601标准）} \\
  &R(i,j) = 1.164 \times (Y(i,j)-16) + 1.596 \times (V(i,j)-128) \\
  &G(i,j) = 1.164 \times (Y(i,j)-16) - 0.813 \times (V(i,j)-128) - 0.391 \times (U(i,j)-128) \\
  &B(i,j) = 1.164 \times (Y(i,j)-16) + 2.018 \times (U(i,j)-128) \\
  &\text{Step 3: 数值裁剪与缩放} \\
  &R_{\text{norm}}(i,j) = \text{clip}\left(R(i,j), 0, 255\right) \times \frac{\text{scale}}{255} \\
  &G_{\text{norm}}(i,j) = \text{clip}\left(G(i,j), 0, 255\right) \times \frac{\text{scale}}{255} \\
  &B_{\text{norm}}(i,j) = \text{clip}\left(B(i,j), 0, 255\right) \times \frac{\text{scale}}{255} \\
  &\text{Step 4: 输出赋值} \\
  &\text{outputData}[i \times \text{width} \times 3 + j \times 3 + c] = 
  \begin{cases}
  R_{\text{norm}}(i,j) & c=0 \\
  G_{\text{norm}}(i,j) & c=1 \\
  B_{\text{norm}}(i,j) & c=2
  \end{cases}
  \end{align*}
$$

  其中：
- $Y(i,j) \in \mathbb{Z}_{[0,255]}$ 是 NV12 格式中位置 $(i,j)$ 的亮度分量
- $U(i,j) \in \mathbb{Z}_{[0,255]}$ 是 NV12 格式中位置 $(i,j)$ 的蓝色色度分量（色度 U）
- $V(i,j) \in \mathbb{Z}_{[0,255]}$ 是 NV12 格式中位置 $(i,j)$ 的红色色度分量（色度 V）
- $i \in [0, \text{height}-1]$ 是图像行索引， $j \in [0, \text{width}-1]$ 是图像列索引
- $\text{clip}(x, a, b) = \max\left(\min(x, b), a\right)$ 是数值裁剪函数，限制 $x$ 在 $[a,b]$ 范围内
- $c \in \{0,1,2\}$ 是输出通道索引（0=R、1=G、2=B）
- $\text{width} \in \mathbb{Z}_{>0}$ 是输入图像宽度， $\text{height} \in \mathbb{Z}_{>0}$ 是输入图像高度
- $\text{scale} \in \mathbb{R}$ 是输出数据的缩放系数
- $\text{nv12Data} \in \mathbb{U8}^{(\text{width} \times \text{height} \times 3/2)}$ 是 NV12 格式输入数据（CUDA 设备内存）
- $\text{outputData} \in \mathbb{R}^{(\text{width} \times \text{height} \times 3)}$ 是预处理后输出数据（CUDA 设备内存）
### 参数说明
- **nv12Data** (const uint8_t* __restrict, 入参): NV12 格式的输入图像数据指针，需位于 CUDA 设备内存
- **outputData** (float* __restrict, 出参): 预处理后的输出数据指针，结果写入该 CUDA 设备内存地址
- **width** (int, 入参): 输入图像的宽度
- **height** (int, 入参): 输入图像的高度
- **scale** (float, 入参): 预处理后数据的缩放系数
- **stream** (cudaStream_t, 入参): CUDA 流，用于指定算子的异步执行流
### 返回值
无返回值，预处理结果直接写入`outputData`指针指向的内存。
### 约束与调用
- 所有数据指针（`nv12Data`、`outputData`）必须位于 CUDA 设备内存
- 输入数据需严格符合 NV12 格式（Y 分量占`width×height`字节，UV 分量交替存储占`width×height/2`字节）
- `width`、`height`需为正偶数（符合 NV12 分辨率要求）
- `stream`需为有效的`cudaStream_t`对象
- 支持输入类型：`uint8_t`；输出类型：`float`
### 调用示例
```cpp
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"
#include "process_interface.h"  
int main() {
    // 1. 定义输入参数（选偶数分辨率，符合NV12格式要求）
    const int width = 32;          // 图像宽度（偶数）
    const int height = 32;         // 图像高度（偶数）
    const float scale = 1.0f / 255.0f;  // 归一化缩放系数
    // NV12数据大小：Y分量(width*height) + UV分量(width*height/2)
    const size_t nv12_data_size = width * height * 3 / 2;
    // 输出数据大小：RGB三通道，float类型
    const size_t output_data_size = width * height * 3 * sizeof(float);
    // 2. 构造Host端输入数据（简单初始化NV12数据）
    std::vector<uint8_t> nv12_data_h(nv12_data_size, 128);  // 初始化为灰度值128
    // 输出Host数组（存储RGB结果）
    std::vector<float> output_data_h(width * height * 3, 0.0f);
    // 3. 分配Device端内存
    uint8_t* nv12_data_d = nullptr;
    float* output_data_d = nullptr;
    CHECK_CUDA_ERR(cudaMalloc(&nv12_data_d, nv12_data_size));
    CHECK_CUDA_ERR(cudaMalloc(&output_data_d, output_data_size));
    // 4. Host → Device 拷贝数据
    CHECK_CUDA_ERR(cudaMemcpy(nv12_data_d, nv12_data_h.data(), nv12_data_size, 
                              cudaMemcpyHostToDevice));
    // 5. 创建CUDA流（可选，也可传0使用默认流）
    cudaStream_t stream;
    CHECK_CUDA_ERR(cudaStreamCreate(&stream));
    // 6. 调用fused_preprocess_nv12算子
    fused_preprocess_nv12(nv12_data_d, output_data_d, width, height, scale, stream);
    // 7. 等待CUDA流执行完成
    CHECK_CUDA_ERR(cudaStreamSynchronize(stream));
    // 8. Device → Host 拷贝结果
    CHECK_CUDA_ERR(cudaMemcpy(output_data_h.data(), output_data_d, output_data_size, 
                              cudaMemcpyDeviceToHost));
    // 9. 验证结果（打印前10个输出值）
    std::cout << "fused_preprocess_nv12 运算结果（前10个RGB值）：" << std::endl;
    for (int i = 0; i < 10; ++i) {
        std::cout << output_data_h[i] << " ";
    }
    std::cout << std::endl;
    // 10. 释放资源
    CHECK_CUDA_ERR(cudaStreamDestroy(stream));
    cudaFree(nv12_data_d);
    cudaFree(output_data_d);
    return 0;
}
```
