## 121. fused_moe_gate_opt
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
## 122. fused_silu_mul_dq_quant_interface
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
- 维度计算：算子内部根据 `input.size (-1)` 计算隐藏层维度 `hidden_size`，并基于总元素数推导 `num_tokens`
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
## 123. mx_awq_dequantize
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
## 124. tree_speculative_sampling_target_only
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
## 125. verify_tree_greedy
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
## 126. reconstruct_indices_from_tree_mask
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
## 127. build_tree_kernel_efficient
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
- 内存布局：所有传入的张量应当是连续的（Contiguous），因为内核直接通过 `data_ptr ()` 访问底层物理地址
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
## 128. segment_packbits
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def segment_packbits(
    x: torch.Tensor,
    input_indptr: torch.Tensor,
    output_indptr: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    cuda_stream: int = 0
) -> None
```
### 功能描述
segment_packbits 算子实现了分段位打包（Bit-packing）功能。它将输入的布尔型张量按照指定的段偏移指针（indptr）划分为多个段，并在每个段内将连续的布尔值压缩为比特位（1 个比特位代表 1 个布尔值），最终以 uint8 字节流的形式存储。该算子在位打包时采用小端序（Little-endian）逻辑，常用于树状投机采样等变长序列场景中，以降低布尔掩码的显存占用和传输带宽。
- 计算公式：

$$
  \text{dst}[\text{output\\_indptr}[b] + \text{byte\\_off}] |= \text{int}(\text{input}[\text{input\\_indptr}[b] + 8 \times \text{byte\\_off} + \text{bit\\_idx}]) \ll \text{bit\\_idx}
$$

  其中， $\text{int}(\cdot)$ 将布尔值转换为整数（ $\text{True}$ 映射为 $1$ ， $\text{False}$ 映射为 $0$ ），且位打包遵循小端序（Little-endian）逻辑。
  其中元素的线性索引与多维位置的映射关系为：

$$
  \text{input\\_n} = \text{input\\_indptr}[b] + 8 \times \text{byte\\_off} + \text{bit\\_idx} \\
  \text{output\\_n} = \text{output\\_indptr}[b] + \text{byte\\_off}
$$

  各变量的维度与含义：
- $\text{input} \in \mathbb{B}^{\text{input\\_len}}$ ：输入布尔张量，数据类型为 $\mathbb{B}$ （ $\text{bool}$ ），包含待压缩的原始数据
- $\text{dst} \in \mathbb{U}^{\text{output\\_len}}$ ：输出张量，存储打包后的比特数据，数据类型为 $\mathbb{U}$ （ $\text{uint8}$ ）
- $\text{input\\_indptr} \in \mathbb{I}^{\text{num\\_segments}+1}$ ：输入段偏移指针，用于定义输入张量 $\text{input}$ 中每个 Segment 的起始和结束位置，数据类型为 $\mathbb{I}$ （ $\text{int32}$ ）
- $\text{output\\_indptr} \in \mathbb{I}^{\text{num\\_segments}+1}$ ：输出段偏移指针，用于定义输出张量 $\text{dst}$ 中每个 Segment 的起始和结束位置，数据类型与 $\text{input\\_indptr}$ 一致
- $b$ ：分段索引（Batch 索引），范围为 $0 \leq b < \text{num\\_segments}$
- $\text{byte\\_off}$ ：当前 Segment 内的字节偏移，范围为 $0 \leq \text{byte\\_off} < \lfloor (\text{input\\_indptr}[b+1] - \text{input\\_indptr}[b])/8 \rfloor$
- $\text{bit\\_idx}$ ：字节内的比特位索引，范围为 $0 \leq \text{bit\\_idx} < 8$
- $\text{num\\_segments}$ ：需要处理的总分段数量
- $\text{input\\_len}$ ：输入张量的总长度，满足 $\text{input\\_len} = \text{input\\_indptr}[\text{num\\_segments}]$
- $\text{output\\_len}$ ：输出张量的总长度，满足 $\text{output\\_len} = \text{output\\_indptr}[\text{num\\_segments}]$
### 参数说明
- **x** (torch.Tensor, 入参): 输入的布尔型张量，包含待压缩的原始布尔数据
- **input_indptr** (torch.Tensor, 入参): 输入段偏移指针，用于定义 `x` 中各段的起始和结束位置，数据类型为 **int32**
- **output_indptr** (torch.Tensor, 入参): 输出段偏移指针，用于定义压缩后各段在 `y` 中的起始和结束位置，数据类型为 **int32**
- **y** (torch.Tensor, 出参): 输出张量，用于存储打包后的比特数据，数据类型为 **uint8**
- **batch_size** (int, 入参): 批处理大小，即总共需要处理的分段数量
- **cuda_stream** (int, 入参): 异步执行任务的 CUDA 流指针
### 返回值
无返回值，打包后的结果直接写入输出张量 `y` 中
### 约束与调用
- 所有输入输出张量必须位于同一个 CUDA 设备上
- 数据类型限制：
- `x` 必须为 **bool** 类型
- `y` 必须为 **uint8** 类型
- `input_indptr` 与 `output_indptr` 必须为 **int32** 类型
- `output_indptr` 的长度必须大于等于 `batch_size + 1`
- 算子内部直接通过 `data_ptr ()` 访问地址，建议所有张量保持内存连续（Contiguous）
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
# Set computing device
device = "cuda"
# Core parameters
batch_size = 2
bits_per_segment = 16  # Each segment has 16 boolean flags
total_bits = batch_size * bits_per_segment
# 1. Construct input tensors
# x: Input boolean tensor to be packed
x = torch.randint(0, 2, (total_bits,), dtype=torch.bool, device=device)
# input_indptr: Defines the start/end indices of segments in input 'x'
# Must be int32 and size should be batch_size + 1
input_indptr = torch.tensor([0, 16, 32], dtype=torch.int32, device=device)
# output_indptr: Defines the start/end indices of packed segments in output 'y'
# 16 bits pack into 2 bytes (uint8)
output_indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
# 2. Construct output tensor
# y: Output tensor for packed bits, must be uint8 (or int8)
y = torch.empty((4,), dtype=torch.uint8, device=device)
cuda_stream = 0
# 3. Call the operator
# Registered in sgl_kernel namespace with 6 arguments
torch.ops.sgl_kernel.segment_packbits(
    x=x,
    input_indptr=input_indptr,
    output_indptr=output_indptr,
    y=y,
    batch_size=batch_size,
    cuda_stream=cuda_stream
)
# Output results
print("segment_packbits computation completed")
print(f"Input boolean tensor shape: {x.shape}")
print(f"Output packed tensor (uint8) shape: {y.shape}")
```
## 129. transfer_kv_per_layer
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def transfer_kv_per_layer(
    src_k: torch.Tensor,
    dst_k: torch.Tensor,
    src_v: torch.Tensor,
    dst_v: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    item_size: int,
    block_quota: int,
    num_warps_per_block: int
) -> None
```
### 功能描述
transfer_kv_per_layer 算子用于在单层维度上，根据指定的源索引和目标索引，将 Key (K) 和 Value (V) 的 Cache 数据从源张量复制到目标张量中。该操作主要应用于大模型推理过程中的 KV Cache 显存管理场景，如 Page Attention 中的物理块搬运、碎片整理等。
- 计算公式：

$$
  \text{dst\\_k}[\mathcal{A}_{\text{dst}}] = \text{src\\_k}[\mathcal{A}_{\text{src}}]
$$



$$
  \text{dst\\_v}[\mathcal{A}_{\text{dst}}] = \text{src\\_v}[\mathcal{A}_{\text{src}}]
$$

  其中地址偏移量的映射关系为：

$$
  \mathcal{A}_{\text{src}} = \text{src\\_indices}[b] \times \text{item\\_size} + j
$$



$$
  \mathcal{A}_{\text{dst}} = \text{dst\\_indices}[b] \times \text{item\\_size} + j
$$

  各变量的维度与含义：
- $\text{src\\_k} \in \mathbb{T}^{\text{total\\_size}}$ ：源 Key 缓存张量，视为一维线性内存，数据类型为 $\mathbb{T}$
- $\text{dst\\_k} \in \mathbb{T}^{\text{total\\_size}}$ ：目标 Key 缓存张量，数据类型与 $\text{src\\_k}$ 一致
- $\text{src\\_v} \in \mathbb{T}^{\text{total\\_size}}$ ：源 Value 缓存张量，视为一维线性内存
- $\text{dst\\_v} \in \mathbb{T}^{\text{total\\_size}}$ ：目标 Value 缓存张量，数据类型与 $\text{src\\_v}$ 一致
- $\text{src\\_indices} \in \mathbb{Z}^{\text{num\\_blocks}}$ ：源数据块索引张量，数据类型为整型
- $\text{dst\\_indices} \in \mathbb{Z}^{\text{num\\_blocks}}$ ：目标数据块索引张量，长度与 $\text{src\\_indices}$ 一致
- $b$ ：数据块的遍历索引，范围为 $0 \leq b < \text{num\\_blocks}$ （其中 $\text{num\\_blocks}$ 为索引张量的长度）
- $j$ ：块内元素的字节或线性偏移量，范围为 $0 \leq j < \text{item\\_size}$
- $\text{item\\_size}$ ：单个数据块（Page/Slot）的内存大小（单位通常为字节或元素个数）
- $\mathcal{A}_{\text{src}}$ ：计算得到的源数据在显存中的绝对线性偏移量
- $\mathcal{A}_{\text{dst}}$ ：计算得到的目标数据在显存中的绝对线性偏移量
### 参数说明
- **src_k** (torch.Tensor, 入参): 源 Key Cache 张量，待读取的 K Cache 数据存储于此。
- **dst_k** (torch.Tensor, 出参): 目标 Key Cache 张量，复制后的 K Cache 数据将写入此处。
- **src_v** (torch.Tensor, 入参): 源 Value Cache 张量，待读取的 V Cache 数据存储于此。
- **dst_v** (torch.Tensor, 出参): 目标 Value Cache 张量，复制后的 V Cache 数据将写入此处。
- **src_indices** (torch.Tensor, 入参): 源数据块索引张量，用于指定需要搬运的源数据位置。
- **dst_indices** (torch.Tensor, 入参): 目标数据块索引张量，用于指定搬运后数据的存储位置。
- **item_size** (int, 入参): 单个数据块的大小（通常为`head_dim * sizeof (dtype)`或页大小），用于计算内存偏移量。
- **block_quota** (int, 入参): CUDA Kernel 发射时的 Block 配额，用于控制计算并行度。
- **num_warps_per_block** (int, 入参): 每个 CUDA Block 使用的 Warp 数量。
### 返回值
无返回值，计算结果直接写入`dst_k`和`dst_v`张量中。
### 约束与调用
- 所有输入张量必须部署在 CUDA 设备上。
- `src_indices`和`dst_indices`的元素数量必须一致，且数据类型均为整型。
- `src_k`与`dst_k`的数据类型及张量形状需兼容，`src_v`与`dst_v`的数据类型及张量形状也需兼容。
- `item_size`必须准确反映待搬运的连续内存块大小，否则会导致数据错位。
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
# 设置计算设备
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "transfer_kv_per_layer only supports CUDA devices"
# 核心参数
num_blocks_to_copy = 32      
item_size = 4096              
total_pool_blocks = 1024      
block_quota = 128            
num_warps_per_block = 4      
# 1. 构造输入张量
src_k = torch.randn(
    total_pool_blocks * item_size,
    dtype=torch.float32, device=device, requires_grad=False
)
src_v = torch.randn(
    total_pool_blocks * item_size,
    dtype=torch.float32, device=device, requires_grad=False
)
# 构造目标 Key/Value Cache 池 (初始化为空或零)
dst_k = torch.zeros(
    total_pool_blocks * item_size,
    dtype=torch.float32, device=device, requires_grad=False
)
dst_v = torch.zeros(
    total_pool_blocks * item_size,
    dtype=torch.float32, device=device, requires_grad=False
)
# 构造索引张量 (指定从哪里搬运到哪里)
src_indices = torch.randint(
    0, total_pool_blocks, (num_blocks_to_copy,),
    dtype=torch.int64, device=device, requires_grad=False
)
dst_indices = torch.randint(
    0, total_pool_blocks, (num_blocks_to_copy,),
    dtype=torch.int64, device=device, requires_grad=False
)
# 调用算子
torch.ops.sgl_kernel.transfer_kv_per_layer(
    src_k=src_k,
    dst_k=dst_k,
    src_v=src_v,
    dst_v=dst_v,
    src_indices=src_indices,
    dst_indices=dst_indices,
    item_size=item_size,
    block_quota=block_quota,
    num_warps_per_block=num_warps_per_block
)
# 输出结果
print("transfer_kv_per_layer computation completed")
print(f"Source K shape: {src_k.shape}")
print(f"Destination K shape: {dst_k.shape}")
print(f"Number of blocks transferred: {src_indices.shape[0]}")
```
## 130. transfer_kv_per_layer_pf_lf
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def transfer_kv_per_layer_pf_lf(
    src_k: torch.Tensor,
    dst_k: torch.Tensor,
    src_v: torch.Tensor,
    dst_v: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    layer_id: int,
    item_size: int,
    src_layout_dim: int,
    block_quota: int,
    num_warps_per_block: int
) -> None
```
### 功能描述
transfer_kv_per_layer_pf_lf 算子实现了针对特定层（Per Layer）的 KV Cache 数据搬运与格式转换。该算子根据给定的源索引（src_indices）和目标索引（dst_indices），将 Key 和 Value 张量从源存储位置传输到目标存储位置。后缀 `pf_lf` 通常指代特定的页面格式（Page Format）或布局格式（Layout Format）的处理，用于优化推理过程中的显存管理和访问效率。
- 计算公式：

$$
  \text{dst\\_k}[\text{dst\\_addr}] = \text{src\\_k}[\text{src\\_addr}]
$$



$$
  \text{dst\\_v}[\text{dst\\_addr}] = \text{src\\_v}[\text{src\\_addr}]
$$

  其中源地址索引与目标地址索引的映射关系为：

$$
  \text{src\\_addr} = \text{layer\\_id} \times \text{src\\_layout\\_dim} + \text{src\\_indices}[i] \times \text{item\\_size} + j
$$



$$
  \text{dst\\_addr} = \text{dst\\_indices}[i] \times \text{item\\_size} + j
$$

  各变量的维度与含义：
- $\text{src\\_k}, \text{src\\_v} \in \mathbb{T}^{\text{Total\\_Src} \times \text{item\\_size}}$ ：源键值张量，数据类型为 $\mathbb{T}$ 。
- $\text{dst\\_k}, \text{dst\\_v} \in \mathbb{T}^{\text{Total\\_Dst} \times \text{item\\_size}}$ ：目标键值张量，数据类型与源张量一致。
- $\text{src\\_indices} \in \mathbb{Z}^{N}$ ：源数据索引张量，包含 $N$ 个待搬运块/页的索引值。
- $\text{dst\\_indices} \in \mathbb{Z}^{N}$ ：目标数据索引张量，包含 $N$ 个目标位置的索引值。
- $i$ ：索引张量的遍历下标，范围为 $0 \leq i < N$ ，其中 $N$ 为本次传输涉及的索引数量（即`indices`张量的长度）。
- $j$ ：数据块内的元素偏移，范围为 $0 \leq j < \text{item\\_size}$ 。
- $\text{layer\\_id} \in \mathbb{Z}$ ：当前处理的层级 ID，用于在源数据中定位特定层。
- $\text{src\\_layout\\_dim} \in \mathbb{Z}$ ：源数据的布局维度跨度（Stride），用于计算层级偏移量。通常表示不同层之间的数据间隔。
- $\text{item\\_size} \in \mathbb{Z}$ ：单个 KV 数据块（或 Head 维度）的元素数量。
### 参数说明
- **src_k** (torch.Tensor, 入参): 源 Key 张量，包含待传输的 K 数据。
- **dst_k** (torch.Tensor, 入参/出参): 目标 Key 张量，数据将被写入此位置。
- **src_v** (torch.Tensor, 入参): 源 Value 张量，包含待传输的 V 数据。
- **dst_v** (torch.Tensor, 入参/出参): 目标 Value 张量，数据将被写入此位置。
- **src_indices** (torch.Tensor, 入参): 源数据索引张量，指定从源张量中读取数据的位置。
- **dst_indices** (torch.Tensor, 入参): 目标数据索引张量，指定写入目标张量的位置。
- **layer_id** (int, 入参): 当前操作的层 ID，用于计算偏移或定位特定层的数据。
- **item_size** (int, 入参): 单个元素的大小或隐藏层维度大小（Hidden Size）。
- **src_layout_dim** (int, 入参): 源数据的布局维度参数，用于处理内存跨度。
- **block_quota** (int, 入参): CUDA 计算块的配额限制，用于资源控制。
- **num_warps_per_block** (int, 入参): 每个 CUDA Block 中使用的 Warp 数量，用于调优并行度。
### 返回值
无返回值，计算结果直接更新到`dst_k`和`dst_v`张量中。
### 约束与调用
- 所有输入张量通常需位于 CUDA 设备上。
- `src_indices`和`dst_indices`的长度应保持逻辑一致，确保搬运的数据量匹配。
- `dst_k`和`dst_v`必须预先分配足够的空间以容纳传输的数据。
- `block_quota`和`num_warps_per_block`需根据具体硬件架构设置合理的数值以获得最佳性能。
### 调用示例
```python
import torch
import mcoplib.sgl_kernel 
# 设置计算设备
device = "cuda"
# 核心参数
num_blocks = 32           
item_size = 128        
layer_id = 5           
src_layout_dim = 4096   
block_quota = 64       
num_warps = 4             
# 1. 构造输入张量
# Source Tensors: 模拟包含多层数据的源显存池
# 大小通常需要覆盖 layer_id * src_layout_dim 的偏移范围
total_src_size = src_layout_dim * (layer_id + 1) + 2048
src_k = torch.randn(
    total_src_size, item_size,
    dtype=torch.float16, device=device, requires_grad=False
)
src_v = torch.randn(
    total_src_size, item_size,
    dtype=torch.float16, device=device, requires_grad=False
)
# Destination Tensors: 模拟目标 KV Cache
total_dst_size = 10000
dst_k = torch.zeros(
    total_dst_size, item_size,
    dtype=torch.float16, device=device, requires_grad=False
)
dst_v = torch.zeros(
    total_dst_size, item_size,
    dtype=torch.float16, device=device, requires_grad=False
)
# Indices: 构造搬运索引
# src_indices 指向源数据中的相对偏移
src_indices = torch.randint(
    0, 2048, (num_blocks,),
    dtype=torch.int64, device=device
)
# dst_indices 指向目标 Cache 中的物理页/块位置
dst_indices = torch.randint(
    0, total_dst_size, (num_blocks,),
    dtype=torch.int64, device=device
)
# 调用算子
torch.ops.sgl_kernel.transfer_kv_per_layer_pf_lf(
    src_k,
    dst_k,
    src_v,
    dst_v,
    src_indices,
    dst_indices,
    layer_id,
    item_size,
    src_layout_dim,
    block_quota,
    num_warps
)
# 输出结果
print("transfer_kv_per_layer_pf_lf computation completed")
print(f"Destination Key buffer shape: {dst_k.shape}")
print(f"Destination Value buffer shape: {dst_v.shape}")
```
## 131. transfer_kv_per_layer_ph_lf
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def transfer_kv_per_layer_ph_lf(
    src_k: torch.Tensor,
    dst_k: torch.Tensor,
    src_v: torch.Tensor,
    dst_v: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    layer_id: int,
    item_size: int,
    src_layout_dim: int,
    page_size: int,
    head_num: int,
    block_quota: int,
    num_warps_per_block: int
) -> None
```
### 功能描述
transfer_kv_per_layer_ph_lf 算子实现了 Transformer 模型指定层中键（K）值（V）张量的跨位置传输操作，基于源/目标索引映射关系，将源 KV 张量（src_k/src_v）中指定位置的数据迁移至目标 KV 张量（dst_k/dst_v）的对应位置，适配布局维度、页大小、注意力头数等参数，同时遵循块配额、warp 数量等 CUDA 计算资源约束。
- 计算公式：

$$
  \text{dst\\_k}[\text{dst\\_idx}] = \text{src\\_k}[\text{src\\_idx}], \quad \text{dst\\_v}[\text{dst\\_idx}] = \text{src\\_v}[\text{src\\_idx}]
$$

  其中源数据与目标数据的线性索引计算为：

$$
  \text{src\\_idx} = \text{layer\\_id} \times \text{src\\_layout\\_dim} + \text{src\\_indices}[i] \times \text{block\\_size} + j
$$



$$
  \text{dst\\_idx} = \text{dst\\_indices}[i] \times \text{block\\_size} + j
$$

  元素的线性索引映射关系为：

$$
  n = \text{page\\_idx} \times \text{block\\_size} + j
$$

  式中：

$$
  0 \leq i < N, \quad 0 \leq j < \text{block\\_size}, \quad N = \text{len}(\text{src\\_indices}) = \text{len}(\text{dst\\_indices})
$$



$$
  \text{block\\_size} = \text{head\\_num} \times \text{page\\_size} \times \text{item\\_size}
$$

  各变量的维度与含义：
- $\text{src\\_k} \in \mathbb{T}^{*}$ ：源输入 K 张量，包含所有层的 K 数据，数据类型为 $\mathbb{T}$
- $\text{src\\_v} \in \mathbb{T}^{*}$ ：源输入 V 张量，包含所有层的 V 数据，数据类型与 $\text{src\\_k}$ 一致
- $\text{dst\\_k} \in \mathbb{T}^{*}$ ：目标输出 K 张量（通常为 Paged Attention 的显存池），数据类型与 $\text{src\\_k}$ 一致
- $\text{dst\\_v} \in \mathbb{T}^{*}$ ：目标输出 V 张量（通常为 Paged Attention 的显存池），数据类型与 $\text{src\\_k}$ 一致
- $\text{block\\_size} \in \mathbb{Z}$ ：单个显存页/块包含的元素总数，计算方式为 $\text{block\\_size} = \text{head\\_num} \times \text{page\\_size} \times \text{item\\_size}$
- $i \in \mathbb{Z}$ ：块/页索引遍历下标，范围为 $0 \leq i < N$ ，其中 $N$ 为 $\text{src\\_indices}$ （或 $\text{dst\\_indices}$ ）张量的长度（即本次搬运的页数）
- $j \in \mathbb{Z}$ ：块内元素的线性偏移，范围为 $0 \leq j < \text{block\\_size}$
- $\text{src\\_indices} \in \mathbb{Z}^{N}$ ：源数据的页/块索引张量，维度为 $N$ （ $N$ 为本次搬运的页数）
- $\text{dst\\_indices} \in \mathbb{Z}^{N}$ ：目标数据的页/块索引张量（物理页地址），维度为 $N$
- $\text{layer\\_id} \in \mathbb{Z}$ ：当前操作的目标层 ID
- $\text{src\\_layout\\_dim} \in \mathbb{Z}$ ：源数据中层与层之间的内存步长（Stride），通常以元素个数为单位
- $\text{page\\_size} \in \mathbb{Z}$ ：每个分页包含的 Token 数量（槽位大小）
- $\text{head\\_num} \in \mathbb{Z}$ ：注意力头（Attention Heads）的数量
- $\text{item\\_size} \in \mathbb{Z}$ ：单个 Token 的特征维度大小（通常为 Head Dimension）
- $\text{src\\_idx} \in \mathbb{Z}$ ：源张量中元素的线性索引
- $\text{dst\\_idx} \in \mathbb{Z}$ ：目标张量中元素的线性索引
- $n \in \mathbb{Z}$ ：张量元素的通用线性索引，范围为 $0 \leq n < \text{block\\_size} \times N$ （本次搬运的总元素数）
- $\text{page\\_idx} \in \mathbb{Z}$ ：页/块索引（可取 $\text{src\\_indices}[i]$ 或 $\text{dst\\_indices}[i]$ ）
- $N \in \mathbb{Z}$ ：本次搬运的页数，即 $\text{src\\_indices}$/$\text{dst\\_indices}$ 张量的长度
### 参数说明
- **src_k** (torch.Tensor, 入参): 源键张量，提供待传输的键数据
- **dst_k** (torch.Tensor, 入参/出参): 目标键张量，接收源键数据，传输完成后会被结果覆盖
- **src_v** (torch.Tensor, 入参): 源值张量，提供待传输的值数据
- **dst_v** (torch.Tensor, 入参/出参): 目标值张量，接收源值数据，传输完成后会被结果覆盖
- **src_indices** (torch.Tensor, 入参): 源索引张量，指定 src_k/src_v 中参与传输的数据位置索引
- **dst_indices** (torch.Tensor, 入参): 目标索引张量，指定 dst_k/dst_v 中接收数据的位置索引
- **layer_id** (int, 入参): 层编号，标识当前执行 KV 传输的 Transformer 层 ID
- **item_size** (int, 入参): 单个 KV 数据项的尺寸，定义基础数据单元大小
- **src_layout_dim** (int, 入参): 源 KV 张量的布局维度，描述张量的维度组织方式
- **page_size** (int, 入参): 内存页大小，适配分页存储的尺寸参数
- **head_num** (int, 入参): 注意力头数量，匹配 Transformer 模型的注意力头配置
- **block_quota** (int, 入参): 计算块资源配额，限制单个 CUDA 块可使用的资源上限
- **num_warps_per_block** (int, 入参): 每个 CUDA 计算块的 warp 数量，指定硬件执行单元的组织方式
### 返回值
无返回值，KV 数据传输结果直接写入 dst_k 和 dst_v 张量中
### 约束与调用
- 所有张量必须部署在 CUDA 设备上
- src_indices/dst_indices 的元素值需在对应 KV 张量的有效索引范围内
- page_size、item_size、src_layout_dim 需为正整数且维度匹配
- head_num 需为正整数，符合 Transformer 模型的注意力头数量设计规范
- block_quota 和 num_warps_per_block 需满足 CUDA 硬件的计算块资源限制
- 支持的数据类型：float16, bfloat16, float32
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
# 设置计算设备
device = "cuda"
# 核心参数
num_blocks = 16            # 本次搬运的页/块数量 (Indices length)
layer_id = 3               # 当前处理的层级 ID (Layer ID)
item_size = 128            # 单个元素的维度大小 (Head Dim)
page_size = 16             # 每个页包含的 Token 数 (Page Size)
head_num = 8               # 注意力头数 (Head Num)
src_layout_dim = 100000    # 源数据层间跨度 (Layer Stride)
block_quota = 64           # CUDA Block 配额
num_warps = 4              # 每个 Block 的 Warp 数量
# 计算单个 Page/Block 对应的行数或元素偏移 (用于构造张量形状)
# 假设数据是平铺存储，每个 Block 包含 head_num * page_size 个 item_size 向量
block_elem_count = page_size * head_num 
# 1. 构造输入张量
# Source Tensors: 模拟源显存池，需覆盖 layer_id 的偏移量
# 形状足够大以容纳 src_layout_dim * (layer_id + 1)
total_src_rows = src_layout_dim * (layer_id + 2) 
src_k = torch.randn(
    total_src_rows, item_size,
    dtype=torch.float16, device=device, requires_grad=False
)
src_v = torch.randn(
    total_src_rows, item_size,
    dtype=torch.float16, device=device, requires_grad=False
)
# Destination Tensors: 模拟目标 Paged Attention 显存池
# 假设总容量为 1024 个物理页
max_physical_pages = 1024
total_dst_rows = max_physical_pages * block_elem_count
dst_k = torch.zeros(
    total_dst_rows, item_size,
    dtype=torch.float16, device=device, requires_grad=False
)
dst_v = torch.zeros(
    total_dst_rows, item_size,
    dtype=torch.float16, device=device, requires_grad=False
)
# Indices: 构造索引张量
# src_indices: 源数据中的逻辑块索引
src_indices = torch.arange(
    0, num_blocks, 
    dtype=torch.int64, device=device
)
# dst_indices: 目标显存池中的物理块索引 (随机指定位置)
dst_indices = torch.randint(
    0, max_physical_pages, (num_blocks,),
    dtype=torch.int64, device=device
)
# 调用算子
torch.ops.sgl_kernel.transfer_kv_per_layer_ph_lf(
    src_k=src_k,
    dst_k=dst_k,
    src_v=src_v,
    dst_v=dst_v,
    src_indices=src_indices,
    dst_indices=dst_indices,
    layer_id=layer_id,
    item_size=item_size,
    src_layout_dim=src_layout_dim,
    page_size=page_size,
    head_num=head_num,
    block_quota=block_quota,
    num_warps_per_block=num_warps
)
# 输出结果
print("transfer_kv_per_layer_ph_lf computation completed")
print(f"Destination Key buffer shape: {dst_k.shape}")
print(f"Destination Value buffer shape: {dst_v.shape}")
print(f"Transferred blocks count: {num_blocks}")
```
## 132. transfer_kv_all_layer
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def transfer_kv_all_layer(
    src_k_layers: torch.Tensor,
    dst_k_layers: torch.Tensor,
    src_v_layers: torch.Tensor,
    dst_v_layers: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    item_size: int,
    num_layers: int,
    block_quota: int,
    num_warps_per_block: int
) -> None
```
### 功能描述
transfer_kv_all_layer 算子实现了跨所有层的 KV Cache（键值缓存）数据传输操作。该算子根据指定的源索引（`src_indices`）和目标索引（`dst_indices`），将 Key 和 Value 张量数据从源存储（`src`）复制到目标存储（`dst`）。这通常用于大模型推理过程中的显存管理、分页注意力机制（Paged Attention）或缓存整理。
- 计算公式：
  对于任意层索引 $l$ （ $0 \leq l < \text{num\\_layers}$ ）和任意索引位置 $idx$ （ $0 \leq idx < \text{block\\_quota}$ ），有：

$$
  \begin{cases}
  \text{dst\\_k\\_layers}[l][\text{dst\\_indices}[idx]] = \text{src\\_k\\_layers}[l][\text{src\\_indices}[idx]] \\
  \text{dst\\_v\\_layers}[l][\text{dst\\_indices}[idx]] = \text{src\\_v\\_layers}[l][\text{src\\_indices}[idx]]
  \end{cases}
$$

  其中，单个 layer 内张量元素的线性索引与二维位置的映射关系为：

$$
  n = s \times \text{item\\_size} + f
$$

  各变量的维度与含义：
- $\text{src\\_k\\_layers} \in \mathbb{T}^{\text{num\\_layers} \times S \times \text{item\\_size}}$ ：源 Key 张量集合，数据类型为 $\mathbb{T}$ ，包含 $\text{num\\_layers}$ 个 layer 的 Key 张量，每个 layer 的 Key 张量维度为 $S \times \text{item\\_size}$ （ $S$ 为源序列长度）
- $\text{src\\_v\\_layers} \in \mathbb{T}^{\text{num\\_layers} \times S \times \text{item\\_size}}$ ：源 Value 张量集合，数据类型与 $\text{src\\_k\\_layers}$ 一致
- $\text{dst\\_k\\_layers} \in \mathbb{T}^{\text{num\\_layers} \times D \times \text{item\\_size}}$ ：目标 Key 张量集合，数据类型与 $\text{src\\_k\\_layers}$ 一致，包含 $\text{num\\_layers}$ 个 layer 的 Key 张量，每个 layer 的 Key 张量维度为 $D \times \text{item\\_size}$ （ $D$ 为目标序列长度）
- $\text{dst\\_v\\_layers} \in \mathbb{T}^{\text{num\\_layers} \times D \times \text{item\\_size}}$ ：目标 Value 张量集合，数据类型与 $\text{src\\_v\\_layers}$ 一致
- $\text{src\\_indices} \in \mathbb{Z}^{\text{block\\_quota}}$ ：源张量的索引列表，每个元素对应 $\text{src\\_k\\_layers}/\text{src\\_v\\_layers}$ 单个 layer 内的线性索引
- $\text{dst\\_indices} \in \mathbb{Z}^{\text{block\\_quota}}$ ：目标张量的索引列表，每个元素对应 $\text{dst\\_k\\_layers}/\text{dst\\_v\\_layers}$ 单个 layer 内的线性索引
- $\text{item\\_size} \in \mathbb{Z}^+$ ：每个 Key/Value 元素的特征维度大小
- $\text{num\\_layers} \in \mathbb{Z}^+$ ：张量集合包含的 layer 数量
- $\text{block\\_quota} \in \mathbb{Z}^+$ ：单次传输的索引数量（即 $\text{src\\_indices}/\text{dst\\_indices}$ 的长度）
- $\text{num\\_warps\\_per\\_block}$ ：CUDA 核函数的 warp 配置参数（不参与计算逻辑）
- $n$ ：单个 layer 内张量元素的线性索引，范围为 $0 \leq n < S$ （源）或 $0 \leq n < D$ （目标）
- $s$ ：单个 layer 内张量的序列维度索引，范围为 $0 \leq s < S$ （源）或 $0 \leq s < D$ （目标）
- $f$ ：单个 layer 内张量的特征维度索引，范围为 $0 \leq f < \text{item\\_size}$
### 参数说明
- **src_k_layers** (torch.Tensor, 入参): 源 Key 缓存张量，包含所有层的数据。
- **dst_k_layers** (torch.Tensor, 入参/出参): 目标 Key 缓存张量，数据将被写入此张量。
- **src_v_layers** (torch.Tensor, 入参): 源 Value 缓存张量，包含所有层的数据。
- **dst_v_layers** (torch.Tensor, 入参/出参): 目标 Value 缓存张量，数据将被写入此张量。
- **src_indices** (torch.Tensor, 入参): 源数据的索引张量，指示从哪里读取数据。
- **dst_indices** (torch.Tensor, 入参): 目标数据的索引张量，指示将数据写入何处。
- **item_size** (int, 入参): 单个数据项的大小（通常对应 hidden_dim 或 head_dim 的字节大小或元素数量）。
- **num_layers** (int, 入参): 模型 Transformer 层的总数。
- **block_quota** (int, 入参): CUDA 核心计算时的块配额或限制参数。
- **num_warps_per_block** (int, 入参): 每个 CUDA 线程块（Block）中使用的 Warp 数量，用于配置并行计算粒度。
### 返回值
无返回值，计算结果直接写入 `dst_k_layers` 和 `dst_v_layers` 张量中。
### 约束与调用
- 设备限制: 所有输入张量必须位于 CUDA 设备上（由 `m.impl (..., torch::kCUDA, ...)` 决定）。
- 数据一致性: `src` 和 `dst` 的张量维度应由 `item_size` 和 `num_layers` 及其对应的索引逻辑保证一致。
- 底层实现: 该函数通过 PyTorch 的 C++ 扩展绑定到 CUDA 核心实现，调用时需确保传入正确的 CUDA 上下文。
### 调用示例
```python
import torch
import numpy as np
import mcoplib.sgl_kernel
# Set computation device
device = "cuda"
# Core parameters
num_layers = 2
capacity = 1024
item_size = 128
idx_len = 16
block_quota = 8
num_warps = 4
# 1. Construct Data Tensors (Float16)
src_k = torch.randn(num_layers, capacity, item_size, dtype=torch.float16, device=device)
dst_k = torch.zeros_like(src_k)
src_v = torch.randn_like(src_k)
dst_v = torch.zeros_like(src_k)
# 2. Construct Pointer Tensors (UInt64)
# The operator requires tensors containing memory addresses (pointers)
def to_uint64_ptr(t):
    return torch.tensor(
        np.array([sub.data_ptr() for sub in t], dtype=np.uint64),
        device=device, dtype=torch.uint64
    )
src_k_ptrs = to_uint64_ptr(src_k)
dst_k_ptrs = to_uint64_ptr(dst_k)
src_v_ptrs = to_uint64_ptr(src_v)
dst_v_ptrs = to_uint64_ptr(dst_v)
# 3. Construct Index Tensors
src_idx = torch.arange(idx_len, device=device, dtype=torch.long)
dst_idx = torch.arange(idx_len, device=device, dtype=torch.long)
# Call the operator
torch.ops.sgl_kernel.transfer_kv_all_layer(
    src_k_ptrs,
    dst_k_ptrs,
    src_v_ptrs,
    dst_v_ptrs,
    src_idx,
    dst_idx,
    item_size,
    num_layers,
    block_quota,
    num_warps
)
# Output results
torch.cuda.synchronize()
print("transfer_kv_all_layer computation completed")
print(f"src_k_ptrs.shape: {src_k_ptrs.shape}")
print(f"item_size: {item_size} | 张量dtype字节数: {src_k_ptrs.element_size()}")
```
## 133. transfer_kv_all_layer_lf_pf
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def transfer_kv_all_layer_lf_pf(
    src_k_layers: torch.Tensor,
    dst_k: torch.Tensor,
    src_v_layers: torch.Tensor,
    dst_v: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    item_size: int,
    dst_layout_dim: int,
    num_layers: int,
    block_quota: int,
    num_warps_per_block: int
) -> None
```
### 功能描述
transfer_kv_all_layer_lf_pf 算子实现了多 layer 源 KV 张量到目标 KV 张量的索引式传输操作。该算子将包含`num_layers`个 layer 的源 Key/Value 张量集合（`src_k_layers`、`src_v_layers`），按照指定的源索引（`src_indices`）和目标索引（`dst_indices`），搬运到对应的目标 Key/Value 张量（`dst_k`、`dst_v`）中，常用于 Transformer 模型的 KV 缓存数据高效搬运场景。
- 计算公式：
  对于任意层索引 $l$ （ $0 \leq l < \text{num\\_layers}$ ）、任意索引位置 $idx$ （ $0 \leq idx < \text{block\\_quota}$ ），以及任意特征维度索引 $f$ （ $0 \leq f < \text{item\\_size}$ ），有：

$$
  \begin{cases}
  \text{dst\\_k}\left[\text{dst\\_indices}[idx] \times \text{dst\\_layout\\_dim} + f\right] = \text{src\\_k\\_layers}[l]\left[\text{src\\_indices}[idx] \times \text{item\\_size} + f\right] \\
  \text{dst\\_v}\left[\text{dst\\_indices}[idx] \times \text{dst\\_layout\\_dim} + f\right] = \text{src\\_v\\_layers}[l]\left[\text{src\\_indices}[idx] \times \text{item\\_size} + f\right]
  \end{cases}
$$

  其中，源层内张量元素的线性索引与目标张量元素的线性索引映射关系分别为：

$$
  n_{\text{src}} = \text{src\\_indices}[idx] \times \text{item\\_size} + f
$$

  

$$
  n_{\text{dst}} = \text{dst\\_indices}[idx] \times \text{dst\\_layout\\_dim} + f
$$

  各变量的维度与含义：
- $\text{src\\_k\\_layers} \in \mathbb{T}^{\text{num\\_layers} \times S \times \text{item\\_size}}$ ：源 Key 张量集合，数据类型为 $\mathbb{T}$ ，包含 $\text{num\\_layers}$ 个 layer 的 Key 张量，每个 layer 的 Key 张量维度为 $S \times \text{item\\_size}$ （ $S$ 为源序列长度）
- $\text{src\\_v\\_layers} \in \mathbb{T}^{\text{num\\_layers} \times S \times \text{item\\_size}}$ ：源 Value 张量集合，数据类型与 $\text{src\\_k\\_layers}$ 一致
- $\text{dst\\_k} \in \mathbb{T}^{D \times \text{dst\\_layout\\_dim}}$ ：目标 Key 张量，数据类型与 $\text{src\\_k\\_layers}$ 一致，维度为 $D \times \text{dst\\_layout\\_dim}$ （ $D$ 为目标序列长度， $\text{dst\\_layout\\_dim} \geq \text{item\\_size}$ 以保证内存对齐）
- $\text{dst\\_v} \in \mathbb{T}^{D \times \text{dst\\_layout\\_dim}}$ ：目标 Value 张量，数据类型与 $\text{src\\_v\\_layers}$ 一致
- $\text{src\\_indices} \in \mathbb{Z}^{\text{block\\_quota}}$ ：源张量的索引列表，每个元素对应 $\text{src\\_k\\_layers}/\text{src\\_v\\_layers}$ 单个 layer 内的序列维度索引
- $\text{dst\\_indices} \in \mathbb{Z}^{\text{block\\_quota}}$ ：目标张量的索引列表，每个元素对应 $\text{dst\\_k}/\text{dst\\_v}$ 的序列维度索引
- $\text{item\\_size} \in \mathbb{Z}^+$ ：每个 Key/Value 元素的特征维度大小
- $\text{dst\\_layout\\_dim} \in \mathbb{Z}^+$ ：目标张量的内存步长（序列维度单步对应的内存间隔）
- $\text{num\\_layers} \in \mathbb{Z}^+$ ：源张量集合包含的 layer 数量
- $\text{block\\_quota} \in \mathbb{Z}^+$ ：单次传输的索引数量（即 $\text{src\\_indices}/\text{dst\\_indices}$ 的长度）
- $\text{num\\_warps\\_per\\_block}$ ：CUDA 核函数的 warp 配置参数（不参与计算逻辑）
- $n_{\text{src}}$ ：源层内张量元素的线性索引，范围为 $0 \leq n_{\text{src}} < S \times \text{item\\_size}$
- $n_{\text{dst}}$ ：目标张量元素的线性索引，范围为 $0 \leq n_{\text{dst}} < D \times \text{dst\\_layout\\_dim}$
- $S$ ：源序列长度，满足 $0 \leq \text{src\\_indices}[idx] < S$
- $D$ ：目标序列长度，满足 $0 \leq \text{dst\\_indices}[idx] < D$
### 参数说明
- **src_k_layers** (torch.Tensor, 入参): 源 Key 张量集合，维度为`num_layers × 源序列长度 × item_size`，存储待传输的多 layer 源 Key 数据
- **dst_k** (torch.Tensor, 入参/出参): 目标 Key 张量，维度为`目标序列长度 × dst_layout_dim`，传输后的 Key 数据会写入该张量
- **src_v_layers** (torch.Tensor, 入参): 源 Value 张量集合，维度与`src_k_layers`一致，存储待传输的多 layer 源 Value 数据
- **dst_v** (torch.Tensor, 入参/出参): 目标 Value 张量，维度与`dst_k`一致，传输后的 Value 数据会写入该张量
- **src_indices** (torch.Tensor, 入参): 源索引列表，长度为`block_quota`，元素对应`src_k_layers/src_v_layers`单 layer 内的序列维度索引
- **dst_indices** (torch.Tensor, 入参): 目标索引列表，长度为`block_quota`，元素对应`dst_k/dst_v`的序列维度索引
- **item_size** (int, 入参): 单个 Key/Value 元素的特征维度大小
- **dst_layout_dim** (int, 入参): 目标张量的内存步长（序列维度单步对应的内存间隔）
- **num_layers** (int, 入参): 源 KV 张量集合包含的 layer 数量
- **block_quota** (int, 入参): 单次传输的索引数量（即`src_indices`/`dst_indices`的长度）
- **num_warps_per_block** (int, 入参): CUDA 核函数的 warp 配置参数，用于控制并行执行粒度
### 返回值
无返回值，传输结果直接写入`dst_k`和`dst_v`张量中
### 约束与调用
- 所有张量必须位于 CUDA 设备上（代码包含`DCHECK_CUDA`检查）
- `src_k_layers`的 layer 数量必须等于`num_layers`（代码包含`DCHECK_EQ (src_k_layers.size (0), num_layers)`检查）
- `src_indices`与`dst_indices`的长度必须等于`block_quota`
- 支持的张量数据类型：CUDA 设备兼容的浮点类型（如 float16、bfloat16、float32 等）
### 调用示例
```python
import torch
import numpy as np
import mcoplib.sgl_kernel
# Set computation device
device = "cuda"
# Core parameters
num_layers = 2
capacity = 1024
item_size = 128
dst_layout_dim = capacity  # 新增参数，通常指显存布局的维度/跨度
idx_len = 16
block_quota = 8
num_warps = 4
# 1. Construct Source Tensors (Need Pointer Conversion)
# src_k/v_layers: [num_layers, capacity, item_size]
src_k_data = torch.randn(num_layers, capacity, item_size, dtype=torch.float16, device=device)
src_v_data = torch.randn_like(src_k_data)
# 2. Construct Destination Tensors (Direct Tensor, NO Pointer Conversion)
# dst_k/v: The operator expects raw data tensors for destination, not a pointer table.
# Shape usually matches the flat buffer or specific layout.
dst_k = torch.zeros(num_layers, capacity, item_size, dtype=torch.float16, device=device)
dst_v = torch.zeros_like(dst_k)
# 3. Helper: Convert Source to UInt64 Pointer Tensor
def to_uint64_ptr(t):
    # Only for Source layers which require address table
    return torch.tensor(
        np.array([sub.data_ptr() for sub in t], dtype=np.uint64),
        device=device, dtype=torch.uint64
    )
src_k_ptrs = to_uint64_ptr(src_k_data)
src_v_ptrs = to_uint64_ptr(src_v_data)
# 4. Construct Index Tensors
src_idx = torch.arange(idx_len, device=device, dtype=torch.long)
dst_idx = torch.arange(idx_len, device=device, dtype=torch.long)
# Call the operator
# Note argument order: src(Ptr), dst(Data), src(Ptr), dst(Data), indices...
torch.ops.sgl_kernel.transfer_kv_all_layer_lf_pf(
    src_k_ptrs,       # Source K: Pointer Tensor (UInt64)
    dst_k,            # Dest K:   Data Tensor (Float16)
    src_v_ptrs,       # Source V: Pointer Tensor (UInt64)
    dst_v,            # Dest V:   Data Tensor (Float16)
    src_idx,
    dst_idx,
    item_size,
    dst_layout_dim,   # New int parameter
    num_layers,
    block_quota,
    num_warps
)
# Output results
torch.cuda.synchronize()
print("transfer_kv_all_layer_lf_pf computation completed")
```
## 134. transfer_kv_all_layer_lf_ph
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def transfer_kv_all_layer_lf_ph(
    const at::Tensor src_k_layers,
    at::Tensor dst_k,
    const at::Tensor src_v_layers,
    at::Tensor dst_v,
    const at::Tensor src_indices,
    const at::Tensor dst_indices,
    int64_t item_size,
    int64_t dst_layout_dim,
    int64_t num_layers,
    int64_t page_size,
    int64_t head_num,
    int64_t block_quota,
    int64_t num_warps_per_block
) -> None
```
### 功能描述
transfer_kv_all_layer_lf_ph 算子实现 KV 缓存跨层的数据传输功能：读取源 K/V 层张量（src_k_layers、src_v_layers）数据，基于源索引（src_indices）和目标索引（dst_indices），将对应数据传输并写入到目标 K/V 张量（dst_k、dst_v）中，同时完成层数校验、维度适配等逻辑处理，适用于 Transformer 模型 KV 缓存的跨层数据调度场景。
- 计算公式：
  对于索引张量的每个线性索引 $n$ （ $0 \leq n < \text{len}(\text{src\\_indices})$ ），执行 KV 张量的元素转移：

$$
  \text{dst\\_k}[\text{dst\\_indices}[n]] = \text{src\\_k\\_layers}[\text{src\\_indices}[n]]
$$



$$
  \text{dst\\_v}[\text{dst\\_indices}[n]] = \text{src\\_v\\_layers}[\text{src\\_indices}[n]]
$$

  同时需满足以下约束：

$$
  \text{num\\_layers} = \text{src\\_k\\_layers.size}(0)
$$



$$
  \text{item\\_size} \% 8 == 0
$$

  各变量的维度与含义：
- $\text{src\\_k\\_layers} \in \mathbb{T}^{\text{num\\_layers} \times *}$ ：源 k 的层张量，数据类型为 $\mathbb{T}$ ，其第 0 维度长度等于 $\text{num\\_layers}$
- $\text{dst\\_k} \in \mathbb{T}^{*}$ ：目标 k 张量，存储转移后的 k 数据，数据类型与 $\text{src\\_k\\_layers}$ 一致
- $\text{src\\_v\\_layers} \in \mathbb{T}^{\text{num\\_layers} \times *}$ ：源 v 的层张量，数据类型与 $\text{src\\_k\\_layers}$ 一致，其第 0 维度长度等于 $\text{num\\_layers}$
- $\text{dst\\_v} \in \mathbb{T}^{*}$ ：目标 v 张量，存储转移后的 v 数据，数据类型与 $\text{src\\_v\\_layers}$ 一致
- $\text{src\\_indices} \in \text{long}^{\text{N}}$ ：源索引张量（CUDA 张量）， $\text{N}$ 为索引长度，每个元素对应源张量的索引
- $\text{dst\\_indices} \in \text{long}^{\text{N}}$ ：目标索引张量（CUDA 张量），长度与 $\text{src\\_indices}$ 相同（ $\text{len}(\text{dst\\_indices}) = \text{len}(\text{src\\_indices})$ ），每个元素对应目标张量的索引
- $\text{item\\_size}$ ：每个转移项的字节大小，需满足 $ \text{item\\_size} \% 8 == 0 $ 以保证内存对齐
- $\text{dst\\_layoutdim}$ ：目标张量的布局维度，用于目标张量的内存布局计算
- $\text{num\\_layers}$ ：参与转移的层数，与 $\text{src\\_k\\_layers}$ 的第 0 维度长度相等
- $\text{page\\_size}$ ：页大小，用于张量的页式内存管理
- $\text{head\\_num}$ ：多头注意力的头数量，对应 KV 张量的头维度
- $\text{block\\_quota}$ ：CUDA 核函数的块资源配额，用于块级资源分配
- $\text{num\\_warps\\_per\\_block}$ ：每个 CUDA 块分配的 warps 数量，用于核函数的线程调度
- $n$ ：索引张量的线性索引，范围为 $0 \leq n < \text{N}$ ，其中 $\text{N} = \text{len}(\text{src\\_indices})$
### 参数说明
- **src_k_layers** (const at::Tensor, 入参): 源 K 层张量，存储各层 K 缓存数据
- **dst_k** (at::Tensor, 入参/出参): 目标 K 张量，计算完成后会被传输后的 K 缓存数据覆盖
- **src_v_layers** (const at::Tensor, 入参): 源 V 层张量，存储各层 V 缓存数据
- **dst_v** (at::Tensor, 入参/出参): 目标 V 张量，计算完成后会被传输后的 V 缓存数据覆盖
- **src_indices** (const at::Tensor, 入参): 源数据索引张量，用于定位 src_k_layers/src_v_layers 中待传输的数据位置
- **dst_indices** (const at::Tensor, 入参): 目标位置索引张量，用于定位 dst_k/dst_v 中数据写入的位置
- **item_size** (int64_t, 入参): 单个 KV 数据项的字节大小
- **dst_layout_dim** (int64_t, 入参): 目标 K/V 张量的布局维度，用于适配数据写入的维度规则
- **num_layers** (int64_t, 入参): 待处理的 KV 缓存层数，需与 src_k_layers 的实际层数匹配
- **page_size** (int64_t, 入参): KV 缓存的页大小，用于数据分片传输的粒度控制
- **head_num** (int64_t, 入参): 注意力头数量，适配 KV 缓存按头维度的传输逻辑
- **block_quota** (int64_t, 入参): 块配额，用于限制 CUDA 核函数的块资源使用
- **num_warps_per_block** (int64_t, 入参): 每个 CUDA 块的线程束数量，用于核函数的线程调度
### 返回值
无返回值，计算结果直接写入 dst_k 和 dst_v 张量中
### 约束与调用
- 所有张量必须位于 CUDA 设备上（算子基于 CUDA 实现）
- src_k_layers 的实际层数必须与入参 num_layers 严格匹配（代码中通过 TORCH_CHECK 校验）
- 支持的数据类型需与 CUDA 核函数兼容（如 float16、bfloat16 等常见深度学习张量类型）
- dst_layout_dim 需与 dst_k/dst_v 的实际维度结构匹配，否则会导致数据写入位置错误
- block_quota 和 num_warps_per_block 需符合 CUDA 设备的线程/块资源限制，避免核函数启动失败
### 调用示例
```python
import torch
import numpy as np
import mcoplib.sgl_kernel
# Set computation device
device = "cuda"
# Core parameters
num_layers = 2
capacity = 1024
item_size = 128
dst_layout_dim = capacity  # Layout dimension stride
# Specific parameters for _ph (PageHeadLayout)
page_size = 16
head_num = 4
idx_len = 16
block_quota = 8
num_warps = 4
# 1. Construct Source Tensors (Need Pointer Conversion)
# src_k/v_layers: [num_layers, capacity, item_size]
src_k_data = torch.randn(num_layers, capacity, item_size, dtype=torch.float16, device=device)
src_v_data = torch.randn_like(src_k_data)
# 2. Construct Destination Tensors (Direct Tensor, NO Pointer Conversion)
# dst_k/v: Raw data tensors. Shape depends on the specific layout, 
# ensuring sufficient size for testing.
dst_k = torch.zeros(num_layers, capacity, item_size, dtype=torch.float16, device=device)
dst_v = torch.zeros_like(dst_k)
# 3. Helper: Convert Source to UInt64 Pointer Tensor
def to_uint64_ptr(t):
    return torch.tensor(
        np.array([sub.data_ptr() for sub in t], dtype=np.uint64),
        device=device, dtype=torch.uint64
    )
src_k_ptrs = to_uint64_ptr(src_k_data)
src_v_ptrs = to_uint64_ptr(src_v_data)
# 4. Construct Index Tensors
src_idx = torch.arange(idx_len, device=device, dtype=torch.long)
dst_idx = torch.arange(idx_len, device=device, dtype=torch.long)
# Call the operator
# Signature: src_ptr, dst_data, src_ptr, dst_data, indices, ...
# Extra args: dst_layout_dim, num_layers, page_size, head_num, ...
torch.ops.sgl_kernel.transfer_kv_all_layer_lf_ph(
    src_k_ptrs,       # Source K: Pointer Tensor (UInt64)
    dst_k,            # Dest K:   Data Tensor (Float16)
    src_v_ptrs,       # Source V: Pointer Tensor (UInt64)
    dst_v,            # Dest V:   Data Tensor (Float16)
    src_idx,
    dst_idx,
    item_size,
    dst_layout_dim,   # arg 1
    num_layers,       # arg 2
    page_size,        # arg 3 (New)
    head_num,         # arg 4 (New)
    block_quota,
    num_warps
)
# Output results
torch.cuda.synchronize()
print("transfer_kv_all_layer_lf_ph computation completed")
```
## 135. transfer_kv_per_layer_mla
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def transfer_kv_per_layer_mla(
    src: torch.Tensor,
    dst: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    item_size: int,
    block_quote: int,
    num_warps_per_block: int
) -> None
```
### 功能描述
该算子基于 CUDA 实现**单一层的 KV（Key-Value）数据传输**，通过源索引张量（`src_indices`）和目标索引张量（`dst_indices`），将源张量（`src`）中的 KV 数据搬运到目标张量（`dst`）中，用于 KV 缓存相关的数据迁移操作。
- 计算公式：
  对于索引张量的每个线性索引 $n$ （ $0 \leq n < \text{len}(\text{src\\_indices})$ ），执行张量元素的转移操作：

$$
  \text{dst}[\text{dst\\_indices}[n]] = \text{src}[\text{src\\_indices}[n]]
$$

  同时需满足内存对齐约束：

$$
  \text{item\\_size} \% 8 == 0
$$

  各变量的维度与含义：
- $\text{src} \in \mathbb{T}^{*}$ ：源张量，数据类型为 $\mathbb{T}$ ，存储待转移的原始数据
- $\text{dst} \in \mathbb{T}^{*}$ ：目标张量，存储转移后的数据，数据类型与 $\text{src}$ 一致
- $\text{src\\_indices} \in \text{long}^{\text{N}}$ ：源索引张量（CUDA 张量）， $\text{N}$ 为索引长度，每个元素对应 $\text{src}$ 中待转移元素的索引
- $\text{dst\\_indices} \in \text{long}^{\text{N}}$ ：目标索引张量（CUDA 张量），长度与 $\text{src\\_indices}$ 相同（ $\text{len}(\text{dst\\_indices}) = \text{len}(\text{src\\_indices})$ ），每个元素对应 $\text{dst}$ 中存储转移元素的索引
- $\text{item\\_size}$ ：每个转移项的字节大小，需满足 $ \text{item\\_size} \% 8 == 0 $ 以保证内存对齐
- $\text{block\\_quota}$ ：CUDA 核函数的块资源配额，用于块级资源分配
- $\text{num\\_warps\\_per\\_block}$ ：每个 CUDA 块分配的 warps 数量，用于核函数的线程调度
- $n$ ：索引张量的线性索引，范围为 $0 \leq n < \text{N}$ ，其中 $\text{N} = \text{len}(\text{src\\_indices})$
### 参数说明
- **src** (const at::Tensor, 入参): 源 KV 数据张量，需存储于 CUDA 设备
- **dst** (const at::Tensor, 入参/出参): 目标 KV 数据张量，需存储于 CUDA 设备；传输完成后，数据会写入此张量
- **src_indices** (const at::Tensor, 入参): 源数据的索引张量，需存储于 CUDA 设备，用于指定从`src`中读取数据的位置
- **dst_indices** (const at::Tensor, 入参): 目标数据的索引张量，需存储于 CUDA 设备，用于指定向`dst`中写入数据的位置
- **item_size** (int64_t, 入参): 单个 KV 数据项的字节大小
- **block_quote** (int64_t, 入参): 与 CUDA 块相关的配置参数
- **num_warps_per_block** (int64_t, 入参): 每个 CUDA 块分配的 warp 数量
### 返回值
无返回值，计算结果直接写入 dst 和 dst 张量中
### 约束与调用
- 所有输入张量（`src`、`dst`、`src_indices`、`dst_indices`）必须位于 CUDA 设备上
- `src_indices` 必须是 CUDA 张量，且数据类型为`long`
- `dst_indices` 必须是 CUDA 张量，且数据类型为`long`
- `src_indices` 与 `dst_indices` 的长度必须完全一致
- `item_size` 必须能被 8 整除（即`item_size % 8 == 0`）
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
# 设置计算设备
device = "cuda"
# 核心参数
item_size = 128
idx_len = 16
block_quota = 8
num_warps = 4
# 1. 构造输入输出张量 (直接使用数据 Tensor)
# 假设数据形状为 [token_num, item_size]
src = torch.randn(1024, item_size, dtype=torch.float16, device=device)
dst = torch.zeros_like(src)
# 2. 构造索引张量
src_idx = torch.arange(idx_len, device=device, dtype=torch.long)
dst_idx = torch.arange(idx_len, device=device, dtype=torch.long)
# 调用算子
torch.ops.sgl_kernel.transfer_kv_per_layer_mla(
    src=src,
    dst=dst,
    src_indices=src_idx,
    dst_indices=dst_idx,
    item_size=item_size,
    block_quota=block_quota,
    num_warps_per_block=num_warps
)
# 输出结果
torch.cuda.synchronize()
print("transfer_kv_per_layer_mla computation completed")
```
## 136. transfer_kv_per_layer_mla_pf_lf
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def transfer_kv_per_layer_mla_pf_lf(
    src: torch.Tensor,
    dst: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    layer_id: int,
    item_size: int,
    src_layout_dim: int,
    block_quote: int,
    num_warps_per_block: int
) -> None
```
### 功能描述
该算子基于 CUDA 实现**带布局维度与层标识的单一层 KV（Key-Value）数据传输**，通过源索引张量（`src_indices`）、目标索引张量（`dst_indices`）及层标识（`layer_id`），结合源数据布局维度（`src_layout_dim`），将源张量（`src`）中的 KV 数据搬运到目标张量（`dst`）中，用于 KV 缓存场景下的层内数据迁移。
- 计算公式：
  对于索引张量的每个线性索引 $n$ （ $0 \leq n < \text{len}(\text{src\\_indices})$ ），结合指定层编号 $\text{layer\\_id}$ 执行张量元素的转移操作：

$$
  \text{dst}[\text{dst\\_indices}[n]] = \text{src}[\text{src\\_indices}[n] + \text{layer\\_id} \times \text{src\\_layout\\_dim}]
$$

  同时需满足内存对齐约束：

$$
  \text{item\\_size} \% 8 == 0
$$

  各变量的维度与含义：
- $\text{src} \in \mathbb{T}^{*}$ ：源张量，数据类型为 $\mathbb{T}$ ，包含多层数据（层间数据由 $\text{src\\_layout\\_dim}$ 分隔），存储待转移的原始数据
- $\text{dst} \in \mathbb{T}^{*}$ ：目标张量，存储转移后的数据，数据类型与 $\text{src}$ 一致
- $\text{src\\_indices} \in \text{long}^{\text{N}}$ ：源索引张量（CUDA 张量）， $\text{N}$ 为索引长度，每个元素对应 $\text{src}$ 中当前层内待转移元素的索引
- $\text{dst\\_indices} \in \text{long}^{\text{N}}$ ：目标索引张量（CUDA 张量），长度与 $\text{src\\_indices}$ 相同（ $\text{len}(\text{dst\\_indices}) = \text{len}(\text{src\\_indices})$ ），每个元素对应 $\text{dst}$ 中存储转移元素的索引
- $\text{layer\\_id}$ ：当前处理的层编号，用于定位 $\text{src}$ 中对应层的数据（当前层数据的起始偏移为 $\text{layer\\_id} \times \text{src\\_layout\\_dim}$ ）
- $\text{item\\_size}$ ：每个转移项的字节大小，需满足 $ \text{item\\_size} \% 8 == 0 $ 以保证内存对齐
- $\text{src\\_layout\\_dim}$ ：源张量的层内布局维度，用于计算当前层在 $\text{src}$ 中的数据偏移
- $\text{block\\_quota}$ ：CUDA 核函数的块资源配额，用于块级资源分配
- $\text{num\\_warps\\_per\\_block}$ ：每个 CUDA 块分配的 warps 数量，用于核函数的线程调度
- $n$ ：索引张量的线性索引，范围为 $0 \leq n < \text{N}$ ，其中 $\text{N} = \text{len}(\text{src\\_indices})$
### 参数说明
- **src** (const at::Tensor, 入参): 源 KV 数据张量，需存储于 CUDA 设备，作为数据读取的数据源。
- **dst** (const at::Tensor, 入参/出参): 目标 KV 数据张量，需存储于 CUDA 设备；数据传输完成后，结果直接写入此张量。
- **src_indices** (const at::Tensor, 入参): 源数据索引张量，需存储于 CUDA 设备，用于指定从`src`中读取数据的位置。
- **dst_indices** (const at::Tensor, 入参): 目标数据索引张量，需存储于 CUDA 设备，用于指定向`dst`中写入数据的位置。
- **layer_id** (int64_t, 入参): 当前待处理的 KV 数据所属的层标识。
- **item_size** (int64_t, 入参): 单个 KV 数据项的字节大小。
- **src_layout_dim** (int64_t, 入参): 源 KV 数据张量的布局维度参数，用于匹配数据存储结构。
- **block_quote** (int64_t, 入参): CUDA 核函数启动时的块级配置参数。
- **num_warps_per_block** (int64_t, 入参): 每个 CUDA 块分配的 warp 数量，用于控制 CUDA 并行计算的调度逻辑。
### 返回值
无返回值，数据传输结果直接写入`dst`张量中。
### 约束与调用
- 所有输入张量（`src`、`dst`、`src_indices`、`dst_indices`）必须存储在 CUDA 设备上。
- `src_indices` 需为 CUDA 张量，且数据类型为`long`（int64）。
- `dst_indices` 需为 CUDA 张量，且数据类型为`long`（int64）。
- `src_indices` 与 `dst_indices` 的张量长度必须完全一致。
- `item_size` 必须满足`item_size % 8 == 0`（即能被 8 整除）。
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
# 设置计算设备
device = "cuda"
# 核心参数
layer_id = 0
item_size = 128
src_layout_dim = 1024  # 源数据的布局维度跨度
idx_len = 16
block_quota = 8
num_warps = 4
# 1. 构造输入输出张量
src = torch.randn(2048, item_size, dtype=torch.float16, device=device)
dst = torch.zeros(1024, item_size, dtype=torch.float16, device=device)
# 2. 构造索引张量
src_idx = torch.arange(idx_len, device=device, dtype=torch.long)
dst_idx = torch.arange(idx_len, device=device, dtype=torch.long)
# 调用算子
torch.ops.sgl_kernel.transfer_kv_per_layer_mla_pf_lf(
    src=src,
    dst=dst,
    src_indices=src_idx,
    dst_indices=dst_idx,
    layer_id=layer_id,
    item_size=item_size,
    src_layout_dim=src_layout_dim,
    block_quota=block_quota,
    num_warps_per_block=num_warps
)
# 输出结果
torch.cuda.synchronize()
print("transfer_kv_per_layer_mla_pf_lf computation completed")
```
## 137. transfer_kv_all_layer_mla
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def transfer_kv_all_layer_mla(
    src_layers: torch.Tensor,
    dst_layers: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    item_size: int,
    num_layers: int,
    block_quote: int,
    num_warps_per_block: int
) -> None
```
### 功能描述
该算子基于 CUDA 实现**所有层的 KV（Key-Value）数据传输**：先校验源层张量（`src_layers`）的层数与指定总层数（`num_layers`）是否一致，再通过源索引张量（`src_indices`）、目标索引张量（`dst_indices`），将源层张量中的 KV 数据批量搬运到目标层张量（`dst_layers`）中，核心用于 KV 缓存场景下的多层数据迁移操作。
- 计算公式：
  对于索引张量的每个线性索引 $n$ （ $0 \leq n < \text{len}(\text{src\\_indices})$ ），执行多层张量的元素转移操作：

$$
  \text{dst\\_layers}[\text{dst\\_indices}[n]] = \text{src\\_layers}[\text{src\\_indices}[n]]
$$

  同时需满足层数匹配约束：

$$
  \text{num\\_layers} = \text{src\\_layers.size}(0)
$$

  及内存对齐约束：

$$
  \text{item\\_size} \% 8 == 0
$$

  各变量的维度与含义：
- $\text{src\\_layers} \in \mathbb{T}^{\text{num\\_layers} \times *}$ ：源层张量，数据类型为 $\mathbb{T}$ ，其第 0 维度长度等于 $\text{num\\_layers}$ ，存储待转移的多层原始数据
- $\text{dst\\_layers} \in \mathbb{T}^{\text{num\\_layers} \times *}$ ：目标层张量，存储转移后的多层数据，数据类型与 $\text{src\\_layers}$ 一致
- $\text{src\\_indices} \in \text{long}^{\text{N}}$ ：源索引张量（CUDA 张量）， $\text{N}$ 为索引长度，每个元素对应 $\text{src\\_layers}$ 中待转移元素的索引
- $\text{dst\\_indices} \in \text{long}^{\text{N}}$ ：目标索引张量（CUDA 张量），长度与 $\text{src\\_indices}$ 相同（ $\text{len}(\text{dst\\_indices}) = \text{len}(\text{src\\_indices})$ ），每个元素对应 $\text{dst\\_layers}$ 中存储转移元素的索引
- $\text{item\\_size}$ ：每个转移项的字节大小，需满足 $ \text{item\\_size} \% 8 == 0 $ 以保证内存对齐
- $\text{num\\_layers}$ ：参与转移的层数，与 $\text{src\\_layers}$ 的第 0 维度长度相等（ $\text{num\\_layers} = \text{src\\_layers.size}(0)$ ）
- $\text{block\\_quota}$ ：CUDA 核函数的块资源配额，用于块级资源分配
- $\text{num\\_warps\\_per\\_block}$ ：每个 CUDA 块分配的 warps 数量，用于核函数的线程调度
- $n$ ：索引张量的线性索引，范围为 $0 \leq n < \text{N}$ ，其中 $\text{N} = \text{len}(\text{src\\_indices})$
### 参数说明
- **src_layers** (const at::Tensor, 入参): 源所有层的 KV 数据张量，需存储于 CUDA 设备，作为多层数据读取的数据源。
- **dst_layers** (const at::Tensor, 入参/出参): 目标所有层的 KV 数据张量，需存储于 CUDA 设备；数据传输完成后，结果直接写入此张量。
- **src_indices** (const at::Tensor, 入参): 源数据索引张量，需存储于 CUDA 设备，用于指定从`src_layers`中读取数据的位置。
- **dst_indices** (const at::Tensor, 入参): 目标数据索引张量，需存储于 CUDA 设备，用于指定向`dst_layers`中写入数据的位置。
- **item_size** (int64_t, 入参): 单个 KV 数据项的字节大小。
- **num_layers** (int64_t, 入参): 待处理的 KV 数据总层数，需与`src_layers`的层数匹配。
- **block_quote** (int64_t, 入参): CUDA 核函数启动时的块级配置参数。
- **num_warps_per_block** (int64_t, 入参): 每个 CUDA 块分配的 warp 数量，用于控制 CUDA 并行计算的调度逻辑。
### 返回值
无返回值，数据传输结果直接写入`dst_layers`张量中。
### 约束与调用
- 所有输入张量（`src_layers`、`dst_layers`、`src_indices`、`dst_indices`）必须存储在 CUDA 设备上。
- `num_layers`必须与`src_layers.size (0)`（即源层张量的层数）完全一致，否则会触发参数合法性校验失败。
- `src_indices`需为 CUDA 张量，且数据类型为`long`（int64）。
- `dst_indices`需为 CUDA 张量，且数据类型为`long`（int64）。
- `src_indices`与`dst_indices`的张量长度必须完全一致。
- `item_size`必须满足`item_size % 8 == 0`（即能被 8 整除）。
### 调用示例
```python
import torch
import numpy as np
import mcoplib.sgl_kernel
# 设置计算设备
device = "cuda"
# 核心参数
num_layers = 2
capacity = 1024
item_size = 128
idx_len = 16
block_quota = 8
num_warps = 4
# 1. 构造基础数据张量 (Float16)
src_data = torch.randn(num_layers, capacity, item_size, dtype=torch.float16, device=device)
dst_data = torch.zeros_like(src_data)
# 2. 构造 UInt64 指针张量 (用于多层寻址)
def to_uint64_ptr(t):
    return torch.tensor(
        np.array([sub.data_ptr() for sub in t], dtype=np.uint64),
        device=device, dtype=torch.uint64
    )
src_layers_ptrs = to_uint64_ptr(src_data)
dst_layers_ptrs = to_uint64_ptr(dst_data)
# 3. 构造索引张量
src_idx = torch.arange(idx_len, device=device, dtype=torch.long)
dst_idx = torch.arange(idx_len, device=device, dtype=torch.long)
# 调用算子
torch.ops.sgl_kernel.transfer_kv_all_layer_mla(
    src_layers=src_layers_ptrs,  # UInt64 指针表
    dst_layers=dst_layers_ptrs,  # UInt64 指针表
    src_indices=src_idx,
    dst_indices=dst_idx,
    item_size=item_size,
    num_layers=num_layers,
    block_quota=block_quota,
    num_warps_per_block=num_warps
)
# 输出结果
torch.cuda.synchronize()
print("transfer_kv_all_layer_mla computation completed")
```
## 138. transfer_kv_all_layer_mla_lf_pf
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
def transfer_kv_all_layer_mla_lf_pf(
    src_layers: torch.Tensor,
    dst: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    item_size: int,
    dst_layout_dim: int,
    num_layers: int,
    block_quote: int,
    num_warps_per_block: int
) -> None
```
### 功能描述
该算子基于 CUDA 实现**带目标布局维度的所有层 KV（Key-Value）数据传输**：先校验源层张量（`src_layers`）的层数与指定总层数（`num_layers`）是否一致，再结合目标布局维度（`dst_layout_dim`），通过源索引张量（`src_indices`）、目标索引张量（`dst_indices`），将源层张量中的 KV 数据批量搬运到目标张量（`dst`）中，用于 KV 缓存场景下的多层数据迁移。
- 计算公式：
  对于索引张量的每个线性索引 $n$ （ $0 \leq n < \text{len}(\text{src\\_indices})$ ），执行多层源张量到目标张量的元素转移操作：

$$
  \text{dst}[\text{dst\\_indices}[n]] = \text{src\\_layers}[\text{src\\_indices}[n]]
$$

  同时需满足层数匹配约束：

$$
  \text{num\\_layers} = \text{src\\_layers.size}(0)
$$

  及内存对齐约束：

$$
  \text{item\\_size} \% 8 == 0
$$

  各变量的维度与含义：
- $\text{src\\_layers} \in \mathbb{T}^{\text{num\\_layers} \times *}$ ：源层张量，数据类型为 $\mathbb{T}$ ，其第 0 维度长度等于 $\text{num\\_layers}$ ，存储待转移的多层原始数据
- $\text{dst} \in \mathbb{T}^{*}$ ：目标张量，存储转移后的多层数据，数据类型与 $\text{src\\_layers}$ 一致
- $\text{src\\_indices} \in \text{long}^{\text{N}}$ ：源索引张量（CUDA 张量）， $\text{N}$ 为索引长度，每个元素对应 $\text{src\\_layers}$ 中待转移元素的索引
- $\text{dst\\_indices} \in \text{long}^{\text{N}}$ ：目标索引张量（CUDA 张量），长度与 $\text{src\\_indices}$ 相同（ $\text{len}(\text{dst\\_indices}) = \text{len}(\text{src\\_indices})$ ），每个元素对应 $\text{dst}$ 中存储转移元素的索引
- $\text{item\\_size}$ ：每个转移项的字节大小，需满足 $ \text{item\\_size} \% 8 == 0 $ 以保证内存对齐
- $\text{dst\\_layout\\_dim}$ ：目标张量的布局维度，用于目标张量的内存布局计算
- $\text{num\\_layers}$ ：参与转移的层数，与 $\text{src\\_layers}$ 的第 0 维度长度相等（ $\text{num\\_layers} = \text{src\\_layers.size}(0)$ ）
- $\text{block\\_quota}$ ：CUDA 核函数的块资源配额，用于块级资源分配
- $\text{num\\_warps\\_per\\_block}$ ：每个 CUDA 块分配的 warps 数量，用于核函数的线程调度
- $n$ ：索引张量的线性索引，范围为 $0 \leq n < \text{N}$ ，其中 $\text{N} = \text{len}(\text{src\\_indices})$
### 参数说明
- **src_layers** (const at::Tensor, 入参): 源所有层的 KV 数据张量，需存储于 CUDA 设备，作为多层数据读取的数据源。
- **dst** (const at::Tensor, 入参/出参): 目标 KV 数据张量，需存储于 CUDA 设备；数据传输完成后，结果直接写入此张量。
- **src_indices** (const at::Tensor, 入参): 源数据索引张量，需存储于 CUDA 设备，用于指定从`src_layers`中读取数据的位置。
- **dst_indices** (const at::Tensor, 入参): 目标数据索引张量，需存储于 CUDA 设备，用于指定向`dst`中写入数据的位置。
- **item_size** (int64_t, 入参): 单个 KV 数据项的字节大小。
- **dst_layout_dim** (int64_t, 入参): 目标 KV 数据张量的布局维度参数，用于匹配目标数据存储结构。
- **num_layers** (int64_t, 入参): 待处理的 KV 数据总层数，需与`src_layers`的层数匹配。
- **block_quote** (int64_t, 入参): CUDA 核函数启动时的块级配置参数。
- **num_warps_per_block** (int64_t, 入参): 每个 CUDA 块分配的 warp 数量，用于控制 CUDA 并行计算的调度逻辑。
### 返回值
无返回值，数据传输结果直接写入`dst`张量中。
### 约束与调用
- 所有输入张量（`src_layers`、`dst`、`src_indices`、`dst_indices`）必须存储在 CUDA 设备上。
- `num_layers`必须与`src_layers.size (0)`（即源层张量的层数）完全一致，否则会触发参数合法性校验失败。
- `src_indices`需为 CUDA 张量，且数据类型为`long`（int64）。
- `dst_indices`需为 CUDA 张量，且数据类型为`long`（int64）。
- `src_indices`与`dst_indices`的张量长度必须完全一致。
- `item_size`必须满足`item_size % 8 == 0`（即能被 8 整除）。
### 调用示例
```python
import torch
import numpy as np
import mcoplib.sgl_kernel
# 设置计算设备
device = "cuda"
# 核心参数
num_layers = 2
capacity = 1024
item_size = 128
dst_layout_dim = capacity  # 目标张量的布局维度
idx_len = 16
block_quota = 8
num_warps = 4
# 1. 构造源数据 (多层) 与 目标数据 (连续)
src_data = torch.randn(num_layers, capacity, item_size, dtype=torch.float16, device=device)
# 目标是一个连续的大张量 [num_layers, capacity, item_size]
dst_tensor = torch.zeros(num_layers, capacity, item_size, dtype=torch.float16, device=device)
# 2. 构造源指针张量 (UInt64)
def to_uint64_ptr(t):
    return torch.tensor(
        np.array([sub.data_ptr() for sub in t], dtype=np.uint64),
        device=device, dtype=torch.uint64
    )
src_layers_ptrs = to_uint64_ptr(src_data)
# 3. 构造索引张量
src_idx = torch.arange(idx_len, device=device, dtype=torch.long)
dst_idx = torch.arange(idx_len, device=device, dtype=torch.long)
# 调用算子
torch.ops.sgl_kernel.transfer_kv_all_layer_mla_lf_pf(
    src_layers=src_layers_ptrs,  # UInt64 指针表
    dst=dst_tensor,              # 直接使用数据张量 (at::Tensor)
    src_indices=src_idx,
    dst_indices=dst_idx,
    item_size=item_size,
    dst_layout_dim=dst_layout_dim,
    num_layers=num_layers,
    block_quota=block_quota,
    num_warps_per_block=num_warps
)
# 输出结果
torch.cuda.synchronize()
print("transfer_kv_all_layer_mla_lf_pf computation completed")
```
## 139. transfer_kv_direct
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def transfer_kv_direct(
    src_layers: List[torch.Tensor],
    dst_layers: List[torch.Tensor],
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    page_size: int
) -> None
```
### 功能描述
transfer_kv_direct 算子主要用于在不同的 KV Cache 层之间进行数据的直接传输与拷贝。其核心逻辑采用了贪婪策略来优化传输效率：算子会将索引数据移动到 CPU，遍历索引数组，自动检测“源索引（src）”和“目标索引（dst）”是否同时保持物理连续。如果检测到连续的块，它会将这些连续的页合并为一个大的批次，然后按层调用底层的 transfer_page_direct 函数进行批量传输。这种机制有效减少了碎片化的内存拷贝调用次数。
- 计算公式：

$$
  \text{dst\\_layers}[l][\text{dst\\_index} + k] = \text{src\\_layers}[l][\text{src\\_index} + k], \quad k \in [0, \text{num\\_tokens})
$$

  其中批量划分规则为：

$$
  \text{end\\_index} = 
  \begin{cases} 
  i+1, & \text{当 } (\text{src\\_indices}[i+1] - \text{src\\_indices}[i] \neq 1) \lor (\text{dst\\_indices}[i+1] - \text{dst\\_indices}[i] \neq 1) \\
  \text{num\\_indices}, & \text{当 } i = \text{num\\_indices} - 1
  \end{cases}
$$

  算子执行前需满足的合法性约束：

$$
  \begin{cases}
  \text{len}(\text{src\\_layers}) = \text{len}(\text{dst\\_layers}) \\
  \text{num\\_indices} = \text{len}(\text{src\\_indices}) = \text{len}(\text{dst\\_indices}) \\
  \text{page\\_size} > 0 \\
  \text{num\\_indices} \% \text{page\\_size} = 0
  \end{cases}
$$

  各变量的维度与含义：
- $\text{src\\_layers} \in \mathbb{List}[\mathbb{T}^{*}]$ ：源 KV 缓存层张量列表，每个张量为任意维度的 KV 缓存数据，数据类型为 $\mathbb{T}$ ，列表长度为 $\text{num\\_layers}$
- $\text{dst\\_layers} \in \mathbb{List}[\mathbb{T}^{*}]$ ：目标 KV 缓存层张量列表，与 $\text{src\\_layers}$ 的维度、数据类型、列表长度均一致，用于接收传输后的数据
- $\text{src\\_indices} \in \mathbb{Z}^{\text{num\\_indices}}$ ：源 KV 缓存的位置索引张量，元素为整数类型，用于索引源数据的位置
- $\text{dst\\_indices} \in \mathbb{Z}^{\text{num\\_indices}}$ ：目标 KV 缓存的位置索引张量，元素为整数类型，用于索引目标存储位置
- $\text{page\\_size} \in \mathbb{Z}^+$ ：批量处理的页大小，为正整数
- $\text{num\\_indices} \in \mathbb{Z}^+$ ：索引张量的元素总数，满足 $\text{num\\_indices} \% \text{page\\_size} = 0$
- $\text{num\\_layers} \in \mathbb{Z}^+$ ：KV 缓存的层数，即 $\text{len}(\text{src\\_layers})$
- $l$ ：KV 缓存层索引，范围为 $0 \leq l < \text{num\\_layers}$
- $\text{start\\_index} \in \mathbb{Z}$ ：批量传输的起始索引，范围为 $0 \leq \text{start\\_index} < \text{num\\_indices}$
- $\text{end\\_index} \in \mathbb{Z}$ ：批量传输的结束索引，范围为 $\text{start\\_index} < \text{end\\_index} \leq \text{num\\_indices}$
- $\text{num\\_tokens} \in \mathbb{Z}^+$ ：单批次传输的 token 数量，满足 $\text{num\\_tokens} = \text{end\\_index} - \text{start\\_index}$
- $\text{src\\_index} \in \mathbb{Z}$ ：单批次源数据的起始位置，即 $\text{src\\_indices}[\text{start\\_index}]$
- $\text{dst\\_index} \in \mathbb{Z}$ ：单批次目标数据的起始位置，即 $\text{dst\\_indices}[\text{start\\_index}]$
- $k$ ：单批次内的 token 偏移量，范围为 $0 \leq k < \text{num\\_tokens}$
- $i$ ：全局索引遍历变量，范围为 $0 \leq i < \text{num\\_indices}$
### 参数说明
- **src_layers** (const std::vector<at::Tensor>&, 入参): 源 KV Cache 层的张量列表
- **dst_layers** (std::vector<at::Tensor>, 入参/出参): 目标 KV Cache 层的张量列表，数据将被写入其中
- **src_indices** (const at::Tensor, 入参): 源数据的页索引张量
- **dst_indices** (const at::Tensor, 入参): 目标数据的页索引张量
- **page_size** (int64_t, 入参): 每一页的大小（以元素数量或特定单位计，代码中用于校验索引整除性）
### 返回值
无返回值，计算结果直接更新到 dst_layers 所指向的内存中
### 约束与调用
- src_layers 的数量必须等于 dst_layers 的数量
- src_indices 的元素个数必须等于 dst_indices 的元素个数
- page_size 必须大于 0
- src_indices 的元素总数必须能被 page_size 整除
- src_indices 和 dst_indices 必须为 int64（Long）类型的张量
- 索引张量会被显式拷贝到 CPU（. cpu ()）进行连续性判断，但实际的数据传输（transfer_page_direct）依然在原设备（通常是 GPU）上执行
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
# 设置计算设备
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "transfer_kv_direct 仅支持CUDA设备"
# 核心参数
num_layers = 2
page_size = 16
head_dim = 64
num_heads = 8
total_pages = 100
# 1. 构造 KV Cache 层
# 原始物理存储: [total_pages, num_heads, page_size, head_dim]
src_layers = []
dst_layers = []
for _ in range(num_layers):
    s = torch.randn(total_pages, num_heads, page_size, head_dim, dtype=torch.float16, device=device)
    d = torch.zeros(total_pages, num_heads, page_size, head_dim, dtype=torch.float16, device=device)
    src_layers.append(s)
    dst_layers.append(d)
# 【关键修复】算子需要 Token 级扁平视图: [Total_Tokens, Heads, Dim]
src_layers_flat = [t.view(-1, num_heads, head_dim) for t in src_layers]
dst_layers_flat = [t.view(-1, num_heads, head_dim) for t in dst_layers]
# 2. 构造索引 (Indices)
# 示例：Source Page 5 -> Dest Page 10
src_page_ids = [5, 6]
dst_page_ids = [10, 11]
src_indices_list = []
dst_indices_list = []
for s_id, d_id in zip(src_page_ids, dst_page_ids):
    # 计算扁平化后的 Token 索引范围
    src_indices_list.append(torch.arange(s_id * page_size, (s_id + 1) * page_size, device=device))
    dst_indices_list.append(torch.arange(d_id * page_size, (d_id + 1) * page_size, device=device))
src_indices = torch.cat(src_indices_list).to(dtype=torch.int64)
dst_indices = torch.cat(dst_indices_list).to(dtype=torch.int64)
# 3. 调用算子
torch.ops.sgl_kernel.transfer_kv_direct(
    src_layers_flat,
    dst_layers_flat,
    src_indices,
    dst_indices,
    page_size
)
print("transfer_kv_direct computation completed")
# 验证数据
is_equal = torch.allclose(src_layers[0][5], dst_layers[0][10])
print(f"Data verification (Source Page 5 == Dest Page 10): {is_equal}")
#  打印维度信息 
print("\n=== Tensor Dimensions Info ===")
print(f"Original Layer Shape (Page-based):   {src_layers[0].shape}")
print(f"Flattened Layer Shape (Token-based): {src_layers_flat[0].shape}")
print(f"Source Indices Shape:                {src_indices.shape}")
print(f"Dest Indices Shape:                  {dst_indices.shape}")
```
## 140. transfer_kv_per_layer_direct_pf_lf
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def transfer_kv_per_layer_direct_pf_lf(
    src_ptrs: List[torch.Tensor],
    dst_ptrs: List[torch.Tensor],
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    layer_id: int,
    page_size: int
) -> None
```
### 功能描述
该算子是 `transfer_kv_page_first_direct_impl` 的一个特化封装版本。它通过将模板参数 `IsLf2Pf` 设置为 `false` 来调用底层实现。
具体逻辑如下：
1. **调用路径**：直接调用 `transfer_kv_page_first_direct_impl<false>(...)`。
2. **核心逻辑**（源于其调用的 Impl 中的 `else` 分支）：
 - 遍历页（Pages）和层（Layers）。
 - 针对每一页和每一层，计算源和目标的偏移索引。
 - 调用 `transfer_page_direct` 进行实际的数据搬运。
 - **MLA 支持**：代码中包含针对 MLA（Multi-Head Latent Attention）的逻辑判断（通过检查 `src_ptrs.size () == 1`），如果不是 MLA (`! is_mla`)，则会进行额外的 `transfer_page_direct` 调用来处理后续数据。
 - 从函数命名后缀 `_pf_lf` 和模板参数 `false` 推断，该算子用于处理与“Layer First to Page First”相反或特定的内存布局转换（可能是 Page First to Layer First）。
 - 计算公式：

$$
  \text{dst\\_layer}[\text{dst\\_offset} + t] = \text{src\\_layer}[\text{src\\_offset} + t], \quad t \in [0, \text{batch\\_tokens})
$$

  其中批次偏移量与 token 数的计算规则：

$$
  \begin{cases}
  \text{src\\_offset} = \text{src\\_indices}[\text{batch\\_start}] \\
  \text{dst\\_offset} = \text{dst\\_indices}[\text{batch\\_start}] \\
  \text{batch\\_tokens} = \text{batch\\_end} - \text{batch\\_start}
  \end{cases}
$$

  批次划分的终止条件：

$$
  \text{batch\\_end} = 
  \begin{cases} 
  b+1, & \text{当 } (\text{src\\_indices}[b+1] - \text{src\\_indices}[b] \neq 1) \lor (\text{dst\\_indices}[b+1] - \text{dst\\_indices}[b] \neq 1) \\
  \text{total\\_indices}, & \text{当 } b = \text{total\\_indices} - 1
  \end{cases}
$$

  算子执行前的合法性约束：

$$
  \begin{cases}
  \text{total\\_indices} = \text{len}(\text{src\\_indices}) = \text{len}(\text{dst\\_indices}) \\
  \text{page\\_size} > 0 \\
  \text{total\\_indices} \% \text{page\\_size} = 0
  \end{cases}
$$

  各变量的维度与含义：
- $\text{src\\_layer} \in \mathbb{T}^{*}$ ：单层级的源 KV 缓存张量，数据类型为 $\mathbb{T}$ ，维度为适配 KV 缓存存储的任意维度
- $\text{dst\\_layer} \in \mathbb{T}^{*}$ ：单层级的目标 KV 缓存张量，数据类型、维度与 $\text{src\\_layer}$ 完全一致，用于接收当前层传输后的 KV 数据
- $\text{src\\_indices} \in \mathbb{Z}^{\text{total\\_indices}}$ ：当前层源 KV 缓存的位置索引张量，元素为整数类型，用于索引源数据的位置
- $\text{dst\\_indices} \in \mathbb{Z}^{\text{total\\_indices}}$ ：当前层目标 KV 缓存的位置索引张量，元素为整数类型，用于索引目标存储位置
- $\text{page\\_size} \in \mathbb{Z}^+$ ：批量处理的页大小，为正整数
- $\text{total\\_indices} \in \mathbb{Z}^+$ ：当前层索引张量的元素总数，满足 $\text{total\\_indices} \% \text{page\\_size} = 0$
- $\text{batch\\_start} \in \mathbb{Z}$ ：单批次传输的起始索引，范围为 $0 \leq \text{batch\\_start} < \text{total\\_indices}$
- $\text{batch\\_end} \in \mathbb{Z}$ ：单批次传输的结束索引，范围为 $\text{batch\\_start} < \text{batch\\_end} \leq \text{total\\_indices}$
- $\text{batch\\_tokens} \in \mathbb{Z}^+$ ：单批次传输的 token 数量，满足 $\text{batch\\_tokens} = \text{batch\\_end} - \text{batch\\_start}$
- $\text{src\\_offset} \in \mathbb{Z}$ ：单批次源数据在当前层 KV 缓存中的起始位置，即 $\text{src\\_indices}[\text{batch\\_start}]$
- $\text{dst\\_offset} \in \mathbb{Z}$ ：单批次目标数据在当前层 KV 缓存中的起始位置，即 $\text{dst\\_indices}[\text{batch\\_start}]$
- $t$ ：单批次内的 token 偏移量，范围为 $0 \leq t < \text{batch\\_tokens}$
- $b$ ：全局索引遍历变量，范围为 $0 \leq b < \text{total\\_indices}$
### 参数说明
- **src_ptrs** (const std::vector<at::Tensor>&, 入参): 源 KV Cache 的张量指针列表（通常包含 K 和 V 的 cache）
- **dst_ptrs** (std::vector<at::Tensor>, 入参/出参): 目标 KV Cache 的张量指针列表，数据将被写入其中
- **src_indices** (const at::Tensor&, 入参): 源数据的页索引张量
- **dst_indices** (const at::Tensor&, 入参): 目标数据的页索引张量
- **layer_id** (int64_t, 入参): 当前操作的基础层 ID，用于计算 offset
- **page_size** (int64_t, 入参): 页大小
### 返回值
- 无返回值 (void)。计算结果直接更新到 `dst_ptrs` 指向的内存中
### 约束与调用
- 底层校验（继承自 `transfer_kv_page_first_direct_impl`）：
- `src_indices` 和 `dst_indices` 的元素数量必须相等
- `page_size` 必须大于 0
- `src_indices` 的元素总数必须能被 `page_size` 整除
- 实现依赖：该函数是一个简单的 wrapper，所有具体的计算逻辑、循环遍历和 CUDA/CPU 索引处理均依赖于 `transfer_kv_page_first_direct_impl` 的实现
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
# 设置计算设备
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "此算子仅支持CUDA设备"
# 核心参数
num_layers = 2
page_size = 16
head_dim = 64
num_heads = 8
total_pages = 100
total_tokens = total_pages * page_size
# 1. 构造 KV Cache
# Destination: 标准的分层存储 List[Tensor]
# 物理存储: [total_pages, num_heads, page_size, head_dim] -> 展平为 [total_tokens, num_heads, head_dim]
dst_layers = []
for _ in range(num_layers):
    d = torch.zeros(total_pages, num_heads, page_size, head_dim, dtype=torch.float16, device=device)
    dst_layers.append(d)
dst_layers_flat = [t.view(-1, num_heads, head_dim) for t in dst_layers]
# Source: 聚合存储 (Fused)
# [Total_Tokens, Num_Layers, Num_Heads, Head_Dim]
src_fused = torch.randn(
    total_tokens, num_layers, num_heads, head_dim,
    dtype=torch.float16, device=device
)
# 算子要求 src_ptrs 是 vector<Tensor>，所以要把这个大张量包进列表
src_ptrs = [src_fused]
# 2. 构造索引 (Indices)
# 示例：Source Page 5 -> Dest Page 10
src_page_ids = [5, 6]
dst_page_ids = [10, 11]
src_indices_list = []
dst_indices_list = []
for s_id, d_id in zip(src_page_ids, dst_page_ids):
    src_indices_list.append(torch.arange(s_id * page_size, (s_id + 1) * page_size, device=device))
    dst_indices_list.append(torch.arange(d_id * page_size, (d_id + 1) * page_size, device=device))
src_indices = torch.cat(src_indices_list).to(dtype=torch.int64)
dst_indices = torch.cat(dst_indices_list).to(dtype=torch.int64)
# 3. 调用算子
# C++签名: transfer_kv_per_layer_direct_pf_lf(src_ptrs, dst_ptrs, src_indices, dst_indices, layer_id, page_size)
torch.ops.sgl_kernel.transfer_kv_per_layer_direct_pf_lf(
    src_ptrs,
    dst_layers_flat,
    src_indices,
    dst_indices,
    0, 
    page_size
)
print("transfer_kv_per_layer_direct_pf_lf computation completed")
#  打印维度信息 
print("\n=== Tensor Dimensions Info ===")
print(f"Source Fused Tensor Shape:     {src_fused.shape}")
print(f"Dest Layer 0 Shape (Flat):     {dst_layers_flat[0].shape}")
print(f"Source Indices Shape:          {src_indices.shape}")
print(f"Dest Indices Shape:            {dst_indices.shape}")
```