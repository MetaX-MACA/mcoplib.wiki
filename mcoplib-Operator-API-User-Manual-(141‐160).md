## 142. moe_fused_gate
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
## 143. prepare_moe_input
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
## 145. apply_shuffle_mul_sum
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
## 146. fused_moe_gate_opt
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
## 149. fused_silu_mul_dq_quant_interface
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
## 150. mx_awq_dequantize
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
## 153. tree_speculative_sampling_target_only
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
## 154. verify_tree_greedy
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
## 155. reconstruct_indices_from_tree_mask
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
## 156. build_tree_kernel_efficient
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
## 157. segment_packbits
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
- 算子内部直接通过 `data_ptr()` 访问地址，建议所有张量保持内存连续（Contiguous）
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
## 158. transfer_kv_per_layer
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
- **item_size** (int, 入参): 单个数据块的大小（通常为`head_dim * sizeof(dtype)`或页大小），用于计算内存偏移量。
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
## 159. transfer_kv_per_layer_pf_lf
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
## 160. transfer_kv_per_layer_ph_lf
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