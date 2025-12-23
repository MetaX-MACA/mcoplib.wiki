

# mcoplib算子加速库

mcoplib是一个支持LLM, CNN, DNN,CV等AI网络结构的综合算子库，不仅包含CUDA类AI算子，也包含Triton类AI算子，支持的算子类别非常丰富，从传统AI CV, CNN等常用算子，到LLM Dense/MOE等常用及融合算子。该项目目前支持了vllm-metax所依赖的所有cuda自定义算子， 支持了sglang 所依赖的cuda自定义算子, 支持了lmdeploy 所依赖的所有cuda类算子, 支持了大客户场景下的定制类cuda算子，也支持了传统CV类的CUDA算子。支持主流LLM模型推理训练时所依赖的主要算子，LLM模型包括：Qwen3， DeepSeek，Gemini, GLM等主流大语言模型。

以下是梳理的CUDA类算子API使用说明：

## 1. fused_bias_dropout

### 支持的产品型号
- Metax C500/C550/C588/C600/C588/C600
### 接口原型
```python
def fused_bias_dropout(
    input: at::Tensor,
    residual: at::Tensor,
    dropout_prob: float
) -> at::Tensor
```
### 功能描述
fused_bias_dropout 算子是面向 GPU 优化的融合计算算子，将残差逐元素相加与 dropout 操作合并执行，减少 GPU 显存的读写开销，常用于大语言模型的训练和推理（当前版本中 dropout 功能暂未实现，仅支持 dropout_prob=0.0 的场景）
- 计算公式：
	当前版本中，fused_bias_dropout 算子仅支持 dropout_prob=0.0
	$$
	\text{output}[i_1, i_2, ..., i_n] = \text{input}[i_1, i_2, ..., i_n] + \text{residual}[i_1, i_2, ..., i_n]
	$$
	其中：
	- $\text{input}$：输入张量，形状记为 $S = (s_1, s_2, ..., s_n)$，$n$ 为张量维度数
	- $\text{residual}$：残差张量，形状与 $\text{input}$ 完全一致（即 $S = (s_1, s_2, ..., s_n)$），用于与输入张量执行逐元素相加
	- $\text{output}$：输出张量，形状与 $\text{input}$ 完全一致（即 $S = (s_1, s_2, ..., s_n)$），存储逐元素相加的结果
	- $[i_1, i_2, ..., i_n]$：张量任意位置的多维索引，满足 $0 \leq i_k < s_k$（$k = 1, 2, ..., n$），覆盖张量所有元素
	- $+$：逐元素加法运算符号
### 参数说明
- **input** (at:: Tensor, 入参): 基础输入张量，用于参与逐元素相加运算，形状需与 residual 完全一致
- **residual** (at:: Tensor, 入参): 残差/偏置张量，用于与 input 执行逐元素相加，形状、数据类型需与 input 完全匹配
- **dropout_prob** (float, 入参): dropout 随机丢弃概率，当前版本仅支持取值为 0.0
### 返回值
at::Tensor: 输出张量，形状与 input、residual 完全一致，存储 input 与 residual 逐元素相加的结果（当前无 dropout 处理）
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- input 与 residual 的形状、数据类型必须完全一致
- dropout_prob 仅支持取值为 0.0，非 0 值的 dropout 功能暂未实现
- 支持的数据类型：float16（at::ScalarType::Half）、bfloat16（at::ScalarType::BFloat16）
- 当 input 的元素总数为 8 的倍数时，算子会启用更高效的向量化处理路径
### 调用示例
```python
import torch
import mcoplib.op as op
# 设置计算设备
device = "cuda"
# 定义张量形状
batch_size = 8
seq_len = 512
hidden_size = 4096
# 创建输入张量：需保证input和residual形状、数据类型完全一致
input_tensor = torch.randn(
    batch_size, seq_len, hidden_size,
    dtype=torch.float16,
    device=device,
    requires_grad=True  
)
residual_tensor = torch.randn_like(input_tensor)  
# 调用fused_bias_dropout算子
dropout_prob = 0.0
output_tensor = op.fused_bias_dropout(input_tensor, residual_tensor, dropout_prob)
print("fused_bias_dropout computation completed")
print(f"Input shape: {input_tensor.shape}")
print(f"Residual shape: {residual_tensor.shape}")
print(f"Output shape: {output_tensor.shape}")
print(f"Data type: {output_tensor.dtype}")
```
---
## 2. fused_rope_fwd
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def fused_rope_fwd(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    indexes: Optional[torch.Tensor] = None,
    force_bf16_attn: bool = False
) -> torch.Tensor
```
### 功能描述
fused_rope_fwd 算子实现 RoPE 旋转位置编码的前向计算，是 Transformer 模型中位置编码的核心操作之一。该算子融合了 QKV 张量中 Query（Q）与 Key（K）的旋转逻辑，通过 cos、sin 张量对 Q、K 进行旋转变换，最终输出处理后的 QKV 张量。
- 计算公式：
  对 $QKV$ 张量中的 Query（$Q$）和 Key（$K$）分别执行旋转位置编码变换，核心公式如下：
  $$
  \begin{cases}
  q'_0 = q_0 \cdot \cos(\theta) - q_1 \cdot \sin(\theta) \\
  q'_1 = q_0 \cdot \sin(\theta) + q_1 \cdot \cos(\theta) \\
  k'_0 = k_0 \cdot \cos(\theta) - k_1 \cdot \sin(\theta) \\
  k'_1 = k_0 \cdot \sin(\theta) + k_1 \cdot \cos(\theta)
  \end{cases}
  $$
  其中：
  - $qkv \in \mathbb{R}^{\text{seq} \times \text{qkv\_num} \times \text{num\_head} \times \text{head\_dim}}$：输入的 $QKV$ 融合张量
  - $q_0, q_1 \in \mathbb{R}^{\text{seq} \times \text{num\_head} \times \text{head\_dim\_half}}$：$Q$ 张量在 $\text{head\_dim}$ 维度拆分后的两部分（$\text{head\_dim\_half} = \text{head\_dim}/2$）
  - $k_0, k_1 \in \mathbb{R}^{\text{seq} \times \text{num\_head} \times \text{head\_dim\_half}}$：$K$ 张量在 $\text{head\_dim}$ 维度拆分后的两部分
  - $\cos (\theta), \sin (\theta) \in \mathbb{R}^{\text{seq} \times \text{head\_dim\_half}}$：对应位置的余弦、正弦位置编码张量
  - $\text{seq}$：序列长度，$\text{qkv\_num}$：$Q/K/V$ 的数量（通常为 $3$），$\text{num\_head}$：注意力头数，$\text{head\_dim}$：单头维度
  变换后合并结果并更新至原 $QKV$ 张量：
  $$
  \text{qkv}[..., :\text{head\_dim\_half}] = q'_0, \quad \text{qkv}[..., \text{head\_dim\_half}:] = q'_1
  $$
  $$
  \text{qkv}[..., :\text{head\_dim\_half}] = k'_0, \quad \text{qkv}[..., \text{head\_dim\_half}:] = k'_1
  $$
### 参数说明
- **qkv** (torch.Tensor, 入参/出参): 输入的 QKV 融合张量，形状为[seq, qkv_num, num_head, head_dim]，处理后的结果直接写入该张量并作为返回值
- **cos** (torch.Tensor, 入参): RoPE 对应的余弦值张量，其第二维度需与 head_dim 的一半（head_dim_half）匹配
- **sin** (torch.Tensor, 入参): RoPE 对应的正弦值张量，维度要求与 cos 完全一致
- **indexes** (Optional[torch.Tensor], 入参): 可选的序列索引张量，数据类型需为 long，若传入则用于定位当前序列对应的 cos/sin 值
- **force_bf16_attn** (bool, 入参): 是否强制使用 bfloat16 精度执行计算，默认值为 False
### 返回值
返回处理后的 QKV 张量（与输入 qkv 为同一张量，结果已直接写入）
### 约束与调用
- 所有输入张量必须部署在 CUDA 设备上
- 输入张量需满足内存连续性要求
- 支持的数据类型：float16（Half）、bfloat16
- qkv 维度约束：seq=qkv.size (0)、qkv_num=qkv.size (1)、num_head=qkv.size (2)、head_dim=qkv.size (3)，且 head_dim=2*cos.size (1)
- 若传入 indexes，其数据类型必须为 at::scalar_type::long
### 调用示例
```python
import torch
import mcoplib.op as op
device = "cuda"
# 定义张量维度
seq = 4096  # qkv.size(0)
qkv_num = 4  # qkv.size(1)
num_head = 64  # qkv.size(2)
head_dim = 128  # qkv.size(3)
head_dim_half = head_dim // 2  # 64，对应cos.size(1)
# 创建输入张量
qkv = torch.randn(seq, qkv_num, num_head, head_dim, dtype=torch.float16, device=device)
cos = torch.randn(seq, head_dim_half, dtype=torch.float16, device=device)
sin = torch.randn(seq, head_dim_half, dtype=torch.float16, device=device)
# 可选的indexes张量
indexes = torch.randint(0, seq, (seq,), dtype=torch.long, device=device)
# 若不需要indexes，可设为None：indexes = None
# 调用fused_rope_fwd算子
output_qkv = op.fused_rope_fwd(
    qkv,
    cos,
    sin,
    indexes,
    False
)
print("fused_rope_fwd computation completed")
print(f"Output QKV shape: {output_qkv.shape}")  # 应与输入qkv形状一致
```
---
## 3. fused_rope_bwd
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def fused_rope_bwd(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    indexes: Optional[torch.Tensor] = None,
    force_bf16_attn: bool = False
) -> torch.Tensor
```
### 功能描述
fused_rope_bwd 算子实现 RoPE（旋转位置编码）的反向传播计算，对应 fused_rope_fwd 的梯度回传逻辑。该算子通过 cos、sin 张量对 QKV 梯度张量执行反向旋转变换，完成梯度的反向传播处理
- 计算公式：
  对 $QKV$ 梯度张量中的 Query 梯度（$\nabla q$）和 Key 梯度（$\nabla k$）执行反向旋转变换，核心公式如下：
  $$
  \begin{cases}
  \nabla q'_0 = \nabla q_0 \cdot \cos(\theta) + \nabla q_1 \cdot \sin(\theta) \\
  \nabla q'_1 = -\nabla q_0 \cdot \sin(\theta) + \nabla q_1 \cdot \cos(\theta) \\
  \nabla k'_0 = \nabla k_0 \cdot \cos(\theta) + \nabla k_1 \cdot \sin(\theta) \\
  \nabla k'_1 = -\nabla k_0 \cdot \sin(\theta) + \nabla k_1 \cdot \cos(\theta)
  \end{cases}
  $$
  其中：
  - $\nabla \text{qkv} \in \mathbb{R}^{\text{seq} \times \text{qkv\_num} \times \text{num\_head} \times \text{head\_dim}}$：输入的 $QKV$ 融合梯度张量
  - $\nabla q_0, \nabla q_1 \in \mathbb{R}^{\text{seq} \times \text{num\_head} \times \text{head\_dim\_half}}$：$\nabla q$ 在 $\text{head\_dim}$ 维度拆分后的两部分
  - $\nabla k_0, \nabla k_1 \in \mathbb{R}^{\text{seq} \times \text{num\_head} \times \text{head\_dim\_half}}$：$\nabla k$ 在 $\text{head\_dim}$ 维度拆分后的两部分
  - $\cos (\theta), \sin (\theta) \in \mathbb{R}^{\text{seq} \times \text{head\_dim\_half}}$：对应位置的余弦、正弦位置编码张量（与前向一致）
  - $\text{seq}$：序列长度，$\text{qkv\_num}$：$Q/K/V$ 的数量，$\text{num\_head}$：注意力头数，$\text{head\_dim}$：单头维度
  变换后合并结果并更新至原 $QKV$ 梯度张量：
  $$
  \nabla \text{qkv}[..., :\text{head\_dim\_half}] = \nabla q'_0, \quad \nabla \text{qkv}[..., \text{head\_dim\_half}:] = \nabla q'_1
  $$
  $$
  \nabla \text{qkv}[..., :\text{head\_dim\_half}] = \nabla k'_0, \quad \nabla \text{qkv}[..., \text{head\_dim\_half}:] = \nabla k'_1
  $$
### 参数说明
- **qkv** (torch.Tensor, 入参/出参): 输入的 QKV 梯度张量，形状为[seq, qkv_num, num_head, head_dim]；处理后的梯度结果直接写入该张量并作为返回值
- **cos** (torch.Tensor, 入参): RoPE 对应的余弦值张量，其第二维度需与 head_dim 的一半（head_dim_half）匹配
- **sin** (torch.Tensor, 入参): RoPE 对应的正弦值张量，维度要求与 cos 完全一致
- **indexes** (Optional[torch.Tensor], 入参): 可选的序列索引张量，数据类型需为 long，若传入则用于定位当前序列对应的 cos/sin 值
- **force_bf16_attn** (bool, 入参): 是否强制使用 bfloat16 精度执行计算，默认值为 False
### 返回值
返回处理后的 QKV 梯度张量，与输入`qkv 为同一张量，结果已直接写入
### 约束与调用
- 所有输入张量必须部署在 CUDA 设备上
- 输入张量需满足内存连续性要求
- 支持的数据类型：float16（Half）、bfloat16
- qkv 维度约束：seq=qkv.size (0)、qkv_num=qkv.size (1)、num_head=qkv.size (2)、head_dim=qkv.size (3)，且`ead_dim = 2 * cos.size (1)
- 若传入 indexes，其数据类型必须为 at::scalar_type::long
### 调用示例
```python
import torch
import mcoplib.op as op
device = "cuda"
# 定义与前向一致的张量维度
seq = 4096
qkv_num = 4
num_head = 64
head_dim = 128
head_dim_half = head_dim // 2
# 创建反向传播的输入张量
qkv_grad = torch.randn(seq, qkv_num, num_head, head_dim, dtype=torch.float16, device=device)
# 复用前向的cos/sin
cos = torch.randn(seq, head_dim_half, dtype=torch.float16, device=device)
sin = torch.randn(seq, head_dim_half, dtype=torch.float16, device=device)
# 可选的indexes张量
indexes = torch.randint(0, seq, (seq,), dtype=torch.long, device=device)
# 调用fused_rope_bwd算子
output_qkv_grad = op.fused_rope_bwd(
    qkv_grad,
    cos,
    sin,
    indexes,
    False
)
print("fused_rope_bwd computation completed")
print(f"Output QKV gradient shape: {output_qkv_grad.shape}")
```
---
## 4. fused_bias_swiglu_fwd
### 支持的产品型号
- Metax C500/C550/C588/C600/C588/C600
### 接口原型
```python
def fused_bias_swiglu_fwd(
    input: at::Tensor
) -> at::Tensor
```
### 功能描述
fused_bias_swiglu_fwd 算子实现融合 Bias 的 SwiGLU 激活前向计算，是大模型（Transformer 类）中高效处理中间特征的算子。算子将张量沿最后一个维度分成两部分，并行计算 SwiGLU 激活，拆分后第一部分与 sigmoid (拆分后第二部分) 相乘，并通过算子融合减少内存读写开销
- 计算公式：
  $$
  \sigma(z) = \frac{1}{1 + e^{-z}}
  $$
  $$
  x_1 = \text{input}[..., :d] + b_1
  $$
  $$
  x_2 = \text{input}[..., d:] + b_2
  $$
  $$
  \text{output} = x_1 \odot \sigma(x_2)
  $$
  其中：
	- $\text{input} \in \mathbb{R}^{N \times M \times 2d}$ 是 CUDA 设备上的半精度（half/bfloat16）连续张量，$N$ 为 batch 维度，$M$ 为序列长度维度
	- $d = \frac{\text{input.size (-1)}}{2}$，即输入最后一维长度的 1/2（hidden_size 的 1/2）
	- $x_1$ 是输入张量沿最后一维拆分的前半部分，$x_2$ 是拆分的后半部分
	- $b_1, b_2$ 为对应维度的偏置项（当前实现中暂未启用，默认为 0）
	- $\sigma (z)$ 是 sigmoid 激活函数
	- $\odot$ 表示逐元素乘法
	- $\text{output} \in \mathbb{R}^{N \times M \times d}$ 是输出张量，与输入同设备、同数据类型
### 参数说明
- **input** (at:: Tensor, 入参): 基础输入张量，用于参与逐元素相加运算，形状需与 residual 完全一致
- **residual** (at:: Tensor, 入参): 残差/偏置张量，用于与 input 执行逐元素相加，形状、数据类型需与 input 完全匹配
- **dropout_prob** (float, 入参): dropout 随机丢弃概率，当前版本仅支持取值为 0.0
### 参数说明
- **input** (at:: Tensor, 入参): 前向计算的原始输入张量，用于执行融合 Bias 的 SwiGLU 激活计算。最后一维长度需为偶数，用于拆分为两等份，形状通常为「N×M×2d」（N 为 batch 维度、M 为序列长度维度、d 为 hidden_size 的 1/2）。
### 返回值
at::Tensor: 前向计算输出张量，与输入 input 同设备、同数据类型；形状为「N×M×d」（最后一维长度为 input 的 1/2），存储 input 经 SwiGLU 激活（拆分后前半部分×sigmoid (拆分后后半部分)）计算后的结果。
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- input 张量需为连续内存
- input 最后一维长度必须为偶数，需拆分为两等份用于 SwiGLU 计算
- 支持的数据类型：float16（at::ScalarType::Half）和 bfloat16（at::ScalarType::BFloat16）
- 当 input 的元素总数为 8 的倍数时，算子会启用更高效的向量化批量处理
- 偏置项（b1、b2）当前实现暂未启用，默认按 0 参与计算
### 调用示例
```python
import torch
import mcoplib.op as op
# 设置计算设备
device = "cuda"
# 定义张量形状
batch_size = 8
seq_len = 512
hidden_size = 4096 
# 创建前向输入张量
input_tensor = torch.randn(
    batch_size, seq_len, hidden_size,
    dtype=torch.float16,
    device=device,
    requires_grad=True
)
# 调用fused_bias_swiglu_fwd算子
output_tensor = op.fused_bias_swiglu_fwd(input_tensor)
print("fused_bias_swiglu_fwd computation completed")
print(f"Input shape: {input_tensor.shape}")
print(f"Output shape: {output_tensor.shape}") 
print(f"Data type: {output_tensor.dtype}")
print(f"Device: {output_tensor.device}")
```
---
## 5. fused_bias_swiglu_bwd
### 支持的产品型号
- Metax C500/C550/C588/C600/C588/C600
### 接口原型
```python
def fused_bias_swiglu_bwd(
    input: at::Tensor,
    grad_output: at::Tensor
) -> at::Tensor
```
### 功能描述
fused_bias_swiglu_bwd 算子实现 SwiGLU 激活对应的反向梯度计算，是大模型训练中保障梯度传播的关键算子。算子接收前向计算的原始输入张量和输出梯度张量，通过 CUDA 多线程并行，结合链式法则推导输入梯度，利用原输入计算 sigmoid 导数并与输出梯度相乘，输出与原输入维度一致的半精度梯度张量，为模型参数更新提供支撑
- 计算公式：
  $$
  \sigma(z) = \frac{1}{1 + e^{-z}}
  $$
  $$
  \sigma'(z) = \sigma(z) \cdot (1 - \sigma(z))
  $$
  $$
  x_1 = \text{input}[..., :d] + b_1
  $$
  $$
  x_2 = \text{input}[..., d:] + b_2
  $$
  $$
  \nabla x_1 = G \odot \sigma(x_2)
  $$
  $$
  \nabla x_2 = G \odot x_1 \odot \sigma'(x_2)
  $$
  $$
  \nabla \text{input} = \text{concat}(\nabla x_1, \nabla x_2, \text{dim}=-1)
  $$
  其中：
  - $\text{input} \in \mathbb{R}^{N \times M \times 2d}$ 是前向计算的原始输入张量（CUDA 设备、半精度、连续）
  - $G \in \mathbb{R}^{N \times M \times d}$ 是前向输出张量对应的梯度张量（与输入同设备、同数据类型）
  - $d = \frac{\text{input.size (-1)}}{2}$，与前向计算中$d$的定义一致
  - $x_1, x_2$ 是输入张量沿最后一维拆分的两部分，$b_1, b_2$ 为偏置项（暂未启用，默认为 0）
  - $\sigma (z)$ 是 sigmoid 函数，$\sigma' (z)$ 是 sigmoid 函数的导数
  - $\nabla x_1$ 是拆分前半部分$x_1$的梯度，$\nabla x_2$ 是拆分后半部分$x_2$的梯度
  - $\odot$ 表示逐元素乘法，$\text{concat}(\cdot, \cdot, \text{dim}=-1)$ 表示沿最后一维拼接
  - $\nabla \text{input} \in \mathbb{R}^{N \times M \times 2d}$ 是输出的输入梯度张量，与原始输入$\text{input}$维度、设备、数据类型完全一致
### 参数说明
- **input** (at:: Tensor, 入参): 前向计算时的原始输入张量，用于反向梯度推导的基础数据，需连续内存，形状为[N×M×2d]，与前向计算的 input 完全一致
- **grad_output** (at:: Tensor, 入参): 前向输出张量对应的梯度张量，用于传递反向传播的梯度信号, 需与 input 同设备、同数据类型且为连续内存. 形状与前向输出张量形状一致，最后一维长度为 input 的 1/2
### 返回值
at::Tensor: 输入梯度输出张量，与原始输入 input 同设备、同数据类型、同形状[N×M×2d], 存储通过链式法则推导的 input 对应的梯度值，为模型参数更新提供支撑
### 约束与调用
- 所有张量必须位于 CUDA 设备上，且 input 与 grad_output 需在同一设备
- input 和 grad_output 均需为连续内存，数据类型必须完全一致，仅支持 float16、bfloat16
- input 最后一维长度必须是 grad_output 最后一维长度的 2 倍，与前向计算的拆分逻辑匹配
- 当 grad_output 的元素总数为 8 的倍数时，算子会启用更高效的向量化批量处理
- 偏置项（b1、b2）当前实现暂未启用，梯度计算中默认按偏置为 0 推导
### 调用示例
```python
import torch
import mcoplib.op as op
# 设置计算设备
device = "cuda"
# 定义张量形状
batch_size = 8
seq_len = 512
hidden_size = 4096  
output_hidden_size = hidden_size // 2  
# 先执行前向计算
input_tensor = torch.randn(
    batch_size, seq_len, hidden_size,
    dtype=torch.float16,
    device=device,
    requires_grad=True
)
forward_output = fused_bias_swiglu_fwd(input_tensor)
# 创建输出梯度张量
grad_output = torch.randn_like(forward_output)
# 调用fused_bias_swiglu_bwd算子
grad_input = op.fused_bias_swiglu_bwd(input_tensor, grad_output)
print("fused_bias_swiglu_bwd computation completed")
print(f"Original input shape: {input_tensor.shape}")
print(f"Grad output shape: {grad_output.shape}")
print(f"Input gradient shape: {grad_input.shape}")  
print(f"Data type: {grad_input.dtype}")
print(f"Device: {grad_input.device}")
```
## 6. fused_repeat_kv_fwd
### 支持的产品型号
- Metax C500/C550/C588/C600/C588/C600
### 接口原型
```python
def fused_repeat_kv_fwd(
    input: at::Tensor,
    q_num_head: int,
    kv_num_head: int,
    head_dim: int
) -> at::Tensor
```
### 功能描述
fused_repeat_kv_fwd 是多查询注意力和组查询注意力场景下的前向融合算子，该算子将数量较少的 KV 头，重复扩展至与查询头相同的数量，同时拆分出 Q、K、V 三类张量，通过 CUDA 核融合操作替代 PyTorch 原生的多步操作，提升计算与内存访问效率
- 计算公式：
	输入张量形状：
	$$
	\text{input} \in \mathbb{R}^{\text{seq} \times \text{bs} \times \text{partition} \times (\text{q\_num\_head} + 2 \cdot \text{kv\_num\_head}) \cdot \text{head\_dim}}
	$$
	输出张量形状：
	$$
	\text{output} \in \mathbb{R}^{\text{seq} \times \text{bs} \times 3 \times \text{q\_num\_head} \times \text{head\_dim}}
	$$
	拆分输入为 Q、K、V 分量：
	$$
	\begin{cases}
	\text{Q}_{\text{input}} = \text{input}[..., :\text{q\_num\_head} \cdot \text{head\_dim}] \\
	\text{K}_{\text{input}} = \text{input}[..., \text{q\_num\_head} \cdot \text{head\_dim} : (\text{q\_num\_head} + \text{kv\_num\_head}) \cdot \text{head\_dim}] \\
	\text{V}_{\text{input}} = \text{input}[..., (\text{q\_num\_head} + \text{kv\_num\_head}) \cdot \text{head\_dim} :]
	\end{cases}
	$$
	KV 头重复次数：
	$$
	\text{repeat} = \frac{\text{q\_num\_head}}{\text{kv\_num\_head}}
	$$
	重复 KV 分量至匹配 Q 头数：
	$$
	\begin{cases}
	\text{K}_{\text{repeated}} = \text{repeat}(\text{K}_{\text{input}}, \text{dim}=3, \text{repeats}=\text{repeat}) \\
	\text{V}_{\text{repeated}} = \text{repeat}(\text{V}_{\text{input}}, \text{dim}=3, \text{repeats}=\text{repeat})
	\end{cases}
	$$
	映射至输出张量：
	$$
	\begin{cases}
	\text{output}[..., 0, :, :] = \text{reshape}(\text{Q}_{\text{input}}, [\text{seq}, \text{bs}, \text{q\_num\_head}, \text{head\_dim}]) \\
	\text{output}[..., 1, :, :] = \text{reshape}(\text{K}_{\text{repeated}}, [\text{seq}, \text{bs}, \text{q\_num\_head}, \text{head\_dim}]) \\
	\text{output}[..., 2, :, :] = \text{reshape}(\text{V}_{\text{repeated}}, [\text{seq}, \text{bs}, \text{q\_num\_head}, \text{head\_dim}])
	\end{cases}
	$$
	其中：
	- $\text{seq}$ 是序列长度
	- $\text{bs}$ 是 batch 大小
	- $\text{partition}$ 是张量在头维度的分片数
	- $\text{q\_num\_head}$ 是查询头总数
	- $\text{kv\_num\_head}$ 是键/值头总数
	- $\text{head\_dim}$ 是单个注意力头的维度
	- $\text{repeat}$ 是 KV 头需要重复的次数
### 参数说明
- **input** (at:: Tensor, 入参): 合并的 QKV 输入张量，形状为`[seq, bs, partition, (q_num_head+2*kv_num_head)*head_dim]`
- **q_num_head** (int, 入参): 查询头总数，需为 kv_num_head 的整数倍, 保证 KV 头可均匀重复扩展
- **kv_num_head** (int, 入参): 键/值头总数，与 q_num_head 配合确定 KV 头的重复次数
- **head_dim** (int, 入参): 单个注意力头的维度，用于计算输入/输出张量的维度大小
### 返回值
返回拆分并重复后的 QKV 张量（at::Tensor），形状为`[seq, bs, 3, q_num_head, head_dim]`，其中第 2 维的 3 分别对应 Q、K、V 三个分量
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- 输入张量需为 4 维连续存储的张量
- 支持的数据类型：仅 float16（Half）、bfloat16
- 查询头数 q_num_head 必须是 KV 头数 kv_num_head 的整数倍
- partition 参数需为合法分片数
- 输入/输出的维度需匹配，输入：`[seq, bs, partition, (q_num_head+kv_num_head*2)*head_dim]`，输出：`[seq, bs, 3, q_num_head, head_dim]`）
### 调用示例
```python
import torch
import mcoplib.op as op
device = "cuda"
# 定义算子参数
seq_len = 4096       
batch_size = 2       
partition = 2       
q_num_head = 128     
kv_num_head = 8      
head_dim = 128      
dtype = torch.bfloat16  
# 计算输入张量形状：
input_dim = (q_num_head // partition + 2 * (kv_num_head // partition)) * head_dim
qkv_input = torch.randn(
    seq_len, batch_size, partition, input_dim,
    dtype=dtype, device=device
)
# 调用fused_repeat_kv_fwd算子
output_fwd = op.fused_repeat_kv_fwd(
    qkv_input,
    q_num_head=q_num_head,
    kv_num_head=kv_num_head,
    head_dim=head_dim
)
print("fused_repeat_kv_fwd computation completed")
print(f"输入张量形状: {qkv_input.shape}")
print(f"输出张量形状: {output_fwd.shape}") 
```
---
## 7. fused_repeat_kv_bwd
### 支持的产品型号
- Metax C500/C550/C588/C600/C588/C600
### 接口原型
```python
def fused_repeat_kv_bwd(
    input: at::Tensor,
    q_num_head: int,
    kv_num_head: int,
    partition: int
) -> at::Tensor
```
### 功能描述
fused_repeat_kv_bwd 是 fused_repeat_kv_fwd 对应的反向传播算子，用于多查询注意力和组查询注意力场景下的梯度传递，该算子将前向扩展后的 KV 头维度对应的输出梯度累加汇总回原始 KV 头数量对应的输入梯度形状，实现自动微分的链式法则逻辑，通过 CUDA 核融合提升反向计算效率
- 计算公式：
	输入张量形状（前向输出梯度）：
	$$
	\text{input} \in \mathbb{R}^{\text{seq} \times \text{bs} \times 3 \times \text{q\_num\_head} \times \text{head\_dim}}
	$$
	输出张量形状（前向输入梯度）：
	$$
	\text{output} \in \mathbb{R}^{\text{seq} \times \text{bs} \times \text{partition} \times \frac{(\text{q\_num\_head} + 2 \cdot \text{kv\_num\_head}) \cdot \text{head\_dim}}{\text{partition}}}
	$$
	拆分输入为 Q、K、V 梯度分量：
	$$
	\begin{cases}
	\text{Q}_{\text{grad}} = \text{input}[..., 0, :, :] \\
	\text{K}_{\text{grad}} = \text{input}[..., 1, :, :] \\
	\text{V}_{\text{grad}} = \text{input}[..., 2, :, :]
	\end{cases}
	$$
	KV 头重复次数（与前向一致）：
	$$
	\text{repeat} = \frac{\text{q\_num\_head}}{\text{kv\_num\_head}}
	$$
	累加 KV 梯度至原始头数：
	$$
	\begin{cases}
	\text{K}_{\text{grad\_agg}} = \text{sum}\left( 
	    \text{reshape}(\text{K}_{\text{grad}}, [\text{seq}, \text{bs}, \text{repeat}, \text{kv\_num\_head}, \text{head\_dim}]), 
	    \text{dim}=2 
	\right) \\
	\text{V}_{\text{grad\_agg}} = \text{sum}\left( 
	    \text{reshape}(\text{V}_{\text{grad}}, [\text{seq}, \text{bs}, \text{repeat}, \text{kv\_num\_head}, \text{head\_dim}]), 
	    \text{dim}=2 
	\right)
	\end{cases}
	$$
	将各梯度分量展平为 2D（最后一维合并）：
	$$
	\text{Q}_{\text{grad\_flat}} = \text{reshape}(\text{Q}_{\text{grad}}, [\text{seq}, \text{bs}, \text{q\_num\_head} \cdot \text{head\_dim}])
	$$
	$$
	\text{K}_{\text{grad\_agg\_flat}} = \text{reshape}(\text{K}_{\text{grad\_agg}}, [\text{seq}, \text{bs}, \text{kv\_num\_head} \cdot \text{head\_dim}])
	$$
	$$
	\text{V}_{\text{grad\_agg\_flat}} = \text{reshape}(\text{V}_{\text{grad\_agg}}, [\text{seq}, \text{bs}, \text{kv\_num\_head} \cdot \text{head\_dim}])
	$$
	拼接展平后的梯度分量（沿最后一维）：
	$$
	\text{concat\_grad} = \text{concat}(\text{Q}_{\text{grad\_flat}}, \text{K}_{\text{grad\_agg\_flat}}, \text{V}_{\text{grad\_agg\_flat}}, \text{dim}=-1)
	$$
	分片输出梯度（还原为输入张量的形状）：
	$$
	\text{output} = \text{reshape}(\text{concat\_grad}, [
	    \text{seq}, \text{bs}, \text{partition}, \\
	    \frac{(\text{q\_num\_head} + 2 \cdot \text{kv\_num\_head}) \cdot \text{head\_dim}}{\text{partition}}
	])
	$$
	约束条件：
	$$
	(\text{q\_num\_head} + 2 \cdot \text{kv\_num\_head}) \cdot \text{head\_dim} \quad \text{必须能被} \quad \text{partition} \quad \text{整除}
	$$
	其中：
	- $\text{seq}$ 是序列长度
	- $\text{bs}$ 是 batch 大小
	- $\text{partition}$ 是张量在头维度的分片数（用于张量并行）
	- $\text{q\_num\_head}$ 是查询头总数
	- $\text{kv\_num\_head}$ 是键/值头总数
	- $\text{head\_dim}$ 是单个注意力头的维度
	- $\text{repeat}$ 是 KV 头在前向过程中重复的次数（必须为整数）
	- $\text{concat\_grad}$ 是拼接后的梯度张量（展平状态）
	- $\text{K}_{\text{grad\_agg}}$、$\text{V}_{\text{grad\_agg}}$ 是累加后的 KV 梯度（还原至原始 KV 头数）
	- $\text{Q}_{\text{grad\_flat}}$、$\text{K}_{\text{grad\_agg\_flat}}$、$\text{V}_{\text{grad\_agg\_flat}}$ 是各梯度展平后的中间变量
### 参数说明
- **input** (at:: Tensor, 入参): 前向输出张量的梯度，形状为[seq, bs, 3, q_num_head, head_dim]，与 fused_repeat_kv_fwd 的输出形状一致
- **q_num_head** (int, 入参): 查询头总数，需为 kv_num_head 的整数倍，与前向算子保持一致
- **kv_num_head** (int, 入参): 键/值头总数，用于确定梯度累加的分组数量
- **partition** (int, 入参): 张量在头维度的分片数，用于张量并行，需满足`(q_num_head+2*kv_num_head)*head_dim` 能被其整除
### 返回值
返回前向输入张量的梯度（at::Tensor），形状为`[seq, bs, partition, (q_num_head+2*kv_num_head)*head_dim/partition]`，与 `fused_repeat_kv_fwd` 的输入形状匹配
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- 输入张量需为 5 维连续存储的张量
- 支持的数据类型：仅 float16（Half）、bfloat16
- 查询头数 q_num_head 必须是 KV 头数 kv_num_head 的整数倍
- 输入张量的最后一维维度需与 head_dim 匹配
- 输出张量的维度由输入维度与 partition 参数计算生成，需满足 `(q_num_head+kv_num_head*2)*head_dim/partition` 的合法性
- 输入/输出的维度需匹配，输入：`[seq, bs, partition, (q_num_head+kv_num_head*2)*head_dim]`，输出：`[seq, bs, partition, (q_num_head+kv_num_head*2)*head_dim/partition]`
### 调用示例
```python
import torch
import mcoplib.op as op
device = "cuda"
# 复用fused_repeat_kv_fwd的参数配置
seq_len = 4096
batch_size = 2
partition = 2
q_num_head = 128
kv_num_head = 8
head_dim = 128
dtype = torch.bfloat16
# 先获取fused_repeat_kv_fwd的输出（作为反向算子的输入）
fwd_output = torch.randn(
    seq_len, batch_size, 3, q_num_head, head_dim,
    dtype=dtype, device=device
)
# 调用fused_repeat_kv_bwd算子
output_bwd = op.fused_repeat_kv_bwd(
    fwd_output,
    q_num_head,
    kv_num_head,
    partition
)
print("fused_repeat_kv_bwd computation completed")
print(f"输入张量形状: {fwd_output.shape}")
print(f"输出张量形状: {output_bwd.shape}")  
```
---
## 8. fused_gelu_fwd
### 支持的产品型号
- Metax C500/C550/C588/C600/C588/C600
### 接口原型
```python
def fused_gelu_fwd(
    input: torch.Tensor,
    bias: torch.Tensor
) -> torch.Tensor
```
### 功能描述
fused_gelu_fwd 算子实现了加偏置和 GELU 激活的融合计算操作。该算子首先将偏置张量按 input 的 hidden 维度对应叠加到输入张量上，随后对叠加结果应用 GELU 激活函数。融合操作减少了中间结果的内存读写次数，提升计算效率，常用于神经网络激活层前的偏置叠加与激活组合流程。
- 计算公式：
	加偏置操作：  
	$$
	  T_{b, s, h} = \text{input}_{b, s, h} + \text{bias}_h
	$$
	GELU 激活操作，标准正态分布累积分布函数近似：  
	$$
	  \text{output}_{b, s, h} = T_{b, s, h} \cdot 0.5 \cdot \left(1 + \text{erf}\left(\frac{T_{b, s, h}}{\sqrt{2}}\right)\right)
	$$
	其中：  
	- $\text{input} \in \mathbb{R}^{B \times S \times H}$ 为输入张量（$B$=batchsize，$S$=序列长度，$H$=hidden 维度）；  
	- $\text{bias} \in \mathbb{R}^H$ 为偏置张量，通过广播机制匹配 $\text{input}$ 的 $H$ 维度；  
	- $T$ 为加偏置后的中间张量（形状与 $\text{input}$ 一致）；  
	- $\text{erf}(\cdot)$ 为误差函数；  
	- $\text{output} \in \mathbb{R}^{B \times S \times H}$ 为最终输出张量，形状与 $\text{input}$ 一致。  
### 参数说明
- **input** (torch.Tensor, 入参): 待处理的输入张量，需进行加偏置与 GELU 激活计算
- **bias** (torch.Tensor, 入参): 偏置张量，形状需匹配 input 的 hidden 维度
### 返回值
返回 torch.Tensor 类型的输出张量，形状与 input 完全一致，存储计算结果
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- input 需包含 hidden 维度
- bias 的形状需与 input 的 hidden 维度匹配
- 支持的数据类型：float32, float16, bfloat16
### 调用示例
```python
import torch
import mcoplib.op as op
device = "cuda"
# 参数配置
batch_size = 2
seq_len = 1024
hidden_size = 768  
dtype = torch.bfloat16 
# 创建输入张量
input = torch.randn(
    batch_size, seq_len, hidden_size,
    dtype=dtype, device=device
)
bias = torch.randn(
    hidden_size,  
    dtype=dtype, device=device
)
# 调用fused_gelu_fwd算子
output_fwd = op.fused_gelu_fwd(input, bias)
# 验证输出
print("fused_gelu_fwd computation completed")
print(f"输入input形状: {input.shape}")
print(f"输入bias形状: {bias.shape}")
print(f"输出output_fwd形状: {output_fwd.shape}")
```
---
## 9. fused_gelu_bwd
### 支持的产品型号
- Metax C500/C550/C588/C600/C588/C600
### 接口原型
```python
def fused_gelu_bwd(
    input: torch.Tensor,
    input1: torch.Tensor,
    bias: torch.Tensor
) -> torch.Tensor
```
### 功能描述
fused_gelu_bwd 算子实现了加偏置和 GELU 激活的反向传播融合计算。该算子根据前向计算的输入张量、偏置张量，以及上游传递的梯度张量，计算得到对应前向输入的梯度结果。融合操作减少了反向传播的内存交互开销，提升计算效率，是 fused_gelu_fwd 算子的配套反向算子
- 计算公式：
	前向加偏置的中间张量：  
	$$
	  T_{b, s, h} = \text{input}_{b, s, h} + \text{bias}_h
	$$
	GELU 函数在 $T$ 处的导数，链式法则中间项：  
	$$
	  \text{gelu\_deriv}_{b, s, h} = 0.5 \cdot \left(1 + \text{erf}\left(\frac{T_{b, s, h}}{\sqrt{2}}\right)\right) + \frac{T_{b, s, h}}{\sqrt{2\pi}} \cdot \exp\left(-\frac{T_{b, s, h}^2}{2}\right)
	$$
	输入张量 $\text{input}$ 的梯度，链式法则传递上游梯度：  
	$$
	  \text{output}_{b, s, h} = \text{input1}_{b, s, h} \cdot \text{gelu\_deriv}_{b, s, h}
	$$
	其中：  
	- $\text{input} \in \mathbb{R}^{B \times S \times H}$ 为前向输入张量；  
	- $\text{input1} \in \mathbb{R}^{B \times S \times H}$ 为上游传递的梯度张量（对应前向输出 $\text{output}$ 的梯度）；  
	- $\text{bias} \in \mathbb{R}^H$ 为前向使用的偏置张量；  
	- $T$ 为前向加偏置后的中间张量（形状与 $\text{input}$ 一致）；  
	- $\text{gelu\_deriv}$ 为 GELU 函数在 $T$ 处的导数张量（形状与 $\text{input}$ 一致）；  
	- $\text{output} \in \mathbb{R}^{B \times S \times H}$ 为最终输出张量（对应前向输入 $\text{input}$ 的梯度，形状与 $\text{input}$ 一致）；  
	- $\text{erf}(\cdot)$ 为误差函数，$\exp (\cdot)$ 为指数函数。
### 参数说明
- **input** (torch.Tensor, 入参): 前向计算时的输入张量
- **input1** (torch.Tensor, 入参): 上游传递的梯度张量，对应 fused_gelu_fwd 输出的梯度
- **bias** (torch.Tensor, 入参): 前向计算时使用的偏置张量，形状需匹配 input 的 hidden 维度
### 返回值
返回 torch.Tensor 类型的输出张量，形状与 input 完全一致，存储对应前向输入的梯度计算结果
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- input 与 input1 的形状必须完全相同
- bias 的形状需与 input 的 hidden 维度匹配
- 支持的数据类型：float32, float16, bfloat16
### 调用示例
```python
import torch
import mcoplib.op as op
device = "cuda"
# 复用fused_gelu_fwd的参数配置
batch_size = 2
seq_len = 1024
hidden_size = 768
dtype = torch.bfloat16
# 创建输入张量
input = torch.randn( 
    batch_size, seq_len, hidden_size,
    dtype=dtype, device=device
)
input1 = torch.randn( 
    batch_size, seq_len, hidden_size,
    dtype=dtype, device=device
)
bias = torch.randn(  
    hidden_size,
    dtype=dtype, device=device
)
# 调用fused_gelu_bwd算子
output_bwd = op.fused_gelu_bwd(input, input1, bias)
# 验证输出
print("fused_gelu_bwd computation completed")
print(f"前向input形状: {input.shape}")
print(f"上游梯度input1形状: {input1.shape}")
print(f"输出output_bwd形状: {output_bwd.shape}")
```
---
## 10. moe_swiglu_dynamic_quantize
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def moe_swiglu_dynamic_quantize(
    scatter_tokens: torch.Tensor,
    smooth_scale: torch.Tensor,
    experts_tokens_start: torch.Tensor,
    experts_tokens_count: torch.Tensor,
    y: torch.Tensor,
    per_tokens_scale: torch.Tensor,
    total_experts_num: int
) -> None
```
### 功能描述
moe_swiglu_dynamic_quantize 算子实现混合专家（MoE）架构下 SwigLU 计算的动态量化逻辑。该算子针对分散的 tokens 数据，结合各专家对应的 tokens 分布信息（起始位置、数量）与平滑缩放因子，执行动态量化处理，输出量化后的结果张量及每个 token 对应的缩放因子，以此提升 MoE 模块的计算效率并降低内存开销。
- 计算公式：
	对于第 $k$ 个专家（$k \in \{0, 1, ..., K-1\}$，$K = \text{total\_experts\_num}$）：
	$$
	X_k = \text{scatter\_tokens}[s_k : s_k + c_k, :]
	$$
	其中：
	- $s_k = \text{experts\_tokens\_start}[k]$：第$k$个专家的 tokens 在$\text{scatter\_tokens}$中的起始索引
	- $c_k = \text{experts\_tokens\_count}[k]$：第$k$个专家包含的 tokens 数量
	平滑缩放处理，对专家$k$的 tokens 子集应用平滑缩放因子：
	$$
	X_k' = X_k \odot S_k
	$$
	其中：
	- $S_k = \text{smooth\_scale}[k, :] \in \mathbb{R}^D$（$D = \text{hidden\_size}$为隐藏层维度）
	- $\odot$表示逐元素乘法（$S_k$广播至$X_k$的形状$[c_k, D]$）
	逐 token 动态缩放因子计算，对于$X_k'$中的第$i$个 token $x'_i \in \mathbb{R}^D$（$i \in \{0, 1, ..., c_k-1\}$），计算其缩放因子：
	$$
	\text{scale}_i = \max_{j=1..D} |x'_{i,j}|
	$$
	动态量化输出，将缩放后的 token 值归一化到缩放因子范围内，得到量化结果：
	$$
	y_{s_k + i, :} = \frac{x'_{i, :}}{\text{scale}_i}
	$$
	同时记录该 token 对应的缩放因子：
	$$
	\text{per\_tokens\_scale}[s_k + i] = \text{scale}_i
	$$
	融合操作的单步表达式：
	$$
	\text{moe\_swiglu\_dynamic\_quantize}(\text{scatter\_tokens}, \text{smooth\_scale}, \text{experts\_tokens\_start}, \text{experts\_tokens\_count}, K) = \left( y, \text{per\_tokens\_scale} \right)
	$$
	其中，
	- $K = \text{total\_experts\_num}$：混合专家架构的专家总数
	- $\text{scatter\_tokens} \in \mathbb{R}^{N \times D}$：所有专家的分散 tokens 集合（$N$为总 token 数）
	- $D = \text{hidden\_size}$：tokens 的隐藏层维度
	- $y \in \mathbb{R}^{N \times D}$：量化后的输出张量（结果写入出参）
	- $\text{per\_tokens\_scale} \in \mathbb{R}^N$：每个 token 对应的动态缩放因子（结果写入出参）
### 参数说明
- **scatter_tokens** (torch.Tensor, 入参): 分散的 tokens 输入张量，形状为[总 token 数, hidden_size]，存储待量化的 MoE tokens 数据
- **smooth_scale** (torch.Tensor, 入参): 平滑缩放因子张量，形状为[total_experts_num, hidden_size]，用于 SwigLU 计算中的缩放调整
- **experts_tokens_start** (torch.Tensor, 入参): 各专家对应的 tokens 起始位置张量，形状为[total_experts_num]，标记每个专家的 tokens 在 scatter_tokens 中的起始索引
- **experts_tokens_count** (torch.Tensor, 入参): 各专家对应的 tokens 数量张量，形状为[total_experts_num]，标记每个专家包含的 tokens 数量
- **y** (torch.Tensor, 出参): 量化后的输出张量，形状与 scatter_tokens 一致（[总 token 数, hidden_size]），存储动态量化后的结果
- **per_tokens_scale** (torch.Tensor, 出参): 每个 token 对应的缩放因子张量，形状为[总 token 数]，存储动态量化过程中每个 token 对应的缩放系数
- **total_experts_num** (int, 入参): 混合专家架构中的专家总数量
### 返回值
无返回值，量化结果直接写入出参张量 y，每个 token 的缩放因子直接写入出参张量 per_tokens_scale 中
### 约束与调用
- 所有输入/输出张量必须位于 CUDA 设备上
- 输入张量需满足连续存储约束
- scatter_tokens 的维度需为 2 维, 总 token 数×hidden_size
- experts_tokens_start、experts_tokens_count 的长度必须与 total_experts_num 一致
- 支持的数据类型：float16、bfloat16、float32, 对应代码中类型转换逻辑支持的类型
- smooth_scale 的形状需匹配[total_experts_num, hidden_size]，与 scatter_tokens 的 hidden_size 维度一致
### 调用示例
```python
import torch
import mcoplib.op as op
device = "cuda"
# 定义参数
total_experts_num = 8  
num_tokens = 2048    
hidden_size = 4096     
# 输入张量：scatter_tokens（待量化的token特征）
scatter_tokens = torch.randn(
    num_tokens, hidden_size,
    dtype=torch.float16, 
    device=device, 
    requires_grad=True
)
# 输入张量：smooth_scale（量化的平滑缩放系数）
smooth_scale = torch.randn(
    total_experts_num, 3, hidden_size//2, 2,
    dtype=torch.float32,
    device=device,
    requires_grad=True
)
# 元数据：每个专家的token数量（experts_token_count）
experts_token_count = torch.randint(
    low=1, high=10,
    size=(total_experts_num,),
    dtype=torch.int32,
    device=device
)
# 确保总token数不超过num_tokens，调整最后一个专家的count
experts_token_count[-1] = num_tokens - experts_token_count[:-1].sum()
# 元数据：每个专家的token起始索引（experts_token_start）
experts_token_start = torch.zeros_like(experts_token_count)
for i in range(1, total_experts_num):
    experts_token_start[i] = experts_token_start[i-1] + experts_token_count[i-1]
# 输出张量：量化后的token（y）
y = torch.empty(
    num_tokens, hidden_size//2,
    dtype=torch.int8,
    device=device
)
# 输出张量：每个token的量化缩放系数（per_tokens_scale）
per_tokens_scale = torch.empty(
    num_tokens, hidden_size//2,
    dtype=torch.float32,
    device=device
)
# 调用moe_swiglu_dynamic_quantize算子
op.moe_swiglu_dynamic_quantize(
    scatter_tokens=scatter_tokens,
    smooth_scale=smooth_scale,
    experts_token_start=experts_token_start,
    experts_token_count=experts_token_count,
    y=y,
    per_tokens_scale=per_tokens_scale,
    total_experts_num=total_experts_num
)
print("moe_swiglu_dynamic_quantize computation completed")
print(f"Output y shape: {y.shape}, data type: {y.dtype}")
print(f"Output per_tokens_scale shape: {per_tokens_scale.shape}, data type: {per_tokens_scale.dtype}")
```
---
## 11. moe_softmax_topk
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def moe_softmax_topk(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    gating_output: torch.Tensor,
    pre_softmax: bool
) -> None
```
### 功能描述
moe_softmax_topk 算子实现混合专家（MoE）架构下 gating 网络输出的 Top-K Softmax 处理逻辑。该算子接收 gating 网络的输出张量，根据 pre_softmax 标记判断是否对输入执行 Softmax 计算，随后筛选出每个 token 对应的 Top-K 个专家的权重与索引，最终将结果写入指定的输出张量，为 MoE 架构的专家选择环节提供核心的 Top-K 专家信息。
- 计算公式
	对于第 $k$ 个专家（$k \in \{0, 1, ..., K-1\}$，其中 $K = \text{total\_experts\_num}$），从输入张量 scatter_tokens 中提取属于该专家的 tokens 子集 $X_k$：
	$$
	X_k = \text{scatter\_tokens}[s_k : s_k + c_k, :]
	$$
	其中：
	- $s_k = \text{experts\_tokens\_start}[k]$：第 $k$ 个专家的 tokens 在 scatter_tokens 中的起始索引。
	- $c_k = \text{experts\_tokens\_count}[k]$：第 $k$ 个专家包含的 tokens 数量。
	- 提取后，$X_k$ 的形状为 $[c_k, D]$，其中 $D = \text{hidden\_size}$ 是隐藏层维度。
	对提取出的专家 $k$ 的 tokens 子集 $X_k$ 应用平滑缩放因子 $S_k$：
	$$
	X_k' = X_k \odot S_k
	$$
	其中：
	- $S_k = \text{smooth\_scale}[k, :] \in \mathbb{R}^D$：第 $k$ 个专家的平滑缩放因子，其形状为 $[D]$。
	- $\odot$：表示逐元素（element-wise）乘法。由于 $S_k$ 的形状为 $[D]$，它会被广播（broadcast）到与 $X_k$ 相同的形状 $[c_k, D]$ 后再进行乘法运算。
	- 运算后，$X_k'$ 的形状仍为 $[c_k, D]$。
	对于 $X_k'$ 中的第 $i$ 个 token（$i \in \{0, 1, ..., c_k-1\}$），即向量 $x'_i \in \mathbb{R}^D$，计算其动态缩放因子 $\text{scale}_i$：
	$$
	\text{scale}_i = \max_{j=1..D} |x'_{i,j}|
	$$
	其中 $x'_{i, j}$ 是向量 $x'_i$ 的第 $j$ 个元素。$\text{scale}_i$ 是该 token 在所有维度上绝对值的最大值。
	使用计算出的缩放因子 $\text{scale}_i$ 对 token $x'_i$ 进行量化，并将结果写入输出张量 y 的对应位置。同时，记录该 token 的缩放因子。
	量化输出：
	$$
	y_{s_k + i, :} = \frac{x'_{i, :}}{\text{scale}_i}
	$$
	这个操作将 $x'_i$ 的每个元素值归一化到 $[-1, 1]$ 的范围内（假设原始数据为浮点型）。结果写入 y 中从索引 $s_k + i$ 开始的行。
	记录缩放因子：
	$$
	\text{per\_tokens\_scale}[s_k + i] = \text{scale}_i
	$$
	将计算出的 $\text{scale}_i$ 存入 per_tokens_scale 张量的对应位置，以便后续可能的反量化操作。
	算子对所有专家（从 $k=0$ 到 $k=K-1$）重复上述步骤 1 到步骤 4。最终，y 张量将包含所有量化后的 tokens，per_tokens_scale 张量将包含每个 token 对应的缩放因子。
	整个过程可以概括为：
	$$
	(\text{y}, \text{per\_tokens\_scale}) = \text{moe\_swiglu\_dynamic\_quantize}(\text{scatter\_tokens}, \text{smooth\_scale}, \text{experts\_tokens\_start}, \text{experts\_tokens\_count}, K)
	$$
	其中：
	- $\text{scatter\_tokens} \in \mathbb{R}^{N \times D}$：输入，所有专家的 tokens 分散存储，$N$ 为总 token 数。
	- $\text{y} \in \mathbb{R}^{N \times D}$：输出，量化后的 tokens，与 scatter_tokens 形状相同。
	- $\text{per\_tokens\_scale} \in \mathbb{R}^N$：输出，每个 token 对应的动态缩放因子。
### 参数说明
- **topk_weights** (torch.Tensor, 出参): 输出的 Top-K 专家权重张量，形状为[num_tokens, topk]，存储每个 token 对应的 Top-K 专家的归一化权重
- **topk_indices** (torch.Tensor, 出参): 输出的 Top-K 专家索引张量，形状为[num_tokens, topk]，存储每个 token 对应的 Top-K 专家在所有专家中的索引
- **gating_output** (torch.Tensor, 入参): gating 网络的原始输出张量，形状为[num_tokens, num_experts]，存储每个 token 对应所有专家的原始评分
- **pre_softmax** (bool, 入参): 布尔标记，若为 True 表示 gating_output 是未经过 Softmax 的 logits，需先执行 Softmax 计算；若为 False 则认为 gating_output 已完成 Softmax 归一化
### 返回值
无返回值，Top-K 专家的权重与索引结果直接写入出参张量 topk_weights、topk_indices 中
### 约束与调用
- 所有输入/输出张量必须位于 CUDA 设备上
- 输入/输出张量需满足连续存储（contiguous）约束
- gating_output 需为 2 维张量，维度为[num_tokens, num_experts], num_tokens 为 token 总数，num_experts 为专家总数
- topk_weights 与 topk_indices 需为 2 维张量，维度为[num_tokens, topk], topk 为需筛选的专家数量
- 支持的数据类型：float16、bfloat16、float32, 对应代码中 scalar_t 模板支持的浮点类型
- pre_softmax 需为合法布尔值，用于区分 gating_output 是否已执行 Softmax
### 调用示例
```python
import torch
import mcoplib.op as op
# 定义设备
device = "cuda"
# 定义参数
num_tokens = 1000  
num_experts = 8   
topk = 2           
# 创建输入张量
gating_output = torch.randn(num_tokens, num_experts, dtype=torch.float32, device=device)
# 创建输出张量（预先分配内存）
topk_weights = torch.empty(num_tokens, topk, dtype=torch.float32, device=device)
topk_indices = torch.empty(num_tokens, topk, dtype=torch.int32, device=device)
# 是否需要对 gating_output 进行 softmax
pre_softmax = True
# 调用 moe_softmax_topk 算子
op.moe_softmax_topk(
    topk_weights,
    topk_indices,
    gating_output,
    pre_softmax
)
# 输出结果信息
print("moe_softmax_topk computation completed.")
print(f"Number of tokens: {num_tokens}")
print(f"Number of experts: {num_experts}")
print(f"Top-k: {topk}")
print(f"pre_softmax: {pre_softmax}")
print(f"Shape of topk_weights: {topk_weights.shape}")
print(f"Shape of topk_indices: {topk_indices.shape}")
# 打印部分结果示例
print("\nSample topk_weights (first 2 tokens):")
print(topk_weights[:2])
print("\nSample topk_indices (first 2 tokens):")
print(topk_indices[:2])
```
---
## 12. rms_norm_dynamic_per_token_quant
### 支持的产品型号
- Metax C500/C550/C588/C600/C588/C600
### 接口原型
```python
def rms_norm_dynamic_per_token_quant(
    out: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    smooth_scale: torch.Tensor,
    scales: torch.Tensor,
    var_epsilon: float,
    after_res: torch.Tensor,
    after_norm: torch.Tensor,
    residual: Optional[torch.Tensor] = None
) -> None
```
### 功能描述
rms_norm_dynamic_per_token_quant 算子是融合逐 Token 动态量化的 RMS 归一化算子，支持可选残差连接. 该算子先对输入张量做残差融合（若有残差），再通过 RMS 归一化、权重缩放实现特征标准化，最后通过逐 Token 动态量化生成 int8 输出张量, 同时输出残差融合中间结果、归一化中间结果和逐 Token 量化缩放因子，减少内存交互开销，提升大模型推理效率
- 计算公式：
	残差连接（可选）, 若输入 residual 不为 None，计算残差融合结果, 否则直接沿用输入张量：  
	$$
	\text{after\_res}_{b,s,h} = 
	\begin{cases} 
	\text{input}_{b,s,h} + \text{residual}_{b,s,h}, & \text{residual} \neq \text{None} \\
	\text{input}_{b,s,h}, & \text{residual} = \text{None}
	\end{cases}
	$$
	其中：$\text{after\_res} \in \mathbb{R}^{B \times S \times H}$，$B$为 batch size，$S$为序列长度，$H$为单个 Token 的特征维度。
	逐 Token 计算平方和, 对 after_res 的每个 Token（即每个$(b, s)$位置），计算特征维度上的平方和：  
	$$
	\text{sum\_sq}_{b,s} = \sum_{h=0}^{H-1} \text{after\_res}_{b,s,h}^2
	$$
	其中：$\text{sum\_sq} \in \mathbb{R}^{B \times S}$。
	逐 Token 计算平方均值, 将平方和除以特征维度$H$，得到每个 Token 的平方均值：  
	$$
	\text{mean\_sq}_{b,s} = \frac{\text{sum\_sq}_{b,s}}{H}
	$$
	其中：$\text{mean\_sq} \in \mathbb{R}^{B \times S}$。
	计算逐 Token RMS 值, 为避免除零，给平方均值加上数值稳定小量 var_epsilon 后开根号，得到每个 Token 的 RMS（Root Mean Square）值：  
	$$
	\text{rms}_{b,s} = \sqrt{\text{mean\_sq}_{b,s} + \text{var\_epsilon}}
	$$
	其中：$\text{rms} \in \mathbb{R}^{B \times S}$，$\text{var\_epsilon} > 0$（通常取$10^{-6}$）。
	逐 Token 量化缩放因子, 计算每个 Token 的缩放因子（用于后续量化），即 RMS 值的倒数：  
	$$
	\text{scales}_{b,s} = \frac{1}{\text{rms}_{b,s}}
	$$
	其中：$\text{scales} \in \mathbb{R}^{B \times S}$（需保留该张量用于后续反量化）。
	RMS 归一化, 将 after_res 除以逐 Token 的 RMS 值（通过广播匹配维度），实现逐 Token 的 RMS 归一化：  
	$$
	\text{normed}_{b,s,h} = \frac{\text{after\_res}_{b,s,h}}{\text{rms}_{b,s}}
	$$
	其中：$\text{normed} \in \mathbb{R}^{B \times S \times H}$（$\text{rms}$通过`unsqueeze (-1)`扩展为$B \times S \times 1$，与$\text{after\_res}$广播）。
	权重与平滑缩放, 用 weight（特征维度权重）和 smooth_scale（特征维度平滑因子）对归一化结果做缩放，得到最终归一化中间结果：  
	$$
	\text{after\_norm}_{b,s,h} = \text{normed}_{b,s,h} \cdot \text{weight}_h \cdot \text{smooth\_scale}_h
	$$
	其中：$\text{weight} \in \mathbb{R}^H$，$\text{smooth\_scale} \in \mathbb{R}^H$（均通过广播匹配$B \times S \times H$维度）。
	逐 Token 动态量化, 将 after_norm 按逐 Token 的 scales 缩放到 int8 范围（$-128 \sim 127$）: 
	$$
	\text{out}_{b,s,h} = \text{clamp}\left( \text{round}\left( \text{after\_norm}_{b,s,h} \cdot \text{scales}_{b,s} \right), -128, 127 \right)
	$$
	其中：$\text{out} \in \mathbb{Z}^{B \times S \times H}$（int8 类型），round () 为四舍五入函数，clamp () 为区间限制函数。
### 参数说明
- **out** (torch.Tensor, 出参): 动态量化后的输出张量，数据类型为 int8，形状与 input 一致（B×S×H）
- **input** (torch.Tensor, 入参): 原始输入张量，形状为 B×S×H，支持数据类型为 float16/bfloat16
- **weight** (torch.Tensor, 入参): 特征维度的缩放权重张量，形状为 H，支持数据类型为 float16/bfloat16
- **smooth_scale** (torch.Tensor, 入参): 特征维度的平滑缩放因子张量，形状为 H，支持数据类型为 float16/bfloat16
- **scales** (torch.Tensor, 出参): 逐 Token 的量化缩放因子张量，形状为 B×S，数据类型为 float32（保证量化精度）
- **var_epsilon** (float, 入参): 数值稳定小量，用于避免 RMS 计算中出现除零或数值溢出（通常取 10^-6）
- **after_res** (torch.Tensor, 出参): 残差连接后的中间张量，形状与 input 一致（B×S×H），数据类型与 input 相同
- **after_norm** (torch.Tensor, 出参): 权重缩放后的归一化中间张量，形状与 input 一致（B×S×H），数据类型与 input 相同
- **residual** (Optional[torch.Tensor], 入参): 可选残差张量，形状需与 input 完全一致（B×S×H），支持数据类型为 float16/bfloat16；若为 None，则不进行残差连接
### 返回值
该算子无返回值，所有输出（量化结果、中间结果、缩放因子）均通过指定的出参张量（out、scales、after_res、after_norm）返回。
### 约束与调用
- 所有输入/出参张量必须位于 CUDA 设备上
- input、after_res、after_norm、out 的形状必须完全一致
- weight、smooth_scale 的形状必须与 input 的最后一维匹配
- scales 的形状必须与 input 的前两维匹配；
- 若 residual 不为 None，其形状必须与 input 完全一致。
- input、weight、smooth_scale、residual、after_res、after_norm 支持 float16/bfloat16，out 必须为 int8 类型，scales 必须为 float32 类型
- var_epsilon`必须为正数，否则会导致 RMS 计算数值不稳定或除零错误。
### 调用示例
```python
import torch
import mcoplib.op as op
# 定义运行设备
device = "cuda"
#定义算子所需的参数
B = 4
S = 128
H = 4096 
#创建输入张量
input_tensor = torch.randn(B, S, H, dtype=torch.float16, device=device)
weight = torch.randn(H, dtype=torch.float16, device=device)
smooth_scale = torch.randn(H, dtype=torch.float16, device=device)
residual = torch.randn(B, S, H, dtype=torch.float16, device=device)
#创建输出张量
out = torch.empty(B, S, H, dtype=torch.int8, device=device)
scales = torch.empty(B, S, dtype=torch.float32, device=device)
after_res = torch.empty(B, S, H, dtype=torch.float16, device=device)
after_norm = torch.empty(B, S, H, dtype=torch.float16, device=device)
var_epsilon = 1e-6 
op.rms_norm_dynamic_per_token_quant(
    out,
    input_tensor,
    weight,
    smooth_scale,
    scales,
    var_epsilon,
    after_res,
    after_norm,
    residual 
)
print("rms_norm_dynamic_per_token_quant computation completed.")
print(f"Output tensor 'out' shape: {out.shape}, dtype: {out.dtype}")
print(f"Scales tensor shape: {scales.shape}, dtype: {scales.dtype}")
print(f"After-residual tensor shape: {after_res.shape}")
print(f"After-normalization tensor shape: {after_norm.shape}")
```
## 13. head_rms_norm
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def head_rms_norm(
    out: torch.Tensor,
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    var_epsilon: float,
    head_offset: int,
    head_norm: int
) -> None
```
### 功能描述
head_rms_norm 算子是针对多头注意力机制优化的 RMS（Root Mean Square）归一化算子，该算子将输入的多头隐藏状态按 Head 维度拆分，对每个 Head 单独执行 RMS 归一化和权重缩放，最后将结果拼接输出，避免跨 Head 的归一化干扰，提升注意力机制的计算效率和模型性
- 计算公式：
	多头隐藏状态拆分，设输入 hidden_states 的形状为 $B \times S \times N \times D$（$B$=batch size，$S$=序列长度，$N$=总 Head 数，$D$=单个 Head 的特征维度），或展平形状 $B \times S \times (N \times D)$。算子首先按 Head 维度拆分，得到单个 Head 的隐藏状态张量：  
	$$
	\text{head\_hidden}_{b,s,:} = \text{hidden\_states}_{b,s,\text{head\_idx} \times D : (\text{head\_idx}+1) \times D}
	$$
	其中：$\text{head\_idx}$ 为当前处理的 Head 索引（范围 $0 \sim N-1$），$\text{head\_hidden} \in \mathbb{R}^{B \times S \times D}$。
	对每个 Head 的隐藏状态，在特征维度（$D$ 维）上计算平方和：  
	$$
	\text{sum\_sq}_{b,s} = \sum_{d=0}^{D-1} \text{head\_hidden}_{b,s,d}^2
	$$
	其中：$\text{sum\_sq} \in \mathbb{R}^{B \times S}$。
	将平方和除以特征维度 $D$，得到每个 Token（$b, s$ 位置）在该 Head 下的平方均值：  
	$$
	\text{mean\_sq}_{b,s} = \frac{\text{sum\_sq}_{b,s}}{D}
	$$
	其中：$\text{mean\_sq} \in \mathbb{R}^{B \times S}$。
	为避免除零，给平方均值加上数值稳定小量 var_epsilon 后开根号，得到每个 Token 的 RMS 值：  
	$$
	\text{rms}_{b,s} = \sqrt{\text{mean\_sq}_{b,s} + \text{var\_epsilon}}
	$$
	其中：$\text{rms} \in \mathbb{R}^{B \times S}$，$\text{var\_epsilon} > 0$（通常取 $10^{-6}$）。
	将该 Head 的隐藏状态除以其 RMS 值，通过广播匹配维度，实现归一化：  
	$$
	\text{normed}_{b,s,d} = \frac{\text{head\_hidden}_{b,s,d}}{\text{rms}_{b,s}}
	$$
	其中：$\text{normed} \in \mathbb{R}^{B \times S \times D}$（$\text{rms}$ 扩展为 $B \times S \times 1$ 后与 $\text{head\_hidden}$ 广播）。
	获取当前 Head 对应的权重，head_offset 定位，对归一化结果做缩放：  
	$$
	\text{scaled}_{b,s,d} = \text{normed}_{b,s,d} \times \text{weight}_{\text{head\_idx},d}
	$$
	其中：$\text{weight} \in \mathbb{R}^{N \times D}$（$N$ 为总 Head 数），$\text{scaled} \in \mathbb{R}^{B \times S \times D}$。
	将所有 Head 的缩放后结果按原 Head 顺序拼接，得到最终输出张量：  
	$$
	\text{out}_{b,s,:} = \text{concat}\left( \text{scaled}_{\text{head\_idx}=0}, \text{scaled}_{\text{head\_idx}=1}, \dots, \text{scaled}_{\text{head\_idx}=N-1} \right)
	$$
	其中：$\text{out} \in \mathbb{R}^{B \times S \times (N \times D)}$，与输入 hidden_states 形状一致）
### 参数说明
- **out** (torch.Tensor, 出参): 多头归一化后的输出张量，形状与 hidden_states 一致，支持数据类型为 float16/bfloat16
- **hidden_states** (torch.Tensor, 入参): 多头注意力的隐藏状态张量，支持数据类型为 float16/bfloat16
- **weight** (torch.Tensor, 入参): 分 Head 的权重张量，支持数据类型为 float16/bfloat16
- **var_epsilon** (float, 入参): 数值稳定小量，用于避免 RMS 计算中除零或数值溢出
- **head_offset** (int, 入参): 当前处理的 Head 在 weight 中的起始偏移索引，用于定位目标 Head 的权重
- **head_norm** (int, 入参): 多头注意力的总 Head 数，用于拆分和拼接多头张量
### 返回值
该算子无返回值，返回类型为 None，归一化后的结果通过出参张量 out 返回。
### 约束与调用
- 所有输入/出参张量必须位于 CUDA 设备上
- out 与 hidden_states 的形状必须完全一致，weight`的形状必须为 N×D（N=head_norm，D=单个 Head 的特征维度）
- 若`hidden_states 为展平形状 B×S×(N×D)，则 N×D 必须等于其最后一维的大小；若为未展平形状 B×S×N×D，则其第三维必须等于 N（head_norm），第四维必须等于 D
- hidden_states、weight、out 支持 float16/bfloat16，不支持 float32
- head_offset 必须为非负整数，且满足 0≤head_offset<head_norm
- var_epsilon 必须为正数，否则会导致 RMS 计算数值不稳定
### 调用示例
```python
import torch
import mcoplib.op as op
# 定义运行设备
device = "cuda"
# 定义算子所需的参数
B = 4  
S = 128  
N = 32  
D = 128  
# 创建输入张量
hidden_states = torch.randn(B, S, N * D, dtype=torch.float16, device=device)
weight = torch.randn(N, D, dtype=torch.float16, device=device)
# 创建输出张量
out = torch.empty(B, S, N * D, dtype=torch.float16, device=device)
# 其他参数
var_epsilon = 1e-6
head_offset = 0  
head_norm = N   
# 调用 head_rms_norm 算子
op.head_rms_norm(
    out,
    hidden_states,
    weight,
    var_epsilon,
    head_offset,
    head_norm
)
print("head_rms_norm computation completed.")
print(f"Output tensor 'out' shape: {out.shape}, dtype: {out.dtype}")
```
---
## 14. rms_norm
### 支持的产品型号
- Metax C500/C550/C588/C600/C588/C600
### 接口原型
```python
def rms_norm(
    out: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    var_epsilon: float,
    after_res: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    rms_div: bool
) -> None
```
### 功能描述
rms_norm 算子是基础 RMS（Root Mean Square）归一化算子，支持可选残差连接与两种归一化计算方式，该算子先通过残差连接融合输入与残差张量（若有），再对融合结果计算 RMS 归一化，最后通过权重缩放生成输出，同时支持将残差融合中间结果存入 after_res（可选），并通过 rms_div 参数灵活切换归一化计算逻辑（除法/乘法），适配不同硬件效率需求。
- 计算公式：
	残差连接（可选），若输入 residual 不为 None，计算残差融合结果；否则直接沿用输入张量 input，若 after_res 为非 None 张量，则将融合结果存入 after_res：  
	$$
	\text{after\_res}_{b,s,h} = 
	\begin{cases} 
	\text{input}_{b,s,h} + \text{residual}_{b,s,h}, & \text{residual} \neq \text{None} \\
	\text{input}_{b,s,h}, & \text{residual} = \text{None}
	\end{cases}
	$$
	其中：$\text{after\_res} \in \mathbb{R}^{B \times S \times H}$（$B$=batch size，$S$=序列长度，$H$=特征维度），若`after_res`为 None 则仅在内部使用该融合结果。
	对残差融合后的张量（记为$X$，即$\text{after\_res}$或内部融合结果），在**特征维度（$H$维）** 计算每个$(b, s)$位置的平方和：  
	$$
	\text{sum\_sq}_{b,s} = \sum_{h=0}^{H-1} X_{b,s,h}^2
	$$
	其中：$\text{sum\_sq} \in \mathbb{R}^{B \times S}$。
	将平方和除以特征维度$H$，得到每个$(b, s)$位置的平方均值：  
	$$
	\text{mean\_sq}_{b,s} = \frac{\text{sum\_sq}_{b,s}}{H}
	$$
	其中：$\text{mean\_sq} \in \mathbb{R}^{B \times S}$。
	为避免除零，给平方均值加上数值稳定小量 var_epsilon 后开根号，得到每个$(b, s)$位置的 RMS 值：  
	$$
	\text{rms}_{b,s} = \sqrt{\text{mean\_sq}_{b,s} + \text{var\_epsilon}}
	$$
	其中：$\text{rms} \in \mathbb{R}^{B \times S}$，$\text{var\_epsilon} > 0$（通常取$10^{-6}$）。
	根据 rms_div 参数选择归一化计算方式（核心差异为“除法”或“乘法”，乘法更适配硬件指令优化）：  
	- 当 $\text{rms\_div} = \text{True}$（除法模式）：  
	  $$
	  \text{normed}_{b,s,h} = \frac{X_{b,s,h}}{\text{rms}_{b,s}}
	  $$
	- 当 $\text{rms\_div} = \text{False}$（乘法模式，硬件友好）：  
	  $$
	  \text{normed}_{b,s,h} = X_{b,s,h} \cdot \frac{1}{\text{rms}_{b,s}}
	  $$
	  其中：$\text{normed} \in \mathbb{R}^{B \times S \times H}$（$\text{rms}$通过`unsqueeze (-1)`扩展为$B \times S \times 1$，与$X$广播匹配）。
	  将归一化结果乘以特征维度的权重 weight，最终结果存入 out：  
	$$
	\text{out}_{b,s,h} = \text{normed}_{b,s,h} \cdot \text{weight}_h
	$$
	其中：$\text{weight} \in \mathbb{R}^H$（通过广播匹配$B \times S \times H$维度）。
### 参数说明
- **out** (torch.Tensor, 出参): 归一化后的输出张量，形状与 input 完全一致（B×S×H），支持数据类型为 float16/bfloat16
- **input** (torch.Tensor, 入参): 原始输入张量，形状为 B×S×H，支持数据类型为 float16/bfloat16
- **weight** (torch.Tensor, 入参): 特征维度的缩放权重张量，形状为 H，支持数据类型为 float16/bfloat16
- **var_epsilon** (float, 入参): 数值稳定小量，用于避免 RMS 计算中除零或数值溢出（通常取 10^-6）
- **after_res** (Optional[torch.Tensor], 出参): 可选残差融合中间结果张量，形状与 input 一致（B×S×H），数据类型与 input 相同；若为 None，则不保存该中间结果
- **residual** (Optional[torch.Tensor], 入参): 可选残差张量，形状需与 input 完全一致（B×S×H），支持数据类型为 float16/bfloat16；若为 None，则不进行残差连接
- **rms_div** (bool, 入参): 归一化计算模式开关：True 表示“除以 RMS 值”，False 表示“乘以 RMS 倒数”，后者更适配硬件指令，效率更高
### 返回值
该算子无返回值（返回类型为 None），核心归一化结果通过出参 out 返回，如果需要残差融合中间结果，通过 after_res 返回
### 约束与调用
- 所有输入/出参张量必须位于 CUDA 设备上
- out、input、after_res、residual 的形状必须完全一致（B×S×H），weight 的形状必须与 input 的最后一维（特征维度 H）匹配，input、weight、out、after_res（若有）、residual（若有）仅支持 float16/bfloat16，不支持 float32
- var_epsilon 必须为正数，否则会导致 RMS 计算数值不稳定，rms_div 必须为布尔值
### 调用示例
```python
import torch
import mcoplib.op as op
# 定义运行设备
device = "cuda"
# 1. 定义算子所需的参数
B = 4 
S = 128  
H = 4096  
# 创建输入张量
input_tensor = torch.randn(B, S, H, dtype=torch.float16, device=device)
weight = torch.randn(H, dtype=torch.float16, device=device)
residual = torch.randn(B, S, H, dtype=torch.float16, device=device)
# 创建输出张量和可选的中间结果张量
out = torch.empty(B, S, H, dtype=torch.float16, device=device)
after_res = torch.empty(B, S, H, dtype=torch.float16, device=device)
# 其他参数
var_epsilon = 1e-6
rms_div = False 
# 调用 rms_norm 算子
op.rms_norm(
    out,
    input_tensor,
    weight,
    var_epsilon,
    after_res,   
    residual,      
    rms_div
)
print("rms_norm computation completed.")
print(f"Output tensor 'out' shape: {out.shape}, dtype: {out.dtype}")
print(f"After-residual tensor shape: {after_res.shape}")
```
---
## 15. all_reduce_max
### 支持的产品型号
- Metax C500/C550/C588/C600/C588/C600
### 接口原型
```python
def all_reduce_max(
    input: torch.Tensor,
    output: torch.Tensor
) -> None
```
### 功能描述
all_reduce_max 算子是基于 CUDA 实现的执行最大规约操作的算子，针对`bfloat16`类型张量，为每个 token 执行规约操作，支持向量化访存加速
- 计算公式：
    $$
    \text{all\_reduce\_max}(\mathbf{X}) = \left[ \max_{j=1}^D X_{i,j} \right]_{i=1}^N
    $$
  其中：
  - $\mathbf{X} \in \mathbb{R}^{N \times D}$ 是输入张量（形状为 [num_tokens, hidden_size]）
  - $\text{all\_reduce\_max}(\mathbf{X}) \in \mathbb{R}^N$ 是输出张量（形状为 [num_tokens]）
  - $V \in \mathbb{R}^{B \times H_k \times D \times S}$ 是分页值缓存
  - $N$ 是 token 数量，对应代码中的 $\text{num\_tokens}$
  - $D$ 是隐藏维度，对应代码中的 $\text{hidden\_size}$
  - $X_{i,j}$ 表示输入张量 $\mathbf{X}$ 中第 $i$ 个 token 对应的第 $j$ 个隐藏维度元素
    **主要功能包括**：
- 基于 CUDA 实现张量聚合计算，支持求和与最大值两种核心操作
- 适配分布式计算场景自动选择向量版或普通版 CUDA 核函数
- 通过线程协同，完成跨设备/进程的张量元素聚合，保障数据一致
### 参数说明
- **input** (torch.Tensor, 入参): 输入张量，需位于 CUDA 设备上，形状为[num_tokens, hidden_size]，数据类型仅支持 bfloat16，存储待归约的 bfloat16 数据
- **output** (torch.Tensor, 出参): 输出张量，需位于 CUDA 设备上，形状为[num_tokens]，用于存储每个 token 对应的 hidden_size 维度的求和结果
### 返回值
无返回值，结果直接写入输出张量 output 中
### 约束与调用
- 所有输入/输出张量必须位于 CUDA 设备上
- 仅兼容 bfloat16 数据类型
- 输入张量为连续存储的 2D 张量，形状固定为[num_tokens, hidden_size]
- 根据 hidden_size 是否对齐自动选择是否使用向量化加速
### 调用示例
```python
import torch
import mcoplib.op as op
device = "cuda"
# 定义参数
num_tokens = 4096
hidden_size = 4096
dtype = torch.bfloat16
error_threshold = 1e-3  # 误差阈值
# 创建输入/输出张量
input_tensor = torch.randn((num_tokens, hidden_size), dtype=dtype, device=device)
output_tensor = torch.zeros(num_tokens, dtype=dtype, device=device)
op.all_reduce_max(input_tensor, output_tensor)
# 简单精度检查：用PyTorch原生函数做基准对比
standard_output = torch.max(input_tensor, dim=1).values 
max_error = torch.max(torch.abs(output_tensor - standard_output)).item()  
is_correct = max_error < error_threshold 
print("all_reduce_max computation completed")
print(f"Input shape: {output_tensor.shape}, Output shape: {output_tensor.shape}")
print(f"\nPrecision check: {'PASSED' if is_correct else 'FAILED'}")
print(f"Maximum absolute error: {max_error:.6f} (threshold: {error_threshold})")
print(f"\nFirst 5 results comparison:")
print(f"Operator output: {output_tensor[:5].cpu()}")
print(f"Standard output: {standard_output[:5].cpu()}")
```
---
## 16. all_reduce_sum
### 支持的产品型号
- Metax C500/C550/C588/C600/C588/C600
### 接口原型
```python
def all_reduce_sum(
    input: torch.Tensor,
    output: torch.Tensor
) -> None
```
### 功能描述
all_reduce_sum 算子是基于 CUDA 实现的执行求和规约操作的算子，针对`bfloat16`类型张量，为每个 token 执行 hidden_size 维度的求和规约，支持向量化访存加速
- 计算公式：
    $$
    \text{all\_reduce\_sum}(\mathbf{X}) = \left[ \sum_{j=1}^D X_{i,j} \right]_{i=1}^N
    $$
  其中：
  - $\mathbf{X} \in \mathbb{R}^{N \times D}$ 是输入张量（形状为 [num_tokens, hidden_size]）
  - $\text{all\_reduce\_sum}(\mathbf{X}) \in \mathbb{R}^N$ 是输出张量（形状为 [num_tokens]）
  - $N$ 是 token 数量，对应代码中的 $\text{num\_tokens}$
  - $D$ 是隐藏维度，对应代码中的 $\text{hidden\_size}$
  - $X_{i,j}$ 表示输入张量 $\mathbf{X}$ 中第 $i$ 个 token 对应的第 $j$ 个隐藏维度元素
    **主要功能包括：**
- 基于 CUDA 实现张量聚合计算，支持求和的核心规约操作
- 适配分布式计算场景自动选择向量版或普通版 CUDA 核函数
- 通过线程协同完成计算，结合向量化访存优化提升执行效率
### 参数说明
- **input** (torch.Tensor, 入参): 输入张量，需位于 CUDA 设备上，形状为[num_tokens, hidden_size]，数据类型仅支持 bfloat16，存储待归约的 bfloat16 数据
- **output** (torch.Tensor, 出参): 输出张量，需位于 CUDA 设备上，形状为[num_tokens]，用于存储每个 token 对应的 hidden_size 维度的求和结果
### 返回值
无返回值，结果直接写入输出张量 output 中
### 约束与调用
- 所有输入/输出张量必须位于 CUDA 设备上
- 仅兼容 bfloat16 数据类型
- 输入张量为连续存储的 2D 张量，形状固定为[num_tokens, hidden_size]
- 根据 hidden_size 是否对齐自动选择是否使用向量化加速
### 调用示例
```python
import torch
import mcoplib.op as op
# 设置设备
device = "cuda"
# 定义参数
num_tokens = 4096
hidden_size = 4096
dtype = torch.bfloat16
error_threshold = 1e-3  
# 创建输入/输出张量
input_tensor = torch.randn((num_tokens, hidden_size), dtype=dtype, device=device)
output_tensor = torch.zeros(num_tokens, dtype=dtype, device=device)  # 输出是num_tokens长度的向量
# 调用目标算子
op.all_reduce_sum(input_tensor, output_tensor)
# 简单精度检查：用PyTorch原生sum做基准对比
standard_output = torch.sum(input_tensor, dim=1) 
max_error = torch.max(torch.abs(output_tensor - standard_output)).item()  
is_correct = max_error < error_threshold 
# 打印结果
print("all_reduce_sum computation completed")
print(f"Input shape: {input_tensor.shape}, Output shape: {output_tensor.shape}")
print(f"\nPrecision check: {'PASSED' if is_correct else 'FAILED'}")
print(f"Maximum absolute error: {max_error:.6f} (threshold: {error_threshold})")
print(f"\nFirst 5 results comparison:")
print(f"Operator output: {output_tensor[:5].cpu()}")
print(f"Standard output: {standard_output[:5].cpu()}")
```
---
## 17. moe_gather
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def moe_gather(
    scatter_tokens: torch.Tensor,
    scatter_tokens_offset: torch.Tensor,
    convergent_tokens: torch.Tensor
) -> None
```
### 功能描述
moe_gather 算子实现混合专家（MoE）架构中的令牌聚合操作，将分散存储的专家输出令牌（scatter_tokens），按照偏移信息（scatter_tokens_offset）汇聚到目标张量（convergent_tokens）中，用于完成 MoE 模型中不同专家输出的令牌整合流程
- 计算公式
  $$
  \text{convergent\_tokens}[\text{offset}_i, :] = \text{scatter\_tokens}[i, :] \quad (i = 0, 1, ..., \text{num\_tokens} - 1)
  $$
  其中：
  - $i$：分散令牌的索引，范围为 $[0, \text{num\_tokens} - 1]$
  - $\text{num\_tokens}$：分散令牌的总数，即 $\text{scatter\_tokens}$ 的第一维长度（$\text{scatter\_tokens.size}(0)$）
  - $\text{hidden\_size}$：令牌的隐藏层维度，即 $\text{scatter\_tokens}$ 的第二维长度（$\text{scatter\_tokens.size}(1)$）
  - $\text{offset}_i$：第 $i$ 个分散令牌对应的聚合位置偏移，即 $\text{scatter\_tokens\_offset}[i]$，需满足 $0 \leq \text{offset}_i < \text{convergent\_tokens.size}(0)$（聚合后令牌数）
  - $\text{scatter\_tokens}[i, :]$：第 $i$ 个分散令牌的完整向量（维度为 $[\text{hidden\_size}]$）
  - $\text{convergent\_tokens}[\text{offset}_i, :]$：聚合后张量中对应偏移位置的令牌向量（维度为 $[\text{hidden\_size}]$）
  算子核心逻辑为按偏移索引的逐行赋值，实现分散令牌到聚合张量的定向汇聚，且保持令牌内部的维度结构不变
### 参数说明
- **scatter_tokens** (torch.Tensor, 入参): 分散的专家输出令牌张量，形状为`[num_tokens, hidden_size]`，存储待聚合的令牌数据
- **scatter_tokens_offset** (torch.Tensor, 入参): 令牌聚合偏移张量，形状为`[num_tokens]`，存储每个分散令牌对应的目标聚合位置偏移信息
- **convergent_tokens** (torch.Tensor, 出参): 聚合后的令牌张量，形状通常为`[聚合后令牌数, hidden_size]`，存储最终的令牌聚合结果
### 返回值
无返回值，聚合结果直接写入出参 convergent_tokens 中
### 约束与调用
- 所有输入、输出张量必须位于 CUDA 设备上
- 支持的数据类型：float16、bfloat16
- scatter_tokens 的元素总数需为 hidden_size 的整数倍，即 num_tokens = scatter_tokens.numel () / hidden_size
- scatter_tokens_offset 的长度需与 scatter_tokens 的 num_tokens 维度一致
- 输入张量需满足连续存储的内存布局要求
### 调用示例
```python
import torch
import mcoplib.op as op
device = "cuda"
# 定义参数
num_tokens = 128 
hidden_size = 512  
convergent_num_tokens = 64  
# 创建输入张量
scatter_tokens = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
scatter_tokens_offset = torch.randint(0, convergent_num_tokens, (num_tokens,),dtype=torch.int32,device=device)
# 创建输出张量
convergent_tokens = torch.empty(convergent_num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
# 调用moe_gather算子
op.moe_gather(
    scatter_tokens,
    scatter_tokens_offset,
    convergent_tokens
)
print("MoE gather computation completed")
print(f"Scatter tokens shape: {scatter_tokens.shape}")
print(f"Scatter tokens offset shape: {scatter_tokens_offset.shape}")
print(f"Convergent tokens shape: {convergent_tokens.shape}")
```
---
## 19. store_kv_cache_cuda_interface
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def store_kv_cache_cuda_interface(
    packed_qkv: torch.Tensor,
    q_lens: torch.Tensor,
    accum_q_lens: torch.Tensor,
    cache_lens: torch.Tensor,
    cache_slot_ids: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    batch_size: int,
    q_head_num: int,
    kv_head_num: int
) -> None
```
### 功能描述
store_kv_cache_cuda_interface 算子实现了 CUDA 端 KV 缓存的存储操作：基于序列长度、缓存槽位等信息，将打包好的 packed_qkv 数据分发并存储到对应的 K 缓存与 V 缓存中，同时结合缩放张量完成数据处理。该算子常用于大模型推理的 KV 缓存管理，可减少内存交互、提升缓存写入效率。
- 计算公式
	$$
	\text{k\_cache}[b, h_k, \text{cache\_slot\_ids}[i], d] = \text{packed\_K}[i, h_q, d] \times \text{k\_scale}[h_k]
	$$
	$$
	\text{v\_cache}[b, h_k, \text{cache\_slot\_ids}[i], d] = \text{packed\_V}[i, h_q, d] \times \text{v\_scale}[h_k]
	$$
	packed_qkv 为打包的 Q/K/V 复合张量，首先拆分出参与缓存写入的 K、V 分量（Q 分量不写入 KV 缓存）：
	$$
	\text{packed\_K} = \text{packed\_qkv}[..., 0:d_k],\quad \text{packed\_V} = \text{packed\_qkv}[..., d_k:2d_k]
	$$
	其中单头特征维度 $d_k$ 满足：
	$$
	d_k = \frac{\text{packed\_qkv}.\text{size}(-1)}{3}
	$$
	（packed_qkv 最后一维维度为 $3d_k$，分别对应 Q、K、V 各占 $d_k$ 维度）
	查询头（$h_q$）与 KV 头（$h_k$）的映射关系（适配 GQA/MQA 配置）：
	$$
	h_k = h_q \times \frac{\text{kv\_head\_num}}{\text{q\_head\_num}}
	$$
	其中：
	- $h_q \in [0, \text{q\_head\_num}-1]$：查询头索引
	- $h_k \in [0, \text{kv\_head\_num}-1]$：KV 头索引
	MQA 是 GQA 的特例（$\text{kv\_head\_num}=1$），此时所有查询头映射到同一个 KV 头。
	对于第 $b$ 个 batch（$b \in [0, \text{batch\_size}-1]$），其对应的 token 索引范围由累积长度和查询长度确定：
	$$
	i \in [\text{accum\_q\_lens}[b], \text{accum\_q\_lens}[b] + \text{q\_lens}[b])
	$$
	所有 batch 的 token 总数满足：
	$$
	\sum_{b=0}^{\text{batch\_size}-1} \text{q\_lens}[b] = \text{packed\_K}.\text{size}(0) = \text{packed\_V}.\text{size}(0)
	$$
	cache_slot_ids 的元素值需满足缓存长度边界约束：
	$$
	0 \leq \text{cache\_slot\_ids}[i] < \text{k\_cache}.\text{size}(2)
	$$
	且单 batch 缓存写入后长度需匹配：
	$$
	\text{cache\_lens}[b] + \text{q\_lens}[b] = \max(\text{cache\_slot\_ids}[i \in \text{batch}_b]) + 1
	$$
	其中：
	- $b$：批维度索引，$b \in \mathbb{Z}, 0 \leq b < \text{batch\_size}$
	- $h_q$：查询头维度索引，$h_q \in \mathbb{Z}, 0 \leq h_q < \text{q\_head\_num}$
	- $h_k$：KV 头维度索引，$h_k \in \mathbb{Z}, 0 \leq h_k < \text{kv\_head\_num}$
	- $d$：单头特征维度索引，$d \in \mathbb{Z}, 0 \leq d < d_k$
	- $i$：packed_K/packed_V 的 token 维度索引，$i \in \mathbb{Z}, 0 \leq i < T$（$T$ 为总 token 数）
	- $d_k$：单头特征维度（键/值头维度），$d_k = \frac{\text{模型总特征维度}}{\text{q\_head\_num}}$
	- $\text{packed\_K} \in \mathbb{R}^{T \times \text{q\_head\_num} \times d_k}$：拆解后的键数据张量
	- $\text{packed\_V} \in \mathbb{R}^{T \times \text{q\_head\_num} \times d_k}$：拆解后的值数据张量
	- $\text{k\_cache} \in \mathbb{R}^{\text{batch\_size} \times \text{kv\_head\_num} \times L_{\text{max}} \times d_k}$：K 缓存张量（$L_{\text{max}}$ 为缓存最大长度）
	- $\text{v\_cache} \in \mathbb{R}^{\text{batch\_size} \times \text{kv\_head\_num} \times L_{\text{max}} \times d_k}$：V 缓存张量
	- $\text{cache\_slot\_ids} \in \mathbb{Z}^T$：缓存槽位索引张量（指定每个 token 写入缓存的位置）
	- $\text{k\_scale} \in \mathbb{R}^{\text{kv\_head\_num}}$：K 缓存数据缩放张量（支持广播至 $\mathbb{R}^{1 \times \text{kv\_head\_num} \times 1 \times 1}$）
	- $\text{v\_scale} \in \mathbb{R}^{\text{kv\_head\_num}}$：V 缓存数据缩放张量（支持广播至 $\mathbb{R}^{1 \times \text{kv\_head\_num} \times 1 \times 1}$）
### 参数说明
- **packed_qkv** (torch.Tensor, 入参): 打包后的     QKV 数据张量，是待写入缓存的源数据
- **q_lens** (torch.Tensor, 入参): 查询序列长度的张量，用于确定数据的序列维度范围
- **accum_q_lens** (torch.Tensor, 入参): 累积的 Q 序列长度张量，用于定位数据在 packed_qkv 中的偏移
- **cache_lens** (torch.Tensor, 入参): 缓存当前长度的张量，用于确定缓存的写入起始位置
- **cache_slot_ids** (torch.Tensor, 入参): 缓存槽位 ID 的张量，用于指定数据写入的缓存槽位
- **k_cache** (torch.Tensor, 入参/出参): K 缓存张量，计算后会被写入对应的 KV 数据
- **v_cache** (torch.Tensor, 入参/出参): V 缓存张量，计算后会被写入对应的 KV 数据
- **k_scale** (torch.Tensor, 入参): K 数据的缩放张量，用于对写入 K 缓存的数据做缩放处理
- **v_scale** (torch.Tensor, 入参): V 数据的缩放张量，用于对写入 V 缓存的数据做缩放处理
- **batch_size** (int, 入参): 批处理大小，对应数据的批维度规模
- **q_head_num** (int, 入参): 查询头的数量，对应模型中查询注意力头的维度配置
- **kv_head_num** (int, 入参): KV 头的数量，对应模型中 KV 注意力头的维度配置
### 返回值
无返回值，计算结果直接写入 k_cache 与 v_cache 张量中。
### 约束与调用
- 所有输入张量（packed_qkv、q_lens、accum_q_lens、cache_lens、cache_slot_ids、k_cache、v_cache、k_scale、v_scale）必须位于 CUDA 设备上
- 数值型张量 packed_qkv、k_cache、v_cache、k_scale、v_scale）支持 float16、bfloat16, 整型张量 q_lens、accum_q_lens、cache_lens、cache_slot_ids 支持 int32、int64
- batch_size、q_head_num、kv_head_num 必须为正整数，且 q_head_num 需为 kv_head_num 的整数倍（符合大模型 KV 注意力头映射逻辑）
- q_lens、accum_q_lens、cache_lens 的张量长度需与 batch_size 一致
- cache_slot_ids 的元素总数需匹配 packed_qkv 中待写入缓存的 token 总数，且其元素值需小于 k_cache/v_cache 缓存长度维度的最大值
- k_cache 与 v_cache 的维度需匹配 kv_head_num 配置，且二者形状完全一致（如 k_cache.shape = v_cache.shape = (batch_size, kv_head_num, cache_max_len, head_dim)，head_dim 为单头特征维度）
- packed_qkv 的元素总数需满足：packed_qkv.numel () = sum (q_lens) * q_head_num * head_dim（head_dim 为单头特征维度，与 kv_head_num、模型总特征维度适配）
- k_scale、v_scale 的形状需与 k_cache/v_cache 的头维度兼容（如 k_scale.shape = (kv_head_num,) 或 (1, kv_head_num, 1, 1)），支持广播计算
- 所有输入张量需满足连续存储（contiguous）的内存布局要求
- k_cache、v_cache 需具备可写权限，且内存空间足够容纳本次写入的 KV 缓存数据
---
## 20. moe_scatter_dynamic_quant
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def moe_scatter_dynamic_quant(
    hidden_status: torch.Tensor,
    selected_experts: torch.Tensor,
    moe_weights: torch.Tensor,
    smooth_scale: torch.Tensor,
    scatter_tokens: torch.Tensor,
    scatter_per_token_scale: torch.Tensor,
    scatter_tokens_offset: torch.Tensor,
    experts_token_count: torch.Tensor,
    experts_token_start: torch.Tensor,
    experts_per_rank: int,
    shared_experts_per_rank: int,
    shared_tokens_per_sp: int
) -> None
```
### 功能描述
moe_scatter_dynamic_quant 算子实现了混合专家 MoE 模型中 token 到对应专家的分散分配操作。该算子结合 token 选中的专家索引、权重等信息，将输入隐藏状态张量的 token 特征分散到各专家对应的存储区域，并同步处理缩放因子、token 偏移量、专家 token 计数等辅助信息，减少 MoE 层中数据搬运的开销，提升计算效率，常用于 MoE 架构的模型推理或训练流程
- 计算公式
	$$
	\text{scatter\_tokens}[e, t, :] = \text{dequantize}\left(\text{quantize}\left(\text{hidden\_status}[i, :] \times \text{moe\_weights}[i, e] \times \text{smooth\_scale}[i], s_q^{(i,e)}\right), s_q^{(i,e)}\right)
	$$
	$$
	\text{scatter\_per\_token\_scale}[e, t] = s_q^{(i,e)} \times \text{moe\_weights}[i, e] \times \text{smooth\_scale}[i]
	$$
	$$
	\text{experts\_token\_count}[e] = \sum_{i=0}^{N-1} \mathbb{I}\left(\text{selected\_experts}[i] = e\right)
	$$
	$$
	\text{experts\_token\_start}[e] = \sum_{e'=0}^{e-1} \text{experts\_token\_count}[e']
	$$
	$$
	\text{scatter\_tokens\_offset}[e] = \text{experts\_token\_start}[e]
	$$
	动态量化缩放因子计算：
	$$
	s_q^{(i,e)} = \frac{\max\left(|\text{hidden\_status}[i, :] \times \text{moe\_weights}[i, e] \times \text{smooth\_scale}[i]|\right)}{127}
	$$
	量化/反量化操作定义：
	$$
	\text{quantize}(x, s) = \text{clip}\left(\lfloor \frac{x}{s} \rfloor, -128, 127\right) \quad (\text{int8动态量化})
	$$
	$$
	\text{dequantize}(x_q, s) = x_q \times s \quad (\text{int8反量化})
	$$
	其中：
	- $i$: 全局 token 索引，$i \in [0, N-1]$，其中$N$为输入总 token 数量
	- $e$: 专家索引，$e \in [0, E_{\text{rank}}-1]$，其中$E_{\text{rank}} = \text{experts\_per\_rank}$（单 rank 专家数）
	- $t$: 专家$e$内的局部 token 索引，$t \in [0, C_e-1]$，其中$C_e = \text{experts\_token\_count}[e]$（专家$e$分配到的 token 数）
	- $\text{hidden\_status}[i, :] \in \mathbb{R}^{D}$: 第$i$个 token 的浮点型隐藏状态张量，$D$为特征维度
	- $\text{selected\_experts}[i] \in \mathbb{N}$: 第$i$个 token 选中的目标专家索引
	- $\text{moe\_weights}[i, e] \in \mathbb{R}$: 第$i$个 token 对应专家$e$的权重系数
	- $\text{smooth\_scale}[i] \in \mathbb{R}$: 第$i$个 token 的数值平滑缩放因子
	- $s_q^{(i, e)} \in \mathbb{R}$: 第$i$个 token 分配到专家$e$时的动态量化缩放因子（int8 量化）
	- $\mathbb{I}(\cdot)$: 指示函数，条件为真时返回 1，否则返回 0
	- $E_{\text{shared}} = \text{shared\_experts\_per\_rank}$: 单 rank 部署的共享专家数量
	- $T_{\text{shared}} = \text{shared\_tokens\_per\_sp}$: 单个共享专家支持的最大 token 数量
	- $\text{clip}(\cdot, a, b)$: 裁剪函数，将输入值限制在$[a, b]$范围内
	- $\lfloor \cdot \rfloor$: 向下取整函数
	对于共享专家$e \in [E_{\text{rank}} - E_{\text{shared}}, E_{\text{rank}} - 1]$，需满足 token 数量上限约束：
	$$
	\text{experts\_token\_count}[e] \leq T_{\text{shared}}
	$$
### 参数说明
- **hidden_status** (torch.Tensor, 入参): MoE 层的输入 token 隐藏状态张量，存储待分配的 token 特征数据
- **selected_experts** (torch.Tensor, 入参): 每个 token 对应的选中专家索引张量，指定 token 需分配到的目标专家
- **moe_weights** (torch.Tensor, 入参): 每个 token 对应选中专家的权重张量，用于对 token 特征进行加权
- **smooth_scale** (torch.Tensor, 入参): 数值平滑缩放因子张量，用于提升 token 特征计算的稳定性
- **scatter_tokens** (torch.Tensor, 入参/出参): 输出张量，存储分散到各专家后的 token 特征数据
- **scatter_per_token_scale** (torch.Tensor, 入参/出参): 输出张量，存储每个分散后 token 对应的缩放因子
- **scatter_tokens_offset** (torch.Tensor, 入参/出参): 输出张量，存储各专家对应的 token 在 scatter_tokens 中的起始偏移位置
- **experts_token_count** (torch.Tensor, 入参/出参): 输出张量，存储每个专家实际分配到的 token 数量
- **experts_token_start** (torch.Tensor, 入参/出参): 输出张量，存储每个专家对应的 token 在 scatter_tokens 中的起始位置索引
- **experts_per_rank** (int, 入参): 单个计算设备（rank）上部署的专家数量
- **shared_experts_per_rank** (int, 入参): 单个计算设备（rank）上部署的共享专家数量
- **shared_tokens_per_sp** (int, 入参): 每个共享专家支持处理的最大 token 数量
### 返回值
无返回值，计算结果直接写入 scatter_tokens、scatter_per_token_scale 等输出型张量中
### 约束与调用
- 所有张量必须部署在 CUDA 设备上
- selected_experts 中的专家索引需在当前设备的专家数量范围内，不超出 experts_per_rank 等参数定义的范围
- scatter_tokens、experts_token_count 等输出张量需提前分配足够的内存空间
- 支持的数据类型：float16、bfloat16、float32，需与 hidden_status 的张量类型保持一致
### 调用示例
```python
import torch
import mcoplib.op as op
device = "cuda"
batch_size = 4                
seq_len = 64                  
hidden_dim = 4096             
topk = 2                    
experts_per_rank = 8          
shared_experts_per_rank = 2  
shared_tokens_per_sp = 1024  
total_tokens = batch_size * seq_len 
total_expert_tokens = total_tokens * topk
#创建输入数据
hidden_status = torch.randn(
    total_tokens, hidden_dim,
    dtype=torch.bfloat16, device=device
)
selected_experts = torch.randint(
    0, experts_per_rank, (total_tokens, topk),
    dtype=torch.int32, device=device
)
moe_weights = torch.softmax(
    torch.randn(total_tokens, topk, dtype=torch.float32, device=device),
    dim=-1
)
smooth_scale = torch.randn(
    hidden_dim, dtype=torch.float32, device=device
)
scatter_tokens = torch.randint(
    -128, 127, (total_expert_tokens, hidden_dim),
    dtype=torch.int8, device=device
)
scatter_per_token_scale = torch.randn(
    total_expert_tokens, dtype=torch.float32, device=device
)
scatter_tokens_offset = torch.randint(
    -128, 127, (total_expert_tokens,),
    dtype=torch.int32, device=device
)
experts_token_count = torch.full(
    (experts_per_rank,), total_expert_tokens // experts_per_rank,
    dtype=torch.int32, device=device
)
remainder = total_expert_tokens % experts_per_rank
experts_token_count[:remainder] += 1  
experts_token_start = torch.cumsum(
    torch.cat([torch.tensor([0], dtype=torch.int32, device=device), experts_token_count[:-1]]),
    dim=0
).to(torch.int32)
# 调用算子
op.moe_scatter_dynamic_quant(
    hidden_status,
    selected_experts,
    moe_weights,
    smooth_scale,
    scatter_tokens,
    scatter_per_token_scale,
    scatter_tokens_offset,
    experts_token_count,
    experts_token_start,
    experts_per_rank,
    shared_experts_per_rank,
    shared_tokens_per_sp
)
print("MOE scatter dynamic quant computation completed")
print(f"hidden_status shape: {hidden_status.shape}, dtype: {hidden_status.dtype}")
print(f"selected_experts shape: {selected_experts.shape}, dtype: {selected_experts.dtype}")
print(f"moe_weights shape: {moe_weights.shape}, dtype: {moe_weights.dtype}")
print(f"experts_token_count shape: {experts_token_count.shape}, sum: {experts_token_count.sum().item()}")
print(f"experts_token_start shape: {experts_token_start.shape}, last start: {experts_token_start[-1].item()}")
print(f"Static params: experts_per_rank={experts_per_rank}, shared_experts_per_rank={shared_experts_per_rank}, shared_tokens_per_sp={shared_tokens_per_sp}")
```
---
## 21. scale_dynamic_quant
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def scale_dynamic_quant(
    hidden_states: torch.Tensor,
    smooth_scales: torch.Tensor,
    dst_dtype: torch.dtype = torch.int8
) -> tuple[torch.Tensor, torch.Tensor]
```
### 功能描述
scale_dynamic_quant 算子实现了动态量化与尺度计算的融合操作。该算子首先基于输入的 hidden_states 和 smooth_scales 计算量化尺度 scales，然后将 hidden_states 量化到指定的目标数据类型（默认 int8）。这种融合操作可减少中间变量存储，提高量化过程的计算效率，常用于神经网络中张量的动态量化场景
- 计算公式：
  $$
  \text{scales} = \frac{\max(|\text{hidden\_states}|, \epsilon)}{\text{qmax} \times \text{smooth\_scales}}
  $$
  $$
  \text{quantized\_tensor} = \text{clip}\left(\text{round}\left(\frac{\text{hidden\_states}}{\text{scales}}\right), \text{qmin}, \text{qmax}\right)
  $$
  其中：
  - $\text{hidden\_states} \in \mathbb{R}^{B \times S \times D}$ 是输入隐藏状态张量，$B$ 为批次大小，$S$ 为序列长度，$D$ 为特征维度
  - $\text{smooth\_scales} \in \mathbb{R}^{D}$ 是平滑尺度张量（与特征维度对齐）
  - $\text{scales} \in \mathbb{R}^{D}$ 是计算得到的量化尺度张量（与特征维度对齐）
  - $\text{quantized\_tensor} \in \mathbb{Z}^{B \times S \times D}$ 是量化后的整数张量，数据类型由 $\text{dst\_dtype}$ 指定
  - $\epsilon$ 是数值稳定性参数（默认取 $10^{-8}$），避免分母为 0
  - $\text{qmin}$ 和 $\text{qmax}$ 是目标数据类型 $\text{dst\_dtype}$ 的取值范围边界：
    - 若 $\text{dst\_dtype} = \text{int8}$，则 $\text{qmin} = -128$，$\text{qmax} = 127$
    - 其他整数类型按对应 dtype 的固有范围确定
  - $\max(|\text{hidden\_states}|)$ 表示对 $\text{hidden\_states}$ 在 $B \times S$ 维度上取绝对值后的最大值（按特征维度 $D$ 独立计算）
  - $\text{round}(\cdot)$ 表示四舍五入取整操作
  - $\text{clip}(\cdot, \text{qmin}, \text{qmax})$ 表示将数值裁剪到 $\text{qmin}$ 和 $\text{qmax}$ 之间，确保符合目标 dtype 范围
  补充说明：
  - 当 $\text{smooth\_scales}$ 为标量时，自动广播为 $\mathbb{R}^{D}$ 维度（所有特征维度使用相同平滑系数）
  - 量化尺度计算采用"特征维度独立"策略，每个特征维度对应一个独立的量化尺度
  - 输入 $\text{hidden\_states}$ 的数据类型支持 $\text{float16}$、$\text{bfloat16}$、$\text{float32}$，计算过程中统一转换为 $\text{float32}$ 进行精度保证
### 参数说明
- **hidden_states** (torch.Tensor, 入参): 输入的隐藏状态张量，为量化的原始数据
- **smooth_scales** (torch.Tensor, 入参): 平滑尺度张量，用于辅助计算量化尺度
- **dst_dtype** (torch.dtype, 入参, 可选): 目标量化数据类型，默认值为 torch.int8
### 返回值
返回一个元组 (torch.Tensor, torch.Tensor)，其中：
- 第一个元素为量化后的张量，数据类型为 dst_dtype
- 第二个元素为计算得到的量化尺度张量 scales
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- 输入 hidden_states 支持的数据类型：float16、bfloat16、float32
- 目标数据类型 dst_dtype 通常为整数类型（如 int8）
- smooth_scales 的形状需与 hidden_states 的相关维度匹配，以确保尺度计算的有效性

## 22. rotary_pos_emb_forward
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def rotary_pos_emb_forward(
    input: torch.Tensor,
    sin: torch.Tensor,
    cos: torch.Tensor,
    cumsum_len: torch.Tensor,
    batch_size: int,
    cut_head_dim: int = 0
) -> torch.Tensor
```
### 功能描述
rotary_pos_emb_forward 算子实现旋转位置编码的前向计算，结合输入张量、预计算的正弦/余弦位置编码张量，以及批次样本的累积长度信息，对输入进行旋转位置编码处理，用于增强 Transformer 类模型中序列的位置信息表示。
- 计算公式：
  $$
  \text{rotary\_pos\_emb\_forward}(\mathbf{X}, \sin, \cos, \text{cumsum\_len}, B, D_{cut}) = \mathbf{X}'
  $$
  其中$\mathbf{X}'$的元素计算遵循旋转位置编码（RoPE）规则：
  $$
  \begin{cases}
  x'_{b,l,h,d} = x_{b,l,h,d}, & d < D_{cut} \\
  x'_{b,l,h,2m} = x_{b,l,h,2m} \cdot \cos(\theta_{m, pos_{b,l}}) - x_{b,l,h,2m+1} \cdot \sin(\theta_{m, pos_{b,l}}), & d = 2m \geq D_{cut} \\
  x'_{b,l,h,2m+1} = x_{b,l,h,2m} \cdot \sin(\theta_{m, pos_{b,l}}) + x_{b,l,h,2m+1} \cdot \cos(\theta_{m, pos_{b,l}}), & d = 2m+1 \geq D_{cut}
  \end{cases}
  $$
  位置编码的角度参数定义为：
  $$
  \theta_{m, pos} = \frac{pos}{10000^{2m/D'}}, \quad D' = D - D_{cut}
  $$
  批次中第$b$个样本第$l$个位置的绝对位置：
  $$
  pos_{b,l} = \text{cumsum\_len}[b] + l
  $$
  其中：
	- $\mathbf{X} \in \mathbb{R}^{B \times L \times H \times D}$ 是输入张量（$B$为批次大小，$L$为序列长度，$H$为注意力头数，$D$为头维度）
	- $\sin \in \mathbb{R}^{L_{max} \times D'/2}$ 是预计算的正弦位置编码张量（$L_{max}$为最大序列长度）
	- $\cos \in \mathbb{R}^{L_{max} \times D'/2}$ 是预计算的余弦位置编码张量
	- $\text{cumsum\_len} \in \mathbb{Z}^B$ 是批次中各样本的累积长度张量，用于确定局部位置的绝对偏移
	- $D_{cut} \in \mathbb{N}$ 是裁剪的头维度长度，默认值为 0
	- $D'$ 是参与旋转编码的有效头维度长度
	- $pos_{b, l}$ 是第$b$个样本第$l$个位置的绝对序列位置
	- $\theta_{m, pos}$ 是位置$pos$下第$m$组维度对的旋转角度
### 参数说明
- **input** (torch.Tensor, 入参): 待施加旋转位置编码的输入张量
- **sin** (torch.Tensor, 入参): 预计算的正弦位置编码张量
- **cos** (torch.Tensor, 入参): 预计算的余弦位置编码张量
- **cumsum_len** (torch.Tensor, 入参): 批次中各样本的累积长度张量，用于确定每个样本的局部序列位置
- **batch_size** (int, 入参): 输入数据的批次大小
- **cut_head_dim** (int, 入参，默认 0): 需裁剪的头维度长度，仅对裁剪后的剩余头维度执行旋转编码
### 返回值
torch.Tensor，经过旋转位置编码处理后的输出张量
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- cut_head_dim 的值必须小于输入张量的头维度长度
- 支持的数据类型：float16、bfloat16、float32
- cumsum_len 需与批次内各样本的长度信息匹配
### 调用示例
```python
import torch
import mcoplib.op
device = "cuda"
# 定义参数
batch_size = 4  
seq_len = 64    
num_heads = 32  
head_dim = 128  
cut_head_dim = 32 
max_seq_len = 2048  
# 计算参与旋转编码的有效头维度
effective_head_dim = head_dim - cut_head_dim
assert effective_head_dim % 2 == 0, "Effective head dimension must be even for RoPE"
# 创建输入张量
input_tensor = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=torch.float16, device=device)
# 创建预计算的sin/cos位置编码张量
sin = torch.randn(max_seq_len, effective_head_dim // 2, dtype=torch.float16, device=device)
cos = torch.randn(max_seq_len, effective_head_dim // 2, dtype=torch.float16, device=device)
# 创建批次累积长度张量
cumsum_len = torch.tensor([0, 512, 1024, 1536], dtype=torch.int64, device=device)
# 调用rotary_pos_emb_forward算子
output = op.rotary_pos_emb_forward(
    input_tensor,
    sin,
    cos,
    cumsum_len,
    batch_size,
    cut_head_dim
)
# 打印结果信息
print("Rotary position embedding forward computation completed")
print(f"Input tensor shape: {input_tensor.shape}")
print(f"Output tensor shape: {output.shape}")
print(f"Output tensor dtype: {output.dtype}")
```
---
## 23. rotary_pos_emb_backward
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def rotary_pos_emb_backward(
    input: torch.Tensor,
    sin: torch.Tensor,
    cos: torch.Tensor,
    cumsum_len: torch.Tensor,
    batch_size: int,
    cut_head_dim: int = 0
) -> torch.Tensor
```
### 功能描述
rotary_pos_emb_backward 算子实现旋转位置编码的反向传播计算，基于前向过程的输入、正弦/余弦位置编码及累积长度信息，计算对应输入的梯度，用于模型训练中的反向梯度传递
- 计算公式：
  $$
  \text{rotary\_pos\_emb\_backward}(\mathbf{G}, \sin, \cos, \text{cumsum\_len}, B, D_{cut}) = \nabla \mathbf{X}
  $$
  其中梯度$\nabla \mathbf{X}$的元素由输出梯度$\mathbf{G}$反向推导得到：
  $$
  \begin{cases}
  \nabla x_{b,l,h,d} = g_{b,l,h,d}, & d < D_{cut} \\
  \nabla x_{b,l,h,2m} = g_{b,l,h,2m} \cdot \cos(\theta_{m, pos_{b,l}}) + g_{b,l,h,2m+1} \cdot \sin(\theta_{m, pos_{b,l}}), & d = 2m \geq D_{cut} \\
  \nabla x_{b,l,h,2m+1} = -g_{b,l,h,2m} \cdot \sin(\theta_{m, pos_{b,l}}) + g_{b,l,h,2m+1} \cdot \cos(\theta_{m, pos_{b,l}}), & d = 2m+1 \geq D_{cut}
  \end{cases}
  $$
  角度参数$\theta_{m, pos}$和绝对位置$pos_{b, l}$的定义与前向过程一致：
  $$
  \theta_{m, pos} = \frac{pos}{10000^{2m/D'}}, \quad pos_{b,l} = \text{cumsum\_len}[b] + l, \quad D' = D - D_{cut}
  $$
  其中：
	- $\mathbf{G} \in \mathbb{R}^{B \times L \times H \times D}$ 是旋转编码输出的梯度张量（即损失函数对前向输出$\mathbf{X}'$的梯度）
	- $\nabla \mathbf{X} \in \mathbb{R}^{B \times L \times H \times D}$ 是损失函数对前向输入$\mathbf{X}$的梯度张量（算子返回值）
	- $\sin \in \mathbb{R}^{L_{max} \times D'/2}$ 是与前向过程一致的预计算正弦位置编码张量
	- $\cos \in \mathbb{R}^{L_{max} \times D'/2}$ 是与前向过程一致的预计算余弦位置编码张量
	- $\text{cumsum\_len} \in \mathbb{Z}^B$ 是与前向过程一致的批次累积长度张量
	- $B \in \mathbb{N}$ 是批次大小（与前向过程一致）
	- $D_{cut} \in \mathbb{N}$ 是裁剪的头维度长度（与前向过程一致）
	- $D'$ 是参与旋转编码的有效头维度长度
	- $pos_{b, l}$ 是第$b$个样本第$l$个位置的绝对序列位置
	- $\theta_{m, pos}$ 是位置$pos$下第$m$组维度对的旋转角度
	- $g_{b, l, h, d}$ 是梯度张量$\mathbf{G}$在$(b, l, h, d)$位置的元素
	- $\nabla x_{b, l, h, d}$ 是梯度张量$\nabla \mathbf{X}$在$(b, l, h, d)$位置的元素
### 参数说明
- **input** (torch.Tensor, 入参): 反向传播中待计算梯度的输入张量，通常为前向输出的梯度张量
- **sin** (torch.Tensor, 入参): 预计算的正弦位置编码张量，与前向过程使用的张量一致
- **cos** (torch.Tensor, 入参): 预计算的余弦位置编码张量，与前向过程使用的张量一致
- **cumsum_len** (torch.Tensor, 入参): 批次中各样本的累积长度张量，与前向过程使用的张量一致
- **batch_size** (int, 入参): 输入数据的批次大小，与前向过程的批次大小一致
- **cut_head_dim** (int, 入参，默认 0): 需裁剪的头维度长度，与前向过程的裁剪长度一致
### 返回值
torch.Tensor，经过反向传播计算得到的梯度张量
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- cut_head_dim 的值必须小于输入张量的头维度长度
- 支持的数据类型：float16、bfloat16、float32
- 所有参数（sin、cos、cumsum_len 等）需与前向过程对应的参数保持一致
### 调用示例
```python
import torch
import mcoplib.op as op
device = "cuda"
# 定义参数（与前向保持一致）
batch_size = 4
seq_len = 64
num_heads = 32
head_dim = 128
cut_head_dim = 32
max_seq_len = 2048
# 计算参与旋转编码的有效头维度
effective_head_dim = head_dim - cut_head_dim
assert effective_head_dim % 2 == 0, "Effective head dimension must be even for RoPE"
# 创建反向传播的输入张量（前向输出的梯度）：[batch_size, seq_len, num_heads, head_dim]
grad_input = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=torch.float16, device=device)
# 创建与前向一致的sin/cos位置编码张量：[max_seq_len, effective_head_dim//2]
sin = torch.randn(max_seq_len, effective_head_dim // 2, dtype=torch.float16, device=device)
cos = torch.randn(max_seq_len, effective_head_dim // 2, dtype=torch.float16, device=device)
# 创建与前向一致的批次累积长度张量：[batch_size]
cumsum_len = torch.tensor([0, 512, 1024, 1536], dtype=torch.int64, device=device)
# 调用rotary_pos_emb_backward算子
grad_output = op.rotary_pos_emb_backward(
    grad_input,
    sin,
    cos,
    cumsum_len,
    batch_size,
    cut_head_dim
)
# 打印结果信息
print("Rotary position embedding backward computation completed")
print(f"Gradient input shape: {grad_input.shape}")
print(f"Gradient output shape: {grad_output.shape}")
print(f"Gradient output dtype: {grad_output.dtype}")
```
---
## 24. fused_add_rms_norm_dynamic_per_token_quant_padding_output
### 支持的产品型号
- Metax C500/C550/C588/C600/C588/C600
### 接口原型
```python
def fused_add_rms_norm_dynamic_per_token_quant_padding_output(
    output: torch.Tensor,         
    output_rms:torch.Tensor,
    output_quant_int8: torch.Tensor,  
    out_scales: torch.Tensor,     
    input: torch.Tensor,          
    residual: torch.Tensor,       
    weight: torch.Tensor,       
    pad_size: int,                
    epsilon: float             
) -> None
```
### 功能描述
add_rms_norm_dynamic_per_token_quant_padding_output 算子实现带 RMS 归一化、残差连接的动态逐 Token 量化计算与输出填充。该算子先对输入执行 RMS 归一化，结合残差与权重完成运算，再基于每个 Token 的激活特征动态生成量化缩放因子并执行量化，对输出进行填充适配，用于需要填充场景的高效量化推理加速。
- 计算公式：
  $$
  \hat{Y} = \text{Quant}\left( (X \cdot W) + R, \frac{\max_{d}|(X \cdot W + R)_{n,d}| + \epsilon}{Q_{\text{max}}} \right)
  $$
  其中 $\text{Quant}(x,S_n)$ 表示按缩放因子$S_n$对$x$执行量化操作
  矩阵乘加和残差连接：
  $$
  P_{n,d} = (X_n \cdot W_d) + R_{n,d}
  $$
  向量优化：
  $$
  \mathbf{P}_{n,v} = (X_{n,v} \odot W_v) + R_{n,v}
  $$
  计算 Token 级最大激活幅度：
  $$
  M_n = \max_{d \in [1,D]} |P_{n,d}|
  $$
  计算 Token 级缩放因子：
  $$
  S_n = \frac{M_n + \epsilon}{Q_{\text{max}}}
  $$
  浮点数量化为整数：
  $$
  \hat{Y}_{n,d} = \text{round}\left( \text{clamp}\left( \frac{P_{n,d}}{S_n}, -Q_{\text{max}}, Q_{\text{max}} \right) \right)
  $$
  其中：
	- $X \in \mathbb{R}^{N \times D}$ 是输入 Token 特征张量（$N$=num_tokens，$D$=hidden_size）
	- $W \in \mathbb{R}^{D \times D}$ 是隐藏层权重张量
	- $R \in \mathbb{R}^{N \times D}$ 是残差连接张量，维度与输入一致
	- $P \in \mathbb{R}^{N \times D}$ 是乘加+残差后的中间结果张量
	- $\mathbf{P}_{n,v}$ 是向量优化版中间结果（$v$为向量索引，向量长度$L$=vec_len）
	- $X_n$ 是输入第$n$个 Token 的特征向量（$1 \times D$），$W_d$ 是权重第$d$列向量（$D \times 1$）
	- $X_{n,v}/W_v/R_{n,v}$ 是长度为$L$的向量，$\odot$ 表示逐元素乘法，$\cdot$ 表示向量点积
	- $M_n$ 是第$n$个 Token 中间结果的最大绝对值（块内归约得到）
	- $S \in \mathbb{R}^N$ 是 Token 级动态量化缩放因子张量
	- $Q_{\text{max}}$ 是量化类型最大值
	- $\epsilon$ 是防止除零的小值（默认$10^{-6}$）
	- $\hat{Y} \in \mathbb{Z}^{N \times D}$ 是量化后的输出张量（整数类型）
	- $\text{clamp}(x,a,b)$ 表示将$x$截断到$[a,b]$范围，$\text{round}(x)$ 表示四舍五入取整
  算子优化目标：
  $$
  \min_{\hat{Y}} \sum_{n=1}^N \sum_{d=1}^D \left| P_{n,d} - \hat{Y}_{n,d} \cdot S_n \right|^2
  $$
  量化误差约束：
  $$
  \max_{n,d} \left| P_{n,d} - \hat{Y}_{n,d} \cdot S_n \right| \leq Q_{\text{max}} \cdot \epsilon
  $$
  其中 $\hat{Y}_{n,d} \cdot S_n$ 是量化结果的反量化值，约束量化前后的最大绝对误差不超过阈值。
  **主要功能包括：**
- 基于 CUDA 实现 RMS 归一化预处理，稳定输入特征数值范围
- 支持残差连接与矩阵乘加融合计算，保留原始特征并完成线性变换
- 实现动态逐 Token 量化，基于激活最大绝对值生成专属缩放因子
- 提供输出填充适配能力，满足固定维度或边界对齐的推理场景
- 结合向量化访存与线程协同优化，提升 CUDA 核函数执行效率
### 参数说明
- **input** (torch.Tensor, 入参): 形状为[num_tokens, hidden_size]，存储待处理的 Token 特征张量
- **weight** (torch.Tensor, 入参): 形状为[hidden_size, hidden_size]，存储隐藏层权重张量
- **residual** (torch.Tensor, 入参): 形状为[num_tokens, hidden_size]，存储残差连接张量
- **epsilon** (float, 入参): 标量，防止计算 RMS 归一化时除零的极小值
- **pad_size** (int, 入参): 标量，输出张量的填充尺寸，用于对齐输出维度
### 返回值
无返回值，结果直接写到输出张量 output 中，输出张量包含：output, output_rms, output_quant_int8, out_scales 和 residual
- **output**：形状为[num_tokens, hidden_size + pad_size]，数据类型为 bfloat16，存储 RMS 归一化+矩阵乘加+残差后的中间结果张量
- **output_rms**：形状为 [num_tokens, hidden_size]，数据类型为 bfloat16，存储输入张量经过 RMS 归一化后的中间结果张量
- **output_quant_int8**：形状为[num_tokens, hidden_size + pad_size]，数据类型为 int8，存储动态逐 Token 量化后的输出张量
- **out_scales**：形状为[num_tokens]，数据类型为 float，存储每个 Token 对应的量化缩放因子
residual：保持不变
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- 输入张量仅支持 bfloat16，输出张量：output_quant_int8 为 int8，out_scale 为 float，output 为 bfloat16
- 张量形状约束：input 与 residual 形状需一致为[num_tokens, hidden_size]，weight 形状需为[hidden_size, hidden_size]，与 input 的特征维度匹配
- pad_size 必须为非负整数，epsilon 必须为正数
- 仅支持 int8 动态逐 Token 量化，不支持其他量化位宽
### 调用示例
```python

```
---
## 25. rms_norm_dynamic_per_token_quant_custom
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def rms_norm_dynamic_per_token_quant_custom(
    out: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    var_epsilon: float,
    scale_ub: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None
) -> None
```
### 功能描述
rms_norm_dynamic_per_token_quant_custom 算子实现了 RMS 归一化与动态逐 token 量化的融合操作。该算子首先对输入（可选叠加残差）进行 RMS 归一化计算，过程中引入动态逐 token 尺度调整，结合量化尺度参数完成量化操作，最终将结果输出到指定张量，通过融合计算减少内存交互，提升处理效率，适用于量化场景下的 Transformer 模型层。
- 计算公式：
  $$
  \text{input\_merged} =
  \begin{cases}
  \text{input} + \text{residual}, & \text{residual} \neq \text{None} \\
  \text{input}, & \text{residual} = \text{None}
  \end{cases}
  $$
  $$
  \text{rms} = \sqrt{\frac{1}{D} \sum_{d=1}^D \text{input\_merged}_{(\cdot, d)}^2 + \text{var\_epsilon}}
  $$
  $$
  \text{scale\_dynamic} =
  \begin{cases}
  \text{scales}, & \text{scale\_ub} = \text{None} \\
  \min(\text{scales}, \text{scale\_ub}), & \text{scale\_ub} \neq \text{None}
  \end{cases}
  $$
  $$
  \text{out} = \frac{\text{input\_merged}}{\text{rms}} \odot \text{weight} \odot \text{scale\_dynamic}
  $$
  其中：
  - $\text{input} \in \mathbb{R}^{B \times L \times D}$ 是输入张量，$B$ 为批次大小，$L$ 为序列长度，$D$ 为特征维度（hidden_size）
  - $\text{residual} \in \mathbb{R}^{B \times L \times D}$（可选）是残差张量，与 input 形状一致，用于元素级叠加
  - $\text{input\_merged} \in \mathbb{R}^{B \times L \times D}$ 是输入与残差叠加后的中间张量
  - $\text{weight} \in \mathbb{R}^D$ 是 RMS 归一化的权重张量，沿特征维度缩放
  - $\text{var\_epsilon} \in \mathbb{R}^+$ 是数值稳定性参数，避免均方根计算时分母为零（通常取$10^{-6}$量级）
  - $\text{scales} \in \mathbb{R}^{B \times L}$ 是动态逐 token 量化尺度张量，为每个 token 提供独立的量化尺度
  - $\text{scale\_ub} \in \mathbb{R}^{B \times L}$（可选）是尺度上界张量，约束动态尺度的最大值
  - $\text{scale\_dynamic} \in \mathbb{R}^{B \times L}$ 是经过上界约束后的最终动态量化尺度
  - $\text{rms} \in \mathbb{R}^{B \times L}$ 是输入合并张量的均方根值，沿特征维度$D$计算
  - $\text{out} \in \mathbb{R}^{B \times L \times D}$ 是最终输出张量，存储量化后的 RMS 归一化结果
  - $\odot$ 表示元素级乘法（Hadamard 积），维度不匹配时自动广播（如$D$维$\text{weight}$广播至$B \times L \times D$，$B \times L$维$\text{scale\_dynamic}$广播至$B \times L \times D$）
  - $D$ 需满足对齐约束（如$D \% 4 = 0$），以保证 CUDA 设备上的计算效率
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，用于存储最终的量化归一化结果
- **input** (torch.Tensor, 入参): 输入张量，为待进行 RMS 归一化和量化的原始数据
- **weight** (torch.Tensor, 入参): 权重张量，用于 RMS 归一化过程中的缩放调整，形状与归一化维度匹配
- **scales** (torch.Tensor, 入参): 量化尺度张量，用于动态逐 token 量化的尺度计算
- **var_epsilon** (float, 入参): 数值稳定性参数，用于避免 RMS 计算中分母为零，通常取极小正值（如 1e-6）
- **scale_ub** (Optional[torch.Tensor], 入参): 尺度上界张量，可选参数，用于约束动态尺度的上限范围
- **residual** (Optional[torch.Tensor], 入参): 残差张量，可选参数，若存在则先与 input 叠加后再进行后续计算
### 返回值
无返回值，计算结果直接写入 out 张量中
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- 张量需满足连续性要求（
- 支持的数据类型：float16、bfloat16、float32
- 当 residual 存在时，其形状需与 input 匹配以支持元素级相加
- hidden_size 需与输入张量的特征维度匹配，且需满足向量对齐要求, 如代码中提到的 hidden_size % 4 == 0 等对齐约束
### 调用示例
```Python

```
---
## 26. recv_from_attention_node_post_process
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def recv_from_attention_node_post_process(
    hidden_status: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    ori_index: torch.Tensor,
    new_index: torch.Tensor,
    deep_hidden_status: torch.Tensor,
    deeper_topk_weights: torch.Tensor,
    expert_cnt: torch.Tensor,
    valid_idx_size: torch.Tensor,
    begin_expert_id: int,
    num_local_experts: int,
    max_index_size: int,
    work_count: int
) -> None
```
### 功能描述
recv_from_attention_node_post_process 算子实现了从注意力节点接收数据后的后处理操作。该算子主要处理注意力机制输出的 topk 结果，包含索引和权重，通过索引映射更新隐藏状态和深层隐藏状态，并结合专家分配信息（起始专家 ID、本地专家数量等）完成专家相关的计数与权重处理，常用于混合专家模型 MoE 中注意力模块与专家模块的衔接流程
- 计算公式
$$
\text{new\_index}[i] = \text{ori\_index}[\text{topk\_ids}[i]] \quad (0 \leq i < \text{valid\_idx\_size})
$$
$$
\text{expert\_cnt}[e] = \text{expert\_cnt}[e] + \sum_{i=0}^{\text{valid\_idx\_size}-1} \mathbb{I}\left(
    \text{topk\_ids}[i] \in [\text{begin\_expert\_id} + e \cdot \text{max\_index\_size}, \text{begin\_expert\_id} + (e+1) \cdot \text{max\_index\_size} - 1]
\right)
$$
$$
\text{hidden\_status}[j] = \text{hidden\_status}[j] + \sum_{i=0}^{\text{valid\_idx\_size}-1} \text{topk\_weights}[i] \cdot \text{hidden\_status}[\text{new\_index}[i]]
$$
$$
\text{deeper\_topk\_weights}[i] = \text{deeper\_topk\_weights}[i] \cdot \text{topk\_weights}[i] \cdot \frac{1}{\text{work\_count}}
$$
$$
\text{deep\_hidden\_status}[j] = \text{deep\_hidden\_status}[j] + \sum_{i=0}^{\text{valid\_idx\_size}-1} \text{deeper\_topk\_weights}[i] \cdot \text{hidden\_status}[\text{new\_index}[i]]
$$
其中：
- $\text{hidden\_status} \in \mathbb{R}^{M \times D_h}$：隐藏状态张量，$M$ 为序列维度，$D_h$ 为隐藏层特征维度
- $\text{topk\_ids} \in \mathbb{Z}^{K \times 1}$：注意力机制输出的 topk 索引张量，$K$ 为 topk 候选数量
- $\text{topk\_weights} \in \mathbb{R}^{K \times 1}$：注意力机制输出的 topk 权重张量
- $\text{ori\_index} \in \mathbb{Z}^{T \times 1}$：原始索引映射张量，$T$ 为总索引数量
- $\text{new\_index} \in \mathbb{Z}^{K \times 1}$：映射后的新索引张量
- $\text{deep\_hidden\_status} \in \mathbb{R}^{M \times D_{dh}}$：深层隐藏状态张量，$D_{dh}$ 为深层隐藏层特征维度
- $\text{deeper\_topk\_weights} \in \mathbb{R}^{K \times 1}$：更深层 topk 权重张量
- $\text{expert\_cnt} \in \mathbb{Z}^{E \times 1}$：专家计数张量，$E$ 为本地专家总数（$E = \text{num\_local\_experts}$）
- $\text{valid\_idx\_size} \in \mathbb{Z}$：有效索引数量（标量），满足 $0 < \text{valid\_idx\_size} \leq \text{max\_index\_size}$
- $\text{begin\_expert\_id} \in \mathbb{Z}$：起始专家 ID（标量）
- $\text{num\_local\_experts} \in \mathbb{Z}$：本地专家数量（标量）
- $\text{max\_index\_size} \in \mathbb{Z}$：单专家最大索引容量（标量）
- $\text{work\_count} \in \mathbb{Z}$：工作任务计数（标量），用于权重归一化
- $\mathbb{I}(\cdot)$：指示函数，满足条件时取值为 1，否则为 0
- $e$：专家索引，满足 $0 \leq e < \text{num\_local\_experts}$
- $i$：索引遍历维度，满足 $0 \leq i < \text{valid\_idx\_size}$
- $j$：隐藏状态序列维度，满足 $0 \leq j < M$
补充约束公式：
$$
\text{valid\_idx\_size} \leq \text{max\_index\_size}, \quad \text{begin\_expert\_id} + \text{num\_local\_experts} \leq E_{\text{total}}
$$
其中 $E_{\text{total}}$ 为全局专家总数。
### 参数说明
- **hidden_status** (torch.Tensor, 入参/出参): 输入的隐藏状态张量，经后处理后会被更新
- **topk_ids** (torch.Tensor, 入参): 注意力机制输出的 topk 索引张量，存储选中的候选索引
- **topk_weights** (torch.Tensor, 入参): 注意力机制输出的 topk 权重张量，对应 topk_ids 的权重值
- **ori_index** (torch.Tensor, 入参): 原始索引张量，用于索引映射的原始标识
- **new_index** (torch.Tensor, 入参/出参): 新索引张量，存储映射后的索引，会被更新
- **deep_hidden_status** (torch.Tensor, 入参/出参): 深层隐藏状态张量，经后处理后会被更新
- **deeper_topk_weights** (torch.Tensor, 入参/出参): 更深层的 topk 权重张量，会被更新
- **expert_cnt** (torch.Tensor, 入参/出参): 专家计数张量，记录各专家的处理数量，会被更新
- **valid_idx_size** (torch.Tensor, 入参): 有效索引大小张量，存储有效索引的数量
- **begin_expert_id** (int, 入参): 起始专家 ID，标识当前处理的专家起始编号
- **num_local_experts** (int, 入参): 本地专家数量，当前节点包含的专家总数
- **max_index_size** (int, 入参): 最大索引大小，限制索引的最大长度
- **work_count** (int, 入参): 工作计数，标识当前处理的任务数量
### 返回值
无返回值，计算结果直接写入 hidden_status、new_index、deep_hidden_status、deeper_topk_weights、expert_cnt 等张量中
## 27. send_to_attention_node_pre_process
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def send_to_attention_node_pre_process(
    moe_hidden_status: torch.Tensor,
    deep_topk_weights: torch.Tensor,
    ori_index: torch.Tensor,
    new_index: torch.Tensor,
    output: torch.Tensor,
    valid_idx_size: torch.Tensor,
    max_index_size: const int
) -> None
```
### 功能描述
send_to_attention_node_pre_process 算子主要用于为将数据发送至注意力节点做预处理操作。该算子涉及混合专家模型的隐藏状态、深度 TopK 权重以及索引（原始索引与新索引）的处理，通过计算有效张量维度、验证数据类型等操作，为后续注意力节点的计算准备输入输出数据，确保数据格式与规模符合处理要求。
- 计算公式：

## 27. send_to_attention_node_pre_process
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
void reshape_and_cache_new(
    torch::Tensor& key,
    torch::Tensor& value,
    torch::Tensor& key_cache,
    torch::Tensor& value_cache,
    torch::Tensor& slot_mapping,
    const std::string& kv_cache_dtype,
    const double kv_scale,
    const double v_scale
);
```
### 功能描述
reshape_and_cache_new 算子用于 Transformer 注意力机制的 KV 缓存管理：对输入的 key、value 张量进行形状重塑，通过 kv_scale、v_scale 完成缩放处理，再借助 slot_mapping 映射到对应缓存位置，最终将处理结果写入 key_cache 和 value_cache。该算子融合了重塑、缩放、缓存映射流程，减少了内存交互开销，提升了 KV 缓存的存储与访问效率。
### 参数说明
- **key** (torch.Tensor, 入参): 注意力机制的 key 输入张量
- **value** (torch.Tensor, 入参): 注意力机制的 value 输入张量
- **key_cache** (torch.Tensor, 入参/出参): 存储处理后 key 的缓存张量，计算结果会写入其中
- **value_cache** (torch.Tensor, 入参/出参): 存储处理后 value 的缓存张量，计算结果会写入其中
- **slot_mapping** (torch.Tensor, 入参): 缓存位置映射张量，用于定位 key/value 在缓存中的存储地址
- **kv_cache_dtype** (std::string, 入参): KV 缓存使用的数据类型描述字符串
- **kv_scale** (double, 入参): key 与 value 的通用缩放因子
- **v_scale** (double, 入参): value 张量的额外精细化缩放因子
### 约束与调用
- 所有张量必须部署在目标加速设备（如 CUDA/Metax 硬件）上
- kv_cache_dtype 需与 key_cache/value_cache 的实际类型一致，支持 float16、bfloat16、float32
- slot_mapping 的形状需与 key/value、缓存张量的维度匹配，确保映射关系有效
- key、value 的维度需符合 Transformer 注意力机制中 key/value 的标准形状规范
- 计算公式：
  $$
  \begin{align*}
  \text{key}_{\text{reshaped}} &= \text{reshape}(\text{key}, [B, H_k, D, L]) \\
  \text{value}_{\text{reshaped}} &= \text{reshape}(\text{value}, [B, H_k, D, L]) \\
  \text{key}_{\text{scaled}} &= \text{key}_{\text{reshaped}} \times \text{kv\_scale} \\
  \text{value}_{\text{scaled}} &= \text{value}_{\text{reshaped}} \times \text{kv\_scale} \times \text{v\_scale} \\
  \text{key\_cache}[\text{slot\_mapping}] &= \text{key}_{\text{scaled}} \\
  \text{value\_cache}[\text{slot\_mapping}] &= \text{value}_{\text{scaled}}
  \end{align*}
  $$
  其中：
  - $\text{key} \in \mathbb{R}^{B_{\text{in}} \times L_{\text{in}} \times H_k \times D}$ 是输入键张量（重塑前）
  - $\text{value} \in \mathbb{R}^{B_{\text{in}} \times L_{\text{in}} \times H_k \times D}$ 是输入值张量（重塑前）
  - $\text{key}_{\text{reshaped}} \in \mathbb{R}^{B \times H_k \times D \times L}$ 是重塑后的键张量
  - $\text{value}_{\text{reshaped}} \in \mathbb{R}^{B \times H_k \times D \times L}$ 是重塑后的值张量
  - $\text{kv\_scale} \in \mathbb{R}$ 是 key/value 通用缩放因子（标量）
  - $\text{v\_scale} \in \mathbb{R}$ 是 value 张量的额外精细化缩放因子（标量）
  - $\text{key}_{\text{scaled}} \in \mathbb{R}^{B \times H_k \times D \times L}$ 是缩放后的键张量
  - $\text{value}_{\text{scaled}} \in \mathbb{R}^{B \times H_k \times D \times L}$ 是缩放后的值张量
  - $\text{slot\_mapping} \in \mathbb{Z}^{B \times H_k \times D \times L}$ 是缓存位置映射张量，元素为缓存张量的索引（整数型）
  - $\text{key\_cache} \in \mathbb{R}^{B_{\text{cache}} \times H_k \times D \times L_{\text{cache}}}$ 是键缓存张量
  - $\text{value\_cache} \in \mathbb{R}^{B_{\text{cache}} \times H_k \times D \times L_{\text{cache}}}$ 是值缓存张量
  - $B_{\text{in}}$ 是输入批次维度，$L_{\text{in}}$ 是输入序列长度维度
  - $B$ 是重塑后批次维度，$H_k$ 是键值头数（kv_head_num），$D$ 是头维度（head_size），$L$ 是重塑后序列长度维度
  - $B_{\text{cache}}$ 是缓存批次维度，$L_{\text{cache}}$ 是缓存序列长度维度
  形状重塑的具体操作（Transformer 标准 KV 张量维度转换）：
  $$
  \text{reshape}(X, [B, H_k, D, L]) = \text{transpose}(\text{view}(X, [B, L, H_k, D]), 1, 2)
  $$
  其中$X$代表$\text{key}$或$\text{value}$，$\text{view}(\cdot)$为张量维度重塑操作（不改变数据顺序），$\text{transpose}(\cdot, 1, 2)$为维度转置操作（交换第 1 维和第 2 维，维度索引从 0 开始）。
  对于 GQA（Grouped Query Attention）配置兼容场景：
  $$
  H_k = \frac{H}{G}
  $$
  其中$H$是查询头数（q_head_num），$G$是 GQA 分组数（MQA 时$G=H$，此时$H_k=1$；Multi-Head Attention 时$G=1$，此时$H_k=H$）。
### 调用示例
```python

```
## 27. send_to_attention_node_pre_process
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
  - $\mathbb{I}\{\cdot\}$ 是指示函数，满足$\mathbb{I}\{P\}=1$（当条件$P$为真），$\mathbb{I}\{P\}=0$（当条件$P$为假）
  - $i \times \text{stride} + j$ 是张量中位置$(i,j)$对应的一维内存偏移索引（$i$为行索引，$j$为列索引）
  CUDA 并行计算的线程映射规则：
  $$
  \text{global\_tid} = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}
  $$
  $$
  i = \lfloor \text{global\_tid} / \text{width} \rfloor, \quad j = \text{global\_tid} \bmod \text{width}
  $$
  $$
  \text{partial\_sum}[\text{global\_tid}] = \text{input}[i \times \text{stride} + j] \times \mathbb{I}\{\text{mask}[i \times \text{stride} + j] \neq 0\}
  $$
  $$
  \text{dst}[0] = \text{blockReduceSum}(\text{partial\_sum}, \text{stream})
  $$
  其中：
  - $\text{global\_tid} \in \mathbb{N}$ 是 CUDA 线程的全局唯一索引
  - $\text{blockIdx.x} \in \mathbb{N}$ 是 CUDA 线程块的一维索引
  - $\text{blockDim.x} \in \mathbb{N}^+$ 是每个 CUDA 线程块的线程数量
  - $\text{threadIdx.x} \in \mathbb{N}$ 是线程块内的线程索引
  - $\text{partial\_sum}$ 是线程级局部求和缓存张量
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

## 28. fused_silu_mul_dq_mask_quant
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def fused_silu_mul_dq_mask_quant(
    out:torch.Tensor,
    input:torch.Tensor,
    mask:torch.Tensor
) -> None
```
### 功能描述
fused_silu_mul_dq_mask_quant 算子是一个针对 MoE 结构优化的高性能融合算子。该算子主要用于处理门控激活函数（SwiGLU）计算、专家掩码（Masking）应用以及动态量化和数据打包。算子接收包含 Gate 和 Up 投影的输入张量，计算 SiLU 激活与逐元素乘法，应用专家掩码将无效专家的输出置零，然后计算每行的最大绝对值以生成量化 Scale，最后将数据量化为 int8 格式并进行打包，以便后续的矩阵乘法（GEMM）计算。
- 计算公式：
$$
\text{temp\_h}[i] = (\text{SiLU}(\text{input}[i]_{0:D_h}) \odot \text{input}[i]_{D_h:2D_h}) \odot \text{mask}[i]
$$
$$
\text{scale}[i] = \frac{\max_{j}(|\text{temp\_h}[i, j]|)}{127.0}
$$
$$
\text{out}[i, j] = \text{Clamp}\left(\text{Round}\left(\frac{temp\_h[i, j]}{\text{scale}[i]}\right), -128, 127\right)
$$
其中：
  - $\text{input} \in \mathbb{R}^{N \times 2D_h}$ 是输入张量，$N$ 为 Token 数量，$2D_h$ 为两倍的隐藏层维度（包含 Gate 和 Up 两部分投影）
  - $\text{mask} \in \mathbb{R}^{N \times 1}$ 是专家掩码张量，用于指示 Token 是否激活对应专家，支持广播
  - $\text{temp\_h} \in \mathbb{R}^{N \times D_h}$ 是激活与掩码后的中间状态张量
  - $\text{scale} \in \mathbb{R}^{N}$ 是行级量化缩放因子（在内部计算，通常用于量化过程）
  - $\text{out} \in \mathbb{Z}^{N \times D_h}$ 是量化后的输出张量，数据类型为 int8
  - $\odot$ 表示逐元素乘法
  - $\text{SiLU}(x) = \frac{x}{1 + e^{-x}}$ 是激活函数
### 参数说明
  - **out** (at::Tensor, 出参): 输出张量，存储量化及打包后的结果，数据类型通常为 int8。
  - **input** (at::Tensor, 入参): 输入张量，形状通常为 [num_tokens, 2 * hidden_size]，包含 Gate 和 Up 的投影结果。
  - **mask** (at::Tensor, 入参): 掩码张量，用于指示 Token 与专家的对应关系，形状需与 batch/token 维度广播兼容。
### 返回值
无返回值，计算结果直接写入输出张量 out 中
### 约束与调用
  - 输入张量必须位于 CUDA 设备上。
  - input 的最后一维必须是 hidden\_size 的两倍（用于 SwiGLU split）。
  - out 张量需预先分配足够的内存空间以存储量化后的数据。
  - mask 的维度必须与 input 的 token 维度匹配或可广播。
  - 仅支持连续内存布局的张量。
### 调用示例
```python
import torch
import mcoplib.op as op
device = "cuda"
# 定义张量维度
num_tokens = 128
hidden_size = 4096
input_dim = hidden_size * 2
# 创建输入张量
input_tensor = torch.randn(num_tokens, input_dim, dtype=torch.float16, device=device)
mask = torch.ones(num_tokens, 1, dtype=torch.float16, device=device)
out = torch.empty(num_tokens, hidden_size, dtype=torch.int8, device=device)
# 调用fused_silu_mul_dq_mask_quant算子
op.fused_silu_mul_dq_mask_quant(
    out,
    input_tensor,
    mask
)
print("fused_silu_mul_dq_mask_quant computation completed")
print(f"Output shape: {out.shape}")
```
---
## 29. fused_silu_mul_dq_reorder_quant
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def fused_silu_mul_dq_reorder_quant(
    out: torch.Tensor,
    scale: torch.Tensor,
    input: torch.Tensor,
    reorder_topk_ids: torch.Tensor,
    w2_scale: torch.Tensor,
    start_expert_id: int64_t,
    end_expert_id: int64_t
) -> None
```
## 30. gptq_marlin_gemm_legacy
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def gptq_marlin_gemm_legacy(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    g_idx: torch.Tensor,
    perm: torch.Tensor,
    workspace: torch.Tensor,
    num_bits: int,
    size_m: int,
    size_n: int,
    size_k: int,
    is_k_full: bool,
    dtype: torch.dtype = torch.bfloat16,
    use_atomic_cache: bool = True
) -> torch.Tensor
```
### 功能描述
gptq_marlin_gemm_legacy 是 gptq_marlin_gemm 的旧版本实现，功能与前者一致，结合 GPTQ 量化的 Marlin 风格矩阵乘法，用于大语言模型量化推理的线性层加速，仅简化了参数，移除了 size_m_tensor 和 sms，适配旧版调用逻辑。
- 计算公式：
	定义核心变量：
	- 激活矩阵：$A \in \mathbb{R}^{\text{size\_m} \times \text{size\_k}}$
	- 量化权重分组块：$B_q^g \in \mathbb{Z}^{\text{group\_size} \times \text{size\_n}}$（$\text{group\_size}$为分组维度，由$\text{g\_idx}$决定）
	- 分组缩放因子：$S_g \in \mathbb{R}^{1 \times \text{size\_n}}$（第$g$个分组对应的缩放因子）
	量化权重还原，对每个权重分组$g$，将量化权重块乘以对应缩放因子，还原为浮点权重：
	$$B^g = B_q^g \cdot S_g$$
	其中$B^g \in \mathbb{R}^{\text{group\_size} \times \text{size\_n}}$，完整权重矩阵$B$是所有分组块的拼接：
	$$B = \left[ B^1; B^2; \dots; B^{\text{num\_groups}} \right] \in \mathbb{R}^{\text{size\_k} \times \text{size\_n}}$$
	矩阵乘法，激活矩阵与还原后权重矩阵执行矩阵乘法，得到输出：
	$$C = A \cdot B$$
	其中$C \in \mathbb{R}^{\text{size\_m} \times \text{size\_n}}$，即算子的返回张量。
### 参数说明
- **a** (torch.Tensor, 入参): 输入激活张量，形状为[size_m, size_k]，需位于 CUDA 设备且为连续张量
- **b_q_weight** (torch.Tensor, 入参): GPTQ 量化后的权重张量，形状需匹配量化 tile 尺寸要求，需位于 CUDA 设备且为连续张量
- **b_scales** (torch.Tensor, 入参): 量化权重对应的缩放因子张量，形状与分组量化维度匹配，需位于 CUDA 设备且为连续张量
- **g_idx** (torch.Tensor, 入参): 分组量化的索引张量，用于定位分组参数，需位于 CUDA 设备且为连续张量
- **perm** (torch.Tensor, 入参): 维度置换张量，用于维度调整，需位于 CUDA 设备且为连续张量
- **workspace** (torch.Tensor, 入参): 临时工作空间张量，需满足最小尺寸要求
- **num_bits** (int, 入参): 量化位数，仅支持 4 或 8 位
- **size_m** (int, 入参): 输入张量 a 的行数（矩阵乘左矩阵的行数）
- **size_n** (int, 入参): 输出张量的列数（矩阵乘右矩阵的列数）
- **size_k** (int, 入参): 矩阵乘的公共维度（左矩阵的列数、右矩阵的行数）
- **is_k_full** (bool, 入参): 标志 size_k 是否为量化 tile 尺寸的完整倍数
- **dtype** (torch.dtype, 入参, 默认 torch.bfloat16): 输出张量的数据类型，支持 bfloat16、float16
- **use_atomic_cache** (bool, 入参, 默认 True): 是否启用原子缓存优化
### 返回值
返回 torch.Tensor 类型的矩阵乘结果，形状为[size_m, size_n]，数据类型为指定的 dtype
### 约束与调用
与 gptq_marlin_gemm 的约束完全一致：
- 所有输入张量需位于 CUDA 设备且连续
- num_bits 仅支持 4 或 8 位
- 量化权重形状需匹配 tile 尺寸、workspace 满足最小尺寸
- 支持 bfloat16、float16 数据类型
### 调用示例
```python
import torch
import mcoplib.op as op
device = "cuda"
# 定义张量维度
size_m = 4096 
size_n = 4096  
size_k = 4096  
num_bits = 4  
is_k_full = True  
dtype = torch.bfloat16 
# 创建输入张量a
a = torch.randn(size_m, size_k, dtype=dtype, device=device).contiguous()
pack_factor = 32 // num_bits
b_q_weight = torch.randint(0, 2**num_bits, (size_n, size_k // pack_factor), dtype=torch.int32, device=device).contiguous()
group_size = 128  
b_scales = torch.randn(size_k // group_size, size_n, dtype=dtype, device=device).contiguous()
g_idx = torch.arange(0, size_k, group_size, dtype=torch.int32, device=device).repeat_interleave(group_size)
g_idx = g_idx[:size_k].contiguous() 
perm = torch.arange(size_k, dtype=torch.int32, device=device).contiguous() 
workspace_size = size_m * size_n // 1024
workspace = torch.empty(workspace_size, dtype=torch.int8, device=device).contiguous()
output = op.gptq_marlin_gemm_legacy(
    a=a,
    b_q_weight=b_q_weight,
    b_scales=b_scales,
    g_idx=g_idx,
    perm=perm,
    workspace=workspace,
    num_bits=num_bits,
    size_m=size_m,
    size_n=size_n,
    size_k=size_k,
    is_k_full=is_k_full,
    dtype=dtype,
    use_atomic_cache=True
)
print("gptq_marlin_gemm_legacy computation completed")
print(f"Output shape: {output.shape}") 
```
---
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- 支持的数据类型：float16、bfloat16、float32
- valid_idx_size 的值必须小于等于 max_index_size
- topk_ids 的范围必须在有效索引范围内
- begin_expert_id 与 num_local_experts 需匹配，确保专家 ID 不越界
- 所有张量需满足连续性要求，最后维度连续
### 调用示例
```Python
import torch
import mcoplib.op as op
device = "cuda"
# 定义核心参数
seq_dim = 1024             
hidden_dim = 4096      
topk_size = 64            
total_index_size = 8192     
num_local_experts = 8    
begin_expert_id = 0        
max_index_size = 1024    
work_count = 4            
valid_idx_size_val = 50     
# 创建输入/输出张量
hidden_status = torch.randn(seq_dim, hidden_dim, dtype=torch.float16, device=device)
topk_ids = torch.randint(0, total_index_size, (topk_size,), dtype=torch.int64, device=device)
topk_weights = torch.randn(topk_size, dtype=torch.float16, device=device)
ori_index = torch.randint(0, total_index_size, (total_index_size,), dtype=torch.int64, device=device)
new_index = torch.empty(topk_size, dtype=torch.int64, device=device)
deep_hidden_status = torch.randn(seq_dim, hidden_dim, dtype=torch.float16, device=device)
deeper_topk_weights = torch.randn(topk_size, dtype=torch.float16, device=device)
expert_cnt = torch.zeros(num_local_experts, dtype=torch.int64, device=device)
valid_idx_size = torch.tensor([valid_idx_size_val], dtype=torch.int64, device=device)
# 调用recv_from_attention_node_post_process算子
op.recv_from_attention_node_post_process(
    hidden_status,
    topk_ids,
    topk_weights,
    ori_index,
    new_index,
    deep_hidden_status,
    deeper_topk_weights,
    expert_cnt,
    valid_idx_size,
    begin_expert_id,
    num_local_experts,
    max_index_size,
    work_count
)
# 打印执行完成提示及关键张量信息
print("recv_from_attention_node_post_process computation completed")
print(f"Hidden status shape: {hidden_status.shape}")
print(f"New index shape: {new_index.shape}")
print(f"Expert count shape: {expert_cnt.shape}")
print(f"Valid index size: {valid_idx_size.item()}")
```
---
### 调用示例
```Python
import torch
import mcoplib.op as op
device = "cuda"
# 定义参数
batch_size = 8          
seq_len = 1024          
hidden_dim = 4096      
dst_dtype = torch.int8 
# 创建输入张量
hidden_states = torch.randn(batch_size, seq_len, hidden_dim, dtype=torch.bfloat16, device=device)
smooth_scales = torch.randn(hidden_dim, dtype=torch.float32, device=device)  # 特征维度对齐的平滑尺度
# 调用scale_dynamic_quant算子
quantized_hidden_states, scales = op.scale_dynamic_quant(
    hidden_states=hidden_states,
    smooth_scales=smooth_scales,
    dst_dtype=dst_dtype
)
# 打印执行结果
print("Scale dynamic quantization computation completed")
print(f"Quantized hidden states shape: {quantized_hidden_states.shape}, dtype: {quantized_hidden_states.dtype}")
print(f"Computed scales shape: {scales.shape}, dtype: {scales.dtype}")
```
---
### 计算公式：
$$
\text{output}[i] = 
\begin{cases} 
\text{moe\_hidden\_status}[\text{new\_index}[i]] \times \text{deep\_topk\_weights}[\text{new\_index}[i]], & 0 \leq i < \text{valid\_idx\_size}[0] \text{ 且 } \text{new\_index}[i] < \text{max\_index\_size} \\
0, & \text{其他情况}
\end{cases}
$$
其中：
- $\text{moe\_hidden\_status} \in \mathbb{R}^{M \times D_h}$ 是混合专家模型的隐藏状态张量，$M$ 为隐藏状态的样本数量，$D_h$ 为隐藏状态的特征维度
- $\text{deep\_topk\_weights} \in \mathbb{R}^{M \times 1}$ 是深度 TopK 选择的权重张量，$M$ 与$\text{moe\_hidden\_status}$的样本数量一致
- $\text{ori\_index} \in \mathbb{Z}^{I}$ 是原始索引张量，$I$ 为索引总数，元素为非负整数，表征数据的原始位置
- $\text{new\_index} \in \mathbb{Z}^{I}$ 是新索引张量，维度与$\text{ori\_index}$完全一致，满足索引映射关系：
  $$
  \text{new\_index}[i] = \text{ori\_index}[i] - \min(\text{ori\_index}) \quad (0 \leq i < \text{valid\_idx\_size}[0])
  $$
- $\text{output} \in \mathbb{R}^{\text{max\_index\_size} \times D_h}$ 是预处理输出张量，第一维度由最大索引大小约束，第二维度与$\text{moe\_hidden\_status}$的特征维度一致
- $\text{valid\_idx\_size} \in \mathbb{Z}^{1}$ 是有效索引大小张量，仅包含一个标量元素（记为$V = \text{valid\_idx\_size}[0]$），表示参与有效计算的索引数量
- $\text{max\_index\_size} \in \mathbb{Z}^+$ 是最大索引大小，为正整数，用于约束索引的合法范围，满足：
  $$
  V \leq \text{max\_index\_size}
  $$
### 参数说明
- **moe_hidden_status** (at::Tensor, 入参): 混合专家模型的隐藏状态张量，作为预处理的输入数据之一
- **deep_topk_weights** (at::Tensor, 入参): 深度 TopK 选择的权重张量，参与预处理过程中的权重相关计算
- **ori_index** (at::Tensor, 入参): 原始索引张量，用于记录数据的原始位置信息
- **new_index** (at::Tensor, 入参): 新索引张量，用于记录数据经过处理后的新位置信息
- **output** (at::Tensor, 出参): 预处理后的输出张量，存储预处理的结果
- **valid_idx_size** (at::Tensor, 入参): 有效索引大小张量，记录有效索引的数量信息
- **max_index_size** (const int, 入参): 最大索引大小，用于约束索引的范围
### 返回值
无返回值，预处理结果直接写入 output 张量中
### 约束与调用
- 所有张量需位于 CUDA 设备上
- 仅支持可 blittable 类型的数据（ blittable 类型指可直接在设备间进行内存拷贝的数据类型）
- 张量的维度与规模需匹配计算需求，如 moe_hidden_status 的大小需与索引规模、权重规模相适配
- 输入张量需保证连续性或符合特定的内存布局要求（根据底层设备计算需求）
### 调用示例
```Python

```
---
## 31. gptq_marlin_gemm
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def gptq_marlin_gemm(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    g_idx: torch.Tensor,
    perm: torch.Tensor,
    workspace: torch.Tensor,
    num_bits: int,
    size_m_tensor: torch.Tensor,
    size_m: int,
    size_n: int,
    size_k: int,
    sms: int,
    is_k_full: bool,
    dtype: torch.dtype = torch.bfloat16,
    use_atomic_cache: bool = True
) -> torch.Tensor
```
### 功能描述
gptq_marlin_gemm 算子实现了结合 GPTQ 量化的 Marlin 风格高效矩阵乘法，用于大语言模型量化推理中的线性层加速。该算子针对 GPTQ 量化后的权重 b_q_weight，配合缩放因子、分组索引等量化参数，通过 Marlin 的 CUDA 优化内核完成矩阵乘计算，同时支持原子缓存等策略提升计算性能
- 计算公式：
	定义核心变量：
	- 激活矩阵：$A \in \mathbb{R}^{\text{size\_m} \times \text{size\_k}}$
	- 量化权重分组块：$B_q^g \in \mathbb{Z}^{\text{group\_size} \times \text{size\_n}}$（$\text{group\_size}$为分组维度，由$\text{g\_idx}$决定）
	- 分组缩放因子：$S_g \in \mathbb{R}^{1 \times \text{size\_n}}$（第$g$个分组对应的缩放因子）
	量化权重还原，对每个权重分组$g$，将量化权重块乘以对应缩放因子，还原为浮点权重：
	$$B^g = B_q^g \cdot S_g$$
	其中$B^g \in \mathbb{R}^{\text{group\_size} \times \text{size\_n}}$，完整权重矩阵$B$是所有分组块的拼接：
	$$B = \left[ B^1; B^2; \dots; B^{\text{num\_groups}} \right] \in \mathbb{R}^{\text{size\_k} \times \text{size\_n}}$$
	矩阵乘法，激活矩阵与还原后权重矩阵执行矩阵乘法，得到输出：
	$$C = A \cdot B$$
	其中$C \in \mathbb{R}^{\text{size\_m} \times \text{size\_n}}$，即算子的返回张量。
### 参数说明
- **a** (torch.Tensor, 入参): 输入激活张量，形状为[size_m, size_k]，需位于 CUDA 设备且为连续张量
- **b_q_weight** (torch.Tensor, 入参): GPTQ 量化后的权重张量，形状需匹配量化 tile 尺寸要求，需位于 CUDA 设备且为连续张量
- **b_scales** (torch.Tensor, 入参): 量化权重对应的缩放因子张量，形状与分组量化维度匹配，需位于 CUDA 设备且为连续张量
- **g_idx** (torch.Tensor, 入参): 分组量化的索引张量，用于定位分组对应的量化参数，需位于 CUDA 设备且为连续张量
- **perm** (torch.Tensor, 入参): 维度置换张量，用于权重/激活的维度调整，需位于 CUDA 设备且为连续张量
- **workspace** (torch.Tensor, 入参): 临时工作空间张量，用于内核计算的临时存储，需满足最小尺寸要求
- **num_bits** (int, 入参): 量化位数，仅支持 4 或 8 位
- **size_m_tensor** (torch.Tensor, 入参): size_m 对应的张量形式，用于 CUDA 内核的参数传递
- **size_m** (int, 入参): 输入张量 a 的行数（矩阵乘左矩阵的行数）
- **size_n** (int, 入参): 输出张量的列数（矩阵乘右矩阵的列数）
- **size_k** (int, 入参): 矩阵乘的公共维度（左矩阵的列数、右矩阵的行数）
- **sms** (int, 入参): 用于 CUDA 内核计算的流多处理器（SM）数量
- **is_k_full** (bool, 入参): 标志 size_k 是否为量化 tile 尺寸的完整倍数
- **dtype** (torch.dtype, 入参, 默认 torch.bfloat16): 输出张量的数据类型，支持 bfloat16、float16
- **use_atomic_cache** (bool, 入参, 默认 True): 是否启用原子缓存优化，提升内核计算效率
### 返回值
返回 torch.Tensor 类型的矩阵乘结果，形状为[size_m, size_n]，数据类型为指定的 dtype
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上，且为连续张量
- num_bits 仅支持 4 或 8 位量化
- size_m 需满足小于 FULL_M_BLOCK 或能被 FULL_M_BLOCK 整除
- 量化权重 b_q_weight 的形状需与 GPTQ 量化的 tile 尺寸匹配（如能被 tile_size 整除）
- workspace 张量的尺寸需不小于要求的最小工作空间大小
- 支持的数据类型：bfloat16、float16（half）
### 调用示例
```python
import torch
import mcoplib.op as op
#设置设备
device = "cuda"
# 定义张量维度
size_m = 4096  
size_n = 4096  
size_k = 4096  
num_bits = 4 
sms = -1      
is_k_full = True 
dtype = torch.bfloat16  
# 创建输入张量a
a = torch.randn(size_m, size_k, dtype=dtype, device=device).contiguous()
pack_factor = 32 // num_bits
b_q_weight = torch.randint(0, 2**num_bits, (size_n, size_k // pack_factor), dtype=torch.int32, device=device).contiguous()
group_size = 128  
b_scales = torch.randn(size_k // group_size, size_n, dtype=dtype, device=device).contiguous()
g_idx = torch.arange(0, size_k, group_size, dtype=torch.int32, device=device).repeat_interleave(group_size)
g_idx = g_idx[:size_k].contiguous()
perm = torch.arange(size_k, dtype=torch.int32, device=device).contiguous()
workspace_size = size_m * size_n // 1024  
workspace = torch.empty(workspace_size, dtype=torch.int8, device=device).contiguous()
size_m_tensor = torch.tensor([size_m], dtype=torch.int32, device=device)
# 调用gptq_marlin_gemm算子
output = op.gptq_marlin_gemm(
    a=a,
    b_q_weight=b_q_weight,
    b_scales=b_scales,
    g_idx=g_idx,
    perm=perm,
    workspace=workspace,
    num_bits=num_bits,
    size_m_tensor=size_m_tensor,
    size_m=size_m,
    size_n=size_n,
    size_k=size_k,
    sms=sms,
    is_k_full=is_k_full,
    dtype=dtype,
    use_atomic_cache=True
)
print("gptq_marlin_gemm computation completed")
print(f"Output shape: {output.shape}")
```
---
### 功能描述
fused_silu_mul_dq_reorder_quant 算子实现了 SiLU 激活函数、乘法、反量化（dequantization）、量化（quantization）以及基于 TopK 的重排序操作的融合。通过将多个操作融合为一个算子，减少了中间结果的内存读写次数，提升了计算效率，适用于需要高效处理量化模型中多步计算的场景（如 Transformer 模型的专家系统等）
- 计算公式：
  $$
  \text{out}[i] = \text{quant}\left( \text{mul}\left( \text{SiLU}\left( \text{dq}\left( \text{input}[\text{reorder\_topk\_ids}[i]] \right) \right), \text{w2\_scale} \right) \right), \quad \forall i \in [0, L)
  $$
  其中核心基础操作定义：
  $$
  \text{SiLU}(x) = x \cdot \sigma(x) = x \cdot \frac{1}{1 + e^{-x}}
  $$
  $$
  \text{dq}(x, s) = x \times s \quad (\text{反量化操作，其中缩放因子} \ s=\text{scale})
  $$
  $$
  \text{mul}(a, b) = a \times b \quad (\text{逐元素乘法操作})
  $$
  $$
  \text{quant}(y) = \text{clip}\left( \text{round}\left( \frac{y}{\text{quant\_scale}} \right), \text{quant\_min}, \text{quant\_max} \right) \quad (\text{量化操作})
  $$
  计算范围由专家 ID 限定（仅有效专家维度参与计算）：
  $$
  \text{input}_{\text{valid}} = \text{input}[..., e] \quad \text{其中} \ \text{start\_expert\_id} \leq e < \text{end\_expert\_id}
  $$
  变量说明：
  - $\text{input} \in \mathbb{R}^{B \times T \times D \times E}$：输入张量，其中$B$为批量大小，$T$为序列长度，$D$为特征维度，$E$为专家总数；
  - $\text{scale} \in \mathbb{R}^{D}$：反量化缩放因子张量，用于输入张量的反量化数值校准；
  - $\text{w2\_scale} \in \mathbb{R}^{D}$：权重缩放因子张量，参与乘法阶段的逐元素数值调整；
  - $\text{reorder\_topk\_ids} \in \mathbb{Z}^{L}$：TopK 重排序索引张量，$L$为输出张量总元素数，索引值范围为$[0, B \times T \times D \times E)$；
  - $\text{out} \in \mathbb{Z}^{L}$（或$\mathbb{R}^{L}$）：输出张量，存储融合操作的最终结果，数据类型由量化策略决定；
  - $\sigma(x) = \frac{1}{1 + e^{-x}}$：Sigmoid 激活函数，是 SiLU 操作的核心子函数；
  - $\text{quant\_scale} \in \mathbb{R}^{+}$：量化缩放因子，用于将浮点结果映射为量化值；
  - $\text{quant\_min} \in \mathbb{Z}$、$\text{quant\_max} \in \mathbb{Z}$：量化值的上下限，用于裁剪超出范围的量化结果；
  - $\text{start\_expert\_id} \in \mathbb{Z}$、$\text{end\_expert\_id} \in \mathbb{Z}$：专家范围边界，满足$0 \leq \text{start\_expert\_id} < \text{end\_expert\_id} \leq E$，$e$为专家维度的索引；
  - $i \in [0, L)$：输出张量的元素索引，遍历所有输出元素以完成逐元素计算；
  - $\text{round}(\cdot)$：四舍五入函数，将浮点值转换为整数；
  - $\text{clip}(x, \text{min}, \text{max})$：裁剪函数，将$x$限制在$[\text{min}, \text{max}]$范围内。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，用于存储融合操作的最终结果
- **scale** (torch.Tensor, 入参): 缩放因子张量，用于量化/反量化过程中的数值调整
- **input** (torch.Tensor, 入参): 输入张量，作为整个融合操作的原始输入数据
- **reorder_topk_ids** (torch.Tensor, 入参): 用于重排序的 TopK 索引张量，指定元素的重新排列顺序
- **w2_scale** (torch.Tensor, 入参): 权重缩放因子张量，参与乘法和量化过程的数值调整
- **start_expert_id** (int64_t, 入参): 起始专家 ID，用于限定处理的专家范围
- **end_expert_id** (int64_t, 入参): 结束专家 ID，与 start_expert_id 共同划定处理的专家范围
### 返回值
无返回值，计算结果直接写入 out 张量中
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- 支持的数据类型需匹配量化/反量化要求（如 float16、bfloat16、float32 等）
- reorder_topk_ids 的索引值需在有效范围内，且与输入张量的维度匹配
- start_expert_id 和 end_expert_id 需满足合法范围（0 ≤ start_expert_id < end_expert_id ≤ 专家总数）
### 调用示例
```python
import torch
import mcoplib.op as op
device = "cuda"
# 定义张量维度
total_tokens = 1024
hidden_size = 4096
num_selected = 512
input_dim = hidden_size * 2  
start_expert = 0
end_expert = 4
# 创建输入张量
input_tensor = torch.randn(total_tokens, input_dim, dtype=torch.float32, device=device)
reorder_ids = torch.randint(0, total_tokens, (num_selected,), dtype=torch.long, device=device)
w2_scale = torch.ones(1, dtype=torch.float32, device=device)
out = torch.empty(num_selected, hidden_size, dtype=torch.int8, device=device)
scale = torch.empty(num_selected, 1, dtype=torch.float32, device=device)
# 调用fused_silu_mul_dq_reorder_quant算子
op.fused_silu_mul_dq_reorder_quant(
    out,
    scale,
    input_tensor,
    reorder_ids,
    w2_scale,
    start_expert,
    end_expert
)
print("fused_silu_mul_dq_reorder_quant computation completed")
print(f"Output shape: {out.shape}")
```
## 00. rotary_embeding
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def rotary_embedding(
    packed_qkv: torch.Tensor,
    q_len: torch.Tensor,
    accum_q_lens: torch.Tensor,
    cache_lens: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    output: torch.Tensor,
    q_head_num: int,
    kv_head_num: int,
    rope_offset: int = 0
) -> None
```
### 功能描述
rotary_embedding 算子实现了旋转位置编码（Rotary Position Embedding）操作。该算子将位置信息通过预计算的余弦（cos）和正弦（sin）张量编码到打包的查询与键向量（packed_qkv）中，为 Transformer 模型中的注意力机制提供位置感知能力，常用于处理序列数据的位置依赖关系。
- 计算公式：
旋转位置编码（RoPE）对向量的偶数/奇数维度分别执行旋转操作，对于维度为$d$（head_dim）的向量$x$（查询/键向量）、位置为$m$、旋转维度为$rot\_dim$（满足$rot\_dim \leq d$且通常$rot\_dim = d/2$），旋转后的向量$x_{\text{rot}}(m)$计算公式为：
$$
\begin{cases}
x_{\text{rot}, 2i}(m) = x_{2i} \cdot \cos(\theta_i \cdot m) - x_{2i+1} \cdot \sin(\theta_i \cdot m) \\
x_{\text{rot}, 2i+1}(m) = x_{2i} \cdot \sin(\theta_i \cdot m) + x_{2i+1} \cdot \cos(\theta_i \cdot m)
\end{cases}
$$
其中旋转基$\theta_i$的定义为：
$$
\theta_i = \frac{1}{10000^{2i/d}}, \quad i \in [0, \frac{rot\_dim}{2})
$$
考虑偏移量和缓存约束，实际参与旋转编码的位置$m$由序列位置与旋转偏移量（rope_offset）叠加得到：
$$
m = \text{pos} + \text{rope\_offset}
$$
其中$\text{pos}$为序列原始位置索引，由$\text{accum\_q\_lens}$（累积查询长度）和$\text{cache\_lens}$（缓存长度）推导，且满足：
$$
\text{pos} \in [0, \text{cache\_lens} + q\_len)
$$
算子输入$\text{packed\_qkv}$包含查询（Q）和键（K）向量，拆分后分别应用 RoPE：
$$
\text{packed\_qkv} = [Q; K]
$$
其中$Q \in \mathbb{R}^{q\_len \times q\_head\_num \times d}$，$K \in \mathbb{R}^{q\_len \times kv\_head\_num \times d}$；编码后输出张量为：
$$
\text{output} = [Q_{\text{rot}}; K_{\text{rot}}]
$$
对于分组查询注意力（GQA）配置，键值头数与查询头数满足：
$$
kv\_head\_num = \frac{q\_head\_num}{G}
$$
其中$G$为组数（MQA 场景下$G = q\_head\_num$，即$kv\_head\_num = 1$）。
其中：
- $x_{2i}/x_{2i+1}$：原始向量的第$2i$/第$2i+1$维元素
- $x_{\text{rot}, 2i}/x_{\text{rot}, 2i+1}$：旋转后向量的第$2i$/第$2i+1$维元素
- $d$：头维度（head_dim），即单个注意力头的特征维度
- $rot\_dim$：旋转维度，满足$rot\_dim \leq d$
- $q\_len$：查询序列长度
- $q\_head\_num$：查询注意力头数
- $kv\_head\_num$：键/值注意力头数
- $\text{rope\_offset}$：旋转编码偏移量，用于增量推理等场景
- $\text{pos}$：序列原始位置索引，由$\text{accum\_q\_lens}$和$\text{cache\_lens}$计算得到
- $G$：GQA 分组数，为正整数
### 参数说明
- **packed_qkv** (at::Tensor, 入参): 打包的查询与键向量张量，形状为[num_tokens, total_head_num, head_dim]
- **q_len** (at::Tensor, 入参): 查询序列长度张量
- **accum_q_lens** (at::Tensor, 入参): 累积的查询长度张量，用于定位序列位置偏移
- **cache_lens** (at::Tensor, 入参): 缓存长度张量，用于确定有效序列范围
- **cos** (at::Tensor, 入参): 预计算的余弦值张量，用于旋转编码计算
- **sin** (at::Tensor, 入参): 预计算的正弦值张量，用于旋转编码计算
- **output** (at::Tensor, 出参): 输出张量，存储应用旋转编码后的结果
- **q_head_num** (int, 入参): 查询头的数量
- **kv_head_num** (int, 入参): 键值头的数量
- **rope_offset** (int, 入参): 旋转偏移量，用于调整位置编码的起始位置，默认值为 0
### 返回值
无返回值，计算结果直接写入 output 张量中
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- 旋转维度（通常为 head_dim 的一半）必须小于等于头维度（head_dim）
- cos 和 sin 张量必须有足够的大小以支持所有位置偏移量（包括 rope_offset）
- 序列位置加上 rope_offset 后必须在 cos 和 sin 缓存的有效范围内
- 支持的数据类型：float16, bfloat16, float32
### 调用示例
```python
import torch
import mcoplib.op as op 
device = "cuda"
num_seqs = 4
q_head_num = 32
kv_head_num = 8
head_size = 128
max_seq_len = 2048
rope_offset = 0
seq_lens_list = [128, 64, 256, 32]
num_tokens = sum(seq_lens_list)
total_head_num = q_head_num + 2 * kv_head_num 
#创建输入
packed_qkv = torch.randn(num_tokens, total_head_num, head_size, dtype=torch.bfloat16, device=device)
cos = torch.randn(max_seq_len, head_size, dtype=torch.float32, device=device)
sin = torch.randn(max_seq_len, head_size, dtype=torch.float32, device=device)
#创建输出
out = torch.empty_like(packed_qkv)
q_len = torch.tensor(seq_lens_list, dtype=torch.int32, device=device)
accum_q_lens = torch.tensor([0] + seq_lens_list, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
cache_lens = torch.zeros(num_seqs, dtype=torch.int32, device=device)
# 调用rotary_embedding operator算子
op.rotary_embedding(
    packed_qkv,
    q_len,
    accum_q_lens,
    cache_lens,
    cos,
    sin,
    out,
    q_head_num,
    kv_head_num,
    rope_offset
)
print("\nRotary embedding computation completed successfully")
print(f"Final output shape: {out.shape}")
```
## 33. get_cuda_view_from_cpu_tensor
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
torch::Tensor get_cuda_view_from_cpu_tensor(torch::Tensor& cpu_tensor);
```
### 功能描述
get_cuda_view_from_cpu_tensor 算子实现了一种基于统一虚拟寻址（UVA, Unified Virtual Addressing）的零拷贝机制。该算子通过获取 CPU 端锁页内存（Pinned Memory）的物理地址，调用 CUDA Runtime API 获取对应的设备端
指针，并在不进行显式数据拷贝（D2H 或 H2D）的情况下，构建一个共享同一块物理内存的 CUDA Tensor。
此实现主要用于优化 CPU 与 GPU 之间的大内存频繁交互场景，消除 PCIe 传输开销，使 GPU 能直接通过 PCIe 总线访问主机内存。
- 计算公式/逻辑：
	算子首先验证输入张量是否位于 CPU 且使用了锁页内存，调用 `cudaHostGetDevicePointer` 获取设备端映射指针，使用 `torch::from_blob` 构造 CUDA 张量，设置 Deleter 为空操作（No-op），确保内存生命周期仍由 CPU 张量管理。
  $$
    P_{device} \leftarrow \text{cudaHostGetDevicePointer}(P_{host})
  $$
  $$
    \text{Tensor}_{cuda} \leftarrow \text{View}(P_{device}, \text{Size}, \text{Stride})
  $$
**主要功能包括：**
- 零拷贝映射：直接将 CPU 内存映射到 GPU 地址空间，无需数据搬运。
- 生命周期管理：返回的 CUDA Tensor 不拥有内存，依赖原始 CPU Tensor 存活。
- 属性保留：严格保留原 Tensor 的 Shape、Stride 和 Dtype。
- 安全检查：内置 `TORCH_CHECK` 确保输入在 CPU 且 CUDA 环境正常。
### 参数说明
- **cpu_tensor** (torch.Tensor, 入参): 输入张量。必须位于 CPU 设备，且必须通过 `. pin_memory ()` 分配或已位于锁页内存中。
### 返回值
- **torch::Tensor**: 返回一个新的张量，该张量位于 CUDA 设备上，其数据指针指向输入的 CPU 锁页内存。
### 约束与调用
- 输入张量必须在 CPU 上 (`device='cpu'`)。
- 输入张量必须处于锁页内存（Pinned Memory），否则运行时会抛出 CUDA 错误。
- 必须确保 `cpu_tensor` 在 `cuda_tensor` 使用期间不被释放。
- 仅支持支持 UVA 的系统环境。
- 这是一个同步调用，包含 CUDA API 调用。
### 调用示例
```Python
import torch
import random
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cpu"
DTYPE = torch.float32
# 维度设置
SIZE = 1024 * 1024
# 初始化环境
torch.manual_seed(SEED)
random.seed(SEED)
# 注意：输入必须在 CPU 上，故默认设备设为 CPU，后续通过 pin_memory 处理
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
# 必须使用 pin_memory() 将内存锁定，否则无法获取 UVA 设备指针
cpu_tensor = torch.randn(SIZE, dtype=DTYPE).pin_memory()
# 其他参数
# 此算子无其他配置参数
# ================= 算子执行 =================
print(f"Running get_cuda_view_from_cpu_tensor...")
print(f"Input CPU Tensor: {cpu_tensor.shape}, Device: {cpu_tensor.device}, Pinned: {cpu_tensor.is_pinned()}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 假设算子已绑定到 mcoplib._C 或 torch.ops._C
cuda_view = torch.ops._C.get_cuda_view_from_cpu_tensor(
    cpu_tensor
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Device: {cuda_view.device}")
print(f"Output Mean: {cuda_view.mean().item():.4f}")
# 验证零拷贝特性：修改 GPU 视图，检查 CPU 原值
cuda_view[0] = 1234.5678
if torch.cuda.is_available():
    torch.cuda.synchronize()
print(f"Modified CPU Value[0]: {cpu_tensor[0].item():.4f}")
```
## 34. paged_attention_v1
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def paged_attention_v1(
    out: torch.Tensor,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    num_kv_heads: int,
    scale: float,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    max_seq_len: int,
    alibi_slopes: Optional[torch.Tensor],
    kv_cache_dtype: str,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    tp_rank: int,
    blocksparse_local_blocks: int,
    blocksparse_vert_stride: int,
    blocksparse_block_size: int,
    blocksparse_head_sliding_step: int
) -> None:
    pass
```
### 功能描述
`paged_attention_v1` 算子实现分页注意力机制（PagedAttention）的第一版本。该算子是 vLLM 中用于高效执行注意力计算的核心 CUDA 内核启动器。它通过 `paged_attention_v1_launcher` 函数，根据查询（Query）张量、存储在分页缓存（Paged KV Cache）中的键（Key）和值（Value）张量来计算注意力输出。
此实现通过使用 `block_tables`（块表）来管理非连续的内存块，从而极大地提高了内存利用率，减少了碎片。该算子设计为支持多种注意力变体，包括多头注意力 (MHA)、组查询注意力 (GQA) 和多查询注意力 (MQA)。
- 计算公式：
    标准的缩放点积注意力公式：
    $$
    \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + A\right)V
    $$
    其中：
    - $Q \in \mathbb{R}^{N \times H \times D}$ 是查询张量 (`query`)
    - $K \in \mathbb{R}^{B \times H_k \times D \times S}$ 是分页键缓存 (`key_cache`) 的逻辑视图
    - $V \in \mathbb{R}^{B \times H_k \times D \times S}$ 是分页值缓存 (`value_cache`) 的逻辑视图
    - $A$ 是 ALiBi 位置编码偏置 (`alibi_slopes`)，这是一个可选输入
    - $\frac{1}{\sqrt{d_k}}$ 是缩放因子 (`scale`)
    - $N$ 是批次中的序列数 (`num_seqs`)
    - $H$ 是查询头数 (`num_heads`)
    - $H_k$ 是键值头数 (`num_kv_heads`)
    - $D$ 是头维度 (`head_size`)
    - $S$ 是块大小 (`block_size`)
    - $B$ 是物理缓存中的总块数 (`num_blocks`)
- 分页注意力机制通过块表访问：
    算子使用 block_tables 张量将逻辑上的 token 索引映射到 key_cache 和 value_cache 中的物理存储块。对于序列 $q$ 中的第 $l$ 个 token，其对应的键向量 $K_l$ 通过以下方式定位：
    $$
    \begin{aligned} \text{block\_idx} &= \text{block\_tables}[q, \lfloor l / S \rfloor] \\ \text{offset} &= l \bmod S \\ K_l &= \text{key\_cache}[\text{block\_idx}, \dots, \text{offset}] \end{aligned}
    $$
    其中 `...` 代表头和维度的索引。
- 对于 GQA / MQA 配置：
    算子通过 num_heads ($H$) 和 num_kv_heads ($H_k$) 两个不同的参数来原生支持 GQA 和 MQA。查询头 $h_q$ 会被映射到对应的键值头 $h_k$：
    $$
    \begin{aligned} G &= H / H_k \quad (\text{其中 } G \text{ 是组大小}) \\ h_k &= \lfloor h_q / G \rfloor \end{aligned}
    $$
**主要功能包括**：
- 基于查询向量和分页缓存中的键值对，高效计算注意力输出。
- 通过 `block_tables` 支持分页（Paged）键值缓存，极大提升内存利用效率。
- 支持 ALiBi 位置编码（通过 `alibi_slopes` 张量）。
- 支持多种数据类型（如 FP16, BF16）和量化格式（如 FP8 KV 缓存，通过 `kv_cache_dtype` 和 `k_scale`, `v_scale` 参数）。
- 支持块稀疏注意力（Block-Sparse Attention）模式（通过 `IS_BLOCK_SPARSE` 模板参数和 `blocksparse_*` 运行时参数）。
- 通过 `switch (head_size)` 语句和宏 (`LAUNCH_PAGED_ATTENTION_V1`)，为不同 `head_size` 提供了编译时特化内核。
- 通过模板和宏 (`CALL_V1_LAUNCHER_BLOCK_SIZE`) 分发不同 `block_size` 的内核实现。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，形状为 `[num_seqs, num_heads, head_size]`，存储注意力计算结果
- **query** (torch.Tensor, 入参): 查询张量，形状为 `[num_seqs, num_heads, head_size]`
- **key_cache** (torch.Tensor, 入参): 键缓存，形状为 `[num_blocks, num_kv_heads, head_size/x, block_size, x]` (x 取决于 `kv_cache_dtype`，例如 FP8 packed layout)
- **value_cache** (torch.Tensor, 入参): 值缓存，形状为 `[num_blocks, num_kv_heads, head_size, block_size]`
- **num_kv_heads** (int, 入参): 键值头数量，用于 GQA 和 MQA 配置
- **scale** (float, 入参): 注意力缩放因子，通常为 1.0/sqrt (head_size)
- **block_tables** (torch.Tensor, 入参): 块表，形状为 `[num_seqs, max_num_blocks_per_seq]`
- **seq_lens** (torch.Tensor, 入参): 序列长度张量，形状为 `[num_seqs]`
- **block_size** (int, 入参): 每个块的大小
- **max_seq_len** (int, 入参): 最大序列长度
- **alibi_slopes** (Optional[torch.Tensor], 入参): ALiBi 位置编码斜率，可选参数
- **kv_cache_dtype** (str, 入参): KV 缓存数据类型，支持 "auto", "fp8", "fp8_e4m3", "fp8_e5m2"
- **k_scale** (torch.Tensor, 入参): 键缩放因子，用于量化场景
- **v_scale** (torch.Tensor, 入参): 值缩放因子，用于量化场景
- **tp_rank** (int, 入参): 张量并行排名
- **blocksparse_local_blocks** (int, 入参): 块稀疏局部块数
- **blocksparse_vert_stride** (int, 入参): 块稀疏垂直步长
- **blocksparse_block_size** (int, 入参): 块稀疏块大小
- **blocksparse_head_sliding_step** (int, 入参): 块稀疏头滑动步长
### 返回值
无返回值，计算结果直接写入输出张量 out 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- Head Size 限制：必须为 32, 64, 80, 96, 112, 120, 128, 192 或 256 之一
- Block Size 限制：必须为 8, 16 或 32 之一
- query 和 key/value 的 head_size 必须匹配
- num_kv_heads 必须能够整除 num_heads（用于 GQA/MQA）
- block_tables 和 seq_lens 的 batch 维度必须一致
- 支持的数据类型：float16, bfloat16, float32（代码中亦包含对 FP8 KV Cache 及 scale 参数的支持逻辑）
- 内存布局要求：输入张量必须是连续存储的
### 调用示例
```python
import torch
import random
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.bfloat16
# 维度设置
NUM_SEQS = 7
NUM_KV_HEADS = 8
HEAD_SIZE = 128
BLOCK_SIZE = 16
NUM_QUERY_HEADS = 32
NUM_BLOCKS = 128
MAX_SEQ_LEN = 256
# 初始化环境
torch.manual_seed(SEED)
random.seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
scale = 1.0 / (HEAD_SIZE ** 0.5)
query = torch.randn(NUM_SEQS, NUM_QUERY_HEADS, HEAD_SIZE, dtype=DTYPE)
# Cache 结构
x = 16
key_cache = torch.randn(NUM_BLOCKS, NUM_KV_HEADS, HEAD_SIZE // x, BLOCK_SIZE, x, dtype=DTYPE)
value_cache = torch.randn(NUM_BLOCKS, NUM_KV_HEADS, BLOCK_SIZE, HEAD_SIZE, dtype=DTYPE)
# 序列长度
seq_lens_list = [random.randint(1, MAX_SEQ_LEN) for _ in range(NUM_SEQS)]
seq_lens_list[-1] = MAX_SEQ_LEN
seq_lens = torch.tensor(seq_lens_list, dtype=torch.int)
max_seq_len_actual = max(seq_lens_list)
# Block Tables
max_num_blocks_per_seq = (max_seq_len_actual + BLOCK_SIZE - 1) // BLOCK_SIZE
block_tables = torch.randint(0, NUM_BLOCKS, (NUM_SEQS, max_num_blocks_per_seq), dtype=torch.int)
# 其他参数
output = torch.empty_like(query)
alibi_slopes = None
kv_cache_dtype = "auto"
k_scale = torch.tensor(1.0, dtype=torch.float32)
v_scale = torch.tensor(1.0, dtype=torch.float32)
# 稀疏/TP 参数
tp_rank = 0
blocksparse_local_blocks = 0
blocksparse_vert_stride = 0
blocksparse_block_size = 0
blocksparse_head_sliding_step = 0
# ================= 算子执行 =================
print(f"Running paged_attention_v1...")
print(f"Query: {query.shape}, Key: {key_cache.shape}, Value: {value_cache.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.paged_attention_v1(
    output,
    query,
    key_cache,
    value_cache,
    NUM_KV_HEADS,
    scale,
    block_tables,
    seq_lens,
    BLOCK_SIZE,
    max_seq_len_actual,
    alibi_slopes,
    kv_cache_dtype,
    k_scale,
    v_scale,
    tp_rank,
    blocksparse_local_blocks,
    blocksparse_vert_stride,
    blocksparse_block_size,
    blocksparse_head_sliding_step
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Mean: {output.mean().item():.4f}")
```
## 35. paged_attention_v2
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def paged_attention_v2(
    out: torch.Tensor,
    exp_sums: torch.Tensor,
    max_logits: torch.Tensor,
    tmp_out: torch.Tensor,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    num_kv_heads: int,
    scale: float,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    max_seq_len: int,
    alibi_slopes: Optional[torch.Tensor],
    kv_cache_dtype: str,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    tp_rank: int,
    blocksparse_local_blocks: int,
    blocksparse_vert_stride: int,
    blocksparse_block_size: int,
    blocksparse_head_sliding_step: int
) -> None:
    pass
```
### 功能描述
`paged_attention_v2` 算子实现分页注意力机制（PagedAttention）的第二版本，针对长序列场景进行了并行优化。该算子是 vLLM 中用于高效执行注意力计算的核心 CUDA 内核启动器。它通过 `paged_attention_v2_launcher` 函数启动计算内核，并结合 `paged_attention_v2_reduce_kernel` 进行结果归约。
与 V1 不同，V2 版本采用了“分块并行-归约”（Map-Reduce）的策略，将长序列在序列维度上切分为多个分区（partitions），并行计算每个分区的注意力分数，最后通过归约内核合并结果。此外，该算子还支持块稀疏注意力（Block Sparse Attention）和 FP8 KV 缓存，进一步提升了在不同硬件配置下的计算效率。
- 计算公式：
    标准的缩放点积注意力公式（V2 版本引入了并行归约的中间变量）：
    $$
    \text{Attention}(Q, K, V) = \text{Reduce}\left(\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + A\right)V\right)
    $$
    其中：
    - $Q \in \mathbb{R}^{N \times H \times D}$ 是查询张量 (`query`)
    - $K, V$ 是存储在分页缓存中的键值张量，支持 FP8 数据类型 (`KV_DTYPE`)
    - $O_{\text{tmp}} \in \mathbb{R}^{N \times H \times P \times D}$ 是临时输出张量 (`tmp_out`)，其中 $P$ 是分区数 (`max_num_partitions`)
    - $L \in \mathbb{R}^{N \times H \times P}$ 是每个分区的指数和 (`exp_sums`)
    - $M \in \mathbb{R}^{N \times H \times P}$ 是每个分区的最大逻辑值 (`max_logits`)
    - $A$ 是 ALiBi 位置编码偏置 (`alibi_slopes`)，这是一个可选输入
    - $\frac{1}{\sqrt{d_k}}$ 是缩放因子 (`scale`)
- 分页注意力机制通过块表访问：
    算子使用 block_tables 张量将逻辑上的 token 索引映射到 key_cache 和 value_cache 中的物理存储块。对于序列 $q$ 中的第 $l$ 个 token，其物理位置计算如下：
    $$
    \begin{aligned} \text{block\_idx} &= \text{block\_tables}[q, \lfloor l / S \rfloor] \\ \text{offset} &= l \bmod S \\ K_l &= \text{key\_cache}[\text{block\_idx}, \dots, \text{offset}] \end{aligned}
    $$
    其中 $S$ 是块大小 (block_size)，... 代表头和维度的索引。
- 并行计算与稀疏支持：
    为了处理长上下文，V2 算子将序列长度划分为大小为 PARTITION_SIZE 的多个分区。计算过程分为两个阶段：
    1. 计算阶段：各 CUDA block 并行计算部分注意力结果，并将中间统计量写入 `exp_sums` 和 `max_logits`。
    2. 归约阶段：调用 reduce_kernel 根据中间统计量合并最终输出 out。
        此外，算子支持块稀疏性 (is_block_sparse)，通过 blocksparse_local_blocks 等参数控制局部和跨步的稀疏模式。
- 对于 GQA / MQA 配置：
    算子通过 num_heads ($H$) 和 num_kv_heads ($H_k$) 参数原生支持 GQA 和 MQA。查询头 $h_q$ 映射到键值头 $h_k$ 的逻辑为：
    $$
    \begin{aligned} G &= H / H_k \quad (\text{其中 } G \text{ 是组大小}) \\ h_k &= \lfloor h_q / G \rfloor \end{aligned}
    $$
**主要功能包括：**
- 基于查询向量和分页缓存中的键值对，利用分块并行（Partitioning）策略高效计算注意力输出。
- 通过 `block_tables` 支持分页（Paged）键值缓存，极大提升内存利用效率。
- 支持 ALiBi 位置编码（通过 `alibi_slopes` 张量）。
- 支持多种数据类型（如 FP16, BF16）和量化格式（如 FP8 KV 缓存，通过 `kv_cache_dtype` 和 `k_scale`, `v_scale` 参数）。
- 支持块稀疏注意力（Block-Sparse Attention）模式（通过 `IS_BLOCK_SPARSE` 模板参数和 `blocksparse_*` 运行时参数）。
- 通过 `switch (head_size)` 语句和宏 (`LAUNCH_PAGED_ATTENTION_V2`)，为不同 `head_size` 提供了编译时特化内核。
- 通过模板和宏 (`CALL_V2_LAUNCHER_BLOCK_SIZE`) 分发不同 `block_size` 的内核实现。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，形状为 `[num_seqs, num_heads, head_size]`，存储注意力计算最终结果
- **exp_sums** (torch.Tensor, 出参): 指数和中间张量，形状为 `[num_seqs, num_heads, max_num_partitions]`，用于 Reduce 操作
- **max_logits** (torch.Tensor, 出参): 最大 Logits 中间张量，形状为 `[num_seqs, num_heads, max_num_partitions]`，用于 Reduce 操作
- **tmp_out** (torch.Tensor, 出参): 临时输出张量，形状为 `[num_seqs, num_heads, max_num_partitions, head_size]`，存储各分区的中间计算结果
- **query** (torch.Tensor, 入参): 查询张量，形状为 `[num_seqs, num_heads, head_size]`
- **key_cache** (torch.Tensor, 入参): 键缓存，形状为 `[num_blocks, num_heads, head_size/x, block_size, x]` (x 取决于 `kv_cache_dtype`，例如 FP8 packed layout)
- **value_cache** (torch.Tensor, 入参): 值缓存，形状为 `[num_blocks, num_heads, head_size, block_size]`
- **num_kv_heads** (int, 入参): 键值头数量，用于 GQA 和 MQA 配置
- **scale** (float, 入参): 注意力缩放因子，通常为 1.0/sqrt (head_size)
- **block_tables** (torch.Tensor, 入参): 块表，形状为 `[num_seqs, max_num_blocks_per_seq]`
- **seq_lens** (torch.Tensor, 入参): 序列长度张量，形状为 `[num_seqs]`
- **block_size** (int, 入参): 每个块的大小
- **max_seq_len** (int, 入参): 最大序列长度
- **alibi_slopes** (Optional[torch.Tensor], 入参): ALiBi 位置编码斜率，可选参数
- **kv_cache_dtype** (str, 入参): KV 缓存数据类型，支持 "auto", "fp8", "fp8_e4m3", "fp8_e5m2"
- **k_scale** (torch.Tensor, 入参): 键缩放因子，用于量化场景
- **v_scale** (torch.Tensor, 入参): 值缩放因子，用于量化场景
- **tp_rank** (int, 入参): 张量并行排名
- **blocksparse_local_blocks** (int, 入参): 块稀疏局部块数
- **blocksparse_vert_stride** (int, 入参): 块稀疏垂直步长
- **blocksparse_block_size** (int, 入参): 块稀疏块大小
- **blocksparse_head_sliding_step** (int, 入参): 块稀疏头滑动步长
### 返回值
无返回值，计算结果直接写入输出张量 out 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- Head Size 限制：必须为 32, 64, 80, 96, 112, 120, 128, 192 或 256 之
- Block Size 限制：必须为 8, 16 或 32 之一
- query 和 key/value 的 head_size 必须匹配
- num_kv_heads 必须能够整除 num_heads（用于 GQA/MQA）
- block_tables 和 seq_lens 的 batch 维度必须一致
- 中间张量 (`exp_sums`, `max_logits`, `tmp_out`) 的 partition 维度大小必须满足 `max_num_partitions` 的计算要求（通常基于 `PARTITION_SIZE=512`）
- 支持的数据类型：float16, bfloat16, float32（代码中亦包含对 FP8 KV Cache 及 scale 参数的支持逻辑）
- 内存布局要求：输入张量必须是连续存储的
### 调用示例
```python
import torch
import random
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.bfloat16
# 维度设置
NUM_SEQS = 7
NUM_KV_HEADS = 8
HEAD_SIZE = 128
BLOCK_SIZE = 16
NUM_QUERY_HEADS = 32
NUM_BLOCKS = 128
MAX_SEQ_LEN = 256
PARTITION_SIZE = 512
# 初始化环境
torch.manual_seed(SEED)
random.seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
scale = 1.0 / (HEAD_SIZE ** 0.5)
query = torch.randn(NUM_SEQS, NUM_QUERY_HEADS, HEAD_SIZE, dtype=DTYPE)
# Cache 结构
x = 16
key_cache = torch.randn(NUM_BLOCKS, NUM_KV_HEADS, HEAD_SIZE // x, BLOCK_SIZE, x, dtype=DTYPE)
value_cache = torch.randn(NUM_BLOCKS, NUM_KV_HEADS, BLOCK_SIZE, HEAD_SIZE, dtype=DTYPE)
# 序列长度
seq_lens_list = [random.randint(1, MAX_SEQ_LEN) for _ in range(NUM_SEQS)]
seq_lens_list[-1] = MAX_SEQ_LEN
seq_lens = torch.tensor(seq_lens_list, dtype=torch.int)
max_seq_len_actual = max(seq_lens_list)
# Block Tables
max_num_blocks_per_seq = (max_seq_len_actual + BLOCK_SIZE - 1) // BLOCK_SIZE
block_tables = torch.randint(0, NUM_BLOCKS, (NUM_SEQS, max_num_blocks_per_seq), dtype=torch.int)
# V2 中间 Tensor
max_num_partitions = (max_seq_len_actual + PARTITION_SIZE - 1) // PARTITION_SIZE
output = torch.empty_like(query)
exp_sums = torch.empty(NUM_SEQS, NUM_QUERY_HEADS, max_num_partitions, dtype=torch.float32)
max_logits = torch.empty(NUM_SEQS, NUM_QUERY_HEADS, max_num_partitions, dtype=torch.float32)
tmp_out = torch.empty(NUM_SEQS, NUM_QUERY_HEADS, max_num_partitions, HEAD_SIZE, dtype=DTYPE)
# 其他参数
alibi_slopes = None
kv_cache_dtype = "auto"
k_scale = torch.tensor(1.0, dtype=torch.float32)
v_scale = torch.tensor(1.0, dtype=torch.float32)
# 稀疏/TP 参数
tp_rank = 0
blocksparse_local_blocks = 0
blocksparse_vert_stride = 0
blocksparse_block_size = 0
blocksparse_head_sliding_step = 0
# ================= 算子执行 =================
print(f"Running paged_attention_v2...")
print(f"Query: {query.shape}, Key: {key_cache.shape}, Value: {value_cache.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.paged_attention_v2(
    output,
    exp_sums,
    max_logits,
    tmp_out,
    query,
    key_cache,
    value_cache,
    NUM_KV_HEADS,
    scale,
    block_tables,
    seq_lens,
    BLOCK_SIZE,
    max_seq_len_actual,
    alibi_slopes,
    kv_cache_dtype,
    k_scale,
    v_scale,
    tp_rank,
    blocksparse_local_blocks,
    blocksparse_vert_stride,
    blocksparse_block_size,
    blocksparse_head_sliding_step
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Mean: {output.mean().item():.4f}")
```
## 36. merge_attn_states
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def merge_attn_states(
    output: torch.Tensor,
    output_lse: Optional[torch.Tensor],
    prefix_output: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix_output: torch.Tensor,
    suffix_lse: torch.Tensor
) -> None:
    pass
```
### 功能描述
merge_attn_states 算子实现了 Split-KV（KV 分离）场景下的注意力结果合并逻辑，具体参考了 arXiv: 2501.01005 论文的第 2.2 节。在分块预填充（Chunked Prefill）或混合注意力机制中，该算子用于将前缀（prefix）和后缀（suffix）的局部注意力结果基于其 Log-Sum-Exp (LSE) 值进行加权归约，生成最终的注意力输出。
该算子通过 CUDA 核心 `merge_attn_states_kernel` 并行执行，利用 128 位向量化加载（Vectorized Load）技术优化内存访问效率。
- 计算公式：
    算子通过比较前缀和后缀的 LSE 值来计算归一化权重，并据此融合输出状态。
    设前缀 LSE 为 $L_p$，后缀 LSE 为 $L_s$，计算过程如下：
    1. 计算最大 LSE 用于数值稳定性：
        $$
        m = \max(L_p, L_s)
        $$
    2. 计算指数权重（Softmax 分母部分）：
        $$
        w_p = \exp(L_p - m), \quad w_s = \exp(L_s - m)
        $$
        $$
        w_{out} = w_p + w_s
        $$
    3. 计算加权输出：
        $$
        O_{out} = \frac{O_p \cdot w_p + O_s \cdot w_s}{w_{out}}
        $$
    4. 更新最终 LSE：
        $$
        L_{out} = \log(w_{out}) + m
        $$
- 异常值处理：
    算子内置了针对 Split-KV 边缘情况的保护逻辑。例如，当分块请求没有命中的前缀时（$L_p = L_s = -\infty$），算子会直接传递前缀输出（通常为全 0）和前缀 LSE，避免计算过程中出现 NaN。
**主要功能包括：**
- 基于 softmax 归一化因子，精确合并两组注意力输出 ($O$) 和其对应的对数和 ($LSE$)。
- 通过减去最大值 ($max\_lse$) 的方式进行 LogSumExp 计算，防止浮点溢出。
- 使用 `uint4` 类型进行 128-bit 的打包读写，显著提升显存带宽利用率。
- 支持 FP16/BF16 输入，但在内部累加和计算时强制转换为 FP32 以保证精度。
### 参数说明
- **output** (torch.Tensor, 出参): 合并后的注意力输出张量，形状为 `[num_tokens, num_heads, head_size]`。
- **output_lse** (Optional[torch.Tensor], 出参): 可选，合并后的 Log-Sum-Exp 张量，形状为 `[num_heads, num_tokens]`。
- **prefix_output** (torch.Tensor, 入参): 前缀部分的注意力输出，形状为 `[num_tokens, num_heads, head_size]`。
- **prefix_lse** (torch.Tensor, 入参): 前缀部分的 LSE 值，形状为 `[num_heads, num_tokens]`。
- **suffix_output** (torch.Tensor, 入参): 后缀部分的注意力输出，形状为 `[num_tokens, num_heads, head_size]`。
- **suffix_lse** (torch.Tensor, 入参): 后缀部分的 LSE 值，形状为 `[num_heads, num_tokens]`。
### 返回值
无返回值，计算结果直接写入输出张量 `output` 和 `output_lse`（若提供）中。
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上。
- `output`, `prefix_output`, `suffix_output` 的最后两个维度必须在内存中连续（即 stride 满足 `stride(-2) == head_size` 且 `stride(-1) == 1`）。
- `head_size` 必须是 `pack_size` 的倍数（对于 Float 为 4 的倍数，对于 Half/BF16 为 8 的倍数）。
- 输入张量之间的 `num_tokens`, `num_heads`, `head_size` 维度必须一致。
- 数据类型需支持 `torch.float32`, `torch.float16`, `torch.bfloat16`。
### 调用示例
```python
import torch
import random
import mcoplib._C
# 配置参数
SEED = 0F
DEVICE = "cuda"
DTYPE = torch.bfloat16
# 维度设置
NUM_TOKENS = 128
NUM_HEADS = 32
HEAD_SIZE = 128
# 初始化环境
torch.manual_seed(SEED)
random.seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建输入 Tensor
# Attention Output 通常为 [num_tokens, num_heads, head_size]
prefix_output = torch.randn(NUM_TOKENS, NUM_HEADS, HEAD_SIZE, dtype=DTYPE)
suffix_output = torch.randn(NUM_TOKENS, NUM_HEADS, HEAD_SIZE, dtype=DTYPE)
# LSE (Log-Sum-Exp) 必须为 float32, 形状通常为 [num_heads, num_tokens]
prefix_lse = torch.randn(NUM_HEADS, NUM_TOKENS, dtype=torch.float32)
suffix_lse = torch.randn(NUM_HEADS, NUM_TOKENS, dtype=torch.float32)
# 2. 创建输出 Tensor
output = torch.empty_like(prefix_output)
output_lse = torch.empty_like(prefix_lse)
# ================= 算子执行 =================
print(f"Running merge_attn_states...")
print(f"Shapes - Output: {prefix_output.shape}, LSE: {prefix_lse.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.merge_attn_states(
    output,
    output_lse,
    prefix_output,
    prefix_lse,
    suffix_output,
    suffix_lse
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Mean: {output.mean().item():.4f}")
print(f"Output LSE Mean: {output_lse.mean().item():.4f}")
```
## 37. convert_vertical_slash_indexes
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def convert_vertical_slash_indexes(
    block_count: torch.Tensor,
    block_offset: torch.Tensor,
    column_count: torch.Tensor,
    column_index: torch.Tensor,
    q_seqlens: torch.Tensor,
    kv_seqlens: torch.Tensor,
    vertical_indexes: torch.Tensor,
    slash_indexes: torch.Tensor,
    context_size: int,
    block_size_M: int,
    block_size_N: int,
    causal: bool
) -> None:
    pass
```
### 功能描述
convert_vertical_slash_indexes 算子用于将稀疏注意力机制中的垂直索引和斜线索引转换为适用于块稀疏计算的索引格式。
该算子在 GPU 上并行处理每个注意力头和查询块，读取预先计算好的垂直模式索引（代表全局重要 Token）和斜线模式索引（代表局部滑动窗口），并将它们合并映射为物理内存中的块偏移量和独立的列索引。
在计算过程中，算子会根据输入的查询序列长度和键值序列长度动态调整处理范围，同时通过因果参数控制是否应用因果掩码，确保注意力计算不越过当前时间步。对于每个查询块，算法首先确定斜线索引覆盖的 KV 块范围，然后遍历垂直索引，将落在斜线范围内的垂直点合并处理，将范围外的独立垂直点记录为列索引，最终输出每一行对应的有效块数量、块偏移列表以及独立列数量和列索引列表，从而加速后续的块稀疏注意力计算。
- 计算逻辑涉及根据斜线索引 $S_{idx}$ 确定覆盖范围：
	$$
	\text{range\_start} = S_{idx} - \text{BLOCK\_SIZE\_M}
	$$
$$
\text{range\_end} = S_{idx}
$$
	其中 $S_{idx}$ 会根据因果关系 causal 进行调整。
	若开启因果掩码，则需确保索引满足 
	$$
	S_{idx} \le \text{end\_m} + (\text{kv\_seqlen} - \text{q\_seqlen})
	$$
	任何超出该范围的索引将被截断或忽略，从而保证注意力机制只关注到合法的历史信息。
**主要功能包括：**
- 稀疏索引格式转换：将预计算的垂直模式索引（全局重要 Token）和斜线模式索引（局部滑动窗口）高效映射为适用于块稀疏计算的物理内存块偏移 (`block_offset`) 和独立列索引 (`column_index`)。
- 动态范围合并与分离：依据块大小 (`block_size_M/N`) 计算斜线索引覆盖范围，自动将落在范围内的垂直点合并处理，并将范围外的垂直点分离为独立列索引，优化后续内存访问。
- 因果掩码与边界控制：结合动态序列长度 (`q_seqlens`/`kv_seqlens`) 与因果参数 (`causal`)，严格执行 $S_{idx}$ 边界截断逻辑，确保注意力机制不包含非法的前瞻性信息。
- 并行加速预处理：利用 GPU 并行计算各注意力头及查询块的有效块数量 (`block_count`) 与偏移，通过预先剔除无效块，显著提升后续稀疏 Attention 算子的计算效率。
### 参数说明
- **block_count** (torch.Tensor, 出参): 形状为 `[BATCH, N_HEADS, NUM_ROWS]`，存储每行（Query Block）包含的有效 KV 块数量。
- **block_offset** (torch.Tensor, 出参): 形状为 `[BATCH, N_HEADS, NUM_ROWS, NNZ_S]`，存储每行对应的有效 KV 块起始索引。
- **column_count** (torch.Tensor, 出参): 形状为 `[BATCH, N_HEADS, NUM_ROWS]`，存储每行包含的独立垂直列数量。
- **column_index** (torch.Tensor, 出参): 形状为 `[BATCH, N_HEADS, NUM_ROWS, NNZ_V]`，存储每行对应的独立垂直列索引。
- **q_seqlens** (torch.Tensor, 入参): 形状为 `[BATCH]`，当前批次中每个样本的 Query 序列长度。
- **kv_seqlens** (torch.Tensor, 入参): 形状为 `[BATCH]`，当前批次中每个样本的 KV 序列长度。
- **vertical_indexes** (torch.Tensor, 入参): 形状为 `[BATCH, N_HEADS, NNZ_V]`，预计算的垂直模式索引。
- **slash_indexes** (torch.Tensor, 入参): 形状为 `[BATCH, N_HEADS, NNZ_S]`，预计算的斜线模式索引。
- **context_size** (int, 入参): 上下文窗口大小，用于确定总行数。
- **block_size_M** (int, 入参): Query 维度的块大小。
- **block_size_N** (int, 入参): KV 维度的块大小。
- **causal** (bool, 入参): 是否应用因果掩码，True 表示因果注意力，False 表示双向注意力。
### 返回值
无返回值，计算结果直接写入 `block_count`, `block_offset`, `column_count`, `column_index` 张量中。
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上。
- 输入索引张量的数据类型必须为 `int32`。
- `NUM_ROWS` 必须等于 `(context_size + block_size_M - 1) / block_size_M`。
- `NNZ_V` 和 `NNZ_S` 为输入索引张量的最后一维，表示最大的保留稀疏点数。
- 线程块配置固定为 64 线程，Grid 维度由 Batch、Heads 和 Rows 决定。
### 调用示例
```python
import torch
import random
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
# 维度设置
BATCH_SIZE = 2
NUM_HEADS = 8
CONTEXT_SIZE = 1024
BLOCK_SIZE_M = 64
BLOCK_SIZE_N = 64
NNZ_V = 32
NNZ_S = 16
NUM_ROWS = (CONTEXT_SIZE + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M
# 初始化环境
torch.manual_seed(SEED)
random.seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建输入 Tensor
q_seqlens = torch.randint(1, CONTEXT_SIZE, (BATCH_SIZE,), dtype=torch.int32)
kv_seqlens = torch.randint(1, CONTEXT_SIZE, (BATCH_SIZE,), dtype=torch.int32)
# 索引必须有序
vertical_indexes, _ = torch.sort(torch.randint(0, CONTEXT_SIZE, (BATCH_SIZE, NUM_HEADS, NNZ_V), dtype=torch.int32), dim=-1)
slash_indexes, _ = torch.sort(torch.randint(0, CONTEXT_SIZE, (BATCH_SIZE, NUM_HEADS, NNZ_S), dtype=torch.int32), dim=-1)
# 2. 创建输出 Tensor
block_count = torch.zeros(BATCH_SIZE, NUM_HEADS, NUM_ROWS, dtype=torch.int32)
block_offset = torch.zeros(BATCH_SIZE, NUM_HEADS, NUM_ROWS, NNZ_S, dtype=torch.int32)
column_count = torch.zeros(BATCH_SIZE, NUM_HEADS, NUM_ROWS, dtype=torch.int32)
column_index = torch.zeros(BATCH_SIZE, NUM_HEADS, NUM_ROWS, NNZ_V, dtype=torch.int32)
# 标量参数
causal = True
# ================= 算子执行 =================
print(f"Running convert_vertical_slash_indexes...")
print(f"Shapes - Vertical: {vertical_indexes.shape}, Slash: {slash_indexes.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.convert_vertical_slash_indexes(
    block_count,
    block_offset,
    column_count,
    column_index,
    q_seqlens,
    kv_seqlens,
    vertical_indexes,
    slash_indexes,
    CONTEXT_SIZE,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    causal
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Block Count Mean: {block_count.float().mean().item():.4f}")
print(f"Column Count Mean: {column_count.float().mean().item():.4f}")
```
## 38. convert_vertical_slash_indexes_mergehead
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def convert_vertical_slash_indexes_mergehead(
    block_count: torch.Tensor,
    block_offset: torch.Tensor,
    column_count: torch.Tensor,
    column_index: torch.Tensor,
    q_seqlens: torch.Tensor,
    kv_seqlens: torch.Tensor,
    vertical_indexes: torch.Tensor,
    slash_indexes: torch.Tensor,
    vertical_indices_count: torch.Tensor,
    slash_indices_count: torch.Tensor,
    context_size: int,
    block_size_M: int,
    block_size_N: int,
    causal: bool
) -> None:
    pass
```
### 功能描述
convert_vertical_slash_indexes_mergehead 算子实现了 MInference 稀疏注意力机制中索引转换的核心步骤（对应论文 Algorithm 4）。该算子负责将稀疏模式中的“垂直线（Vertical）”和“斜线（Slash）”索引转换为用于实际计算的块偏移量（block_offset）和列索引（column_index）。
与标准版本不同，此 mergehead 版本支持每头（Per-Head）动态的 TopK 配置。它通过 vertical_indices_count 和 slash_indices_count 参数为每个注意力头独立指定有效的索引数量，而不是所有头使用统一的固定 NNZ（非零元素数量）。这允许在多头注意力中根据不同头的稀疏模式特征灵活分配计算资源。
- 索引转换逻辑：
    算子遍历每个查询块（Q Block），根据 slash_indexes 确定的斜线位置生成连续的 KV 块范围，并将这些范围存储在 block_offset 中；同时，根据 vertical_indexes 确定的垂直线位置生成离散的列索引，存储在 column_index 中。
- 动态 TopK 机制：
    在内核执行时，虽然输入张量 vertical_indexes 和 slash_indexes 的物理尺寸由最大缓冲大小 NNZ_V 和 NNZ_S 决定，但实际参与计算的有效索引数量由 per_head_vertical_topkv（对应 vertical_indices_count）和 per_head_slash_topkv（对应 slash_indices_count）控制：
    $$
    \text{Effective\_NNZ}_V[h] = \text{vertical\_indices\_count}[h]
    $$
    $$
    \text{Effective\_NNZ}_S[h] = \text{slash\_indices\_count}[h]
    $$
    内核循环仅在 0 到 Effective_NNZ 的范围内读取索引，从而实现变长的稀疏模式处理。
- 块与列的计数：
    算子同时计算并填充 block_count 和 column_count 张量，记录每个 Q 块对应的有效 KV 块数量和离散列数量，供后续的注意力计算内核（如 paged_attention 或类似的稀疏注意力内核）使用，以跳过无效的计算区域。
**主要功能包括：**
- 将垂直和斜线形式的稀疏索引转换为块稀疏（Block-Sparse）格式。
- 支持 Causal（因果）和 Non-Causal 注意力掩码模式。
- 支持每头独立的稀疏度配置（MergeHead），允许不同头拥有不同数量的垂直线和斜线索引。
- 自动处理边界条件，将超出范围的索引截断或转换为填充块。
- 并行化处理：以 `(N_HEADS, BATCH_SIZE)` 为 Grid，并在 Row 维度上进行线程块划分，利用 GPU 高效执行。
### 参数说明
- **block_count** (torch.Tensor, 出参): 存储每个 Q 块对应的 KV 块数量，形状为 `[BATCH, N_HEADS, NUM_ROWS]`，数据类型需为 int32
- **block_offset** (torch.Tensor, 出参): 存储斜线模式转换后的 KV 块偏移索引，形状为 `[BATCH, N_HEADS, NUM_ROWS, NNZ_S]`，数据类型需为 int32
- **column_count** (torch.Tensor, 出参): 存储每个 Q 块对应的离散列数量，形状为 `[BATCH, N_HEADS, NUM_ROWS]`，数据类型需为 int32
- **column_index** (torch.Tensor, 出参): 存储垂直线模式转换后的离散列索引，形状为 `[BATCH, N_HEADS, NUM_ROWS, NNZ_V]`，数据类型需为 int32
- **q_seqlens** (torch.Tensor, 入参): 查询序列长度，形状为 `[BATCH]`，数据类型需为 int32
- **kv_seqlens** (torch.Tensor, 入参): 键值序列长度，形状为 `[BATCH]`，数据类型需为 int32
- **vertical_indexes** (torch.Tensor, 入参): 垂直线索引，形状为 `[BATCH, N_HEADS, NNZ_V]`，数据类型需为 int32
- **slash_indexes** (torch.Tensor, 入参): 斜线索引，形状为 `[BATCH, N_HEADS, NNZ_S]`，数据类型需为 int32
- **vertical_indices_count** (torch.Tensor, 入参): 每个头的有效垂直线索引数量，形状为 `[N_HEADS]`，数据类型需为 int32
- **slash_indices_count** (torch.Tensor, 入参): 每个头的有效斜线索引数量，形状为 `[N_HEADS]`，数据类型需为 int32
- **context_size** (int, 入参): 上下文窗口大小，用于计算 `NUM_ROWS`
- **block_size_M** (int, 入参): Q 维度的块大小（通常为 64）
- **block_size_N** (int, 入参): KV 维度的块大小（通常为 64）
- **causal** (bool, 入参): 是否应用因果掩码（True 为 Intra-Attention，False 为 Successor/Encoder-Decoder Attention）
### 返回值
无返回值，计算结果直接写入输出张量 `block_count`, `block_offset`, `column_count`, `column_index` 中
### 约束与调用
- 所有输入 Tensor 必须位于 CUDA 设备上
- 所有索引相关的 Tensor（包括 count, offset, index）数据类型必须为 `torch.int32` (`int`)
- `vertical_indexes` 和 `slash_indexes` 的最后一维大小决定了内核中的 `NNZ_V` 和 `NNZ_S` 缓冲区大小，但实际读取量由 `*_indices_count` 控制
- `block_count` 等输出张量的 `NUM_ROWS` 维度必须等于 `(context_size + block_size_M - 1) // block_size_M`
- `q_seqlens` 和 `kv_seqlens` 的 batch 维度必须与输入索引张量的 batch 维度一致
- `vertical_indices_count` 和 `slash_indices_count` 的长度必须等于 `N_HEADS`
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
BATCH_SIZE = 1
N_HEADS = 4
CONTEXT_SIZE = 128
BLOCK_SIZE_M = 64
BLOCK_SIZE_N = 64
NNZ_V = 8  # 垂直索引缓冲区大小
NNZ_S = 8  # 斜线索引缓冲区大小
DEVICE = "cuda"
# 计算行数
NUM_ROWS = (CONTEXT_SIZE + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M
# 初始化环境
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 序列长度
q_seqlens = torch.tensor([CONTEXT_SIZE] * BATCH_SIZE, dtype=torch.int32)
kv_seqlens = torch.tensor([CONTEXT_SIZE] * BATCH_SIZE, dtype=torch.int32)
# 模拟输入的稀疏索引 (Batch, Heads, NNZ)
vertical_indexes = torch.randint(0, CONTEXT_SIZE, (BATCH_SIZE, N_HEADS, NNZ_V), dtype=torch.int32)
slash_indexes = torch.randint(0, CONTEXT_SIZE, (BATCH_SIZE, N_HEADS, NNZ_S), dtype=torch.int32)
# 关键：每头的动态 TopK 计数
# 假设 Head 0 使用 2 个垂直索引，Head 1 使用 5 个，以此类推
vertical_indices_count = torch.randint(1, NNZ_V + 1, (N_HEADS,), dtype=torch.int32)
slash_indices_count = torch.randint(1, NNZ_S + 1, (N_HEADS,), dtype=torch.int32)
# 分配输出张量
block_count = torch.zeros((BATCH_SIZE, N_HEADS, NUM_ROWS), dtype=torch.int32)
column_count = torch.zeros((BATCH_SIZE, N_HEADS, NUM_ROWS), dtype=torch.int32)
block_offset = torch.zeros((BATCH_SIZE, N_HEADS, NUM_ROWS, NNZ_S), dtype=torch.int32)
column_index = torch.zeros((BATCH_SIZE, N_HEADS, NUM_ROWS, NNZ_V), dtype=torch.int32)
causal = True
# ================= 算子执行 =================
print(f"Running convert_vertical_slash_indexes_mergehead...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.convert_vertical_slash_indexes_mergehead(
    block_count,
    block_offset,
    column_count,
    column_index,
    q_seqlens,
    kv_seqlens,
    vertical_indexes,
    slash_indexes,
    vertical_indices_count,
    slash_indices_count,
    CONTEXT_SIZE,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    causal
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Block Count Max: {block_count.max().item()}")
print(f"Column Count Max: {column_count.max().item()}")
```
## 39. silu_and_mul
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def silu_and_mul(
    out: torch.Tensor,
    input: torch.Tensor
) -> None:
    pass
```
### 功能描述
silu_and_mul 算子实现了融合的 SiLU 激活函数与逐元素乘法操作，通常被称为 SwiGLU（Swish-Gated Linear Unit）激活函数的变体。该算子在 vLLM 等大语言模型推理框架中常用于前馈神经网络（FFN）层，通过融合操作减少内存访问次数，从而提高计算效率。
该算子利用 CPU 向量化指令（如 AVX）和 OpenMP 并行化技术，对输入张量进行高效处理。它假定输入张量的最后一个维度包含了门控机制所需的两部分数据。
- 计算公式：
    算子首先将输入张量在最后一个维度上平分为两部分 $x$ 和 $y$，然后计算 SiLU 激活后的 $x$ 与 $y$ 的逐元素乘积：
    $$
    \text{out} = \text{SiLU}(x) \odot y
    $$
    其中 SiLU（Sigmoid Linear Unit）定义为：
    $$
    \text{SiLU}(x) = x \cdot \sigma (x) = \frac{x}{1 + e^{-x}}
    $$
    输入与切分逻辑：
    - $I \in \mathbb{R}^{\dots \times 2D}$ 是输入张量 (`input`)
    - $x = I[\dots, 0: D]$ 是输入的前半部分
    - $y = I[\dots, D: 2D]$ 是输入的后半部分
    - $O \in \mathbb{R}^{\dots \times D}$ 是输出张量 (`out`)
    - $D$ 是输出的隐藏层维度 (`d`)
**主要功能包括：**
- 自动将输入张量的最后一个维度 $2d$ 切分为两个 $d$ 维向量。
- 对前半部分向量执行 SiLU 激活计算。
- 将激活后的结果与后半部分向量进行逐元素相乘（Hadamard Product）。
- 利用 `vec_op::FP32Vec8` 进行 SIMD 向量化计算，并结合 OpenMP 实现多线程并行处理。
- 支持浮点类型分发（通过 `VLLM_DISPATCH_FLOATING_TYPES`），适配不同的数据精度。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，形状为 `[..., d]`，存储计算结果
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[..., 2 * d]`，包含待激活部分和门控部分
### 返回值
无返回值，计算结果直接写入输出张量 out 中
### 约束与调用
- 输入张量 `input` 的最后一个维度必须是偶数。
- 输出张量 `out` 的最后一个维度必须是输入张量 `input` 最后一个维度的一半。
- `out` 和 `input` 的其他维度（batch size, sequence length 等）必须完全一致。
- 输入张量应在 CPU 内存中（基于提供的 CPU kernel 实现）。
- 维度 $d$ 必须是向量长度（`VEC_ELEM_NUM`，通常为 8）的倍数，以满足向量化对齐要求。
- 支持的数据类型：float, bfloat16, half（依赖于具体的 `scalar_t` 实例化）。
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float32
# 维度设置
NUM_TOKENS = 10
HIDDEN_SIZE = 128  # d
INPUT_SIZE = 256   # 2 * d
# 初始化环境
torch.manual_seed(SEED)
# ================= 数据准备 =================
# 创建 Input Tensor [num_tokens, 2 * d]
input_tensor = torch.randn(NUM_TOKENS, INPUT_SIZE, dtype=DTYPE, device=DEVICE)
# 创建 Output Tensor [num_tokens, d]
output_tensor = torch.empty(NUM_TOKENS, HIDDEN_SIZE, dtype=DTYPE, device=DEVICE)
# ================= 算子执行 =================
print(f"Running silu_and_mul...")
print(f"Input shape: {input_tensor.shape}")
print(f"Output shape: {output_tensor.shape}")
torch.ops._C.silu_and_mul(
    output_tensor,
    input_tensor
)
print("执行成功。")
# 验证结果逻辑 (仅作参考)
x, y = input_tensor.chunk(2, dim=-1)
expected = torch.nn.functional.silu(x) * y
print(f"Output Mean: {output_tensor.mean().item():.4f}")
```
## 40. silu_and_mul_quant
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def silu_and_mul_quant(
    out: torch.Tensor,
    input: torch.Tensor,
    scale: torch.Tensor
) -> None:
    pass
```
### 功能描述
silu_and_mul_quant 算子实现了一个融合的激活、门控（Gating）和量化操作。它通常用于大语言模型（LLM）的前馈神经网络（FFN）层，特别是在 SwiGLU 激活函数后接量化的场景中。该算子从输入张量中分离出门控部分和值部分，应用 SiLU 激活函数，执行逐元素乘法，然后将结果除以缩放因子并量化为 FP8 格式。
该算子通过将多个操作融合到一个 CUDA 内核中 (act_and_mul_quant_kernel)，减少了显存读写次数，显著提升了推理性能。
- 计算公式：
    输入张量 input 在最后一个维度上被分为两部分 $x$ 和 $y$（各占一半维度 $d$）。
    $$
    \text{out} = \text{Quant}_{FP8}\left ( \frac{\text{SiLU}(x) \odot y}{\text{scale}} \right)
    $$
    其中：
    - $x$ 是 `input` 的前一半通道 (`input[..., : d]`)
    - $y$ 是 `input` 的后一半通道 (`input[..., d:]`)
    - $\text{SiLU}(x) = \frac{x}{1 + e^{-x}}$
    - $\odot$ 表示逐元素乘法
    - $\text{scale}$ 是量化缩放因子
    - $\text{Quant}_{FP8}$ 表示转换为 FP8 数据类型（e4m3fn 或 e4m3fnuz）
**主要功能包括：**
- 融合计算：在一个内核中完成 Split、SiLU 激活、乘法和量化。
- FP8 量化支持：直接输出 FP8 格式（`float8_e4m3fn` 或 `float8_e4m3fnuz`），减少显存占用并加速后续计算。
- 高效内存访问：使用 128-bit 向量化加载和存储，优化显存带宽利用率。
- 精度支持：输入支持 FP16 和 BF16，计算过程使用高精度，仅在输出时进行截断和量化。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，形状为 `[..., d]`，数据类型为 FP8 (`torch.float8_e4m3fn` 或 `torch.float8_e4m3fnuz`)。
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[..., 2 * d]`，数据类型支持 `torch.float16` 或 `torch.bfloat16`。包含拼接在一起的 Gate 和 Up 投影结果。
- **scale** (torch.Tensor, 入参): 量化缩放因子，通常为标量张量 (float)，用于反量化或调整数值范围。
### 返回值
无返回值，计算结果直接写入输出张量 out 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上。
- `out` 的数据类型必须是 `torch.float8_e4m3fn` 或 `torch.float8_e4m3fnuz`。
- `input` 的数据类型必须是 `torch.float16` 或 `torch.bfloat16`。
- `input` 的最后一个维度大小必须是偶数（即 `input.size (-1) % 2 == 0`），因为它需要被平均分为两部分。
- `scale` 张量必须包含有效的浮点数值。
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
INPUT_DTYPE = torch.bfloat16
OUTPUT_DTYPE = torch.float8_e4m3fn 
# 维度设置
BATCH_SIZE = 16
SEQ_LEN = 512
HIDDEN_DIM = 4096  # 这是 d，input 的最后一维将是 2*d
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
# input shape: [BATCH, SEQ, 2 * HIDDEN]
input_tensor = torch.randn(BATCH_SIZE, SEQ_LEN, 2 * HIDDEN_DIM, dtype=INPUT_DTYPE)
# scale 通常是一个标量 float tensor
scale = torch.tensor([0.5], dtype=torch.float32, device=DEVICE)
# output shape: [BATCH, SEQ, HIDDEN]
output = torch.empty(BATCH_SIZE, SEQ_LEN, HIDDEN_DIM, dtype=OUTPUT_DTYPE)
# ================= 算子执行 =================
print(f"Running silu_and_mul_quant...")
print(f"Input shape: {input_tensor.shape}, Output shape: {output.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.silu_and_mul_quant(
    output,
    input_tensor,
    scale
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
# 由于 output 是 FP8，打印数值可能需要转换回 float 查看近似值
print(f"Output Mean (cast to float): {output.float().mean().item():.4f}")
```
## 41. mul_and_silu
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def mul_and_silu(
    out: torch.Tensor,
    input: torch.Tensor
) -> None:
    pass
```
### 功能描述
mul_and_silu 算子实现了一种融合的激活与门控机制。该算子是 vLLM 中用于高效执行前馈神经网络（FFN）或多层感知机（MLP）中间层计算的 CUDA 内核。
此实现通过将输入张量在最后一个维度上一分为二，对后半部分应用 SiLU 激活函数，然后与前半部分进行逐元素乘法。这种操作通常用于门控线性单元（Gated Linear Units）的变体计算中，通过融合操作减少内存访问次数（Kernel Fusion），从而显著提升计算吞吐量。
- 计算公式：
    输入张量 input 被视为两个逻辑部分 $x$ 和 $y$，沿最后一个维度分割：
    $$
    \text{input} = [x, y]
    $$
    其中：
    - $x \in \mathbb{R}^{\dots \times D}$ 是输入的前半部分
    - $y \in \mathbb{R}^{\dots \times D}$ 是输入的后半部分
    - $D$ 是输出维度 (`d`)，输入维度为 $2D$
    输出计算如下：
    $$
    \text{out} = x \odot \text{SiLU}(y)
    $$
    SiLU（Sigmoid Linear Unit）激活函数定义为：
    $$
    \text{SiLU}(z) = \frac{z}{1 + e^{-z}}
    $$
**主要功能包括：**
- 高效的逐元素融合计算，避免了多次显存读写。
- 原生支持 `mul_and_silu` 逻辑，即对输入的后半部分进行激活，与前半部分相乘（注意这与 `silu_and_mul` 的激活顺序相反）。
- 自动处理向量化加载（Vectorized Loads），优化内存带宽利用率。
- 支持多种浮点数据类型（FP16, BF16, FP32）。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，形状为 `[..., d]`，存储计算结果
- **input** (torch.Tensor, 入参): 输入张量，形状为 `[..., 2 * d]`，包含拼接在一起的门控分量和值分量
### 返回值
无返回值，计算结果直接写入输出张量 out 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- `input` 张量的最后一个维度必须是偶数
- `out` 张量的最后一个维度必须是 `input` 张量最后一个维度的一半
- `input` 和 `out` 的其他维度（Batch size, Token num 等）必须完全一致
- 内存布局要求：输入张量建议是连续存储的，以获得最佳性能
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.float16
# 维度设置
NUM_TOKENS = 128
HIDDEN_SIZE = 4096  # d
INPUT_SIZE = HIDDEN_SIZE * 2  # 2 * d
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
# input 包含 [gate, value] 或 [x, y]，维度为 [..., 2*d]
input_tensor = torch.randn(NUM_TOKENS, INPUT_SIZE, dtype=DTYPE)
# out 维度为 [..., d]
output_tensor = torch.empty(NUM_TOKENS, HIDDEN_SIZE, dtype=DTYPE)
# ================= 算子执行 =================
print(f"Running mul_and_silu...")
print(f"Input: {input_tensor.shape}, Output: {output_tensor.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 调用底层算子
torch.ops._C.mul_and_silu(
    output_tensor,
    input_tensor
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
# 简单验证计算逻辑
d = HIDDEN_SIZE
x = input_tensor[..., :d].float()
y = input_tensor[..., d:].float()
expected = x * (y / (1.0 + torch.exp(-y)))
diff = (output_tensor.float() - expected).abs().max()
print(f"Max Difference: {diff.item():.6f}")
```
## 42. gelu_and_mul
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
    输入张量 input 被视为由两个部分 $x$ 和 $y$ 拼接而成。假设输入张量的最后一个维度大小为 $2d$，则前 $d$ 个元素为 $x$，后 $d$ 个元素为 $y$。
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
    在 CUDA 内核中，$\frac{1}{\sqrt{2}}$ 对应常量 M_SQRT1_2。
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
## 43. gelu_tanh_and_mul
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
## 44. fatrelu_and_mul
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
    - Input 被分割为两部分：$x_{\text{gate}}$ 为输入的前半部分，$x_{\text{up}}$ 为输入的后半部分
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
## 45. swigluoai_and_mul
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
    输入张量 input 的最后一个维度大小为 $2d$，算子将其分割为两个维度为 $d$ 的部分：$x_{gate}$ 和 $x_{up}$。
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
## 46. gelu_new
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
## 47. gelu_fast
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
## 48. gelu_quick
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
## 49. rms_norm
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def rms_norm(
    out: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float
) -> None:
    pass
```
### 功能描述
rms_norm 算子实现均方根归一化（Root Mean Square Normalization）。该算子是神经网络中常用的归一化层，旨在稳定训练过程并加速收敛。代码实现针对 CPU 进行了优化，利用 OpenMP ( ` #pragma omp parallel for`) 实现多线程并行计算，并结合向量化指令 (vec_op) 提升数据处理效率。
该算子支持标准的 RMS Norm 计算流程，即计算输入张量的均方根，对输入进行归一化，并应用可学习的权重参数。
- 计算公式：
    $$
    y_i = \frac{x_i}{\text{RMS}(x)} \cdot w_i
    $$
    其中均方根 $\text{RMS}(x)$ 定义为：
    $$
    \text{RMS}(x) = \sqrt{\frac{1}{n} \sum_{j=1}^{n} x_j^2 + \epsilon}
    $$
    其中：
    - $x$ 是输入向量 (`input`) 的一行，维度为 $n$ (`hidden_size`)
    - $w$ 是权重向量 (`weight`)
    - $\epsilon$ 是为了数值稳定性添加的微小常量 (`epsilon`)
    - $y$ 是输出向量 (`out`)
**主要功能包括：**
- 并行化：算子按 token 维度 (`num_tokens`) 进行并行划分，每个线程处理一部分 token 的归一化计算。
- 向量化：在计算方差（平方和）以及最终的元素级乘法（归一化后的值乘以权重）时，使用了向量化操作（`vec_op::FP32Vec8` 等），以 `VEC_ELEM_NUM` 为步长进行循环展开和计算。
- 精度处理：计算统计量（方差、倒数平方根）时使用 FP32 精度以保证数值稳定性，最终输出转换回目标数据类型。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，形状与 `input` 相同，存储归一化后的结果。
- **input** (torch.Tensor, 入参): 输入张量，形状通常为 `[num_tokens, hidden_size]` 或 `[batch_size, seq_len, hidden_size]`。
- **weight** (torch.Tensor, 入参): 仿射变换的权重张量（Gain），形状为 `[hidden_size]`。
- **epsilon** (float, 入参): 数值稳定性常量，防止分母为零，通常取值如 1e-5 或 1e-6。
### 返回值
无返回值，计算结果直接写入输出张量 out 中。
### 约束与调用
- 输入张量 (`out`, `input`, `weight`) 必须位于 CPU 设备上。
- `input` 和 `weight` 的最后一个维度大小 (`hidden_size`) 必须一致。
- `hidden_size` 必须能被向量化元素的数量 (`VEC_ELEM_NUM`) 整除，以满足向量化指令的对齐要求（通常取决于具体的数据类型和硬件架构）。
- 支持浮点数据类型（通过 `VLLM_DISPATCH_FLOATING_TYPES` 分发），如 float32, float16, bfloat16。
- 输入张量应在内存中连续存储，以确保向量化加载的正确性。
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
device = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32
HIDDEN_SIZE = 128  # 需满足向量对齐要求
NUM_TOKENS = 10
EPSILON = 1e-5
# 初始化环境
torch.manual_seed(SEED)
# ================= 数据准备 =================
# 创建 Tensor
input_tensor = torch.randn(10, 128).to(device)
weight = torch.ones(HIDDEN_SIZE, dtype=DTYPE, device=device)
out = torch.empty_like(input_tensor)
# ================= 算子执行 =================
print(f"Running rms_norm...")
print(f"Input shape: {input_tensor.shape}, Weight shape: {weight.shape}")
torch.ops._C.rms_norm(
    out,
    input_tensor,
    weight,
    EPSILON
)
print("执行成功。")
# 验证结果（简单对比）
ref_out = input_tensor * torch.rsqrt(input_tensor.pow(2).mean(-1, keepdim=True) + EPSILON) * weight
diff = (out - ref_out).abs().max()
print(f"Max difference from reference: {diff:.6f}")
```
## 50. fused_add_rms_norm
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
## 51. apply_repetition_penalties_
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
    对于序列 $i$ 中的第 $j$ 个词表词汇，算子首先检查其是否在历史序列中出现过。判定依据是 prompt_mask 或 output_mask 在对应位置是否为真。如果该词汇已出现，则根据 logits 的正负情况应用惩罚系数 $p_i$：
    $$
    \text{logits}_{i, j} = \begin{cases} \frac{\text{logits}_{i, j}}{p_i} & \text{if } \text{logits}_{i, j} > 0 \\ \text{logits}_{i, j} \times p_i & \text{if } \text{logits}_{i, j} \le 0 \end{cases}
    $$
    其中：
    - $\text{logits}_{i, j}$ 是第 $i$ 个序列中第 $j$ 个 token 的原始分数
    - $p_i$ 是第 $i$ 个序列对应的重复惩罚系数 (`repetition_penalties`)
    - 惩罚通常设置 $p_i > 1.0$。对于正数 logit，除以 $p_i$ 使其变小（概率降低）；对于负数 logit，乘以 $p_i$ 使其更小（负得更多，概率降低）。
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
## 52. rms_norm_static_fp8_quant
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
    然后进行归一化并乘以权重 $w$：
    $$
    y_i = \frac{x_i}{\text{RMS}(x)} \cdot w_i
    $$
    最后进行静态 FP8 量化：
    $$
    \text{out}_i = \text{scaled\_fp8\_conversion}(y_i, \text{scale}^{-1})
    $$
    其中：
    - $x \in \mathbb{R}^{N \times D}$ 是输入张量 (`input`)
    - $w \in \mathbb{R}^{D}$ 是权重张量 (`weight`)
    - $d$ 是隐藏层维度 (`hidden_size`)
    - $\epsilon$ 是数值稳定性常数 (`epsilon`)
    - $\text{scale}$ 是量化缩放因子，张量形状为 `[1]`
    - $\text{scaled\_fp8\_conversion}$ 表示将浮点数转换为 FP8 格式的操作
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
## 53. fused_add_rms_norm_static_fp8_quant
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
        同时更新显存中的 residual 张量：$residual \leftarrow x_{sum}$
    2. RMS 归一化 (RMS Normalization):
        $$
        y = \frac{x_{sum}}{\sqrt{\frac{1}{n} \sum_{i=1}^{n} x_{sum, i}^2 + \epsilon}} \times weight
        $$
        其中 $n$ 是隐藏层维度 (hidden_size)，$\epsilon$ 是防止除零的微小常数。
    3. 静态 FP8 量化 (Static FP8 Quantization):
        $$
        out = \text{cast\_to\_fp8}\left (y \times \frac{1}{scale}\right)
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
## 54. rms_norm_dynamic_per_token_quant
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def rms_norm_dynamic_per_token_quant(
    out: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    epsilon: float,
    scale_ub: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None
) -> None:
    pass
```
### 功能描述
rms_norm_dynamic_per_token_quant 算子实现融合的 RMS Normalization（均方根归一化）与动态逐 Token 量化功能。该算子是 vLLM 推理场景中用于通过量化降低显存带宽压力并加速计算的关键组件。它将归一化、残差连接（可选）和量化操作融合在一个 CUDA 内核中执行。
此实现支持将高精度输入（FP16/BF16）归一化后，动态计算每个 Token 的量化比例因子，并将其量化为低精度格式（Int8 或 FP8）。
- 计算公式：
    1. 残差更新（可选）：
        如果提供了 residual 张量，首先更新输入：
        $$
        x_{new} = x + r
        $$
        其中 $x$ 是输入张量 input，$r$ 是残差张量 residual。
    2. RMS 计算：
        计算输入向量的均方根：
        $$
        \text{RMS}(x) = \sqrt{\frac{1}{n} \sum_{i=1}^{n} x_i^2 + \epsilon}
        $$
        其中 $n$ 是隐藏层维度 (hidden_size)，$\epsilon$ 是防止除零的微小常数 (epsilon)。
    3. 动态缩放因子计算：
        根据归一化后的值计算当前 Token 的最大绝对值，进而导出量化缩放因子 $s$。如果提供了 scale_ub，则会应用缩放上限。
    4. 归一化与量化：
        $$
        y = \text{Quantize}\left ( \frac{x}{\text{RMS}(x)} \odot w, s \right)
        $$
        其中 $w$ 是权重向量 weight，$\odot$ 表示逐元素乘法，$s$ 记录在输出 scales 中。
**主要功能包括：**
- 融合算子：将残差相加、RMS 归一化和数据量化融合在单个 Kernel 中，减少全局内存访问。
- 动态逐 Token 量化：针对每个 Token 独立计算量化参数，相比静态量化能更好地保留精度。
- 混合精度支持：输入支持 FP16/BF16，输出支持 Int8 或 FP8（E4M3FN/E4M3FNUZ）。
- 残差连接：支持 In-place 更新残差张量，适用于 Transformer 架构中的 Pre-Norm 设置。
- 向量化优化：针对 `hidden_size` 为 4 的倍数的情况进行了向量化读写优化。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，存储量化后的结果，数据类型为 `int8` 或 `float8_e4m3fn`/`float8_e4m3fnuz`，形状为 `[..., hidden_size]`
- **input** (torch.Tensor, 入参): 输入张量，数据类型通常为 `float16` 或 `bfloat16`，形状为 `[..., hidden_size]`
- **weight** (torch.Tensor, 入参): RMSNorm 的权重张量（gamma），形状为 `[hidden_size]`
- **scales** (torch.Tensor, 出参): 量化缩放因子，数据类型为 `float32`，形状为 `[num_tokens]`，其中 `num_tokens` 为输入展平后的 Token 总数
- **epsilon** (float, 入参): 用于 RMS 计算的数值稳定性常数
- **scale_ub** (Optional[torch.Tensor], 入参): 可选的缩放因子上限，通常用于 FP8 量化以限制数值范围
- **residual** (Optional[torch.Tensor], 入/出参): 可选的残差张量，形状与 `input` 相同。如果提供，将在归一化前执行 `input + residual`，并 In-place 更新此张量
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- 输入 `input` 和权重 `weight` 的数据类型必须一致
- 输出 `out` 必须是连续内存（Contiguous）
- 输出 `out` 的数据类型必须是 Int8 或 FP8 格式
- `scales` 必须是 Float32 类型
- `hidden_size` 建议为 4 的倍数以启用向量化优化
- `residual`（如果存在）的数据类型必须与 `input` 一致
### 返回值
无返回值，计算结果写入 `out` 和 `scales`，若提供 `residual` 则会更新该张量
### 调用示例
```Python
import torch
import mcoplib._C 
# 配置参数
SEED = 42
DEVICE = "cuda"
INPUT_DTYPE = torch.bfloat16
OUTPUT_DTYPE = torch.int8
# 维度设置
BATCH_SIZE = 4
SEQ_LEN = 128
HIDDEN_SIZE = 4096
EPSILON = 1e-5
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 创建 Tensor
input_tensor = torch.randn(BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE, dtype=INPUT_DTYPE)
weight = torch.ones(HIDDEN_SIZE, dtype=INPUT_DTYPE)
residual = torch.randn_like(input_tensor)
# 计算 Token 总数
num_tokens = input_tensor.numel() // HIDDEN_SIZE
# 准备输出和 Scale 张量
out = torch.empty(BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE, dtype=OUTPUT_DTYPE)
scales = torch.empty(num_tokens, dtype=torch.float32)
# 可选参数
scale_ub = None # 或 torch.tensor(224.0, dtype=torch.float32)
# ================= 算子执行 =================
print(f"Running rms_norm_dynamic_per_token_quant...")
print(f"Input: {input_tensor.shape}, Dtype: {INPUT_DTYPE}")
print(f"Output Target Dtype: {OUTPUT_DTYPE}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 注意：此处调用路径取决于具体绑定实现，对应 C++ 函数 rms_norm_dynamic_per_token_quant
torch.ops._C.rms_norm_dynamic_per_token_quant(
    out,
    input_tensor,
    weight,
    scales,
    EPSILON,
    scale_ub,
    residual
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Shape: {out.shape}")
print(f"Scales Sample: {scales[0:5]}")
```
## 55. rotary_embedding
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def rotary_embedding(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: Optional[torch.Tensor],
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool
) -> None:
    pass
```
### 功能描述
rotary_embedding 算子用于对查询（Query）和可选的键（Key）张量应用旋转位置编码（Rotary Positional Embeddings, RoPE）。该算子是 vLLM 中用于将位置信息注入 Transformer 模型注意力机制的核心 CUDA 内核。它根据输入的位置索引（positions）从预计算的余弦和正弦缓存（cos_sin_cache）中检索旋转参数，并在原地（In-place）修改输入张量。
该算子支持两种主流的 RoPE 实现变体：GPT-NeoX 风格（将头维度切分为两半进行旋转）和 GPT-J 风格（相邻元素配对旋转）。
- 计算公式：
    对于特征向量中的每一对元素 $(x, y)$，根据其对应的旋转角度 $\theta$，旋转后的值 $(x', y')$ 计算如下：
    $$
    \begin{pmatrix} x' \\ y' \end{pmatrix} = \begin{pmatrix} \cos \theta & -\sin \theta \\ \sin \theta & \cos \theta \end{pmatrix} \begin{pmatrix} x \\ y \end{pmatrix}
    $$
    展开为标量运算：
    $$
    \begin{aligned} x' &= x \cdot \cos \theta - y \cdot \sin \theta \\ y' &= y \cdot \cos \theta + x \cdot \sin \theta \end{aligned}
    $$
- 旋转维度配对策略（根据 `is_neox` 参数）：
    - GPT-NeoX 模式 (is_neox=True)：
        将特征维度分为前半部分和后半部分进行配对。对于偏移量 $i$，配对索引为 $i$ 和 $i + D/2$（其中 $D$ 为旋转维度）。
        $$
        \text{Pair: } (v[i], v[i + D/2])
        $$
    - GPT-J 模式 (is_neox=False)：
        将相邻的两个元素进行配对。对于偏移量 $i$，配对索引为 $2i$ 和 $2i+1$。
        $$
        \text{Pair: } (v[2i], v[2i+1])
        $$
**主要功能包括**：
- 高效的 CUDA 内核实现，支持原地修改 Query 和 Key 张量，节省显存。
- 支持处理连续的（Batch, Seq, Head, Dim）或扁平化的（Tokens, Head, Dim）张量形状。
- 灵活支持 Query 和 Key 具有不同数量的头（如 GQA/MQA 场景），前提是头数倍数关系合法。
- 自动处理不同的张量步长（Stride），支持非连续内存布局。
- 兼容多种浮点数据类型（通过 `VLLM_DISPATCH_FLOATING_TYPES` 分发）。
### 参数说明
- **positions** (torch.Tensor, 入参): 位置索引张量，形状为 `[batch_size, seq_len]` 或 `[num_tokens]`，指示每个 token 在序列中的位置
- **query** (torch.Tensor, 入参/出参): 查询张量，计算后会被原地修改。形状支持 `[batch_size, seq_len, num_heads, head_size]` 或其扁平化变体
- **key** (Optional[torch.Tensor], 入参/出参): 键张量，可选。若存在，计算后会被原地修改。形状逻辑同 query，但头数可以是 query 的约数
- **head_size** (int, 入参): 注意力头的维度大小
- **cos_sin_cache** (torch.Tensor, 入参): 预计算的 RoPE 缓存，包含 cos 和 sin 值。形状为 `[max_position, rot_dim]`
- **is_neox** (bool, 入参): 标志位，True 表示使用 GPT-NeoX 风格（交错）旋转，False 表示使用 GPT-J 风格（相邻）旋转
### 返回值
无返回值，计算结果直接原地更新到 query 和 key 张量中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- `positions` 的维度必须是 1D 或 2D，且 token 总数必须与 `query` 和 `key` 一致
- `head_size` 必须能整除 `query` 和 `key` 的隐藏层总维度
- `query` 的头数必须是 `key` 头数的整数倍（支持 MQA/GQA）
- `cos_sin_cache` 的第二维 `rot_dim` 必须与旋转逻辑匹配（通常为 `head_size` 或其部分）
- 支持的数据类型：float16, bfloat16, float32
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
NUM_KV_HEADS = 8  # GQA
HEAD_SIZE = 128
ROT_DIM = HEAD_SIZE
MAX_POS = 2048
IS_NEOX = True
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
positions = torch.arange(SEQ_LEN, device=DEVICE).repeat(BATCH_SIZE, 1)
# Query 和 Key
query = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_HEADS, HEAD_SIZE, dtype=DTYPE)
key = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_KV_HEADS, HEAD_SIZE, dtype=DTYPE)
# Cos/Sin Cache (模拟数据)
# cache layout: [max_position, rot_dim] -> 但实际上 kernel 内部按 offsets 读取 cos/sin
# 这里简化构造一个兼容形状
cos_sin_cache = torch.randn(MAX_POS, ROT_DIM, dtype=DTYPE)
# ================= 算子执行 =================
print(f"Running rotary_embedding (Neox Mode: {IS_NEOX})...")
print(f"Query: {query.shape}, Key: {key.shape}, Positions: {positions.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.rotary_embedding(
    positions,
    query,
    key,
    HEAD_SIZE,
    cos_sin_cache,
    IS_NEOX
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Query Output Mean: {query.mean().item():.4f}")
```
## 56. batched_rotary_embedding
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
    对于特征向量中的每一对元素 $(x, y)$，根据其对应的旋转角度 $\theta$，旋转后的值 $(x', y')$ 计算如下：
    $$
    \begin{pmatrix} x' \\ y' \end{pmatrix} = \begin{pmatrix} \cos \theta & -\sin \theta \\ \sin \theta & \cos \theta \end{pmatrix} \begin{pmatrix} x \\ y \end{pmatrix}
    $$
- 缓存检索机制：
    不同于普通 RoPE，该算子引入了 cos_sin_cache_offsets。对于第 $i$ 个 token，其位置为 pos，对应的旋转参数（cos/sin）在缓存中的地址计算如下：
    $$
    \text{cache\_ptr} = \text{cos\_sin\_cache} + (\text{cos\_sin\_cache\_offsets}[i] + \text{positions}[i]) \times \text{rot\_dim}
    $$
    这使得批次中的不同序列可以使用缓存中不同的段。
- 旋转维度配对策略（根据 `is_neox` 参数）：
    - GPT-NeoX 模式 (is_neox=True)：
        将特征维度分为前半部分和后半部分进行配对。对于偏移量 $j$，配对索引为 $j$ 和 $j + D/2$（其中 $D$ 为旋转维度 rot_dim）。
        $$
        \text{Pair: } (v[j], v[j + D/2])
        $$
    - GPT-J 模式 (is_neox=False)：
        将相邻的两个元素进行配对。对于偏移量 $j$，配对索引为 $2j$ 和 $2j+1$。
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
## 57. awq_gemm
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
## 58. awq_dequantize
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
## 59. awq_to_gptq_4bit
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
    \text{num\_in\_channels} = \text{qweight.size}(0)
    $$
    $$
    \text{num\_out\_channels} = \text{qweight.size}(1) \times 8
    $$
    为了适应 Marlin 的内存布局，输出张量的维度 compact_n 和 compact_output_k 计算如下（其中 $R$ 为 PACK_RATIO_4BITS）：
    $$
    \text{compact\_n} = \frac{\text{num\_out\_channels} + R - 1}{R}
    $$
    $$
    \text{compact\_output\_k} = \frac{\text{num\_in\_channels} + R - 1}{R}
    $$
- 网格与块配置：
    算子使用固定的 block_size = 256。
    计算总的 tile 数量：
    $$
    \text{tile\_all\_num} = \text{compact\_n} \times \text{compact\_output\_k}
    $$
    计算 CUDA 网格大小：
    $$
    \text{grid\_size} = \frac{\text{tile\_all\_num} + 255}{256}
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
## 60. cutlass_moe_mm_gemm_kernel_m_w8a8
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
## 61. cutlass_moe_mm_w8a8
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
## 62. cutlass_moe_bf16_mm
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
## 63. cutlass_scaled_mm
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
## 64. cutlass_scaled_mm_azp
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
    算子计算 $C = \alpha (A \times B) + \beta$，并在此基础上应用 AZP 修正项。
    $$
    \text{Out} = \text{ScaledMM}(A, B, \text{scales}) + \text{AZP\_Correction} + \text{Bias}
    $$
    其中包含针对输入 $A$（Per-Token）和权重 $B$（Per-Channel）的零点调整。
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
    - $A$: `[M, K]`
    - $B$: `[K, N]`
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
## 66. cutlass_scaled_mm_supports_block_fp8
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
## 67. cutlass_group_gemm_supported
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
## 68. cutlass_mla_decode
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
void cutlass_mla_decode(
    torch::Tensor& out,
    torch::Tensor& q_nope,
    torch::Tensor& q_pe,
    torch::Tensor& kv_c_and_k_pe_cache,
    torch::Tensor& seq_lens,
    torch::Tensor& page_table,
    double scale
);
```
### 功能描述
`cutlass_mla_decode` 算子利用 CUTLASS 库的高效矩阵乘法能力，实现多头潜在注意力（Multi-Head Latent Attention, MLA）的解码阶段计算。该算子专为 DeepSeek-V2/V3 等采用 MLA 架构的模型设计，旨在通过压缩键值（KV）缓存来减少显存占用并提高推理吞吐量。
在 MLA 架构中，查询（Query）被拆分为非位置编码部分（`q_nope`）和位置编码部分（`q_pe`），而键值缓存（KV Cache）则以压缩形式存储潜在向量（Compressed KV）和键的位置编码部分（Key PE）。该算子根据输入的查询向量和分页管理的压缩 KV 缓存，计算注意力输出。
- 核心计算逻辑：
    算子执行以下形式的注意力计算（简化描述）：
    1. Score 计算：结合 `q_nope` 与压缩 KV 缓存中的上投影（Up-Projection），以及 `q_pe` 与缓存中的 `k_pe`，计算注意力分数。
    2. Softmax：应用缩放因子 `scale` 并进行 Softmax 归一化。
    3. Output 计算：将归一化后的分数与 Value 向量（从压缩 KV 恢复）进行加权求和。
**主要功能包括：**
- MLA 优化：原生支持 MLA 的解耦 RoPE 策略（Decoupled RoPE Strategy），分别处理旋转位置编码部分和非旋转部分。
- CUTLASS 加速：底层使用 CUTLASS 模板库进行 GEMM（通用矩阵乘）优化，适配 GPU 硬件特性。
- Paged Attention：通过 `page_table` 支持分页内存管理，适配 vLLM 的 PagedKVBlock 机制，支持长序列生成。
### 参数说明
- **out** (torch.Tensor, 出参): 输出张量，形状通常为 `[num_seqs, num_heads, head_dim]`，存储注意力计算结果。
- **q_nope** (torch.Tensor, 入参): 查询向量的非位置编码部分（Non-RoPE Query），形状为 `[num_seqs, num_heads, q_nope_dim]`。
- **q_pe** (torch.Tensor, 入参): 查询向量的位置编码部分（RoPE Query），形状为 `[num_seqs, num_heads, q_pe_dim]`。
- **kv_c_and_k_pe_cache** (torch.Tensor, 入参): 压缩的 KV 和 Key-PE 缓存。这是物理显存中的分页缓存，包含潜在向量 $c_{KV}$ 和 $k_{PE}$。
- **seq_lens** (torch.Tensor, 入参): 当前批次中每个序列的实际长度，形状为 `[num_seqs]`，用于计算掩码或确定读取位置。
- **page_table** (torch.Tensor, 入参): 页表张量，用于将逻辑块索引映射到 `kv_c_and_k_pe_cache` 中的物理块索引。
- **scale** (double, 入参): 注意力分数的缩放因子，通常为 $\frac{1}{\sqrt{d_{head}}}$。
### 返回值
无返回值，计算结果直接写入输出张量 `out` 中。
### 约束与调用
- **参数数量严格限制**：根据报错信息，该接口严格接受 7 个参数。调用时请勿传入额外的参数（如 `block_size` 或 `max_seq_len` 等，除非它们被隐式包含在 Tensor 属性中，否则不在参数列表中）。
- **设备要求**：所有 Tensor 必须位于 CUDA 设备上。
- **维度匹配**：`q_nope` 和 `q_pe` 的 batch 维度（num_seqs）必须一致；`page_table` 必须能正确索引到 `kv_c_and_k_pe_cache`。
- **数据类型**：通常要求输入为半精度（float16 或 bfloat16），scale 为 float/double。
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.bfloat16
# 模拟 MLA 维度 (参考 DeepSeek-V2 配置)
NUM_SEQS = 4
NUM_HEADS = 16
Q_NOPE_DIM = 512
Q_PE_DIM = 64
HEAD_DIM = 576  # 512 + 64 (投影后的总维度)
KV_LORA_RANK = 512
BLOCK_SIZE = 64
NUM_BLOCKS = 100
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Query Tensors
q_nope = torch.randn(NUM_SEQS, NUM_HEADS, Q_NOPE_DIM, dtype=DTYPE)
q_pe = torch.randn(NUM_SEQS, NUM_HEADS, Q_PE_DIM, dtype=DTYPE)
# 2. 创建 Cache (模拟压缩后的 MLA Cache)
# 假设 cache 存储结构适配具体的 kernel 实现，这里仅作形状示意
# kv_c_and_k_pe_cache 通常包含 [num_blocks, block_size, ...]
kv_c_and_k_pe_cache = torch.randn(NUM_BLOCKS, BLOCK_SIZE, KV_LORA_RANK + Q_PE_DIM, dtype=DTYPE)
# 3. 创建 Page Table 和 Seq Lens
seq_lens = torch.randint(1, 100, (NUM_SEQS,), dtype=torch.int32)
# 简单的 page table 映射
max_blocks_per_seq = 10
page_table = torch.randint(0, NUM_BLOCKS, (NUM_SEQS, max_blocks_per_seq), dtype=torch.int32)
# 4. 输出 Tensor
out = torch.empty(NUM_SEQS, NUM_HEADS, HEAD_DIM, dtype=DTYPE)
# 5. Scale
scale = 1.0 / (HEAD_DIM ** 0.5)
# ================= 算子执行 =================
print("Running cutlass_mla_decode...")
print(f"q_nope shape: {q_nope.shape}")
print(f"q_pe shape: {q_pe.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 注意：根据报错信息，这里严格传入 7 个参数
torch.ops._C.cutlass_mla_decode(
    out,
    q_nope,
    q_pe,
    kv_c_and_k_pe_cache,
    seq_lens,
    page_table,
    scale
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Mean: {out.mean().item():.4f}")
```
## 69. scaled_fp4_quant
### 支持的产品型号
- Metax C500/C550
### 接口原型
```Python
def scaled_fp4_quant(
    output: torch.Tensor,
    input: torch.Tensor,
    output_scale: torch.Tensor,
    input_scale: torch.Tensor
) -> None:
    pass
```
### 功能描述
scaled_fp4_quant 算子实现浮点数到 FP4 格式的缩放量化。该算子用于将高精度输入张量（如 BF16/FP16/FP32）转换为 FP4 数据格式，同时计算或应用相应的缩放因子，以支持低精度推理和训练加速。
此实现主要针对支持 FP4 数据类型的硬件加速器设计，通过缩放因子保持量化过程中的数值精度。
- 计算公式：
    标准的缩放量化公式：
    $$
    \text{output} = \text{Quant}_{\text{FP4}}\left (\frac{\text{input} \cdot \text{input\_scale}}{\text{output\_scale}}\right)
    $$
    其中：
    - $\text{input}$ 是输入的高精度张量
    - $\text{input\_scale}$ 是输入的缩放因子（作为入参传入）
    - $\text{output\_scale}$ 是输出的缩放因子（作为出参计算得到，或用于调整量化范围）
    - $\text{Quant}_{\text{FP4}}$ 表示向 FP4 格式的截断、舍入及打包操作
- 量化机制：
    算子根据输入数据和输入缩放因子计算 FP4 表示，并将结果存储在 output 中。同时，根据数据的动态范围计算输出缩放因子并写入 output_scale，以便后续的反量化或计算操作能够恢复数值幅度。
**主要功能包括：**
- 高效执行从浮点到 FP4 的量化转换。
- 支持动态或静态缩放因子的处理（通过 `input_scale` 和 `output_scale`）。
- 适配张量并行或特定的硬件内存布局要求（取决于底层 Kernel 实现）。
### 参数说明
- **output** (torch.Tensor, 出参): 输出张量，存储量化后的 FP4 数据（通常以 uint8 或 int8 打包形式存储），形状与 input 对应
- **input** (torch.Tensor, 入参): 输入张量，数据类型通常为 float16, bfloat16 或 float32
- **output_scale** (torch.Tensor, 出参): 输出缩放因子，存储量化过程中计算得到的 Scale 值
- **input_scale** (torch.Tensor, 入参): 输入缩放因子，用于在量化前调整输入数据的幅度
### 返回值
无返回值，计算结果直接写入输出张量 output 和 output_scale 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- input 和 output 的形状必须符合量化打包规则（例如 output 在某些维度上可能因打包而减小）
- input_scale 和 output_scale 必须符合广播规则或特定的 Block-wise 量化形状要求
- 必须有编译好的 nvfp4 量化内核支持（如报错提示 "No compiled nvfp4 quantization kernel" 所示）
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
BATCH_SIZE = 8
SEQ_LEN = 128
HIDDEN_SIZE = 4096
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
input_tensor = torch.randn(BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE, dtype=DTYPE)
input_scale = torch.tensor([1.0], dtype=torch.float32)
# Output 结构 (假设 FP4 打包存储在 uint8 中，实际大小取决于打包比率，此处仅作示意)
output_tensor = torch.empty(BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE // 2, dtype=torch.uint8) 
output_scale = torch.empty(BATCH_SIZE, SEQ_LEN, 1, dtype=torch.float32)
# ================= 算子执行 =================
print(f"Running scaled_fp4_quant...")
print(f"Input: {input_tensor.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.scaled_fp4_quant(
    output_tensor,
    input_tensor,
    output_scale,
    input_scale
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
```
## 70. scaled_fp4_experts_quant
### 支持的产品型号
- Metax C500/C550
### 接口原型
```Python
def scaled_fp4_experts_quant(
    output: torch.Tensor,
    output_scale: torch.Tensor,
    input: torch.Tensor,
    input_global_scale: torch.Tensor,
    input_offset_by_experts: torch.Tensor,
    output_scale_offset_by_experts: torch.Tensor
) -> None:
    pass
```
### 功能描述
scaled_fp4_experts_quant 算子实现针对混合专家模型（MoE）场景的 FP4 缩放量化。该算子旨在高效处理按专家（Expert）分段的数据，将其从高精度浮点格式（如 BF16/FP16）转换为 FP4 格式，并计算相应的缩放因子。
此实现通过引入专家偏移量（Offsets）参数，支持在非连续或打包的内存布局中对特定专家的数据段进行独立量化处理，适用于 MoE 模型的专家路由和计算阶段。
- 计算公式：
    MoE 场景下的分段缩放量化：
    $$
    \text{output}_e = \text{Quant}_{\text{FP4}}\left (\frac{\text{input}_e \cdot \text{global\_scale}}{\text{scale}_e}\right)
    $$
    其中对于第 $e$ 个专家：
    - $\text{input}_e$ 是根据 `input_offset_by_experts` 定位的输入数据片段
    - $\text{global\_scale}$ 是输入的全局缩放因子 (`input_global_scale`)
    - $\text{scale}_e$ 是该专家对应的输出缩放因子，存储位置由 `output_scale_offset_by_experts` 确定
    - $\text{Quant}_{\text{FP4}}$ 表示 FP4 格式的量化操作
- 专家偏移寻址：
    算子不假设数据是均匀分布的，而是通过偏移量数组来确定每个专家处理的数据范围。这允许灵活处理不同专家负载不均衡的情况。
**主要功能包括：**
- 针对 MoE 架构优化的 FP4 量化转换。
- 支持基于偏移量（Offsets）的非连续内存访问，适配专家路由后的数据布局。
- 计算并输出动态缩放因子 `output_scale`，保持低精度计算的数值稳定性。
- 结合全局输入缩放 `input_global_scale` 进行量化前预处理。
### 参数说明
- **output** (torch.Tensor, 出参): 输出张量，存储量化后的 FP4 数据，形状通常与 input 对应（或根据打包规则调整）
- **output_scale** (torch.Tensor, 出参): 输出缩放因子张量，存储每个量化块或专家的 Scale 值
- **input** (torch.Tensor, 入参): 输入张量，包含待量化的高精度数据（如 BF16/FP16）
- **input_global_scale** (torch.Tensor, 入参): 全局输入缩放因子，用于调整整体输入幅度
- **input_offset_by_experts** (torch.Tensor, 入参): 专家输入偏移量张量，指示每个专家数据在 `input` 中的起始位置
- **output_scale_offset_by_experts** (torch.Tensor, 入参): 专家输出缩放偏移量张量，指示每个专家的缩放因子在 `output_scale` 中的存储位置
### 返回值
无返回值，计算结果直接写入 `output` 和 `output_scale` 张量中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- 必须有编译好的 nvfp4 experts 量化内核支持
- input 和 output 的数据类型及 layout 需符合 FP4 硬件指令要求
- offset 张量通常为 int32 或 int64 类型，且必须单调递增以映射连续的内存段
- 内存布局要求：输入张量本身在物理内存上应是连续分配的，逻辑分段由 offset 控制
### 调用示例
```Python
import torch
import mcoplib._C
# 配置参数
SEED = 0
DEVICE = "cuda"
DTYPE = torch.bfloat16
# 维度设置
NUM_EXPERTS = 8
TOKENS_PER_EXPERT = 128
HIDDEN_SIZE = 4096
TOTAL_TOKENS = NUM_EXPERTS * TOKENS_PER_EXPERT
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 Tensor
input_tensor = torch.randn(TOTAL_TOKENS, HIDDEN_SIZE, dtype=DTYPE)
input_global_scale = torch.tensor([1.0], dtype=torch.float32)
# Offsets 构造 (模拟均匀负载)
input_offsets = torch.arange(0, TOTAL_TOKENS + 1, TOKENS_PER_EXPERT, dtype=torch.int32)
# Output Scale Offsets (假设每个 token 对应一个 scale 或每个 expert 对应一组)
# 这里简化假设 scale 维度与 input 维度某种缩减关系
scale_dim = TOTAL_TOKENS # 示例逻辑
output_scale_offsets = torch.arange(0, scale_dim + 1, TOKENS_PER_EXPERT, dtype=torch.int32)
# Output 结构
output_tensor = torch.empty_like(input_tensor, dtype=torch.uint8) # 假设 FP4 存储容器
output_scale = torch.empty(scale_dim, 1, dtype=torch.float32)
# ================= 算子执行 =================
print(f"Running scaled_fp4_experts_quant...")
print(f"Input: {input_tensor.shape}, Experts: {NUM_EXPERTS}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C.scaled_fp4_experts_quant(
    output_tensor,
    output_scale,
    input_tensor,
    input_global_scale,
    input_offsets,
    output_scale_offsets
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
```
## 71. cutlass_scaled_mm_supports_fp4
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
    \text{Supported} = (\text{cuda\_device\_capability} \ge 100) \land (\text{runtimeVersion} \ge 12080)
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
## 73. gptq_shuffle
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
    \text{Height} = \text{q\_weight.size}(0) \times \frac{32}{\text{bit}}
    $$
    $$
    \text{Width} = \text{q\_weight.size}(1)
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
## 75. dynamic_scaled_fp8_quant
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
        \text{scale} = \frac{\max (|input|)}{\text{FP8\_MAX}}
        $$
    2. 执行量化：
        $$
        out = \text{cast}_{\text{fp8}}\left (\frac{input}{\text{scale}}\right)
        $$
        其中：
    - $input$ 是输入的高精度张量
    - $\text{FP8\_MAX}$ 是目标 FP8 类型（通常为 E4M3 或 E5M2）可表示的最大浮点数值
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
        s'_i = \begin{cases} \min (m_i, \text{scale\_ub}) & \text{if scale\_ub is provided} \\ m_i & \text{otherwise} \end{cases}
        $$
    3. 计算缩放因子（确保数值稳定性）：
        $$
        \text{scale}_i = \max\left (\frac{s'_i}{\text{FP8\_MAX}}, \epsilon\right)
        $$
    4. 执行量化：
        $$
        \text{out}_{i, j} = \text{cast}_{\text{fp8}}\left (\frac{X_{i, j}}{\text{scale}_i}\right)
        $$
        其中：
    - $\text{FP8\_MAX}$ 是目标 FP8 类型（通常为 E4M3）的最大表示值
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
## 78. dynamic_scaled_int8_quant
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
        \text{min\_val} = \min (input), \quad \text{max\_val} = \max (input)
        $$
        $$
        \text{scale} = \frac{\text{max\_val} - \text{min\_val}}{255.0}
        $$
        $$
        \text{azp} = \text{round}\left (-128 - \frac{\text{min\_val}}{\text{scale}}\right)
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
    对于序列中的每个时间步 $t$：
    1. 参数离散化：
        $$
        \Delta_t = \text{softplus}(\text{delta}_t + \text{delta\_bias}) \quad (\text{若 delta\_softplus=True})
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
- **ssm_states** (torch.Tensor, 入参/出参): SSM 递归状态张量。形状为 `[batch, dim, dstate]`。计算过程中会原地更新此张量以存储最新的状态 $h_t$。
- **pad_slot_id** (int, 入参): 填充槽位 ID，若缓存索引为此值则跳过计算。
### 返回值
无返回值。计算结果原地更新到 `delta`（存储 $y_t$）和 `z`（存储 $\text{out}_t$，若存在）中，状态更新到 `ssm_states` 中。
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
    对于 block_mapping 中的每一对索引 $(s_i, d_i)$，算子将 src 中索引为 $s_i$ 的块的全部内容复制到 dst 中索引为 $d_i$ 的块位置。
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
## 81. copy_blocks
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
\forall l \in [0, \text{num\_layers}), \quad \forall (s, d) \in \text{block\_mapping}:
$$
$$
\text{key\_caches}[l][d] \leftarrow \text{key\_caches}[l][s]
$$
$$
\text{value\_caches}[l][d] \leftarrow \text{value\_caches}[l][s]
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
## 82. copy_blocks_mla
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
- **kv_caches** (List[torch.Tensor], 入参): 包含多层 KV 缓存的列表。每个元素必须是位于 CUDA 上的 Tensor。通常形状为 `[num_blocks, block_size, hidden_dim]`。注意： 输入 Tensor 必须在内存中连续，以确保 `stride(0)` 正确表示单个块的大小。
- **block_mapping** (torch.Tensor, 入参): 块索引映射表，形状为 `[num_pairs, 2]`。数据类型必须为 `int64` (Long)。每一行 `[src, dst]` 指定将源块复制到目标块。该 Tensor 必须位于 CUDA 设备上。
### 返回值
无返回值。直接修改 `kv_caches` 中的显存内容。
### 约束与调用
- 设备一致性：`kv_caches` 中的所有 Tensor 和 `block_mapping` 必须位于同一个 CUDA 设备上。
- 类型要求：`block_mapping` 必须是 `torch.int64` 类型。
- 内存连续性：`kv_caches` 中的 Tensor 必须是 contiguous 的（或至少 `stride(0)` 能覆盖整个块的数据），否则会导致数据拷贝错误。
- 底层限制：内核线程块维度限制为 `min(1024, mem_footprint_per_block)`。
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
## 83. reshape_and_cache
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
        根据槽位映射张量 $M$ (slot_mapping) 计算块索引 $b$ 和块内偏移 $o$：
        $$
        \text{slot\_idx} = M[t]
        $$
        $$
        b = \lfloor \text{slot\_idx} / \text{block\_size} \rfloor
        $$
        $$
        o = \text{slot\_idx} \bmod \text{block\_size}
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
## 84. reshape_and_cache_flash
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
        首先检查 slot_mapping，若索引小于 0 则跳过（Padding Token）。对于有效 Token，根据槽位映射张量 $M$ 计算块索引 $b$ 和块内偏移 $o$：
        $$
        \text{slot\_idx} = M[t]
        $$
        $$
        b = \lfloor \text{slot\_idx} / \text{block\_size} \rfloor
        $$
        $$
        o = \text{slot\_idx} \bmod \text{block\_size}
        $$
    2. Key Cache 写入 ($KC$)：
        key_cache 通常采用为了向量化读取优化的打包布局。若数据类型为 FP8，写入时会乘以缩放因子 k_scale。对于第 $h$ 个头和第 $d$ 个特征维度：
        $$
        KC[\text{addr}_{k}] = K[t, h, d] \times \text{k\_scale}
        $$
        其中 $\text{addr}_{k}$ 由 key_stride、block_stride 等参数计算得出，物理上对应于 [b, h, d/x, o, x] 的布局。
    3. Value Cache 写入 ($VC$)：
        value_cache 存储逻辑类似，若数据类型为 FP8，写入时会乘以缩放因子 v_scale。对于第 $h$ 个头和第 $d$ 个特征维度：
        $$
        VC[\text{addr}_{v}] = V[t, h, d] \times \text{v\_scale}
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
## 85. concat_and_cache_mla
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
    \text{Cache}[\text{slot\_idx}] \leftarrow \text{Concat}(\text{kv\_c}, \text{k\_pe})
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
## 86. convert_fp8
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
        \text{dst\_cache}[i] \leftarrow \text{CastToFP8}(\text{src\_cache}[i] \times \text{scale})
        $$
    - 反量化 (FP8 $\to$ Float):
        $$
        \text{dst\_cache}[i] \leftarrow \text{CastToFloat}(\text{src\_cache}[i]) \times \text{scale}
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
## 87. gather_and_maybe_dequant_cache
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
设 $L$ 为块大小（block_size），$\gamma$ 为量化缩放因子（scale）。
1. 目标位置映射：
    根据累积序列长度 cu_seq_lens，计算该 Token 在目标张量 dst 中的全局线性索引 $pos$：
    $$
    pos = \text{cu\_seq\_lens}[i] + j
    $$
2. 源物理地址计算：
    根据 block_table 查找该 Token 所在的物理块 ID ($B_{id}$) 和块内偏移 ($B_{off}$)：
    $$
    B_{id} = \text{block\_table}[i][\lfloor j / L \rfloor]
    $$
    $$
    B_{off} = j \pmod L
    $$
3. 数据搬运与反量化：
    读取源数据并根据 kv_cache_dtype 进行反量化（若需要），写入目标位置：
    $$
    \text{dst}[pos] = \text{Dequant}(\text{src\_cache}[B_{id}][B_{off}], \gamma)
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
## 88. cp_gather_cache
### 支持的产品型号
- Metax C500/C550
### 接口原型
```Python
def cp_gather_cache(
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    batch_size: int,
    seq_starts: Optional[torch.Tensor] = None
) -> None:
    pass
```
### 功能描述
cp_gather_cache 算子用于将非连续存储的分页 KV Cache（Paged KV Cache）数据聚合（Gather）到连续的显存空间中。
该算子主要用于大语言模型推理的 Decoding 阶段，将分散在不同物理显存块中的 KV 数据直接拷贝并重组为连续的 Tensor。与支持反量化的 gather 算子不同，本算子仅执行纯粹的数据搬运（Copy），保持源数据的数值和精度不变。
核心逻辑：
算子根据 block_table 提供的逻辑到物理的映射关系，以及 cu_seq_lens 提供的序列长度信息，遍历每个请求的 Token，将其从物理块中搬运至目标 Tensor 的连续位置。
假设 $L$ 为块大小（`block_size`），对于第 $i$ 个序列的第 $j$ 个 Token：
1. 目标位置：
    $$
    pos = \text{cu\_seq\_lens}[i] + j
    $$
2. 源物理位置：
    若提供了 seq_starts，则逻辑偏移 $j' = j + \text{seq\_starts}[i]$；否则 $j' = j$。
    $$
    B_{id} = \text{block\_table}[i][\lfloor j' / L \rfloor]
    $$
    $$
    B_{off} = j' \pmod L
    $$
3. 数据拷贝：
    $$
    \text{dst}[pos] \leftarrow \text{src\_cache}[B_{id}][B_{off}]
    $$
**主要功能包括：**
- Paged Gather：基于 Block Table 将分散的物理显存映射回连续的逻辑视图。
- Type Agnostic：基于元素位宽（Bit Width）进行内核分发，支持 8-bit (如 int8, uint8, fp8), 16-bit (如 fp16, bf16), 32-bit (如 fp32, int32) 数据类型。
- Zero-Conversion：仅做内存复制，不涉及数据类型转换或量化/反量化。
### 参数说明
- **src_cache** (torch.Tensor, 入参): 源 KV Cache 张量，采用分页存储结构。形状通常为 `[num_blocks, block_size, ...]`（如 `[num_blocks, block_size, num_heads, head_size]`）。
- **dst** (torch.Tensor, 出参): 目标 KV Cache 张量，连续存储。形状为 `[total_tokens, ...]`。数据类型必须与 `src_cache` 完全一致。
- **block_table** (torch.Tensor, 入参): 块索引映射表，形状为 `[batch_size, max_blocks_per_seq]`。数据类型必须为 `int32`。
- **cu_seq_lens** (torch.Tensor, 入参): 累积序列长度张量（Prefix Sum），形状为 `[batch_size + 1]`。数据类型必须为 `int32`。
- **batch_size** (int, 入参): 当前批次的序列数量。
- **seq_starts** (Optional[torch.Tensor], 入参): 可选参数，形状为 `[batch_size]`，类型为 `int32`。若提供，表示每个序列在逻辑视图中的起始偏移（用于处理滑动窗口或部分解码场景）。
### 返回值
无返回值。聚合结果直接写入 `dst` 张量中。
### 约束与调用
- 数据一致性：`src_cache` 和 `dst` 的数据类型（dtype）必须严格一致。
- 类型支持：算子底层基于位宽分发，仅支持元素位宽为 8, 16, 32 位的类型。
- 索引类型：`block_table`、`cu_seq_lens` 和 `seq_starts` 必须为 `torch.int32`。
- 设备一致性：所有输入 Tensor 必须位于同一个 CUDA 设备上。
- 参数传递：若不使用 `seq_starts`，务必显式传入 `None`。
### 调用示例
```Python
import torch
import mcoplib._C
# ================= 配置参数 =================
BATCH_SIZE = 2
NUM_BLOCKS = 16
BLOCK_SIZE = 16
NUM_KV_HEADS = 8
HEAD_SIZE = 128
DEVICE = "cuda"
DTYPE = torch.float16 # 16-bit 类型
# 初始化环境
torch.manual_seed(42)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建 KV Cache Tensors (Paged)
# 形状: [NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE]
src_cache = torch.randn((NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE), dtype=DTYPE)
# 2. 准备 Block Table (int32)
# Seq 0 -> Block 0
# Seq 1 -> Block 1, 2
block_table = torch.zeros((BATCH_SIZE, 4), dtype=torch.int32)
block_table[0, 0] = 0
block_table[1, 0] = 1
block_table[1, 1] = 2
# 3. 准备 cu_seq_lens (int32)
# Seq 0 长度 10, Seq 1 长度 20 -> Total 30
cu_seq_lens = torch.tensor([0, 10, 30], dtype=torch.int32)
# 4. 创建目标 Tensor (Contiguous)
total_tokens = 30
dst = torch.zeros((total_tokens, NUM_KV_HEADS, HEAD_SIZE), dtype=DTYPE)
# ================= 算子执行 =================
print(f"Running cp_gather_cache...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 假设算子注册在 torch.ops._C_cache_ops 下
# 注意：seq_starts 为可选参数，不使用时需传入 None
torch.ops._C_cache_ops.cp_gather_cache(
    src_cache,
    dst,
    block_table,
    cu_seq_lens,
    BATCH_SIZE,
    None
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print(">>> 算子执行完毕 <<<")
# ================= 结果验证 =================
# 验证 Seq 1 的第 0 个 Token (在 dst 中的 index 为 10)
# 它对应 block_table[1][0] -> Block 1 的第 0 个位置
dst_token = dst[10]
src_token = src_cache[1, 0] # Block 1, Offset 0
diff = (dst_token - src_token).abs().sum().item()
if diff < 1e-3:
    print("验证通过：数据复制正确。")
else:
    print(f"验证失败：差异为 {diff}")
```
## 89. indexer_k_cache
### 支持的产品型号
- Metax C500/C550
### 接口原型
```Python
def indexer_k_cache(
    k: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor
) -> None:
    pass
```
### 功能描述
indexer_k_cache 算子用于将计算生成的 Key (K) 张量写入到分页存储的 KV Cache 中。该算子通常在大语言模型推理的 Prefill 或 Decoding 阶段使用，根据 slot_mapping 提供的物理地址映射关系，将当前批次中每个 Token 的 Key 向量离散地存储到对应的显存块（Block）中。
此功能主要应用于以下场景：
1. Cache Update：在 Attention 计算前或计算后，将当前步骤生成的 K 向量保存到 KV Cache，以供后续步骤使用。
2. Paged Memory Management：支持将连续的 Token 数据“散射”（Scatter）到不连续的物理显存页中。
- 操作逻辑：
    算子遍历输入 k 中的每个 Token。
    对于第 $i$ 个 Token，根据 slot_mapping[i] 获取其在 KV Cache 中的物理槽位索引。
    算子计算物理块索引（Block Index）和块内偏移（Block Offset），将 k[i] 的数据写入 kv_cache 的对应位置。
    $$
    \forall i, \quad \text{kv\_cache}[B_{idx}][B_{off}] \leftarrow \text{k}[i]
    $$
    其中 $B_{idx}$ 和 $B_{off}$ 由 slot_mapping[i] 和块大小推导得出。
**主要功能包括**：
- 高效的 K 向量写入操作。
- 支持基于 Slot Mapping 的非连续显存写入。
- 自动处理向量化读写以优化显存带宽（基于 `vec_size`）。
### 参数说明
- **k** (torch.Tensor, 入参): 当前批次的 Key 张量，形状为 `[num_tokens, head_dim]`，包含需要写入 Cache 的数据
- **kv_cache** (torch.Tensor, 出参): 目标 KV Cache 张量，形状为 `[num_blocks, block_size, cache_stride]`。其中 `cache_stride` 通常等于 `head_dim` 或包含填充
- **slot_mapping** (torch.Tensor, 入参): 物理槽位映射张量，形状为 `[num_tokens]`，数据类型通常为 int64 或 int32。每个元素存储对应 Token 在 Cache 中的全局物理索引（flat index）
### 返回值
无返回值，写入结果直接更新到 `kv_cache` 张量中
### 约束与调用
- `k` 和 `kv_cache` 必须在相同的计算设备上
- `k` 和 `slot_mapping` 必须在相同的计算设备上
- `k` 的数据类型与 `kv_cache` 的数据类型必须一致
- `k` 的第二维（head_dim）大小应适配 `kv_cache` 的 stride 设置
- `slot_mapping` 中的索引值必须在 `kv_cache` 的有效容量范围内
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
HEAD_DIM = 64
NUM_BLOCKS = 8
BLOCK_SIZE = 16
CACHE_STRIDE = 64 # 等于 HEAD_DIM
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入 K Tensor
k = torch.randn((NUM_TOKENS, HEAD_DIM), dtype=DTYPE)
# 2. 创建目标 KV Cache
kv_cache = torch.zeros((NUM_BLOCKS, BLOCK_SIZE, CACHE_STRIDE), dtype=DTYPE)
# 3. 创建 Slot Mapping (物理位置映射)
# 假设我们要将这4个Token分别存入:
# Token 0 -> Block 0, Offset 0 (Slot 0)
# Token 1 -> Block 0, Offset 1 (Slot 1)
# Token 2 -> Block 1, Offset 0 (Slot 16)
# Token 3 -> Block 1, Offset 1 (Slot 17)
slot_mapping = torch.tensor([0, 1, 16, 17], dtype=torch.long)
# 算子执行
print(f"Running indexer_k_cache...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._C_cache_ops.indexer_k_cache(
    k,
    kv_cache,
    slot_mapping
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 验证结果 (以 Token 2 -> Block 1, Offset 0 为例)
# kv_cache[1][0] 应该等于 k[2]
diff = (kv_cache[1][0] - k[2]).abs().sum()
print("执行成功。")
print(f"Diff (Token 2 -> Cache[1][0]): {diff.item()}")
```
## 90. indexer_k_quant_and_cache
### 支持的产品型号
- Metax C500/C550
### 接口原型
```Python
def indexer_k_quant_and_cache(
    k: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str
) -> None:
    pass
```
### 功能描述
`indexer_k_quant_and_cache` 算子用于将输入的 Key (K) 张量进行 FP8 量化，并根据页表映射存储到非连续的 Paged KV Cache 中。该算子专为支持 FP8 (E4M3) 推理的大语言模型设计，通过在线量化减少显存占用。
操作流程：
1. 映射寻址：根据 `slot_mapping` 提供的物理索引，确定每个 Key Token 在 `kv_cache` 中的写入位置。
2. 在线量化：
    - 以 `quant_block_size` 为单位（通常为 128 或 `head_dim`），计算输入数据块的绝对最大值。
    - 根据最大值计算缩放因子（Scale）。
    - 如果 `scale_fmt` 为 `"ue8m0"`，则将 Scale 对齐到 2 的幂次（Power-of-2），以优化后续的反量化计算。
    - 将输入数据除以 Scale 并转换为 FP8 E4M3 格式。
3. 压缩存储：
    - 将量化后的 FP8 数据写入 `kv_cache` 的数据区。
    - 将计算出的 Scale（Float32 格式）写入 `kv_cache` 的元数据区（紧随数据区之后）。
**主要功能包括**：
- Paged Layout：支持基于 Block/Page 的非连续内存写入。
- Fused Operation：在内核中融合了 Max 规约、Scale 计算、量化转换和内存写入。
- Compact Storage：在同一个 Tensor 中紧凑存储量化数据和对应的 Scale。
### 参数说明
- **k** (torch.Tensor, 入参): 输入的 Key 张量，形状为 `[num_tokens, head_dim]`。
- **kv_cache** (torch.Tensor, 出参): 目标 KV Cache 张量，形状为 `[num_blocks, block_size, cache_stride]`。
    - 通常类型为 `torch.uint8` 或 `torch.int8` 作为物理容器。
    - `cache_stride` 必须足够大，以容纳 `head_dim` 个 FP8 元素加上对应的 Scale 数据。
- **slot_mapping** (torch.Tensor, 入参): 物理槽位映射张量，形状为 `[num_tokens]`，类型为 `int64`。表示每个输入 Token 在 Cache 中的平坦物理索引（flat index）。
- **quant_block_size** (int, 入参): 量化块大小。表示多少个连续的 Head 元素共享一个 Scale。
- **scale_fmt** (str, 入参): Scale 的格式字符串。当前支持 `"ue8m0"`（表示 Unsigned Exponent 8-bit, Mantissa 0-bit，即 float32 存储的 2 的幂次缩放因子）。
### 返回值
无返回值。计算结果直接写入 `kv_cache`。
### 约束与调用
- 设备一致性：`k`、`kv_cache` 和 `slot_mapping` 必须位于同一个 CUDA 设备上。
- 维度限制：`head_dim` 必须能被 `quant_block_size` 整除。
- Stride 要求：`kv_cache` 的最后一维 (`cache_stride`) 必须满足特定布局要求，通常为：`head_dim * sizeof(fp8) + (head_dim / quant_block_size) * sizeof(float)`。
### 调用示例
```Python
import torch
import mcoplib._C
# ================= 配置参数 =================
BATCH_SIZE = 1
NUM_TOKENS = 4
HEAD_DIM = 128
NUM_BLOCKS = 8
BLOCK_SIZE = 16
QUANT_BLOCK_SIZE = 128 # 通常等于 head_dim 或 128
SCALE_FMT = "ue8m0"
DEVICE = "cuda"
# 初始化环境
torch.manual_seed(0)
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 计算 cache_stride
# FP8 数据占用: HEAD_DIM * 1 byte
# Scale 数据占用: (HEAD_DIM / QUANT_BLOCK_SIZE) * 4 bytes (float32)
scale_bytes = (HEAD_DIM // QUANT_BLOCK_SIZE) * 4
cache_stride = HEAD_DIM + scale_bytes
# 2. 创建输入 Tensor K (Float16)
k = torch.randn((NUM_TOKENS, HEAD_DIM), dtype=torch.float16)
# 3. 创建 KV Cache (Uint8 容器)
# 形状: [num_blocks, block_size, stride]
kv_cache = torch.zeros((NUM_BLOCKS, BLOCK_SIZE, cache_stride), dtype=torch.uint8)
# 4. 创建 Slot Mapping (Int64)
# 模拟映射到 Block 0 的前 4 个位置
slot_mapping = torch.arange(0, NUM_TOKENS, dtype=torch.int64)
# ================= 算子执行 =================
print("Running indexer_k_quant_and_cache...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 假设算子已注册
torch.ops._C_cache_ops.indexer_k_quant_and_cache(
    k,
    kv_cache,
    slot_mapping,
    QUANT_BLOCK_SIZE,
    SCALE_FMT
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print(">>> 算子执行完毕 <<<")
# 验证：检查 kv_cache 是否非全零
print(f"KV Cache Non-zero elements: {kv_cache.count_nonzero().item()}")
```
## 93. topk_softmax
### 支持的产品型号
- Metax C500/C550
### 接口原型
```Python
def topk_softmax(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor
) -> None:
    pass
```
### 功能描述
topk_softmax 算子用于 Mixture of Experts (MoE) 模型中的门控网络（Gating Network）计算。该算子接收门控网络的原始输出 logits，高效地筛选出得分最高的 Top-K 个专家，并计算这 K 个专家的归一化概率权重，同时生成用于辅助 Token 路由（Routing）的专家索引。
- 操作逻辑：
    1. Top-K 筛选：对于输入 `gating_output` 中的每个 Token 对应的 Logits 向量 $G_i$，选出数值最大的 $K$ 个值及其对应的专家索引。
    2. Softmax 归一化：对选出的 $K$ 个 Logits 进行 Softmax 变换，得到最终的专家权重。
       $$
       w_{i, j} = \text{softmax}(\text{topk\_logits}_i)_j = \frac{e^{G_{i, \text{idx}_{i, j}}}}{\sum_{m=1}^{K} e^{G_{i, \text{idx}_{i, m}}}}
       $$
       其中 $\text{idx}_{i, j}$ 表示第 $i$ 个 Token 选择的第 $j$ 个专家的索引。
    3. 索引生成：
       - `topk_indices`：记录每个 Token 选中的 $K$ 个专家的原始 ID。
       - `token_expert_indices`：生成用于后续 MoE 路由操作（如 Permutation/Unpermutation）的辅助索引。
**主要功能包括：**
- 融合了 Top-K 排序与 Softmax 计算，提升 Kernel 执行效率。
- 针对专家数量为 2 的幂次或较小规模（<= 256）的场景进行了特定的显存与计算优化。
- 支持多种索引数据类型（Int32, Int64）的输出。
### 参数说明
- **topk_weights** (torch.Tensor, 出参): 存储计算后的 Top-K 专家权重，形状为 `[num_tokens, topk]`，数据类型通常为 float32。
- **topk_indices** (torch.Tensor, 出参): 存储选中的 Top-K 专家索引，形状为 `[num_tokens, topk]`，数据类型支持 int32 或 int64。
- **token_expert_indices** (torch.Tensor, 出参): 存储用于路由的 Token-Expert 映射索引，形状为 `[num_tokens, topk]`，数据类型通常为 int32。
- **gating_output** (torch.Tensor, 入参): 门控网络的输出 Logits，形状为 `[num_tokens, num_experts]`，数据类型通常为 float16, bfloat16 或 float32。
### 返回值
无返回值，计算结果直接写入 `topk_weights`、`topk_indices` 和 `token_expert_indices` 张量中。
### 约束与调用
- `gating_output` 必须为 2D 张量。
- 输出张量 (`topk_weights`, `topk_indices`, `token_expert_indices`) 的形状必须匹配 `[num_tokens, topk]`。
- `topk` 值由输出张量的最后一维大小决定，且必须小于等于 `num_experts`。
- `topk_indices` 的数据类型支持 `torch.int32` 或 `torch.int64`。
- 所有输入输出张量必须位于同一 CUDA 设备上。
### 调用示例
```Python
import torch
import mcoplib._moe_C
# 配置参数
SEED = 0
DEVICE = "cuda"
NUM_TOKENS = 16
NUM_EXPERTS = 8
TOP_K = 2
DTYPE = torch.float32
# 初始化环境
torch.manual_seed(SEED)
torch.set_default_device(DEVICE)
# 1. 创建输入 Tensor (模拟门控网络输出)
gating_output = torch.randn(NUM_TOKENS, NUM_EXPERTS, dtype=DTYPE)
# 2. 创建输出 Tensor
topk_weights = torch.empty(NUM_TOKENS, TOP_K, dtype=torch.float32)
topk_indices = torch.empty(NUM_TOKENS, TOP_K, dtype=torch.int32)
token_expert_indices = torch.empty(NUM_TOKENS, TOP_K, dtype=torch.int32)
# 算子执行
print(f"Running topk_softmax...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._moe_C.topk_softmax(
    topk_weights,
    topk_indices,
    token_expert_indices,
    gating_output
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"TopK Weights Shape: {topk_weights.shape}")
print(f"First Token Indices: {topk_indices[0].tolist()}")
print(f"First Token Weights: {topk_weights[0].tolist()}")
```
## 94. moe_sum
### 支持的产品型号
- Metax C500/C550
### 接口原型
```python
def moe_sum(
    input: torch.Tensor,
    output: torch.Tensor
) -> None:
    pass
```
### 功能描述
`moe_sum` 算子用于混合专家模型（Mixture of Experts, MoE）的推理阶段，执行专家计算结果的最终聚合。该算子将所有被选中专家（Selected Experts）对同一 Token 产生的偏置或加权结果进行求和，生成最终的隐藏层状态。
此实现旨在通过 CUDA 内核高效地处理 MoE 架构中的归约操作，避免了显式的 Python 循环或低效的张量操作。
- 计算公式：
    MoE 聚合求和公式：
    $$
    \text{Output}_{i, d} = \sum_{k=0}^{K-1} \text{Input}_{i, k, d}
    $$
    其中：
    - $\text{Input} \in \mathbb{R}^{N \times K \times D}$ 是输入张量，包含每个 Token 对应的 $K$ 个选中专家的部分计算结果。
    - $\text{Output} \in \mathbb{R}^{N \times D}$ 是输出张量，存储聚合后的结果。
    - $N$ 是批次中的 Token 总数 (`num_tokens`)。
    - $K$ 是每个 Token 选中的专家数量 (`top_k`)。
    - $D$ 是隐藏层维度 (`hidden_size`)。
**主要功能包括：**
- 对输入张量的特定维度（通常是 `top_k` 维度）进行降维求和。
- 支持原位（In-place）或非原位写入输出张量（取决于调用方式，但在 C++ 层面通过 output 引用传递结果）。
- 针对 GPU 架构优化了内存访问模式，以处理大规模 MoE 模型的中间结果聚合。
### 参数说明
- **input** (torch.Tensor, 入参): 输入张量，通常包含来自各个专家的计算结果。形状通常为 `[num_tokens, top_k, hidden_size]`。
- **output** (torch.Tensor, 出参): 输出张量，用于存储求和后的结果。形状通常为 `[num_tokens, hidden_size]`。
### 返回值
无返回值，计算结果直接写入输出张量 output 中。
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上。
- `input` 和 `output` 的数据类型必须一致（如 float16, bfloat16, float32）。
- `input` 的总元素数量必须是 `output` 总元素数量的整数倍（倍数为 `top_k`）。
- `input` 的最后一维（`hidden_size`）必须与 `output` 的最后一维大小一致。
- 内存布局要求：输入输出张量建议是连续存储的。
### 调用示例
```python
import torch
import mcoplib._moe_C
# 配置参数
DEVICE = "cuda"
DTYPE = torch.float16
NUM_TOKENS = 16
HIDDEN_SIZE = 1024
TOP_K = 2
# 初始化环境
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 模拟来自 TOP_K 个专家的部分结果
# Shape: [NUM_TOKENS, TOP_K, HIDDEN_SIZE]
input_tensor = torch.randn(NUM_TOKENS, TOP_K, HIDDEN_SIZE, dtype=DTYPE)
# 准备输出张量
# Shape: [NUM_TOKENS, HIDDEN_SIZE]
output_tensor = torch.empty(NUM_TOKENS, HIDDEN_SIZE, dtype=DTYPE)
# ================= 算子执行 =================
print(f"Running moe_sum...")
print(f"Input shape: {input_tensor.shape}")
print(f"Output shape: {output_tensor.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
# 调用算子
torch.ops._moe_C.moe_sum(input_tensor, output_tensor)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
# 验证结果 (使用 PyTorch 原生操作进行对比)
expected = input_tensor.sum(dim=1)
diff = (output_tensor - expected).abs().max()
print(f"Max difference: {diff.item():.6f}")
```
## 95. moe_align_block_size
### 支持的产品型号
- Metax C500/C550
### 接口原型
```python
def moe_align_block_size(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    experts_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor
) -> None:
    pass
```
### 功能描述
`moe_align_block_size` 算子用于混合专家模型（MoE）推理预处理阶段。该算子主要负责对 Token 进行重排（Reordering）和对齐（Alignment），以便后续的计算核能够以块（Block）为单位高效处理每个专家的负载。
该算子根据输入的 `topk_ids`（每个 Token 选中的专家索引），统计每个专家的负载，计算并填充 `sorted_token_ids` 和 `experts_ids`，同时计算每个专家在经过块大小对齐后的 Token 数量信息。
- 核心逻辑：
    算子执行类似计数排序（Counting Sort）的操作：
    1. 统计（Count）：计算分配给每个专家 $e$ 的 Token 总数。
    2. 排序（Sort）：生成 `sorted_token_ids`，将分配给同一专家的 Token 索引在内存中连续存放。
    3. 对齐（Align）：根据输入的 `block_size`，计算每个专家所需的计算块数量及填充后的总 Token 数，结果存入 `num_tokens_post_pad`。
- 优化策略：
    算子内部根据 `num_experts` 和输入规模采用了不同的 CUDA 内核策略：
    - 小批次/少专家模式：当 `topk_ids` 元素少于 1024 且专家数少于 64 时，使用 `moe_align_block_size_small_batch_expert_kernel` 进行快速处理。
    - 特定专家数优化：针对 128 和 512 个专家的情况，分别使用了优化的内核路径（如 `opt_128_expert_kernel` 和两阶段的 `opt_sql_moe_align_block_size_kernel`）。
    - 通用模式：使用 `moe_align_block_size_kernel` 配合 `count_and_sort_expert_tokens_kernel` 进行通用的直方图统计和排序。
**主要功能包括：**
- 生成按专家分组的 Token 索引列表 (`sorted_token_ids`)。
- 生成对应的专家索引列表 (`experts_ids`)。
- 计算块对齐后的专家负载信息 (`num_tokens_post_pad`)，用于指导后续 MoE 计算算子（如 `moe_sum` 或 MLP 计算）的并行调度。
### 参数说明
- **topk_ids** (torch.Tensor, 入参): 形状为 `[num_tokens, top_k]` 或展平后的 `[total_ids]`，包含每个 Token 选中的专家 ID。数据类型通常为 `int32` 或 `int64`。
- **num_experts** (int, 入参): 模型的专家总数。
- **block_size** (int, 入参): 对齐的块大小，后续计算核通常以此大小为单位进行并行处理。
- **sorted_token_ids** (torch.Tensor, 出参): 排序后的 Token 索引张量，形状与 `topk_ids` 相同。存储了重排后的 Token ID，使得属于同一专家的 Token 连续。
- **experts_ids** (torch.Tensor, 出参): 排序后的专家索引张量，形状与 `topk_ids` 相同。存储了与 `sorted_token_ids` 对应的专家 ID。
- **num_tokens_post_pad** (torch.Tensor, 出参): 存储每个专家对齐后的 Token 计数或累积计数信息。形状通常为 `[num_experts + 1]` 或相关大小，取决于具体实现需求。
### 返回值
无返回值，计算结果直接写入 `sorted_token_ids`, `experts_ids`, `num_tokens_post_pad` 等输出张量中。
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上。
- `topk_ids`, `sorted_token_ids`, `experts_ids` 的元素总数必须一致。
- `num_experts` 必须与模型配置一致，且内部实现对专家数量有一定限制（如代码中 `padded_num_experts < 1024` 的检查）。
- `block_size` 应设置为正整数，通常为 CUDA 线程块大小或其倍数。
### 调用示例
```python
import torch
import mcoplib._moe_C
# 配置参数
DEVICE = "cuda"
NUM_TOKENS = 16
TOP_K = 2
NUM_EXPERTS = 8
BLOCK_SIZE = 32
# 初始化环境
torch.set_default_device(DEVICE)
torch.manual_seed(42) 
# 数据准备
topk_ids = torch.randint(0, NUM_EXPERTS, (NUM_TOKENS, TOP_K), dtype=torch.int32).flatten()
# 准备输出张量 (预留足够空间以防止 Padding 导致越界)
max_possible_size = NUM_TOKENS * TOP_K + (NUM_EXPERTS * BLOCK_SIZE)
sorted_token_ids = torch.empty((max_possible_size,), dtype=torch.int32)
experts_ids = torch.empty((max_possible_size,), dtype=torch.int32)
num_tokens_post_pad = torch.zeros(NUM_EXPERTS + 1, dtype=torch.int32)
# 算子执行
print(f"Running moe_align_block_size...")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._moe_C.moe_align_block_size(
    topk_ids,
    NUM_EXPERTS,
    BLOCK_SIZE,
    sorted_token_ids,
    experts_ids,
    num_tokens_post_pad
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
# 结果展示
total_valid_tokens = torch.sum(num_tokens_post_pad[:NUM_EXPERTS]).item()
print(f"Total Padded Tokens Count: {total_valid_tokens}")
print(f"Sorted Token IDs (First 64): {sorted_token_ids[:64]}")
print(f"Num tokens post pad: {num_tokens_post_pad[:NUM_EXPERTS]}")
```
## 96. moe_permute
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def moe_permute(
    input: torch.Tensor,
    topk_ids: torch.Tensor,
    token_expert_indices: torch.Tensor,
    expert_map: Optional[torch.Tensor],
    n_expert: int,
    n_local_expert: int,
    topk: int,
    align_block_size: Optional[int],
    permuted_input: torch.Tensor,
    expert_first_token_offset: torch.Tensor,
    inv_permuted_idx: torch.Tensor,
    permuted_idx: torch.Tensor,
    m_indices: torch.Tensor
) -> None:
    pass
```
### 功能描述
moe_permute 算子实现混合专家模型（MoE）中的令牌（Token）重排与分发功能。该算子是 MoE 层前向传播过程中的核心组件，用于将输入的 Token 根据其选定的专家（Expert）进行分组和重排，以便后续能够以连续内存块的形式高效地执行专家计算（Computation）。
此实现负责生成重排后的输入张量以及后续 moe_unpermute（反重排）所需的索引信息。它根据 topk_ids 确定的路由策略，将同一专家的 Token 聚集在一起，并计算每个专家的起始偏移量。
- 核心逻辑：
    算子根据输入 Token 的路由结果进行排序和重排。假设输入序列包含 $N$ 个 Token，每个 Token 选择 $K$ 个专家（即 topk），隐藏层维度为 $H$。
    $$
    \begin{aligned} X &\in \mathbb{R}^{N \times H} \\ \text{Indices} &= \text{argsort}(\text{topk\_ids}) \\ X_{\text{permuted}} &= \text{Gather}(X, \text{Indices}) \end{aligned}
    $$
    其中：
    - $X$ 是输入张量 (`input`)
    - $X_{\text{permuted}}$ 是重排后的张量 (`permuted_input`)，形状通常扩展为 $N \cdot K \times H$
    - $\text{Indices}$ 是用于重排的索引 (`permuted_idx`)
- 偏移量计算：
    为了支持变长输入的批量计算或块稀疏计算，算子生成 expert_first_token_offset 张量，指示每个专家在重排后张量中的起始位置。对于第 $e$ 个专家：
    $$
    \text{offset}[e] = \sum_{i=0}^{e-1} \text{count}(i)
    $$
    其中 $\text{count}(i)$ 是分配给第 $i$ 个专家的 Token 总数。
**主要功能包括：**
- Token 重排（Permutation）： 将输入 Token 根据目标专家 ID 进行物理重排，使其在内存中连续存放。
- 索引生成： 生成 `inv_permuted_idx` 用于计算完成后的结果还原（反重排），以及 `permuted_idx` 用于当前的重排操作。
- 专家偏移量统计： 计算 `expert_first_token_offset`，用于后续 GEMM 或 Attention 操作中定位每个专家的数据段。
- 支持 Top-K 路由： 支持每个 Token 路由到多个专家（$K \ge 1$），此时输入 Token 会在重排输出中被复制多次。
- 支持专家映射： 通过 `expert_map` 支持逻辑专家 ID 到物理专家 ID 的映射（常用于分布式/张量并行场景）。
### 参数说明
- **input** (torch.Tensor, 入参): 输入 Token 的隐藏状态，形状为 `[n_token, hidden]`
- **topk_ids** (torch.Tensor, 入参): 每个 Token 选中的专家索引，形状为 `[n_token, topk]`
- **token_expert_indices** (torch.Tensor, 入参): Token 到专家的辅助索引，用于排序辅助，形状通常与 input 关联
- **expert_map** (Optional[torch.Tensor], 入参): 专家 ID 映射表，用于分布式场景下的 ID 转换，可选参数
- **n_expert** (int, 入参): 全局专家的总数量
- **n_local_expert** (int, 入参): 当前设备上的局部专家数量
- **topk** (int, 入参): 每个 Token 选择的专家数量
- **align_block_size** (Optional[int], 入参): 内存对齐块大小，用于优化内存访问，可选参数
- **permuted_input** (torch.Tensor, 出参): 重排后的输入张量，形状为 `[n_token * topk, hidden]`，存储按专家分组后的 Token
- **expert_first_token_offset** (torch.Tensor, 出参): 每个专家的起始 Token 偏移量，形状为 `[n_local_expert + 1]`
- **inv_permuted_idx** (torch.Tensor, 出参): 反重排索引，用于后续恢复顺序，形状为 `[n_token, topk]`
- **permuted_idx** (torch.Tensor, 出参): 重排使用的索引，形状为 `[n_token * topk]`
- **m_indices** (torch.Tensor, 出参): 辅助索引张量，通常用于稀疏矩阵乘法或其他硬件特定优化
### 返回值
无返回值，计算结果直接写入输出张量 `permuted_input`, `expert_first_token_offset`, `inv_permuted_idx`, `permuted_idx`, `m_indices` 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- `permuted_input` 的第一维必须等于 `n_token * topk`
- `expert_first_token_offset` 的大小必须为 `n_local_expert + 1`
- `topk_ids` 中的索引值必须在 `[0, n_expert)` 范围内
- 若提供 `align_block_size`，则相关维度需满足对齐要求
- `input` 和 `permuted_input` 的 hidden 维度必须一致
- 支持的数据类型：float16, bfloat16, float32
### 调用示例
```Python
import torch
import mcoplib._moe_C
# 配置参数
DEVICE = "cuda"
DTYPE = torch.bfloat16
N_TOKEN = 1024
HIDDEN_SIZE = 4096
N_EXPERT = 8
N_LOCAL_EXPERT = 8
TOPK = 2
# 初始化环境
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建输入 Tensor
input_tensor = torch.randn(N_TOKEN, HIDDEN_SIZE, dtype=DTYPE)
# 2. 模拟 TopK 路由结果 (随机选择专家)
topk_ids = torch.randint(0, N_EXPERT, (N_TOKEN, TOPK), dtype=torch.int32)
# 对 topk_ids 进行排序以模拟真实的路由输出
topk_ids, _ = torch.sort(topk_ids, dim=-1)
# 3. 构造辅助 Tensor
token_expert_indices = torch.empty((N_TOKEN, TOPK), dtype=torch.int32) # 具体数值视上游逻辑而定
expert_map = None # 可选
align_block_size = None
# 4. 预分配输出 Tensor
# 重排后的输入，大小为 n_token * topk
permuted_input = torch.empty((N_TOKEN * TOPK, HIDDEN_SIZE), dtype=DTYPE)
# 专家偏移量表
expert_first_token_offset = torch.empty(N_LOCAL_EXPERT + 1, dtype=torch.long)
# 反向索引
inv_permuted_idx = torch.empty((N_TOKEN, TOPK), dtype=torch.int32)
# 正向索引
permuted_idx = torch.empty(N_TOKEN * TOPK, dtype=torch.int32)
# 辅助索引
m_indices = torch.empty(N_TOKEN * TOPK, dtype=torch.int32) # 大小视具体实现需求
# ================= 算子执行 =================
print(f"Running moe_permute...")
print(f"Input: {input_tensor.shape}, TopK: {TOPK}, Experts: {N_EXPERT}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._moe_C.moe_permute(
    input_tensor,
    topk_ids,
    token_expert_indices,
    expert_map,
    N_EXPERT,
    N_LOCAL_EXPERT,
    TOPK,
    align_block_size,
    permuted_input,
    expert_first_token_offset,
    inv_permuted_idx,
    permuted_idx,
    m_indices
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Permuted Input Shape: {permuted_input.shape}")
print(f"Expert Offsets: {expert_first_token_offset}")
```
## 97. moe_unpermute
### 支持的产品型号
- Metax C500/C550
### 接口原型
```C++
def moe_unpermute(
    permuted_hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    inv_permuted_idx: torch.Tensor,
    expert_first_token_offset: Optional[torch.Tensor],
    topk: int,
    hidden_states: torch.Tensor
) -> None:
    pass
```
### 功能描述
moe_unpermute 算子实现混合专家模型（MoE）中的令牌（Token）反重排与结果聚合功能。该算子通常位于 MoE 层专家计算（Computation）之后，是 moe_permute 的逆操作。它用于将经过不同专家处理后的分散数据还原回原始的 Token 序列顺序，并根据路由权重进行加权合并。
此实现利用 inv_permuted_idx（反向索引）将重排后的输出张量中的行映射回原始 Token 的位置。同时，算子结合 topk_weights（路由权重）完成最终的输出聚合，支持 Top-K 路由机制下的加权求和。
- 计算公式：
    反重排与加权聚合公式：
    $$
    Y_{\text{out}}[i, :] = \sum_{k=0}^{K-1} W[i, k] \cdot Y_{\text{in}}[I[i, k], :]
    $$
    其中：
    - $Y_{\text{out}} \in \mathbb{R}^{N \times H}$ 是输出的隐藏状态 (`hidden_states`)
    - $Y_{\text{in}} \in \mathbb{R}^{(N \cdot K) \times H}$ 是专家计算后的重排张量 (`permuted_hidden_states`)
    - $W \in \mathbb{R}^{N \times K}$ 是归一化的路由权重 (`topk_weights`)
    - $I \in \mathbb{Z}^{N \times K}$ 是反向索引 (`inv_permuted_idx`)
    - $N$ 是 Token 总数 (`n_token`)
    - $H$ 是隐藏层维度 (`hidden`)
    - $K$ 是每个 Token 选择的专家数 (`topk`)
- 还原机制：
    在 MoE 前向传播中，Token 被重排（Permute）以连续地输入到各个专家。专家计算完成后，数据顺序是打乱的。moe_unpermute 通过查找 inv_permuted_idx 确定每个 Token 在 permuted_hidden_states 中的物理位置，将其取出并乘以对应的权重，最后累加到输出张量 hidden_states 的对应行中。
**主要功能包括：**
- Token 反重排（Un-permutation）： 将物理上分散在不同专家输出块中的数据，按照原始 batch 和 sequence 的顺序还原。
- 加权聚合（Weighted Reduction）： 根据路由门控网络（Gating Network）输出的权重，对同一 Token 经过不同专家处理的结果进行加权求和。
- 支持 Top-K 聚合： 处理 $K \ge 1$ 的情况，能够正确合并一个 Token 被路由到多个专家的计算结果。
- 兼容性设计： 接口预留了 `expert_first_token_offset` 参数，可用于辅助定位或校验，增强了与 `moe_permute` 输出的对应性。
### 参数说明
- **permuted_hidden_states** (torch.Tensor, 入参): 专家计算后的输出张量，形状为 `[n_token * topk, hidden]`
- **topk_weights** (torch.Tensor, 入参): 每个 Token 对应的专家权重（通常经过 Softmax），形状为 `[n_token, topk]`
- **inv_permuted_idx** (torch.Tensor, 入参): 反重排索引，由 `moe_permute` 生成，形状为 `[n_token, topk]`
- **expert_first_token_offset** (Optional[torch.Tensor], 入参): 每个专家的起始 Token 偏移量，可选参数，形状为 `[n_local_expert + 1]`
- **topk** (int, 入参): 每个 Token 选择的专家数量
- **hidden_states** (torch.Tensor, 出参): 最终输出的隐藏状态张量，形状为 `[n_token, hidden]`
### 返回值
无返回值，计算结果直接写入输出张量 `hidden_states` 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- `permuted_hidden_states` 的第一维必须等于 `n_token * topk`
- `topk_weights` 和 `inv_permuted_idx` 的维度必须匹配
- `hidden_states` 需要预先分配内存，且形状必须为 `[n_token, hidden]`
- `inv_permuted_idx` 中的索引值必须在 valid 范围内 `[0, n_token * topk)`
- 支持的数据类型：float16, bfloat16, float32
### 调用示例
```Python
import torch
import mcoplib._moe_C
# 配置参数
DEVICE = "cuda"
DTYPE = torch.bfloat16
N_TOKEN = 1024
HIDDEN_SIZE = 4096
TOPK = 2
N_LOCAL_EXPERT = 8
# 初始化环境
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 模拟专家计算后的输出 (n_token * topk, hidden)
permuted_hidden_states = torch.randn(N_TOKEN * TOPK, HIDDEN_SIZE, dtype=DTYPE)
# 2. 模拟路由权重 (n_token, topk)，归一化
topk_weights = torch.rand(N_TOKEN, TOPK, dtype=DTYPE)
topk_weights = torch.softmax(topk_weights, dim=-1)
# 3. 模拟反向索引 (通常来自 moe_permute 的输出)
# 这里简单生成随机索引用于演示，实际应使用 moe_permute 的 inv_permuted_idx
inv_permuted_idx = torch.randperm(N_TOKEN * TOPK, dtype=torch.int32).reshape(N_TOKEN, TOPK)
# 4. 可选参数
expert_first_token_offset = torch.zeros(N_LOCAL_EXPERT + 1, dtype=torch.long) # 或 None
# 5. 预分配输出 Tensor
hidden_states = torch.empty((N_TOKEN, HIDDEN_SIZE), dtype=DTYPE)
# ================= 算子执行 =================
print(f"Running moe_unpermute...")
print(f"Permuted Input: {permuted_hidden_states.shape}, Weights: {topk_weights.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._moe_C.moe_unpermute(
    permuted_hidden_states,
    topk_weights,
    inv_permuted_idx,
    expert_first_token_offset,
    TOPK,
    hidden_states
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Shape: {hidden_states.shape}")
print(f"Output Mean: {hidden_states.mean().item():.4f}")
```
## 99. shuffle_rows
### 支持的产品型号
- Metax C500/C550
### 接口原型
```Python
def shuffle_rows(
    input_tensor: torch.Tensor,
    dst2src_map: torch.Tensor,
    output_tensor: torch.Tensor
) -> None:
    pass
```
### 功能描述
shuffle_rows 算子实现基于行索引映射的张量行重排（Row Shuffling）功能。该算子通常用于需要打乱或重新组织数据顺序的场景，例如在 MoE 模型中根据特定的调度策略重新排列 Token，或者在数据预处理阶段进行数据的随机化处理。
此实现依据 dst2src_map（Destination-to-Source Map）定义的映射关系，将输入张量 input_tensor 中的行复制到输出张量 output_tensor 的指定位置。它本质上执行了一个沿第 0 维度的 Gather 操作，但针对整行数据进行了优化。
- 计算公式：
    行重排计算逻辑如下：
    $$
    Y[i, :] = X[\text{map}[i], :]
    $$
    其中：
    - $X \in \mathbb{R}^{N \times H}$ 是输入张量 (`input_tensor`)
    - $Y \in \mathbb{R}^{M \times H}$ 是输出张量 (`output_tensor`)
    - $\text{map} \in \mathbb{Z}^{M}$ 是目标到源的索引映射 (`dst2src_map`)
    - $i$ 表示输出张量的行索引，范围为 $[0, M-1]$
    - $:$ 表示该行的所有列（隐藏层维度数据）
**主要功能包括：**
- 行级重排： 根据提供的索引映射，高效地重新排列输入张量的行顺序。
- 支持非原位操作： 结果写入独立的输出张量，保持输入张量不变。
- 支持任意映射： `dst2src_map` 可以包含重复索引（实现复制）或忽略某些索引（实现下采样），只要索引值在输入张量的有效行范围内。
### 参数说明
- **input_tensor** (torch.Tensor, 入参): 输入数据张量，形状为 `[num_rows, hidden_size]`，包含需要重排的原始数据
- **dst2src_map** (torch.Tensor, 入参): 目标到源的索引映射张量，形状为 `[num_out_rows]`，指定输出张量的每一行应取自输入张量的哪一行
- **output_tensor** (torch.Tensor, 出参): 输出数据张量，形状为 `[num_out_rows, hidden_size]`，用于存储重排后的数据
### 返回值
无返回值，计算结果直接写入输出张量 `output_tensor` 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- `input_tensor` 和 `output_tensor` 的 hidden_size（第 1 维）必须一致
- `dst2src_map` 的大小（第 0 维）必须与 `output_tensor` 的行数（第 0 维）一致
- `dst2src_map` 中的索引值必须在 `[0, input_tensor.size (0))` 范围内
- 支持的数据类型：float16, bfloat16, float32
### 调用示例
```Python
import torch
import mcoplib._moe_C
# 配置参数
DEVICE = "cuda"
DTYPE = torch.bfloat16
NUM_ROWS = 1024
HIDDEN_SIZE = 4096
# 初始化环境
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 创建输入 Tensor
input_tensor = torch.randn(NUM_ROWS, HIDDEN_SIZE, dtype=DTYPE)
# 2. 创建映射 Map (Dst2Src)
# 示例：随机打乱行顺序
dst2src_map = torch.randperm(NUM_ROWS, dtype=torch.int32)
# 3. 预分配输出 Tensor
output_tensor = torch.empty((NUM_ROWS, HIDDEN_SIZE), dtype=DTYPE)
# ================= 算子执行 =================
print(f"Running shuffle_rows...")
print(f"Input: {input_tensor.shape}, Map: {dst2src_map.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._moe_C.shuffle_rows(
    input_tensor,
    dst2src_map,
    output_tensor
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Shape: {output_tensor.shape}")
```
## 100. fused_moe_kernel
### 支持的产品型号
- Metax C500/C550
### 接口原型
```Python
def fused_moe_kernel(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    tileConfig: int
) -> None:
    pass
```
### 功能描述
fused_moe_kernel 算子实现融合的混合专家模型（MoE）矩阵乘法运算。该算子通过调用底层的 mcblasFusedMoe 接口，高效地执行 MoE 层中的核心计算任务。它利用预先排序的 Token 索引（sorted_token_ids）将输入数据动态分发到对应的专家进行计算，并支持将路由权重融合到计算过程中。
此实现专为 GPU 优化，能够处理专家负载不均衡的情况。它不显式地进行数据的物理重排（Permute），而是通过间接索引访问输入 A，计算后直接将结果写入输出 C。根据代码逻辑，该算子支持计算每个 Token 对应各个选中专家的独立输出（非规约结果）。
- 计算公式：
    对于输入 Token $i$ 和其选中的第 $k$ 个专家（$0 \le k < \text{top\_k}$），假设该专家的全局索引为 $E_{i, k}$，权重为 $w_{i, k}$：
    $$
    C[i, k, :] = \left ( A[i, :] \cdot B[E_{i, k}, :, :]^T \right) \cdot \alpha
    $$
    其中：
    - $A$ 是输入张量 (`A`)
    - $B$ 是所有专家的权重库 (`B`)
    - $C$ 是输出张量 (`C`)
    - $\alpha = w_{i, k}$ 如果 `mul_routed_weight` 为 True，否则 $\alpha = 1$
- 核心逻辑：
    - 间接访问与分组 GEMM： 利用 `sorted_token_ids`（通常由 `topk_ids` 展平后排序得到）将归属于同一专家的计算任务聚集，通过底层库执行高效的批量矩阵乘法。
    - 权重融合： 如果启用 `mul_routed_weight`，则在 GEMM 计算后立即应用 Softmax 归一化后的路由权重 `topk_weights`，减少内存读写开销。
**主要功能包括：**
- 融合 MoE GEMM： 执行 $A \times B \rightarrow C$ 的矩阵乘法，专门针对 MoE 的稀疏访问模式优化。
- 权重应用： 可选地将路由权重乘法融合在核函数中。
- 动态调度： 通过 `expert_ids` 和 `num_tokens_post_padded` 处理不同专家的处理长度。
- 混合精度支持： 根据输入张量 `A` 的数据类型（BFloat16 或 Float16）自动选择计算精度。
### 参数说明
- **A** (torch.Tensor, 入参): 输入隐藏状态张量，形状为 `[num_tokens, hidden_size]`
- **B** (torch.Tensor, 入参): 专家权重张量，形状为 `[num_experts, intermediate_size, hidden_size]`
- **C** (torch.Tensor, 出参): 输出张量，形状通常为 `[num_tokens, top_k, intermediate_size]`。注意算子内部会访问其第 3 维 stride，因此必须至少为 3 维张量
- **topk_weights** (torch.Tensor, 入参): 路由权重，形状为 `[num_tokens, top_k]`
- **topk_ids** (torch.Tensor, 入参): 路由索引，形状为 `[num_tokens, top_k]`
- **sorted_token_ids** (torch.Tensor, 入参): 展平并排序后的 Token 索引，形状为 `[num_tokens * top_k]`
- **expert_ids** (torch.Tensor, 入参): 排序后的专家 ID 列表，用于内核调度
- **num_tokens_post_padded** (torch.Tensor, 入参): 每个专家处理的 Token 数量（包含填充），用于分块
- **mul_routed_weight** (bool, 入参): 是否在结果中乘以路由权重
- **top_k** (int, 入参): 每个 Token 选择的专家数量
- **tileConfig** (int, 入参): 硬件分块配置参数
### 返回值
无返回值，计算结果直接写入输出张量 `C` 中
### 约束与调用
- 所有输入张量必须位于 CUDA 设备上
- `topk_weights` 的 stride (1) 必须为 1
- `sorted_token_ids` 的 stride (0) 必须为 1
- `C` 张量必须是 3 维的，因为底层实现会访问 `C.stride (2)`，否则会触发 "Dimension out of range" 错误
- `B` 张量的布局应为 `[num_experts, intermediate_size, hidden_size]`，且 `hidden_size` 对应 dim 2
- 支持的数据类型：`torch.bfloat16`, `torch.float16`（通过 `A.dtype` 判定）
### 调用示例
```Python
import torch
import mcoplib._moe_C
# 配置参数
DEVICE = "cuda"
DTYPE = torch.bfloat16
NUM_TOKENS = 128
HIDDEN_SIZE = 1024
INTERMEDIATE_SIZE = 4096
NUM_EXPERTS = 8
TOP_K = 2
# 初始化环境
torch.set_default_device(DEVICE)
# ================= 数据准备 =================
# 1. 输入数据
A = torch.randn(NUM_TOKENS, HIDDEN_SIZE, dtype=DTYPE)
# B: [Experts, Intermediate, Hidden]
B = torch.randn(NUM_EXPERTS, INTERMEDIATE_SIZE, HIDDEN_SIZE, dtype=DTYPE)
# C: [Tokens, TopK, Intermediate] - 必须是 3D
C = torch.empty(NUM_TOKENS, TOP_K, INTERMEDIATE_SIZE, dtype=DTYPE)
# 2. 路由信息
topk_weights = torch.rand(NUM_TOKENS, TOP_K, dtype=torch.float32)
topk_ids = torch.randint(0, NUM_EXPERTS, (NUM_TOKENS, TOP_K), dtype=torch.int32)
# 3. 辅助索引构造 (通常由 argsort 生成)
# 将 topk_ids 展平并获取排序索引
flatten_ids = topk_ids.view(-1)
sorted_token_ids = torch.argsort(flatten_ids).to(torch.int32)
# 专家 ID 列表 (排序后)
expert_ids = torch.argsort(flatten_ids[sorted_token_ids]).unique_consecutive()[0].to(torch.int32)
# 如果 expert_ids 长度不足 NUM_EXPERTS，需根据实际情况填充，此处简化演示
# 模拟每个专家的 Token 计数
num_tokens_post_padded = torch.zeros(NUM_EXPERTS, dtype=torch.int32)
unique, counts = torch.unique(flatten_ids, return_counts=True)
num_tokens_post_padded[unique.long()] = counts.int()
# 其他参数
mul_routed_weight = True
tile_config = 0
# ================= 算子执行 =================
print(f"Running fused_moe_kernel...")
print(f"A: {A.shape}, B: {B.shape}, C: {C.shape}")
if torch.cuda.is_available():
    torch.cuda.synchronize()
torch.ops._moe_C.fused_moe_kernel(
    A,
    B,
    C,
    topk_weights,
    topk_ids,
    sorted_token_ids,
    expert_ids,
    num_tokens_post_padded,
    mul_routed_weight,
    TOP_K,
    tile_config
)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print("执行成功。")
print(f"Output Mean: {C.mean().item():.4f}")
```
## 101. lmdeploy_rotary_embedding
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
def lmdeploy_rotary_embedding(
    torch::Tensor& positions,
    torch::Tensor& query,
    torch::Tensor& key,
    int64_t head_size,
    torch::Tensor& cos,
    torch::Tensor& sin,
    bool is_neox
) -> None
```
### 功能描述
lmdeploy_rotary_embedding 算子实现了旋转位置编码（Rotary Embedding）功能，用于将序列位置信息编码到 Transformer 模型的查询（query）和键（key）张量中。通过利用余弦（cos）和正弦（sin）函数对向量进行旋转操作，使模型能够感知序列中元素的位置关系，增强对长序列的建模能力。
- 计算公式：
  首先预计算旋转角度对应的余弦/正弦值（缓存于 cos/sin 张量）：
  $$
  \theta_{m,i} = m \cdot 10000^{-2 \cdot (i//2)/d}
  $$
  $$
  \cos_{\text{cache}}[m, i] = \cos(\theta_{m,i}), \quad \sin_{\text{cache}}[m, i] = \sin(\theta_{m,i})
  $$
  对查询张量$Q$或键张量$K$的头内维度对执行旋转操作（由 is_neox 控制维度对索引）：
  1. 当$\text{is\_neox} = \text{false}$（标准 RoPE）：
     头内维度对索引为 $i_1 = 2i + 1, \ i_2 = i$（$0 \leq i < d/2$）
  2. 当$\text{is\_neox} = \text{true}$（GPT-NeoX 风格 RoPE）：
     头内维度对索引为 $i_1 = i, \ i_2 = i + d/2$（$0 \leq i < d/2$）
     对于$Q$（或$K$）中位置$m$、头内维度对$(i_1, i_2)$的元素 $x = Q_{b,s,h,i_2}$（或$K_{b,s,h_k,i_2}$）、$y = Q_{b,s,h,i_1}$（或$K_{b,s,h_k,i_1}$），旋转后结果为：
  $$
  Q'_{b,s,h,i_1} = x \cdot \cos_{\text{cache}}[m, i] - y \cdot \sin_{\text{cache}}[m, i]
  $$
  $$
  Q'_{b,s,h,i_2} = y \cdot \cos_{\text{cache}}[m, i] + x \cdot \sin_{\text{cache}}[m, i]
  $$
  对于 GQA 配置（分组查询注意力），键值头数满足：
  $$
  H_k = \frac{H}{G}
  $$
  其中：
  - $m = \text{positions}[t]$：第$t$个 token 的位置索引
  - $d = \text{head_size}$：注意力头的维度
  - $Q \in \mathbb{R}^{B \times S \times H \times d}$：查询张量（$B$=batch size，$S$=序列长度，$H$=查询头数）
  - $K \in \mathbb{R}^{B \times S \times H_k \times d}$：键张量（$H_k$=键值头数）
  - $\cos_{\text{cache}}, \sin_{\text{cache}} \in \mathbb{R}^{M \times d}$：预计算的余弦/正弦缓存（$M$为最大位置数）
  - $G$：GQA 的组数
### 参数说明
- **positions** (torch::Tensor, 入参): 序列位置张量，存储每个元素的位置索引，用于确定旋转编码的偏移量
- **query** (torch::Tensor, 入参/出参): 查询张量，将被应用旋转位置编码，计算后结果覆盖原张量
- **key** (torch::Tensor, 入参/出参): 键张量，将被应用旋转位置编码，计算后结果覆盖原张量
- **head_size** (int64_t, 入参): 注意力头的维度大小，用于确定旋转编码的计算范围
- **cos** (torch::Tensor, 入参): 余弦值缓存张量，存储预计算的旋转编码余弦值，形状与位置和头维度匹配
- **sin** (torch::Tensor, 入参): 正弦值缓存张量，存储预计算的旋转编码正弦值，形状与位置和头维度匹配
- **is_neox** (bool, 入参): 标志位，指示是否使用类似 GPT-NeoX 的旋转编码实现方式
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- 头维度（head_size）需与 cos、sin 缓存张量的维度匹配
- positions 的取值范围需在 cos、sin 缓存张量的有效索引范围内
- 支持的数据类型：float16、bfloat16、float32
- 旋转维度（rot_dim）不得超过 head_size
### 调用示例
```python

```
## 102. fused_mla_RMS_rotary_emb
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
int64_t fused_mla_RMS_rotary_emb(
    torch::Tensor& q,                
    torch::Tensor& latent_cache,     
    torch::Tensor& cos_sin_cache,      
    torch::Tensor& positions,       
    torch::Tensor& norm_weight,      
    torch::Tensor& kv_a,              
    int64_t q_len,                     
    int64_t num_local_heads,         
    int64_t kv_lora_rank,           
    int64_t qk_rope_head_dim,         
    int64_t qk_nope_head_dim           
);
```
### 功能描述
融合多项操作：对输入张量`q`执行旋转位置编码（rotary_emb），对`latent_cache`执行 RMS 归一化，更新`latent_cache`与`kv_a`，最后再对`latent_cache`执行旋转位置编码。
- 计算公式：
  $$
  \begin{align*}
  &\text{latent\_cache}_{norm} = \text{norm\_weight} \odot \frac{\text{latent\_cache}_{:,0:kv\_lora\_rank}}{\sqrt{\frac{1}{\text{kv\_lora\_rank}} \sum_{i=0}^{\text{kv\_lora\_rank}-1} \text{latent\_cache}_{:,i}^2 + \epsilon}} \\
  &\text{q}_{rope} = \text{RoPE}(\text{q}_{:,:,\text{qk\_nope\_head\_dim}:}, \cos\_\sin\_\text{cache}, \text{positions}) \\
  &\text{latent\_cache}_{update} = [\text{latent\_cache}_{norm} + \text{kv}_a, \text{latent\_cache}_{:,\text{kv\_lora\_rank}:}] \\
  &\text{latent\_cache}_{final} = \text{RoPE}(\text{latent\_cache}_{update}, \cos\_\sin\_\text{cache}, \text{positions})
  \end{align*}
  $$
  其中：
  - $\text{latent\_cache} \in \mathbb{R}^{q\_len \times (\text{kv\_lora\_rank} + \text{qk\_rope\_head\_dim})}$ 是缓存张量，dtype=bf16
  - $\text{norm\_weight} \in \mathbb{R}^{\text{kv\_lora\_rank}}$ 是 RMS 归一化权重，dtype=bf16
  - $\text{q} \in \mathbb{R}^{q\_len \times \text{num\_local\_heads} \times (\text{qk\_nope\_head\_dim} + \text{qk\_rope\_head\_dim})}$ 是查询张量，dtype=bf16
  - $\text{kv}_a \in \mathbb{R}^{q\_len \times \text{kv\_lora\_rank}}$ 是待更新张量，dtype=bf16
  - $\cos\_\sin\_\text{cache} \in \mathbb{R}^{\text{max} \times \text{qk\_rope\_head\_dim}}$ 是 RoPE 的 cos/sin 缓存，dtype=float
  - $\text{positions} \in \mathbb{Z}^{bs}$ 是位置索引张量，dtype=int64
  - $\text{RoPE}(\cdot)$ 是旋转位置编码函数，定义为：
    $$
    \begin{cases}
    x_{rot,i} = x_i \cdot \cos(\theta_{pos,i}) - x_{i+\frac{d}{2}} \cdot \sin(\theta_{pos,i}) \\
    x_{rot,i+\frac{d}{2}} = x_i \cdot \sin(\theta_{pos,i}) + x_{i+\frac{d}{2}} \cdot \cos(\theta_{pos,i})
    \end{cases}
    $$
    其中$d=\text{qk\_rope\_head\_dim}$，$\theta_{pos,i} = \cos\_\sin\_\text{cache}[\text{positions}[b],i]$（$b$为 batch 索引）
  - $\epsilon$ 是 RMS 归一化的数值稳定性参数（默认极小正值）
  - $q\_len$ 是序列长度，$\text{num\_local\_heads}$ 是本地注意力头数，$\text{kv\_lora\_rank}$ 是 LoRA 秩，$\text{qk\_rope\_head\_dim}$ 是启用 RoPE 的头维度，$\text{qk\_nope\_head\_dim}$ 是不启用 RoPE 的头维度
  - $\odot$ 表示逐元素乘法，$[:,a:b]$ 表示张量沿第二维度取$a$到$b$的切片，$+$ 表示逐元素加法
### 参数说明
- **q** (torch.Tensor, 入参): 输入张量，用于旋转位置编码计算，维度需匹配`q_len`、`num_local_heads`等参数
- **latent_cache** (torch.Tensor, 入参/出参): 缓存张量，会被 RMS 归一化更新，后续需执行旋转位置编码
- **cos_sin_cache** (torch.Tensor, 入参): 旋转位置编码的 cos/sin 预缓存张量，数据类型为 float
- **positions** (torch.Tensor, 入参): 位置索引张量，用于匹配`cos_sin_cache`的对应位置
- **norm_weight** (torch.Tensor, 入参): RMS 归一化的权重张量，维度为`kv_lora_rank`
- **kv_a** (torch.Tensor, 入参/出参): 需更新的张量，维度为`[q_len, kv_lora_rank]`
- **q_len** (int64_t, 入参): `q`、`latent_cache`、`kv_a`的第 0 维度长度
- **num_local_heads** (int64_t, 入参): `q`的第 1 维度长度（本地头数）
- **kv_lora_rank** (int64_t, 入参): LoRA 秩，对应`latent_cache`第 1 维度的部分长度
- **qk_rope_head_dim** (int64_t, 入参): 启用旋转编码的头维度，对应`q`第 2 维度的部分长度
- **qk_nope_head_dim** (int64_t, 入参): 不启用旋转编码的头维度，对应`q`第 2 维度的部分长度
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- 各张量形状需满足代码中`TORCH_CHECK`的校验规则（如`q.size (0) == q_len`、`latent_cache.size (1) == kv_lora_rank + qk_rope_head_dim`等）
- 支持的数据类型：bf16（`q`/`latent_cache`/`norm_weight`/`kv_a`）、float（`cos_sin_cache`）、int64（`positions`）
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
# 设置设备
device = "cuda"
# 定义核心参数
q_len = 16             
num_local_heads = 128  
kv_lora_rank = 512     
qk_rope_head_dim = 64   
qk_nope_head_dim = 128   
bs = 8                   
max_cos_sin_len = 2048   
# 构造输入张量
q = torch.randn(
    q_len, num_local_heads, qk_nope_head_dim + qk_rope_head_dim,
    dtype=torch.bfloat16, device=device
)
latent_cache = torch.randn(
    q_len, kv_lora_rank + qk_rope_head_dim,
    dtype=torch.bfloat16, device=device
)
cos_sin_cache = torch.randn(
    max_cos_sin_len, qk_rope_head_dim,
    dtype=torch.float32, device=device 
)
positions = torch.randint(0, max_cos_sin_len, (q_len,), dtype=torch.int64, device=device)
norm_weight = torch.randn(kv_lora_rank, dtype=torch.bfloat16, device=device)
kv_a = torch.randn(q_len, kv_lora_rank, dtype=torch.bfloat16, device=device)
# 调用fused_mla_RMS_rotary_emb算子
ret_code = torch.ops.sgl_kernel.fused_mla_RMS_rotary_emb(
    q=q,
    latent_cache=latent_cache,
    cos_sin_cache=cos_sin_cache,
    positions=positions,
    norm_weight=norm_weight,
    kv_a=kv_a,
    q_len=q_len,
    num_local_heads=num_local_heads,
    kv_lora_rank=kv_lora_rank,
    qk_rope_head_dim=qk_rope_head_dim,
    qk_nope_head_dim=qk_nope_head_dim
)
# 输出调用结果
print("fused_mla_RMS_rotary_emb computation completed")
print(f"Return code: {ret_code}")
print(f"Updated latent_cache shape: {latent_cache.shape}")
print(f"Updated kv_a shape: {kv_a.shape}")
```
---
## 103. fused_mla_normal_kv_element_wise
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
int64_t fused_mla_normal_kv_element_wise(
    torch::Tensor& kv,                
    torch::Tensor& latent_cache,       
    torch::Tensor& k,                  
    torch::Tensor& v,                  
    int64_t q_len,                    
    int64_t num_local_heads,           
    int64_t kv_lora_rank,             
    int64_t qk_nope_head_dim,         
    int64_t qk_rope_head_dim,          
    int64_t v_head_dim              
);
```
### 功能描述
在 prefill 阶段完成融合操作：包含数据拷贝、张量维度变换及逐元素运算，用于处理`kv`、`latent_cache`、`k`、`v`之间的数值交互逻辑。
- 计算公式：
  $$
  \begin{align*}
  &\text{kv}_{reshape} = \text{reshape}(\text{kv}, [\text{bs}, \text{num\_local\_heads}, \text{qk\_nope\_head\_dim} + \text{v\_head\_dim}]) \\
  &\text{kv}_{k\_part} = \text{kv}_{reshape}[:,:,0:\text{qk\_nope\_head\_dim}] \\
  &\text{kv}_{v\_part} = \text{kv}_{reshape}[:,:,\text{qk\_nope\_head\_dim}:] \\
  &\text{kv}_{final} = \text{concat}([\text{kv}_{k\_part} + \text{latent\_cache}_{:,\text{kv\_lora\_rank}:}, \text{kv}_{v\_part} \odot \text{k}_{:,:,\text{qk\_rope\_head\_dim}:}], 2) \\
  &\text{kv} = \text{reshape}(\text{kv}_{final}, [\text{bs}, \text{num\_local\_heads} \times (\text{qk\_nope\_head\_dim} + \text{v\_head\_dim})])
  \end{align*}
  $$
  其中：
  - $\text{kv} \in \mathbb{R}^{\text{bs} \times (\text{num\_local\_heads} \times (\text{qk\_nope\_head\_dim} + \text{v\_head\_dim}))}$ 是输出张量，dtype=bf16
  - $\text{latent\_cache} \in \mathbb{R}^{q\_len \times (\text{kv\_lora\_rank} + \text{qk\_rope\_head\_dim})}$ 是缓存张量，dtype=bf16
  - $\text{k} \in \mathbb{R}^{\text{bs} \times \text{num\_local\_heads} \times (\text{qk\_nope\_head\_dim} + \text{qk\_rope\_head\_dim})}$ 是键张量，dtype=bf16
  - $\text{v} \in \mathbb{R}^{\text{bs} \times \text{num\_local\_heads} \times \text{v\_head\_dim}}$ 是值张量，dtype=bf16
  - $\text{reshape}(\cdot, [d_1, d_2,...])$ 表示张量维度重塑操作
  - $\text{concat}([T_1, T_2], dim)$ 表示沿$dim$维度拼接张量$T_1$和$T_2$
  - $\text{bs}$ 是 batch 大小，$\text{num\_local\_heads}$ 是本地注意力头数，$\text{kv\_lora\_rank}$ 是 LoRA 秩，$\text{qk\_rope\_head\_dim}$ 是启用 RoPE 的头维度，$\text{qk\_nope\_head\_dim}$ 是不启用 RoPE 的头维度，$\text{v\_head\_dim}$ 是值头维度
  - $\odot$ 表示逐元素乘法，$+$ 表示逐元素加法，$[:, a: b]$ 表示张量沿指定维度取$a$到$b$的切片
  - $q\_len$ 是 latent_cache 的序列长度维度，与 prefill 阶段的序列长度匹配
### 参数说明
- **kv** (torch.Tensor, 入参/出参): 输出张量，存储处理后的结果，维度为`[bs, num_local_heads * (qk_nope_head_dim + v_head_dim)]`
- **latent_cache** (torch.Tensor, 入参): 缓存张量，提供运算所需的输入数据
- **k** (torch.Tensor, 入参): 输入张量，维度为`[bs, num_local_heads, qk_nope_head_dim + qk_rope_head_dim]`
- **v** (torch.Tensor, 入参): 输入张量，维度为`[bs, num_local_heads, v_head_dim]`
- **q_len** (int64_t, 入参): `latent_cache`的第 0 维度长度
- **num_local_heads** (int64_t, 入参): 本地头数（`k`、`v`的第 1 维度长度）
- **kv_lora_rank** (int64_t, 入参): LoRA 秩（`latent_cache`第 1 维度的部分长度）
- **qk_nope_head_dim** (int64_t, 入参): 不启用旋转编码的头维度（`k`第 2 维度的部分长度）
- **qk_rope_head_dim** (int64_t, 入参): 启用旋转编码的头维度（`k`第 2 维度的部分长度）
- **v_head_dim** (int64_t, 入参): `v`的第 2 维度长度
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- 各张量形状需匹配参数维度要求（如`k.size (2) == qk_nope_head_dim + qk_rope_head_dim`、`v.size (2) == v_head_dim`等）
- 支持的数据类型：bf16（`kv`/`latent_cache`/`k`/`v`）
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
# 设置设备
device = "cuda"
# 定义核心参数
bs = 8             
q_len = 16             
num_local_heads = 128    
kv_lora_rank = 512      
qk_rope_head_dim = 64    
qk_nope_head_dim = 128   
v_head_dim = 128         
# 构造输入张量（符合参数维度&类型要求）
kv = torch.empty(
    q_len, num_local_heads * (qk_nope_head_dim + v_head_dim),
    dtype=torch.bfloat16, device=device
)
latent_cache = torch.randn(
    q_len, kv_lora_rank + qk_rope_head_dim,
    dtype=torch.bfloat16, device=device
)
k = torch.randn(
    q_len, num_local_heads, qk_nope_head_dim + qk_rope_head_dim,
    dtype=torch.bfloat16, device=device
)
v = torch.randn(
    q_len, num_local_heads, v_head_dim,
    dtype=torch.bfloat16, device=device
)
# 调用fused_mla_normal_kv_element_wise算子
ret_code = torch.ops.sgl_kernel.fused_mla_normal_kv_element_wise(
    kv=kv,
    latent_cache=latent_cache,
    k=k,
    v=v,
    q_len=q_len,
    num_local_heads=num_local_heads,
    kv_lora_rank=kv_lora_rank,
    qk_nope_head_dim=qk_nope_head_dim,
    qk_rope_head_dim=qk_rope_head_dim,
    v_head_dim=v_head_dim
)
# 输出调用结果
print("fused_mla_normal_kv_element_wise computation completed")
print(f"Return code: {ret_code}")
print(f"Updated kv shape: {kv.shape}")
```
---
## 104. fast_hadamard_transform
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def fast_hadamard_transform(
    x: torch.Tensor,
    scale: double
) -> torch.Tensor
```
### 功能描述
`fast_hadamard_transform`系列算子实现了快速哈达玛变换（Hadamard Transform），通过分块、线程并行等方式（基于 CUDA 设备）加速计算，同时支持对结果进行缩放。该算子适用于高维张量的变换操作，常见于信号处理、神经网络等场景。
- 计算公式：
  $$
  \text{y} = \text{fast\_hadamard\_transform}(x, \text{scale}) = \text{HT}(x) \times \text{scale}
  $$
  其中快速哈达玛变换$\text{HT}(x)$基于沃尔什-哈达玛变换的快速并行实现，核心满足：
  $$
  \text{HT}(x) = H_n \cdot x
  $$
  哈达玛矩阵$H_n$满足递归构造规则：
  $$
  H_1 = [1], \quad H_{2^k} = \begin{bmatrix} H_{2^{k-1}} & H_{2^{k-1}} \\ H_{2^{k-1}} & -H_{2^{k-1}} \end{bmatrix}
  $$
  针对不同长度约束的子算子变体，输入张量长度需满足：
  $$
  \text{len}(x) = m \times L
  $$
  其中：
  - $x \in \mathbb{R}^{N}$ 是输入一维张量（高维张量按维度展开后计算），$N$为张量长度
  - $\text{scale} \in \mathbb{R}$ 是变换结果的标量缩放系数
  - $y \in \mathbb{R}^{N}$ 是哈达玛变换并缩放后的输出张量
  - $H_n$ 是$n$阶哈达玛矩阵（$n=N$），元素取值为$\pm1$，满足正交性$H_n^T H_n = nI_n$（$I_n$为$n$阶单位矩阵）
  - $L$ 为子算子标识的固定长度：$\text{fast\_hadamard\_transform}_{12N}$对应$L=12$，$\text{fast\_hadamard\_transform}_{20N}$对应$L=20$，$\text{fast\_hadamard\_transform}_{28N}$对应$L=28$，$\text{fast\_hadamard\_transform}_{40N}$对应$L=40$
  - $m$ 为正整数，保证输入长度为对应$L$的整数倍
  - $k$ 为非负整数，满足$n=2^k$（基础哈达玛变换维度要求）或$n=m \times L$（子算子维度约束）
### 参数说明
- **x** (torch.Tensor, 入参): 输入张量，需位于 CUDA 设备上
- **scale** (double, 入参): 变换后结果的缩放系数
### 返回值
返回经过哈达玛变换及缩放后的结果张量
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- 输入张量的维度需满足对应子算子（如`12N`/`20N`等）的长度约束（如长度为 12、20 等的倍数）
- 支持的数据类型：float32
- 需匹配对应线程配置（代码中包含`THREADS`相关断言，支持 32/16/8/4 线程数）

## 105. fast_hadamard_transform_12N
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def fast_hadamard_transform_12N(
    batch: int,
    dim: int,
    log_N: int,
    x_batch_stride: int64,
    out_batch_stride: int64,
    scale: float,
    xptr: torch.Tensor,
    out_ptr: torch.Tensor
) -> None
```
### 功能描述
fast_hadamard_transform_12N 算子针对 12N 维度特征实现了**快速 Hadamard 变换的 CUDA 并行优化计算**，通过定制化的线程分块、内存步长映射逻辑，适配 12N 维度下的数据排布特性，完成 Hadamard 变换后施加缩放因子，高效输出变换结果，适用于对 12N 维度张量需执行 Hadamard 变换的深度学习或数值计算场景。
- 计算公式：
  $$
  y_b = \text{scale} \times \mathcal{H}_{12,\text{log}_N}(x_b)
  $$
  其中：
  - $b \in \{0, 1, ..., \text{batch}-1\}$ 是批索引
  - $x_b \in \mathbb{R}^{\text{dim}}$ 是第$b$批输入子张量，$\text{dim} = 12 \times 2^{\text{log}_N}$
  - $y_b \in \mathbb{R}^{\text{dim}}$ 是第$b$批输出子张量
  - $\text{scale}$ 是变换结果的数值缩放因子
  - $\mathcal{H}_{12,\text{log}_N}(\cdot)$ 是**12×2^log_N 维度的快速 Hadamard 变换算子**，运算逻辑为：
    1. 将$x_b$划分为$2^{\text{log}_N}$个长度为 12 的子序列：$x_b = [x_{b, 0}^{(12)}, x_{b, 1}^{(12)}, ..., x_{b, 2^{\text{log}_N}-1}^{(12)}]$，其中 $x_{b, k}^{(12)} \in \mathbb{R}^{12}$
    2. 对每个 12 维子序列执行 12 维 Hadamard 子变换：
       $$
       z_{b,k}^{(12)}[i] = \sum_{j=0}^{11} s_{i,j} \cdot x_{b,k}^{(12)}[j] \quad (i=0,1,...,11)
       $$
       （$s_{i, j}$为±1 系数，对应代码中`hadamard_mult_thread_12`的符号规则，例如$i=0$时$s_{0, j}=1$，$i=1$时$s_{1, j}=(-1)^j$）
    3. 对拼接后的序列 $z_b = [z_{b, 0}^{(12)}, z_{b, 1}^{(12)}, ..., z_{b, 2^{\text{log}_N}-1}^{(12)}]$ 执行$2^{\text{log}_N}$维标准 Hadamard 变换：
       $$
       \mathcal{H}_{2^{\text{log}_N}}(z_b) = \begin{cases}
       z_b & (\text{log}_N=0) \\
       \begin{bmatrix} \mathcal{H}_{2^{\text{log}_N-1}} & \mathcal{H}_{2^{\text{log}_N-1}} \\ \mathcal{H}_{2^{\text{log}_N-1}} & -\mathcal{H}_{2^{\text{log}_N-1}} \end{bmatrix} z_b & (\text{log}_N>0)
       \end{cases}
       $$
### 参数说明
- **batch** (int, 入参): 输入数据的批大小，表征并行处理的数据批次数量
- **dim** (int, 入参): 输入张量的特征维度（适配 12N 维度特性）
- **log_N** (int, 入参): Hadamard 变换长度对应的以 2 为底的对数（变换长度为 \(2^{\text{log\_N}}\)，需匹配 12N 维度约束）
- **x_batch_stride** (int64, 入参): 输入张量在批维度上的内存步长，用于定位不同批次的起始地址
- **out_batch_stride** (int64, 入参): 输出张量在批维度上的内存步长，用于定位不同批次输出的起始地址
- **scale** (float, 入参): 变换结果的数值缩放因子，用于调整输出结果的数值范围
- **xptr** (torch.Tensor, 入参): 输入张量（需部署在 CUDA 设备上），存储待执行 Hadamard 变换的 12N 维度特征数据
- **out_ptr** (torch.Tensor, 出参): 输出张量（需部署在 CUDA 设备上），用于存储 12N 维度下 Hadamard 变换的最终结果
### 返回值
无返回值，变换结果直接写入`out_ptr`张量中
### 约束与调用
- 所有输入/输出张量必须位于 CUDA 设备上，不支持 CPU 张量
- `dim`参数需满足 12N 维度特性（N 为正整数），且与`log_N`计算的变换长度匹配
- 算子内部线程数（THREADS）仅支持 32、16、8、4 四种配置
- 输入张量`xptr`的内存布局需与`x_batch_stride`匹配，输出张量`out_ptr`需提前分配足够内存空间
- 支持的数据类型：float（单精度浮点型）

## 106. fast_hadamard_transform_20N
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def fast_hadamard_transform_20N(
    batch: int,
    dim: int,
    log_N: int,
    x_batch_stride: int64,
    out_batch_stride: int64,
    scale: float,
    xptr: torch.Tensor,
    out_ptr: torch.Tensor
) -> None
```
### 功能描述
fast_hadamard_transform_20N 算子针对 20N 维度特征实现了快速 Hadamard 变换的 CUDA 并行优化计算，适配 20N 维度的数据排布特性，通过定制化的线程分块、内存步长映射逻辑执行 Hadamard 变换，并对变换结果施加缩放因子，高效输出最终结果，适用于对 20N 维度张量需执行 Hadamard 变换的深度学习或数值计算场景。
- 计算公式：
  $$
  y_b = \text{scale} \times \mathcal{H}_{20,\text{log}_N}(x_b)
  $$
  其中：
  - $b \in \{0, 1, ..., \text{batch}-1\}$ 是批索引
  - $x_b \in \mathbb{R}^{\text{dim}}$ 是第$b$批输入子张量，满足 $\text{dim} = 20 \times 2^{\text{log}_N}$
  - $y_b \in \mathbb{R}^{\text{dim}}$ 是第$b$批输出子张量
  - $\text{scale}$ 是变换结果的数值缩放因子
  - $\mathcal{H}_{20,\text{log}_N}(\cdot)$ 是**20×2^log_N 维度的快速 Hadamard 变换算子**，运算逻辑为：
    1. 将$x_b$划分为$2^{\text{log}_N}$个长度为 20 的子序列：$x_b = [x_{b, 0}^{(20)}, x_{b, 1}^{(20)}, ..., x_{b, 2^{\text{log}_N}-1}^{(20)}]$，其中 $x_{b, k}^{(20)} \in \mathbb{R}^{20}$
    2. 对每个 20 维子序列执行 20 维 Hadamard 子变换（对应代码中`hadamard_mult_thread_20`的符号规则）：
       $$
       z_{b,k}^{(20)}[i] = \sum_{j=0}^{19} s_{i,j} \cdot x_{b,k}^{(20)}[j] \quad (i=0,1,...,19)
       $$
       （$s_{i, j}$为±1 系数，例如 $i=0$ 时 $s_{0, j}=1$；$i=1$ 时 $s_{1, j}=(-1)^{\mathbb{I}(j=1)} \cdot (-1)^{\mathbb{I}(j=2)} \cdot (-1)^{\mathbb{I}(j=12)} \cdot (-1)^{\mathbb{I}(j=13)}$，对应代码中`out[1]`的加减组合规则）
    3. 对拼接后的序列 $z_b = [z_{b, 0}^{(20)}, z_{b, 1}^{(20)}, ..., z_{b, 2^{\text{log}_N}-1}^{(20)}]$ 执行$2^{\text{log}_N}$维标准 Hadamard 变换：
       $$
       \mathcal{H}_{2^{\text{log}_N}}(z_b) = \begin{cases}
       z_b & (\text{log}_N=0) \\
       \begin{bmatrix} \mathcal{H}_{2^{\text{log}_N-1}} & \mathcal{H}_{2^{\text{log}_N-1}} \\ \mathcal{H}_{2^{\text{log}_N-1}} & -\mathcal{H}_{2^{\text{log}_N-1}} \end{bmatrix} z_b & (\text{log}_N>0)
       \end{cases}
       $$
### 参数说明
- **batch** (int, 入参): 输入数据的批大小，表征并行处理的数据批次数量
- **dim** (int, 入参): 输入张量的特征维度（需满足 20N 维度特性，N 为正整数）
- **log_N** (int, 入参): Hadamard 变换长度对应的以 2 为底的对数，需与 20N 维度约束匹配）
- **x_batch_stride** (int64, 入参): 输入张量在批维度上的内存步长，用于定位不同批次的起始地址
- **out_batch_stride** (int64, 入参): 输出张量在批维度上的内存步长，用于定位不同批次输出的起始地址
- **scale** (float, 入参): 变换结果的数值缩放因子，用于调整输出结果的数值范围
- **xptr** (torch.Tensor, 入参): 输入张量（需部署在 CUDA 设备上），存储待执行 Hadamard 变换的 20N 维度特征数据
- **out_ptr** (torch.Tensor, 出参): 输出张量（需部署在 CUDA 设备上），用于存储 20N 维度下 Hadamard 变换的最终结果
### 返回值
无返回值，变换结果直接写入`out_ptr`张量中
### 约束与调用
- 所有输入/输出张量必须位于 CUDA 设备上，不支持 CPU 张量
- `dim`参数需满足 20N 维度特性（N 为正整数），且需满足 `dim ≤ 20480`（算子对维度的限制）
- `log_N`需与 Hadamard 变换长度、`dim`的 20N 维度特性匹配
- 算子内部线程数（THREADS）仅支持 32、16、8、4 四种配置
- 输入张量`xptr`的内存布局需与`x_batch_stride`匹配，输出张量`out_ptr`需提前分配足够内存空间
- 支持的数据类型：float（单精度浮点型）

## 107. fast_hadamard_transform_28N
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def fast_hadamard_transform_28N(
    batch: int,
    dim: int,
    log_N: int,
    x_batch_stride: int64,
    out_batch_stride: int64,
    scale: float,
    xptr: torch.Tensor,
    out_ptr: torch.Tensor
) -> None
```
### 功能描述
fast_hadamard_transform_28N 算子针对 28N 维度特征实现了**快速 Hadamard 变换的 CUDA 并行优化计算**，适配 28N 维度的数据排布特性，通过定制化的线程分块、内存步长映射逻辑执行 Hadamard 变换，并对变换结果施加缩放因子，高效输出最终结果，适用于对 28N 维度张量需执行 Hadamard 变换的深度学习或数值计算场景。
### 参数说明
- **batch** (int, 入参): 输入数据的批大小，表征并行处理的数据批次数量
- **dim** (int, 入参): 输入张量的特征维度（需满足 28N 维度特性，N 为正整数）
- **log_N** (int, 入参): Hadamard 变换长度对应的以 2 为底的对数, 需与 28N 维度约束匹配
- **x_batch_stride** (int64, 入参): 输入张量在批维度上的内存步长，用于定位不同批次的起始地址
- **out_batch_stride** (int64, 入参): 输出张量在批维度上的内存步长，用于定位不同批次输出的起始地址
- **scale** (float, 入参): 变换结果的数值缩放因子，用于调整输出结果的数值范围
- **xptr** (torch.Tensor, 入参): 输入张量（需部署在 CUDA 设备上），存储待执行 Hadamard 变换的 28N 维度特征数据
- **out_ptr** (torch.Tensor, 出参): 输出张量（需部署在 CUDA 设备上），用于存储 28N 维度下 Hadamard 变换的最终结果
### 返回值
无返回值，变换结果直接写入`out_ptr`张量中
### 约束与调用
- 所有输入/输出张量必须位于 CUDA 设备上，不支持 CPU 张量
- `dim`参数需满足 28N 维度特性（N 为正整数）
- `log_N`需与 Hadamard 变换长度、`dim`的 28N 维度特性匹配
- 算子内部线程数（THREADS）仅支持 32、16、8、4 四种配置
- 输入张量`xptr`的内存布局需与`x_batch_stride`匹配，输出张量`out_ptr`需提前分配足够内存空间
- 支持的数据类型：float（单精度浮点型）

​                                                                                          
## 108. addOp
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
void addOp(
    input0: torch.Tensor,
    input1: torch.Tensor,
    mask: torch.Tensor,
    dst: torch.Tensor,
    width: int,
    height: int,
    stride: int,
    stream: torch.cuda.Stream
)
```
### 功能描述
AddOp 算子实现了带掩码控制的双输入张量逐元素加法运算，结合 width、height、stride 参数定义张量的维度与内存布局，将运算结果写入目标张量。该算子面向 CUDA 设备优化，通过掩码可选择性执行元素级加法，提升计算效率。
- 计算公式：
  $$
  \text{dst}[i, j] = 
  \begin{cases} 
  \text{input0}[i, j] + \text{input1}[i, j] & \text{if } \text{mask}[i, j] = 1, \\
  \text{dst}[i, j] & \text{otherwise}
  \end{cases}
  $$
  其中：
  - $\text{input0} \in \mathbb{R}^{H \times W}$ 是参与加法运算的第一个输入张量，$H = \text{height}$ 为张量高度维度尺寸，$W = \text{width}$ 为张量宽度维度尺寸
  - $\text{input1} \in \mathbb{R}^{H \times W}$ 是参与加法运算的第二个输入张量，维度与$\text{input0}$严格一致
  - $\text{mask} \in \{0, 1\}^{H \times W}$ 是二进制掩码张量，$1$ 表示对应位置执行加法运算，$0$ 表示保留$\text{dst}$原有值
  - $\text{dst} \in \mathbb{R}^{H \times W}$ 是输出张量，用于存储加法运算结果
  - $i \in [0, H-1], j \in [0, W-1]$ 分别为张量高度和宽度维度的索引
  - $\text{stride}$ 为张量内存存储步长参数，扁平存储时张量元素的索引映射满足：
    $$
    \text{input0}[i, j] = \text{input0}_{\text{flat}}[i \times \text{stride} + j]
    $$
    $$
    \text{input1}[i, j] = \text{input1}_{\text{flat}}[i \times \text{stride} + j]
    $$
    $$
    \text{mask}[i, j] = \text{mask}_{\text{flat}}[i \times \text{stride} + j]
    $$
    $$
    \text{dst}[i, j] = \text{dst}_{\text{flat}}[i \times \text{stride} + j]
    $$
  - $\text{stream}$ 为 CUDA 异步执行流，仅控制算子执行流程，不参与数值计算。
### 参数说明
- **input0** (torch.Tensor, 入参): 参与加法运算的第一个源张量
- **input1** (torch.Tensor, 入参): 参与加法运算的第二个源张量
- **mask** (torch.Tensor, 入参): 掩码张量（通常为`torch.uint8`类型），控制元素是否参与加法运算
- **dst** (torch.Tensor, 出参): 目标张量，用于存储加法运算的结果
- **width** (int, 入参): 张量的宽度维度尺寸，描述运算涉及的张量宽度
- **height** (int, 入参): 张量的高度维度尺寸，描述运算涉及的张量高度
- **stride** (int, 入参): 张量在内存中的存储步长参数
- **stream** (torch.cuda.Stream, 入参): CUDA 流对象，用于控制算子的异步执行流程
### 返回值
无返回值，运算结果直接写入`dst`张量中
### 约束与调用
- 所有张量（input0、input1、mask、dst）必须部署在 CUDA 设备上
- 支持的数据类型：input0/input1 支持`torch.uint8`/`torch.int8`/`torch.int16`/`torch.int32`/`torch.float32`/`torch.float64`，dst 需与模板指定的输出类型匹配
- input0、input1、mask、dst 的维度需与 width、height 参数匹配，保证元素级运算的维度一致性
### 调用示例
```C++
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"
#include "arithm.h"
int main() {
    // 1. 定义输入参数（简单2x2的矩阵，连续存储）
    const int width = 2;    
    const int height = 2;   
    const int stride = width; 
    const int num_elems = stride * height; 
    // 2. 构造Host端输入数据
    std::vector<int> input0_h(num_elems, 1);  
    std::vector<int> input1_h(num_elems, 2);  
    std::vector<unsigned char> mask_h(num_elems, 1); 
    std::vector<int> dst_h(num_elems, 0);     
    // 3. 分配Device端内存
    int* input0_d = nullptr;
    int* input1_d = nullptr;
    unsigned char* mask_d = nullptr;
    int* dst_d = nullptr;
    cudaMalloc(&input0_d, num_elems * sizeof(int));
    cudaMalloc(&input1_d, num_elems * sizeof(int));
    cudaMalloc(&mask_d, num_elems * sizeof(unsigned char));
    cudaMalloc(&dst_d, num_elems * sizeof(int));
    // 4. Host → Device 拷贝数据
    cudaMemcpy(input0_d, input0_h.data(), num_elems * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(input1_d, input1_h.data(), num_elems * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(mask_d, mask_h.data(), num_elems * sizeof(unsigned char), cudaMemcpyHostToDevice);
    // 5. 调用Addop<int, int>算子
    AddOp<int, int>(input0_d, input1_d, mask_d, dst_d, width, height, stride, (cudaStream_t)0);
    cudaDeviceSynchronize();
    cudaMemcpy(dst_h.data(), dst_d, num_elems * sizeof(int), cudaMemcpyDeviceToHost);
    // 7. 验证结果（预期是1+2=3）
    std::cout << "Addop computation completed" << std::endl;
    for (int val : dst_h) {
        std::cout << val << " ";
    }
    std::cout << std::endl;
    // 8. 释放Device内存
    cudaFree(input0_d);
    cudaFree(input1_d);
    cudaFree(mask_d);
    cudaFree(dst_d);
    return 0;
}
```
---
## 109. subOp
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
void subOp(
    input0: torch.Tensor,
    input1: torch.Tensor,
    mask: torch.Tensor,
    dst: torch.Tensor,
    width: int,
    height: int,
    stride: int,
    stream: torch.cuda.Stream
) 
```
### 功能描述
subOp 是一个 CUDA 加速的算子，实现 input0 与 input1 之间的减法类运算，支持“带掩码”和“无掩码”两种计算模式：当 mask 存在时，调用`arithm_mask_kernel_no_padding`核函数；无 mask 时调用`arithm_no_mask_kernel_no_padding`核函数。该算子通过模板参数适配不同数据类型，提升张量运算的效率，最终将计算结果写入 dst 张量。
- 计算公式：
### 计算公式
$$
\text{subOp}(\text{input0}, \text{input1}, \text{mask}, \text{dst}, \text{width}, \text{height}, \text{stride}) = 
\begin{cases}
\forall i \in [0, \text{num\_elems}), \text{dst}[i] = 
\begin{cases}
\text{input0}[i] - \text{input1}[i], & \text{mask}[\text{row}(i), \text{col}(i)] \neq 0 \\
\text{dst}[i], & \text{mask}[\text{row}(i), \text{col}(i)] = 0
\end{cases}, & \text{mask} \neq \emptyset \\
\forall i \in [0, \text{num\_elems}), \text{dst}[i] = \text{input0}[i] - \text{input1}[i], & \text{mask} = \emptyset
\end{cases}
$$
其中：
- $\text{num\_elems} = \text{stride} \times \text{height}$：张量参与运算的总元素数量
- $\text{row}(i) = \lfloor \frac{i}{\text{width}} \rfloor$：元素一维索引$i$对应的二维行坐标
- $\text{col}(i) = i \bmod \text{width}$：元素一维索引$i$对应的二维列坐标
- $\text{input0} \in \mathbb{R}^{\text{height} \times \text{width}}$：减法运算的第一个输入张量，数据类型由模板参数$T$指定（如$\text{uint16_t}$、$\text{float4}$、$\text{bfloat16}$等）
- $\text{input1} \in \mathbb{R}^{\text{height} \times \text{width}}$：减法运算的第二个输入张量，数据类型与$\text{input0}$一致（模板参数$T$）
- $\text{mask} \in \{0, 1\}^{\text{height} \times \text{width}}$：掩码张量，数据类型为$\text{unsigned char}$；$0$表示对应位置不执行减法运算，$1$表示执行减法运算
- $\text{dst} \in \mathbb{R}^{\text{height} \times \text{width}}$：输出张量，运算结果直接写入该张量，数据类型由模板参数$D$指定
- $\text{width} \in \mathbb{N}^+$：张量的宽度维度（列数）
- $\text{height} \in \mathbb{N}^+$：张量的高度维度（行数）
- $\text{stride} \in \mathbb{N}^+$：张量的步长，用于计算参与运算的总元素数量
- $i$：张量元素的一维索引，取值范围为$[0, \text{num\_elems})$
### 参数说明
- **input0** (torch.Tensor, 入参): 输入张量，类型由模板参数`T`指定，作为减法运算的第一个操作数
- **input1** (torch.Tensor, 入参): 输入张量，类型由模板参数`T`指定，作为减法运算的第二个操作数
- **mask** (torch.Tensor, 入参): 掩码张量，数据类型为`unsigned char`，用于控制运算的有效区域（决定调用的核函数类型）
- **dst** (torch.Tensor, 出参): 输出张量，类型由模板参数`D`指定，运算结果会直接写入该张量
- **width** (int, 入参): 张量的宽度维度，参与总元素数量的计算
- **height** (int, 入参): 张量的高度维度，参与总元素数量的计算
- **stride** (int, 入参): 张量的步长，总元素数量`num_elems = stride * height`
- **stream** (torch.cuda.Stream, 入参): CUDA 流，用于控制算子的异步执行流程
### 返回值
无返回值，运算结果直接写入`dst`张量中
### 约束与调用
- 所有张量必须部署在 CUDA 设备上
- 模板参数`T`/`D`需与`BytesToType`定义的类型（如`uint16_t`、`uint32_t`、`float4`等）匹配，以支持对应数据类型的运算
- `width`、`height`与`stride`需满足`num_elems = stride * height`的计算逻辑
- mask 的存在状态（非空/空）会自动触发对应核函数的调用
- 支持的数据类型需与`BytesToType`及核函数的模板适配类型一致（如 short、int、float 等对应的封装类型）
### 调用示例
```C++
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"
#include "arithm.h"
int main() {
    // 1. 定义输入参数（简单2x2的矩阵，连续存储）
    const int width = 2;    
    const int height = 2;   
    const int stride = width; 
    const int num_elems = stride * height; 
    // 2. 构造Host端输入数据
    std::vector<int> input0_h(num_elems, 1);  
    std::vector<int> input1_h(num_elems, 2);  
    std::vector<unsigned char> mask_h(num_elems, 1); 
    std::vector<int> dst_h(num_elems, 0);     
    // 3. 分配Device端内存
    int* input0_d = nullptr;
    int* input1_d = nullptr;
    unsigned char* mask_d = nullptr;
    int* dst_d = nullptr;
    cudaMalloc(&input0_d, num_elems * sizeof(int));
    cudaMalloc(&input1_d, num_elems * sizeof(int));
    cudaMalloc(&mask_d, num_elems * sizeof(unsigned char));
    cudaMalloc(&dst_d, num_elems * sizeof(int));
    // 4. Host → Device 拷贝数据
    cudaMemcpy(input0_d, input0_h.data(), num_elems * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(input1_d, input1_h.data(), num_elems * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(mask_d, mask_h.data(), num_elems * sizeof(unsigned char), cudaMemcpyHostToDevice);
    // 5. 调用Addop<int, int>算子
    SubOp<int, int>(input0_d, input1_d, mask_d, dst_d, width, height, stride, (cudaStream_t)0);
    cudaDeviceSynchronize();
    cudaMemcpy(dst_h.data(), dst_d, num_elems * sizeof(int), cudaMemcpyDeviceToHost);
    // 7. 验证结果（预期是1+2=3）
    std::cout << "SubOp computation completed" << std::endl;
    for (int val : dst_h) {
        std::cout << val << " ";
    }
    std::cout << std::endl;
    // 8. 释放Device内存
    cudaFree(input0_d);
    cudaFree(input1_d);
    cudaFree(mask_d);
    cudaFree(dst_d);
    return 0;
}
```
## 110. lessOp
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
template<typename T>
void lessOp(
    const T* __restrict input0,
    const T* __restrict input1,
    unsigned char* __restrict dst,
    int width,
    int height,
    int stride,
    cudaStream_t stream
)
```
### 功能描述
lessOp 算子实现了两个输入张量的逐元素比较的 CUDA 并行加速操作。该算子会逐元素对比 input0 与 input1 对应位置的值，若 input0 元素 < input1 元素则输出非零值，否则输出 0，结果存入目标张量 dst。这种并行实现可提升大规模张量比较的计算效率。
- 计算公式：
  $$
  \text{dst}[p] =
  \begin{cases}
  1, & \text{input0}[p] < \text{input1}[p] \\
  0, & \text{otherwise}
  \end{cases}
  $$
  其中，张量二维索引到一维内存地址的映射（考虑行步长）：
  $$
  p = i \times \text{stride} + j
  $$
  展开为二维索引形式：
  $$
  \text{dst}[i, j] =
  \begin{cases}
  1, & \text{input0}[i \times \text{stride} + j] < \text{input1}[i \times \text{stride} + j] \\
  0, & \text{otherwise}
  \end{cases}
  $$
  其中：
  - $\text{input0} \in \mathbb{R}^{\text{height} \times \text{stride}}$ 是第一个待比较的 CUDA 设备端张量
  - $\text{input1} \in \mathbb{R}^{\text{height} \times \text{stride}}$ 是第二个待比较的 CUDA 设备端张量
  - $\text{dst} \in \{0, 1\}^{\text{height} \times \text{stride}}$ 是比较结果输出张量（unsigned char 类型，1 表示满足小于条件，0 表示不满足）
  - $i \in [0, \text{height}-1]$ 是张量的行索引
  - $j \in [0, \text{width}-1]$ 是张量的有效列索引（仅计算前$\text{width}$列，$j < \text{width}$）
  - $\text{width} \in \mathbb{N}^+$ 是输入张量的有效列数（单行参与比较的元素数）
  - $\text{height} \in \mathbb{N}^+$ 是输入张量的行数
  - $\text{stride} \in \mathbb{N}^+$ 是输入张量的行步长（每行实际存储的元素数，满足$\text{stride} \geq \text{width}$）
  - $p \in \mathbb{N}$ 是张量元素在 CUDA 设备内存中的一维地址偏移量
### 参数说明
- **input0** (const T* __restrict, 入参): 第一个待比较张量的 CUDA 设备端指针
- **input1** (const T* __restrict, 入参): 第二个待比较张量的 CUDA 设备端指针
- **dst** (unsigned char* __restrict, 出参): 比较结果的输出指针（存储 0/非零掩码）
- **width** (int, 入参): 输入张量的单行列数（宽度）
- **height** (int, 入参): 输入张量的行数（高度）
- **stride** (int, 入参): 输入张量的步长（每行实际包含的元素数，通常≥width）
- **stream** (cudaStream_t, 入参): 指定算子执行的 CUDA 异步流
### 约束与调用
- 所有张量（`input0`/`input1`/`dst`）必须位于 CUDA 设备内存中
- 模板参数`T`需满足`16 % sizeof (T) == 0`（如 half (2 字节)、float (4 字节) 等类型）
- `width`/`height`/`stride`需为正整数，且保证`(int64_t) stride * height`不超出张量实际元素范围
- 支持的`T`类型：CUDA 设备端算术类型（half、float、bfloat16 等）
### 调用示例
```C++
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"  
#include "arithm.h"  
int main() {
    // 1. 定义输入参数（2x2矩阵，连续存储）
    const int width = 2;    
    const int height = 2;   
    const int stride = width; 
    const int num_elems = stride * height; 
    // 2. 构造Host端输入/输出数据
    std::vector<int> input0_h(num_elems, 1);  
    std::vector<int> input1_h(num_elems, 2); 
    std::vector<unsigned char> dst_h(num_elems, 0);  
    // 3. 分配Device端内存
    int* input0_d = nullptr;
    int* input1_d = nullptr;
    unsigned char* dst_d = nullptr;
    cudaMalloc(&input0_d, num_elems * sizeof(int));
    cudaMalloc(&input1_d, num_elems * sizeof(int));
    cudaMalloc(&dst_d, num_elems * sizeof(unsigned char));
    // 4. Host → Device 拷贝输入数据
    cudaMemcpy(input0_d, input0_h.data(), num_elems * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(input1_d, input1_h.data(), num_elems * sizeof(int), cudaMemcpyHostToDevice);
    // 5. 调用LessOp算子
    LessOp<int>(input0_d, input1_d, dst_d, width, height, stride, (cudaStream_t)0);
    // 等待CUDA核函数执行完成
    cudaDeviceSynchronize();
    // 6. Device → Host 拷贝结果
    cudaMemcpy(dst_h.data(), dst_d, num_elems * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    std::cout << "LessOp computation completed" << std::endl;
    for (unsigned char val : dst_h) {
        std::cout << static_cast<int>(val) << " ";  
    }
    std::cout << std::endl;
    cudaFree(input0_d);
    cudaFree(input1_d);
    cudaFree(dst_d);
    return 0;
}
```
---
## 111. mulOp
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
template<typename T, typename S, typename D>
void MulOp(
    const T* __restrict input0,
    const T* __restrict input1,
    D* __restrict dst,
    const double scale,
    int width,
    int height,
    int stride,
    cudaStream_t stream
);
```
### 功能描述
MulOp 算子实现了**两个输入张量的逐元素乘法+可选缩放**的融合操作：通过 CUDA 核函数并行计算，当`scale=1`时执行纯逐元素乘；当`scale≠1`时执行乘后缩放。该融合设计减少了内存访问开销，提升了并行计算效率，适用于需要逐元素张量运算的数值场景。
- 计算公式：
  $$
  \text{dst}[n] = 
  \begin{cases} 
  \text{input0}[n] \times \text{input1}[n], & \text{当 } \text{scale} = 1 \\
  \text{input0}[n] \times \text{input1}[n] \times \text{scale}, & \text{当 } \text{scale} \neq 1
  \end{cases}
  $$
  其中元素的线性索引与二维位置的映射关系为：
  $$
  n = i \times \text{stride} + j
  $$
  各变量的维度与含义：
  - $\text{input0} \in \mathbb{T}^{\text{height} \times \text{stride}}$：第一个输入张量，数据类型为$\mathbb{T}$，有效列范围为$0 \leq j < \text{width}$
  - $\text{input1} \in \mathbb{T}^{\text{height} \times \text{stride}}$：第二个输入张量，数据类型与$\text{input0}$一致
  - $\text{dst} \in \mathbb{D}^{\text{height} \times \text{stride}}$：输出张量，存储计算结果，数据类型为$\mathbb{D}$
  - $\text{scale} \in \mathbb{R}$：乘法结果的缩放因子
  - $n$：张量元素的线性索引，范围为$0 \leq n < \text{num\_elems}$，其中$\text{num\_elems} = \text{stride} \times \text{height}$
  - $i$：张量的行索引，范围为$0 \leq i < \text{height}$
  - $j$：张量的列索引，范围为$0 \leq j < \text{stride}$（$\text{stride} \geq \text{width}$，保证内存对齐）
  - $\text{width}$：张量的有效宽度（每行的有效元素数）
  - $\text{height}$：张量的高度（行数）
  - $\text{stride}$：张量的内存步长（每行元素的实际内存间隔）
### 参数说明
- **input0**（const T* __restrict，入参）：第一个输入张量的 CUDA 设备指针，`__restrict`确保无内存别名以优化性能
- **input1**（const T* __restrict，入参）：第二个输入张量的 CUDA 设备指针，同样通过`__restrict`避免内存别名
- **dst**（D* __restrict，出参）：输出张量的 CUDA 设备指针，存储乘法（及缩放）后的结果
- **scale**（const double，入参）：缩放因子，控制是否在乘法后执行缩放（`scale=1`时仅做乘法）
- **width**（int，入参）：张量的宽度维度
- **height**（int，入参）：张量的高度维度
- **stride**（int，入参）：张量的内存步长（每行元素的实际间隔，用于内存对齐）
- **stream**（cudaStream_t，入参）：CUDA 异步流，指定算子的执行上下文
### 约束与调用
- 所有张量指针必须指向 CUDA 设备内存
- 模板参数约束：
  - `T`：`input0`/`input1`的数据类型
  - `S`：缩放操作（`MulScale`）的中间数据类型
  - `D`：`dst`的数据类型
- 元素总数`num_elems = stride * height`需为非负有效数，确保核函数计算范围合法
- CUDA 线程配置：默认单块线程数`num_threads=512`，网格大小`gridSize`由元素数量动态计算
- 需提前实现`Mul<T,D>`（纯乘法）、`MulScale<T,S,D>`（乘+缩放）的算子逻辑

## 112. LargerOp
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
template<typename T>
void largerOp(
    const T* __restrict input0,
    const T* __restrict input1,
    unsigned char* __restrict dst,
    int width,
    int height,
    int stride,
    cudaStream_t stream
);
```
### 功能描述
largerOp 算子通过 CUDA 核函数实现了对两个输入张量的逐元素比较（或对应运算），并将结果写入目标张量。算子采用了 CUDA 线程块/网格的并行调度，同时利用__restrict 关键字优化内存访问，适用于高效的张量逐元素运算场景。
- 计算公式：
  $$
  \text{dst}[i \times \text{stride} + j] =
  \begin{cases}
  1, & \text{input0}[i \times \text{stride} + j] > \text{input1}[i \times \text{stride} + j] \\
  0, & \text{otherwise}
  \end{cases}
  $$
  其中：
  - $input0 \in \mathbb{R}^{\text{height} \times \text{width}}$：第一个输入张量，元素类型为$T$（模板类型，满足$16/\text{sizeof}(T) \in \mathbb{N}^+$）
  - $input1 \in \mathbb{R}^{\text{height} \times \text{width}}$：第二个输入张量，维度、数据类型与$input0$完全一致
  - $dst \in \{0,1\}^{\text{height} \times \text{width}}$：输出张量，元素类型为 unsigned char，存储逐元素比较结果
  - $i$：张量的行索引，取值范围为$i \in [0, \text{height}-1]$
  - $j$：张量的列索引，取值范围为$j \in [0, \text{width}-1]$
  - $\text{stride}$：张量的内存步长（单位：元素数），满足$\text{stride} \geq \text{width}$，用于二维位置到一维线性索引的转换
  - $T$：模板数据类型，需满足$16/\text{sizeof}(T)$为正整数
### 参数说明
- **input0** (const T*, 入参): 第一个输入张量的指针，模板类型 T 支持多种数据类型
- **input1** (const T*, 入参): 第二个输入张量的指针，与 input0 类型一致
- **dst** (unsigned char*, 出参): 运算结果的输出张量指针
- **width** (int, 入参): 输入张量的宽度维度
- **height** (int, 入参): 输入张量的高度维度
- **stride** (int, 入参): 输入张量的步长（用于计算元素总数）
- **stream** (cudaStream_t, 入参): CUDA 流，用于指定核函数的执行流
### 返回值
无返回值，计算结果直接写入 dst 指针指向的内存区域
### 约束与调用
- 所有输入/输出指针对应的内存必须位于 CUDA 设备上
- 模板类型 T 需满足 16 / sizeof (T) 为整数
- 支持的数据类型：由模板 T 决定（需满足上述 N 的计算约束）
- 线程块大小固定为 512，网格大小由元素总数动态计算
### 调用示例
```C++
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"  
#include "arithm.h"  
int main() {
    // 1. 定义输入参数（2x2矩阵，连续存储）
    const int width = 2;    
    const int height = 2;   
    const int stride = width; 
    const int num_elems = stride * height; 
    // 2. 构造Host端输入/输出数据
    std::vector<int> input0_h(num_elems, 1);  
    std::vector<int> input1_h(num_elems, 2); 
    std::vector<unsigned char> dst_h(num_elems, 0);  
    // 3. 分配Device端内存
    int* input0_d = nullptr;
    int* input1_d = nullptr;
    unsigned char* dst_d = nullptr;
    cudaMalloc(&input0_d, num_elems * sizeof(int));
    cudaMalloc(&input1_d, num_elems * sizeof(int));
    cudaMalloc(&dst_d, num_elems * sizeof(unsigned char));
    // 4. Host → Device 拷贝输入数据
    cudaMemcpy(input0_d, input0_h.data(), num_elems * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(input1_d, input1_h.data(), num_elems * sizeof(int), cudaMemcpyHostToDevice);
    // 5. 调用LessOp算子
    LargerOp<int>(input0_d, input1_d, dst_d, width, height, stride, (cudaStream_t)0);
    // 等待CUDA核函数执行完成
    cudaDeviceSynchronize();
    // 6. Device → Host 拷贝结果
    cudaMemcpy(dst_h.data(), dst_d, num_elems * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    std::cout << "LargerOp computation completed" << std::endl;
    for (unsigned char val : dst_h) {
        std::cout << static_cast<int>(val) << " ";  
    }
    std::cout << std::endl;
    cudaFree(input0_d);
    cudaFree(input1_d);
    cudaFree(dst_d);
    return 0;
}
```
---
## 113. EqualOp
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
template<typename T>
void EqualOp(
    const T* __restrict input0,
    const T* __restrict input1,
    unsigned char* __restrict dst,
    int width,
    int height,
    int stride,
    cudaStream_t stream
);
```
### 功能描述
EqualOp 算子实现了两个张量的逐元素相等比较操作，通过 CUDA 核函数异步执行：逐元素判断`input0`与`input1`的对应元素是否相等，将比较结果（相等为 1、不等为 0）写入`dst`。该实现通过融合核函数调用减少内存访问，提升了张量逐元素比较的计算效率。
- 计算公式：
  $$
  \text{dst}[i, j] = 
  \begin{cases} 
  1, & \text{input0}[i \times \text{stride} + j] = \text{input1}[i \times \text{stride} + j] \\
  0, & \text{otherwise}
  \end{cases}
  $$
  其中：
  - $input0 \in \mathbb{R}^{\text{height} \times \text{stride}}$ 是第一个输入张量，存储待比较元素，实际有效计算维度为$\text{height} \times \text{width}$（满足$\text{width} \leq \text{stride}$）
  - $input1 \in \mathbb{R}^{\text{height} \times \text{stride}}$ 是第二个输入张量，与$input0$做逐元素相等性判断，维度与$input0$完全一致
  - $dst \in \{0,1\}^{\text{height} \times \text{stride}}$ 是输出张量，存储逐元素比较结果（1 表示对应位置元素相等，0 表示不等）
  - $i \in [0, \text{height}-1]$ 是张量的行索引，取值范围由高度维度决定
  - $j \in [0, \text{width}-1]$ 是张量的列索引，取值范围由宽度维度决定
  - $\text{height} \in \mathbb{N}^+$ 是张量的高度（总行数），为正整数
  - $\text{width} \in \mathbb{N}^+$ 是张量的宽度（每行有效列数），为正整数
  - $\text{stride} \in \mathbb{N}^+$ 是张量的行步幅（每行元素在内存中的间隔数），为正整数
  - $T \in \{\text{float16}, \text{bfloat16}, \text{float32}\}$ 是输入张量的数值类型，决定元素存储的字节大小
### 参数说明
- **input0** (const T* __restrict, 入参): 第一个输入张量的设备端指针，存储待比较的元素
- **input1** (const T* __restrict, 入参): 第二个输入张量的设备端指针，与`input0`做逐元素比较
- **dst** (unsigned char* __restrict, 出参): 输出张量的设备端指针，存储比较结果（1 表示相等、0 表示不等）
- **width** (int, 入参): 输入张量的宽度维度
- **height** (int, 入参): 输入张量的高度维度
- **stride** (int, 入参): 输入张量的步幅（每行元素的间隔数）
- **stream** (cudaStream_t, 入参): 执行算子的 CUDA 异步流
### 约束与调用
- 所有张量（`input0`、`input1`、`dst`）必须位于 CUDA 设备上
- 模板参数`T`支持的类型：float16、bfloat16、float32（需满足`sizeof (T)`能整除 16，适配核函数中`N=16/sizeof (T)`的计算逻辑）
- 核函数线程块大小固定为 512，网格大小由张量总元素数、线程块大小及`N`共同推导
### 调用示例
```C++
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"  
#include "arithm.h"  
int main() {
    // 1. 定义输入参数（2x2矩阵，连续存储）
    const int width = 2;    
    const int height = 2;   
    const int stride = width; 
    const int num_elems = stride * height; 
    // 2. 构造Host端输入/输出数据
    std::vector<int> input0_h(num_elems, 1);  
    std::vector<int> input1_h(num_elems, 2); 
    std::vector<unsigned char> dst_h(num_elems, 0);  
    // 3. 分配Device端内存
    int* input0_d = nullptr;
    int* input1_d = nullptr;
    unsigned char* dst_d = nullptr;
    cudaMalloc(&input0_d, num_elems * sizeof(int));
    cudaMalloc(&input1_d, num_elems * sizeof(int));
    cudaMalloc(&dst_d, num_elems * sizeof(unsigned char));
    // 4. Host → Device 拷贝输入数据
    cudaMemcpy(input0_d, input0_h.data(), num_elems * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(input1_d, input1_h.data(), num_elems * sizeof(int), cudaMemcpyHostToDevice);
    // 5. 调用算子
    EqualOp<int>(input0_d, input1_d, dst_d, width, height, stride, (cudaStream_t)0);
    // 等待CUDA核函数执行完成
    cudaDeviceSynchronize();
    // 6. Device → Host 拷贝结果
    cudaMemcpy(dst_h.data(), dst_d, num_elems * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    std::cout << "EqualOp computation completed" << std::endl;
    for (unsigned char val : dst_h) {
        std::cout << static_cast<int>(val) << " ";  
    }
    std::cout << std::endl;
    cudaFree(input0_d);
    cudaFree(input1_d);
    cudaFree(dst_d);
    return 0;
}
```
---
## 114. LessEqualOp
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
template<typename T>
void LessEqualOp(
    const T* __restrict input0,
    const T* __restrict input1,
    unsigned char* __restrict dst,
    int width,
    int height,
    int stride,
    cudaStream_t stream
)
```
### 功能描述
LessEqualOp 是一个 CUDA 模板算子，实现了**逐元素“小于等于”比较**的并行计算。该算子会逐元素判断`input0[i] <= input1[i]`，并将比较结果以`unsigned char`类型的“0（不满足）/1（满足）”存储到输出张量`dst`中。通过 CUDA 核函数的并行调度，提升了元素级条件判断的计算效率，常用于张量的逐元素逻辑判断场景。
- 计算公式：
  $$
  \text{dst}[idx] = \begin{cases}
  1 & \text{if } \text{input0}[idx] \leq \text{input1}[idx] \\
  0 & \text{otherwise}
  \end{cases}
  $$
  其中线性索引 $idx$ 由张量的行、列索引与步长计算：
  $$
  idx = i \times \text{stride} + j
  $$
  变量定义：
  - $\text{input0} \in T^{\text{height} \times \text{stride}}$：待比较的输入张量 0，元素类型为 $T$，有效列数为 $\text{width}$
  - $\text{input1} \in T^{\text{height} \times \text{stride}}$：待比较的输入张量 1，元素类型为 $T$，有效列数为 $\text{width}$
  - $\text{dst} \in \text{unsigned char}^{\text{height} \times \text{stride}}$：输出张量，存储逐元素比较结果（1 表示满足 $\leq$，0 表示不满足）
  - $\text{width} \in \mathbb{N}^+$：输入/输出张量的有效列数
  - $\text{height} \in \mathbb{N}^+$：输入/输出张量的行数
  - $\text{stride} \in \mathbb{N}^+$：输入/输出张量的行步长（满足 $\text{stride} \geq \text{width}$，用于内存对齐）
  - $i \in [0, \text{height}-1]$：张量的行索引
  - $j \in [0, \text{width}-1]$：张量的有效列索引
### 参数说明
- **input0** (const T* __restrict, 入参): 待比较的输入张量 0 指针，指向 CUDA 设备内存，`__restrict`用于优化指针别名
- **input1** (const T* __restrict, 入参): 待比较的输入张量 1 指针，指向 CUDA 设备内存
- **dst** (unsigned char* __restrict, 出参): 输出张量指针，存储`input0 <= input1`的逐元素结果，指向 CUDA 设备内存
- **width** (int, 入参): 输入张量的宽度维度
- **height** (int, 入参): 输入张量的高度维度
- **stride** (int, 入参): 输入张量的步长（每行实际存储的元素数，通常≥width 以满足内存对齐）
- **stream** (cudaStream_t, 入参): 执行算子的 CUDA 流，用于管理异步计算任务
### 返回值
无返回值，比较结果直接写入`dst`张量中
### 约束与调用
- 所有张量（input0、input1、dst）必须存储在 CUDA 设备上
- 模板参数`T`的字节数需满足`sizeof (T) 能整除 16`（即`sizeof (T) ∈ {2,4,8,16}`），以适配核函数的分块计算逻辑
- 输入元素总数为`stride * height`，需确保 input0、input1 的存储长度不小于该值
- 支持的数据类型`T`：通常包括 float16、bfloat16、float32、float64 等符合字节数约束的数值类型
### 调用示例
```C++
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"  
#include "arithm.h"  
int main() {
    // 1. 定义输入参数（2x2矩阵，连续存储）
    const int width = 2;    
    const int height = 2;   
    const int stride = width; 
    const int num_elems = stride * height; 
    // 2. 构造Host端输入/输出数据
    std::vector<int> input0_h(num_elems, 1);  
    std::vector<int> input1_h(num_elems, 2); 
    std::vector<unsigned char> dst_h(num_elems, 0);  
    // 3. 分配Device端内存
    int* input0_d = nullptr;
    int* input1_d = nullptr;
    unsigned char* dst_d = nullptr;
    cudaMalloc(&input0_d, num_elems * sizeof(int));
    cudaMalloc(&input1_d, num_elems * sizeof(int));
    cudaMalloc(&dst_d, num_elems * sizeof(unsigned char));
    // 4. Host → Device 拷贝输入数据
    cudaMemcpy(input0_d, input0_h.data(), num_elems * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(input1_d, input1_h.data(), num_elems * sizeof(int), cudaMemcpyHostToDevice);
    // 5. 调用LessOp算子
    LessEqualOp<int>(input0_d, input1_d, dst_d, width, height, stride, (cudaStream_t)0);
    // 等待CUDA核函数执行完成
    cudaDeviceSynchronize();
    // 6. Device → Host 拷贝结果
    cudaMemcpy(dst_h.data(), dst_d, num_elems * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    std::cout << "LessEqualOp computation completed" << std::endl;
    for (unsigned char val : dst_h) {
        std::cout << static_cast<int>(val) << " ";  
    }
    std::cout << std::endl;
    cudaFree(input0_d);
    cudaFree(input1_d);
    cudaFree(dst_d);
    return 0;
}
```
---
## 115. NotEqualOp
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
template<typename T>
void NotEqualOp(
    const T* __restrict input0,
    const T* __restrict input1,
    unsigned char* __restrict dst,
    int width,
    int height,
    int stride,
    cudaStream_t stream
)
```
### 功能描述
NotEqualOp 算子实现了两个同类型输入张量的**逐元素不相等比较**操作，将比较结果（元素不相等时通常记为 1，相等时记为 0）写入输出张量。该算子基于 CUDA Kernel 封装，通过批量计算逻辑提升了逐元素比较的效率，适用于需要元素级不等判断的场景。
- 计算公式：
  $$
  \text{dst}[m, n] = 
  \begin{cases} 
  1, & \text{input0}[m \times \text{stride} + n] \neq \text{input1}[m \times \text{stride} + n] \\
  0, & \text{input0}[m \times \text{stride} + n] = \text{input1}[m \times \text{stride} + n]
  \end{cases}
  $$
  其中：
  - $\text{input0}$：第一个输入张量，元素类型为模板参数$T$（满足$16 \% \text{sizeof}(T) = 0$），存储于 CUDA 设备端，维度为$H \times \text{stride}$，$H = \text{height}$（算子入参，代表张量高度）
  - $\text{input1}$：第二个输入张量，与$\text{input0}$同类型、同维度，存储于 CUDA 设备端
  - $\text{dst}$：输出张量，元素类型为$\text{unsigned char}$，存储于 CUDA 设备端，维度为$H \times \text{stride}$，用于保存逐元素不相等的比较结果
  - $m \in \{0, 1, \dots, H-1\}$：张量的行索引
  - $n \in \{0, 1, \dots, W-1\}$：张量的有效列索引，$W = \text{width}$（算子入参，代表张量宽度），且满足$W \leq \text{stride}$
  - $\text{stride}$：算子入参，代表输入张量每行实际占用的元素个数（步长），用于适配内存对齐规则；对于$n \in \{W, W+1, \dots, \text{stride}-1\}$，$\text{dst}[m, n]$的取值无约束
  CUDA Kernel 批量比较优化逻辑：
  $$
  \text{batch\_cmp}(i) = \bigvee_{t=0}^{B-1} \left( \text{input0}[i \times B + t] \neq \text{input1}[i \times B + t] \right)
  $$
  其中：
  - $B = \frac{16}{\text{sizeof}(T)}$：单次批量比较的元素个数（基于 16 字节对齐的优化策略）
  - $i \in \{0, 1, \dots, \lfloor \frac{H \times \text{stride}}{B} \rfloor - 1\}$：批量计算索引
  - $\text{batch\_cmp}(i)$：批量比较结果（布尔值），若批量内任意元素不相等则为 1，否则为 0；最终通过位运算逐元素还原为$\text{dst}$的取值，以减少 CUDA 线程调度开销
### 参数说明
- **input0** (const T* __restrict, 入参): 第一个输入张量的 CUDA 设备端指针
- **input1** (const T* __restrict, 入参): 第二个输入张量的 CUDA 设备端指针
- **dst** (unsigned char* __restrict, 出参): 输出张量的 CUDA 设备端指针，存储逐元素不相等的比较结果
- **width** (int, 入参): 输入张量的宽度（单行列数）
- **height** (int, 入参): 输入张量的高度（行数）
- **stride** (int, 入参): 输入张量的步长（每行实际包含的元素个数，通常不小于 width）
- **stream** (cudaStream_t, 入参): 执行该操作的 CUDA 流
### 约束与调用
- 所有张量指针必须指向**CUDA 设备内存**
- 模板参数`T`需满足 `16 % sizeof (T) == 0`（即`sizeof (T)`为 2、4、8、16 等），以适配 Kernel 内的批量计算逻辑
- 输入张量`input0`/`input1`的元素总数需与`stride * height`一致
- 输出张量`dst`需提前分配足够的 CUDA 设备内存空间
### 调用示例
```C++
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "utils.h"  
#include "arithm.h"  
int main() {
    // 1. 定义输入参数（2x2矩阵，连续存储）
    const int width = 2;    
    const int height = 2;   
    const int stride = width; 
    const int num_elems = stride * height; 
    // 2. 构造Host端输入/输出数据
    std::vector<int> input0_h(num_elems, 1);  
    std::vector<int> input1_h(num_elems, 2); 
    std::vector<unsigned char> dst_h(num_elems, 0);  
    // 3. 分配Device端内存
    int* input0_d = nullptr;
    int* input1_d = nullptr;
    unsigned char* dst_d = nullptr;
    cudaMalloc(&input0_d, num_elems * sizeof(int));
    cudaMalloc(&input1_d, num_elems * sizeof(int));
    cudaMalloc(&dst_d, num_elems * sizeof(unsigned char));
    // 4. Host → Device 拷贝输入数据
    cudaMemcpy(input0_d, input0_h.data(), num_elems * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(input1_d, input1_h.data(), num_elems * sizeof(int), cudaMemcpyHostToDevice);
    // 5. 调用算子
    NotEqualOp<int>(input0_d, input1_d, dst_d, width, height, stride, (cudaStream_t)0);
    // 等待CUDA核函数执行完成
    cudaDeviceSynchronize();
    // 6. Device → Host 拷贝结果
    cudaMemcpy(dst_h.data(), dst_d, num_elems * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    std::cout << "NotEqualOp computation completed" << std::endl;
    for (unsigned char val : dst_h) {
        std::cout << static_cast<int>(val) << " ";  
    }
    std::cout << std::endl;
    cudaFree(input0_d);
    cudaFree(input1_d);
    cudaFree(dst_d);
    return 0;
}
```
---
## 116. BitAndOp
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
template<typename T, typename D>
void BitAndOp(
    const T* __restrict input0,
    const T* __restrict input1,
    const unsigned char* __restrict mask,
    D* __restrict dst,
    int width,
    int height,
    int stride,
    cudaStream_t stream
)
```
### 功能描述
BitAndOp 算子实现了**基于掩码的并行按位与运算**，通过 CUDA 核函数异步执行：根据掩码是否非空，自动选择“带掩码”或“无掩码”的核函数，减少冗余计算的同时提升并行效率，适用于图像处理等需逐元素按位与的场景。
### 计算公式：
$$
  \text{dst}[i, j] = 
  \begin{cases} 
  \text{input0}[i, j] \& \text{input1}[i, j], & \text{mask}[i, j] \neq 0 \land \text{mask} \neq \text{NULL} \\
  \text{input0}[i, j] \& \text{input1}[i, j], & \text{mask} = \text{NULL} \\
  0, & \text{mask}[i, j] = 0 \land \text{mask} \neq \text{NULL}
  \end{cases}
$$
  其中：
  - $i \in [0, \text{height}-1]$ 是数据的行索引
  - $j \in [0, \text{width}-1]$ 是数据的列索引（有效计算列范围）
  - $\text{input0} \in \mathbb{R}^{\text{height} \times \text{stride}}$ 是第一个输入张量（CUDA 设备端）
  - $\text{input1} \in \mathbb{R}^{\text{height} \times \text{stride}}$ 是第二个输入张量（CUDA 设备端）
  - $\text{mask} \in \{0, 1\}^{\text{height} \times \text{stride}}$ 是掩码张量（CUDA 设备端），$\text{NULL}$ 表示无掩码参与计算
  - $\text{dst} \in \mathbb{R}^{\text{height} \times \text{stride}}$ 是输出张量（CUDA 设备端），存储按位与运算结果
  - $\&$ 表示逐元素按位与运算（bitwise AND）
  - $\text{height}$ 是数据的高度维度，对应张量的总行数
  - $\text{width}$ 是数据的有效宽度维度（实际参与按位与计算的列数）
  - $\text{stride}$ 是数据的行步长（每行实际存储的元素总数，满足 $\text{stride} \geq \text{width}$）
  - $\mathbb{R}^{\text{height} \times \text{stride}}$ 表示维度为 $\text{height} \times \text{stride}$ 的实数张量空间（实际存储为 CUDA 设备端的数值型数据）
### 参数说明
- **input0** (const T* __restrict, 入参): 第一个输入数据的设备指针，__restrict 标识指针无内存别名
- **input1** (const T* __restrict, 入参): 第二个输入数据的设备指针，与 input0 做逐元素按位与
- **mask** (const unsigned char* __restrict, 入参): 掩码数据的设备指针，非空时启用掩码逻辑
- **dst** (D* __restrict, 出参): 运算结果的输出设备指针
- **width** (int, 入参): 数据的宽度维度
- **height** (int, 入参): 数据的高度维度
- **stride** (int, 入参): 数据的行步长（每行包含的元素数量）
- **stream** (cudaStream_t, 入参): CUDA 异步流，用于控制核函数的执行队列
### 约束与调用
- 所有指针指向的内存必须位于 CUDA 设备上
- 模板参数`T`/`D`需与核函数`bit_and<T>`的类型约束兼容
- 当`mask`非空时，掩码数据的元素数量需与输入数据（`stride * height`）匹配
- 线程配置（`num_threads=512`）需满足 CUDA 设备的线程块规格要求
## 117. BitOrOp
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
template<typename T, typename D>
void BitOrOp(
    const T* __restrict input0,
    const T* __restrict input1,
    const unsigned char* __restrict mask,
    D* __restrict dst,
    int width,
    int height,
    int stride,
    cudaStream_t stream
);
```
### 功能描述
BitOrOp 算子实现了基于掩码（可选）的按位或运算的 CUDA 并行加速操作。根据是否传入掩码，分别调用带掩码/无掩码的 CUDA 核函数，对输入张量进行按位或计算并输出结果，用于高效处理大规模数据的按位运算场景。
- 计算公式：
  $$
  \text{BitOrOp}(\text{input0}, \text{input1}, \text{mask}, \text{dst}) = 
  \begin{cases} 
  \text{dst}[x] = \text{input0}[x] \mid \text{input1}[x] & \text{if } \text{mask} = \text{nullptr} \\
  \text{dst}[x] = 
  \begin{cases} 
  \text{input0}[x] \mid \text{input1}[x] & \text{if } \text{mask}[x] = 1 \\
  0 & \text{if } \text{mask}[x] = 0 
  \end{cases} & \text{if } \text{mask} \neq \text{nullptr}
  \end{cases}
  $$
  其中：
  - $\text{input0} \in T^{H \times \text{stride}}$ 是第一个输入张量，$T$ 为支持按位或运算的数值类型
  - $\text{input1} \in T^{H \times \text{stride}}$ 是第二个输入张量，数据类型与 $\text{input0}$ 一致
  - $\text{mask} \in \{0,1\}^{H \times \text{stride}}$ 是掩码张量（可选），元素取值为 0 或 1
  - $\text{dst} \in D^{H \times \text{stride}}$ 是输出张量，$D$ 为与输入类型兼容的输出数据类型
  - $\mid$ 表示按位或运算符，执行二进制位级“或”运算（对应位任意为 1 则结果位为 1）
  - $H$ 是张量的高度（对应参数 $\text{height}$）
  - $\text{stride}$ 是张量的行步长（对应参数 $\text{stride}$），表示一行数据的实际存储长度
  - $x \in [0, \text{num\_elems}-1]$ 是张量元素的一维索引
  算子的元素总数计算：
  $$
  \text{num\_elems} = \text{stride} \times \text{height}
  $$
  输入类型对应的并行处理粒度：
  $$
  N = \frac{16}{\text{sizeof}(T)}
  $$
  核函数的网格大小计算：
  $$
  \text{gridsize} = \frac{\text{num\_elems} + \text{num\_threads} \times N - 1}{\text{num\_threads} \times N}
  $$
  其中：
  
  - $\text{num\_threads} = 512$ 是核函数的线程块大小
### 参数说明
- **input0** (const T* __restrict, 入参): 第一个输入张量指针，`__restrict`表示无别名
- **input1** (const T* __restrict, 入参): 第二个输入张量指针，`__restrict`表示无别名
- **mask** (const unsigned char* __restrict, 入参): 掩码张量指针（可选），`__restrict`表示无别名；非空时启用掩码逻辑
- **dst** (D* __restrict, 出参): 输出张量指针，`__restrict`表示无别名
- **width** (int, 入参): 输入/输出数据的宽度
- **height** (int, 入参): 输入/输出数据的高度
- **stride** (int, 入参): 输入/输出数据的步长（一行数据的实际存储长度）
- **stream** (cudaStream_t, 入参): CUDA 流，用于指定核函数的执行流
### 返回值
无返回值，计算结果直接写入`dst`张量中
### 约束与调用
- 所有指针对应的内存必须位于 CUDA 设备上
- 模板参数`T`为输入数据类型，`D`为输出数据类型
- 核函数的线程块大小固定为 512，网格大小由元素总数、线程块大小及数据类型宽度共同计算得出
- 支持的数据类型需匹配`bit_or<T>`的实现逻辑
## 118. BitXorOp
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
template<typename T, typename D>
void BitXorOp(
    const T* __restrict input0,
    const T* __restrict input1,
    const unsigned char* __restrict mask,
    D* __restrict dst,
    int width,
    int height,
    int stride,
    cudaStream_t stream
);
```
### 功能描述
BitXorOp 算子实现了两个输入张量的按位异或操作，支持**带掩码**和**不带掩码**两种计算模式；通过 CUDA 核函数并行加速运算，减少内存访问开销，提升张量按位逻辑运算的处理效率。
- 计算公式：
  $$
  \text{dst}[i, j] = 
  \begin{cases} 
  \text{input0}[i, j] \oplus \text{input1}[i, j], & \text{mask} = \text{null} \\
  (\text{input0}[i, j] \oplus \text{input1}[i, j]) \cdot \mathbb{I}(\text{mask}[i, j] = 1), & \text{mask} \neq \text{null}
  \end{cases}
  $$
  其中：
  - $i \in \{0, 1, ..., \text{height}-1\}$ 是张量的行索引
  - $j \in \{0, 1, ..., \text{width}-1\}$ 是张量的列索引
  - $\oplus$ 表示按位异或运算（bitwise XOR），对两个输入元素的每一位执行「相同为 0，不同为 1」的逻辑运算
  - $\mathbb{I}(\cdot)$ 是指示函数，当括号内条件为真时取值 1，否则取值 0
  - $\text{input0}[i, j] \in \mathbb{T}$ 是第一个输入张量在$(i, j)$位置的元素，$\mathbb{T}$ 为输入数据类型集合（支持 uint16、uint32、uint64 等满足$16/\text{sizeof}(T) \in \mathbb{N}^+$的类型）
  - $\text{input1}[i, j] \in \mathbb{T}$ 是第二个输入张量在$(i, j)$位置的元素，与$\text{input0}$数据类型一致
  - $\text{mask}[i, j] \in \{0, 1\}$ 是掩码张量在$(i, j)$位置的元素，1 表示保留异或结果，0 表示将结果置 0
  - $\text{dst}[i, j] \in \mathbb{D}$ 是输出张量在$(i, j)$位置的元素，$\mathbb{D}$ 为输出数据类型集合（与输入类型兼容）
### 参数说明
- **T** (模板参数): 输入张量`input0`、`input1`的数据类型
- **D** (模板参数): 输出张量`dst`的数据类型
- **input0** (const T* __restrict, 入参): 第一个输入张量的指针（`__restrict`表示无内存别名）
- **input1** (const T* __restrict, 入参): 第二个输入张量的指针（`__restrict`表示无内存别名）
- **mask** (const unsigned char* __restrict, 入参，可选): 掩码张量指针；非空时执行带掩码的异或计算，为空时执行无掩码计算
- **dst** (D* __restrict, 出参): 输出张量指针，用于存储按位异或的计算结果
- **width** (int, 入参): 输入/输出张量的宽度
- **height** (int, 入参): 输入/输出张量的高度
- **stride** (int, 入参): 输入/输出张量的步长（每行元素的数量）
- **stream** (cudaStream_t, 入参): 执行 CUDA 核函数的流，用于控制计算的异步执行
### 约束与调用
- 所有张量（`input0`、`input1`、`mask`、`dst`）必须位于 CUDA 设备上
- 输入类型`T`需满足`16 / sizeof (T)`为整数（即`T`的字节数为 2、4、8、16 等，匹配`BytesToType`的特化类型）
- 张量元素总数需满足`num_elems = stride * height`，与核函数的计算维度匹配
- 支持的数类型需匹配`BytesToType`及`copy`函数的特化类型（如 uint16、uint32、uint64、float4 等）
## 119. CountNoZeroOp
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
  - $\mathbb{I}(\cdot)$ 是指示函数，满足条件时取值为$1$，否则为$0$
  - $\text{input}[i \times \text{stride} + j] \in \mathbb{T}$ 是输入张量在$(i, j)$位置的元素，$\mathbb{T}$ 为支持的数值类型（int、short、float、double、unsigned char 等）
  - $\text{mask}[i \times \text{stride} + j] \in \{0,1\}$ 是掩码张量在$(i, j)$位置的元素，$1$表示统计该位置，$0$表示跳过
  - $\text{count}_{\text{non-zero}} \in \mathbb{D}$ 是无掩码时的非零元素总数，$\mathbb{D}$ 为整数类型（如 int32、int64）
  - $\text{count}_{\text{non-zero}}^{\text{masked}} \in \mathbb{D}$ 是带掩码时的非零元素总数
  - $\text{height} \in \mathbb{N}^+$ 是输入张量的高度维度大小
  - $\text{width} \in \mathbb{N}^+$ 是输入张量的宽度维度大小
  - $\text{stride} \in \mathbb{N}^+$ 是输入张量的内存步长（单行列数对应的内存偏移量，满足$\text{stride} \geq \text{width}$）
  并行计算时，算子将二维统计任务拆分到线程块/线程中，单线程负责的子区域计数归约公式为：
  $$
  \text{count}_{\text{thread}} = \sum_{(i,j) \in \Omega_{\text{thread}}} \mathbb{I}\left( \text{cond}(i,j) \right)
  $$
  $$
  \text{count}_{\text{non-zero}} = \sum_{\text{thread} \in \text{all\_threads}} \text{count}_{\text{thread}}
  $$
  其中：
  - $\Omega_{\text{thread}}$ 是单个线程负责统计的$(i, j)$位置集合
  - $\text{cond}(i, j)$ 是统计条件（无掩码时为$\text{input}[i \times \text{stride} + j] \neq 0$，带掩码时为$\text{mask}[i \times \text{stride} + j] = 1 \land \text{input}[i \times \text{stride} + j] \neq 0$）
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
## 120. MeanStdevOp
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
  - $x_{i, j} \in \mathbb{R}$ 是输入张量$\text{input}$中第$i$行第$j$列的有效元素，实际存储位置为$\text{input}[i \times \text{stride} + j]$
  - $\mu \in \mathbb{R}$ 是输入张量所有有效元素的均值，计算结果写入$\text{mean}$指针指向的 CUDA 设备内存
  - $\sigma \in \mathbb{R}$ 是输入张量所有有效元素的总体标准差，计算结果写入$\text{std}$指针指向的 CUDA 设备内存
  - $W \in \mathbb{N}^+$ 是输入张量的有效宽度（对应算子参数$\text{width}$）
  - $H \in \mathbb{N}^+$ 是输入张量的高度（对应算子参数$\text{height}$）
  - $\text{stride} \in \mathbb{N}^+$ 是输入张量的存储步长（每行实际存储的元素数，需满足$\text{stride} \geq W$）
  - $\mathbb{N}^+$ 表示正整数集合
  若需计算样本标准差（除以$W \times H - 1$），算子可扩展为：
  $$
  \sigma_{\text{sample}} = \sqrt{\frac{1}{W \times H - 1} \sum_{i=0}^{H-1} \sum_{j=0}^{W-1} (x_{i,j} - \mu)^2}
  $$
  其中$\sigma_{\text{sample}} \in \mathbb{R}$ 为样本标准差，适用于小批量数据统计场景。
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
## 121. fused_postprocess_yuv420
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
  该算子实现$float$类型 RGB 数据到$uint8_t$类型 YUV420 格式的转换，包含数据缩放、颜色空间转换与格式排布：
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
  - $inputData \in \mathbb{R}^{height \times width \times 3}$：$float$类型输入张量，存储每个像素的$R、G、B$通道值（对应索引$0、1、2$）
  - $yuv420Data \in \mathbb{U}^{height \times width + \frac{height \times width}{2}}$：$uint8_t$类型输出张量，存储 YUV420 格式数据
  - $width, height \in \mathbb{N}^+$：目标图像的宽度与高度
  - $scale \in \mathbb{R}^+$：输入数据的缩放因子
  - $R', G', B' \in \mathbb{N}$：缩放并裁剪后的 RGB 通道值，范围$[0,255]$
  - $Y (x, y), U (x, y), V (x, y) \in \mathbb{R}$：转换后的 YUV 分量值
  - $\text{avg}_{2×2}U (x, y)$：$2×2$像素块内$U$分量的均值
  - $\text{avg}_{2×2}V (x, y)$：$2×2$像素块内$V$分量的均值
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
## 122. fused_postprocess_nv12
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```c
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
  该算子实现$float$类型 RGB 数据到$uint8_t$类型 NV12 格式的转换，包含数据缩放、颜色空间转换与格式排布：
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
  - $inputData \in \mathbb{R}^{height \times width \times 3}$：$float$类型输入张量，存储每个像素的$R、G、B$通道值（对应索引$0、1、2$）
  - $nv12Data \in \mathbb{U}^{height \times width + \frac{height \times width}{2}}$：$uint8_t$类型输出张量，存储 NV12 格式数据
  - $width, height \in \mathbb{N}^+$：目标图像的宽度与高度
  - $scale \in \mathbb{R}^+$：输入数据的缩放因子
  - $R', G', B' \in \mathbb{N}$：缩放并裁剪后的 RGB 通道值，范围$[0,255]$
  - $Y (x, y), U (x, y), V (x, y) \in \mathbb{R}$：转换后的 YUV 分量值
  - $\text{avg}_{2×2}U (x, y)$：$2×2$像素块内$U$分量的均值
  - $\text{avg}_{2×2}V (x, y)$：$2×2$像素块内$V$分量的均值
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
## 123. fused_preprocess_nv12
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
  &\text{uv\_idx} = \text{width} \times \text{height} + \left\lfloor \frac{i}{2} \right\rfloor \times \text{width} + \left\lfloor \frac{j}{2} \right\rfloor \times 2 \\
  &U(i,j) = \text{nv12Data}[\text{uv\_idx}] \\
  &V(i,j) = \text{nv12Data}[\text{uv\_idx}+1] \\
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
  - $Y (i, j) \in \mathbb{Z}_{[0,255]}$ 是 NV12 格式中位置$(i, j)$的亮度分量
  - $U (i, j) \in \mathbb{Z}_{[0,255]}$ 是 NV12 格式中位置$(i, j)$的蓝色色度分量（色度 U）
  - $V (i, j) \in \mathbb{Z}_{[0,255]}$ 是 NV12 格式中位置$(i, j)$的红色色度分量（色度 V）
  - $i \in [0, \text{height}-1]$ 是图像行索引，$j \in [0, \text{width}-1]$ 是图像列索引
  - $\text{clip}(x, a, b) = \max\left (\min (x, b), a\right)$ 是数值裁剪函数，限制$x$在$[a, b]$范围内
  - $c \in \{0,1,2\}$ 是输出通道索引（0=R、1=G、2=B）
  - $\text{width} \in \mathbb{Z}_{>0}$ 是输入图像宽度，$\text{height} \in \mathbb{Z}_{>0}$ 是输入图像高度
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
## 124. fused_preprocess_yuv420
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
  - $Y (i, j) \in \mathbb{Z}_{[0,255]}$ 是 YUV420 格式中位置$(i, j)$的亮度分量
  - $U (i, j) \in \mathbb{Z}_{[0,255]}$ 是 YUV420 格式中位置$(i, j)$的蓝色色度分量（色度 U）
  - $V (i, j) \in \mathbb{Z}_{[0,255]}$ 是 YUV420 格式中位置$(i, j)$的红色色度分量（色度 V）
  - $i \in [0, \text{height}-1]$ 是图像行索引，$j \in [0, \text{width}-1]$ 是图像列索引
  - $\text{clip}(x, a, b) = \max\left (\min (x, b), a\right)$ 是数值裁剪函数，限制$x$在$[a, b]$范围内
  - $c \in \{0,1,2\}$ 是输出通道索引（0=R、1=G、2=B）
  - $\text{width} \in \mathbb{Z}_{>0}$ 是输入图像宽度，$\text{height} \in \mathbb{Z}_{>0}$ 是输入图像高度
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
- 
## 125. lightning_attention_decode
### 支持的产品型号
- CUDA 算力适配的 GPU 设备（需满足 CUDA 内核运行要求）
### 接口原型
```cpp
void lightning_attention_decode(
    const torch::Tensor q,
    const torch::Tensor k,
    const torch::Tensor v,
    const torch::Tensor past_kv,
    torch::Tensor output,
    float slope_h
);
```
### 功能描述
实现 Transformer 解码阶段的 Lightning Attention 计算，通过共享内存优化内存访问效率：
1. 将查询（q）、键（k）、值（v）及历史键值缓存（past_kv）加载到共享内存；
2. 计算注意力权重的缩放因子（ratio）；
3. 更新历史键值缓存（past_kv）；
4. 完成注意力加权求和并将结果写入 output 张量。
该算子通过内存访问融合与共享内存复用，提升了解码阶段注意力计算的性能。
- 计算公式：
### 计算公式：
$$
  \begin{align*}
  &\text{K}_{\text{total}} = \text{concat}([\text{past\_kv}_k, K], 2) \\
  &\text{V}_{\text{total}} = \text{concat}([\text{past\_kv}_v, V], 2) \\
  &\text{score} = \frac{Q \cdot \text{K}_{\text{total}}^T}{\sqrt{d_k}} \cdot \frac{1}{1 + \exp(-\text{slope\_h} \cdot \text{len}(\text{K}_{\text{total}}))} \\
  &\text{attn\_weight} = \text{softmax}(\text{score}) \\
  &\text{output} = \text{attn\_weight} \cdot \text{V}_{\text{total}} \\
  &\text{past\_kv} = \text{concat}([\text{past\_kv}, \text{concat}([K, V], 3)], 2)
  \end{align*}
$$
  其中：
  - $Q \in \mathbb{R}^{\text{bs} \times H \times 1 \times d_k}$ 是解码阶段单步查询张量，dtype∈{float16, bfloat16, float32}
  - $K \in \mathbb{R}^{\text{bs} \times H_k \times 1 \times d_k}$ 是解码阶段单步键张量，dtype∈{float16, bfloat16, float32}
  - $V \in \mathbb{R}^{\text{bs} \times H_k \times 1 \times d_v}$ 是解码阶段单步值张量，dtype∈{float16, bfloat16, float32}，通常$d_v = d_k$
  - $\text{past\_kv} = (\text{past\_kv}_k, \text{past\_kv}_v) \in \mathbb{R}^{\text{bs} \times H_k \times L_{\text{past}} \times (d_k + d_v)}$ 是历史键值缓存张量，dtype∈{float16, bfloat16, float32}，入参/出参
  - $\text{output} \in \mathbb{R}^{\text{bs} \times H \times 1 \times d_v}$ 是注意力计算输出张量，dtype∈{float16, bfloat16, float32}
  - $\text{slope\_h} \in \mathbb{R}$ 是注意力权重缩放斜率参数
  - $\text{concat}([T_1, T_2], dim)$ 表示沿$dim$维度拼接张量$T_1$和$T_2$
  - $\text{softmax}(\cdot)$ 表示沿序列维度（第 2 维）的 softmax 归一化操作
  - $\text{len}(\cdot)$ 表示张量沿序列维度的长度计算，$\text{len}(\text{K}_{\text{total}}) = L_{\text{past}} + 1$
  - $\text{bs}$ 是 batch 大小，$H$ 是查询注意力头数，$H_k$ 是键值注意力头数（GQA/MQA 配置下$H_k \leq H$）
  - $d_k$ 是键/查询头维度（head size），$d_v$ 是值头维度，$L_{\text{past}}$ 是历史序列长度
  - $\cdot^T$ 表示张量在最后两个维度的转置操作，$\cdot$ 表示矩阵乘法（最后两个维度）
  - $\exp (\cdot)$ 表示逐元素指数运算，$\sqrt{\cdot}$ 表示开平方运算
  - $+$ 表示逐元素加法，$\cdot$（缩放因子与分数的相乘）表示逐元素乘法
  - $[:, a: b]$ 表示张量沿指定维度取$a$到$b$的切片（CUDA 内核中共享内存加载/存储时的索引操作）
### 参数说明
- **q** (torch.Tensor, 入参): 注意力查询张量，需位于 CUDA 设备且为连续张量
- **k** (torch.Tensor, 入参): 注意力键张量，需位于 CUDA 设备且为连续张量
- **v** (torch.Tensor, 入参): 注意力值张量，需位于 CUDA 设备且为连续张量
- **past_kv** (torch.Tensor, 入参/出参): 历史键值对缓存，计算中会更新该缓存，需位于 CUDA 设备且为连续张量
- **output** (torch.Tensor, 出参): 注意力计算输出张量，结果直接写入此处，需位于 CUDA 设备且为连续张量
- **slope_h** (float, 入参): 用于计算注意力权重缩放因子的参数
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
---
