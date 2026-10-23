

## 1. fused_bias_dropout

### 支持的产品型号

- Metax C500/C550/C588/C600 系列

### 层次组织
- LMDeploy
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
- $\text{input}$ ：输入张量，形状记为 $S = (s_1, s_2, ..., s_n)$ ， $n$ 为张量维度数
- $\text{residual}$ ：残差张量，形状与 $\text{input}$ 完全一致（即 $S = (s_1, s_2, ..., s_n)$ ），用于与输入张量执行逐元素相加
- $\text{output}$ ：输出张量，形状与 $\text{input}$ 完全一致（即 $S = (s_1, s_2, ..., s_n)$ ），存储逐元素相加的结果
- $[i_1, i_2, ..., i_n]$ ：张量任意位置的多维索引，满足 $0 \leq i_k < s_k$ （ $k = 1, 2, ..., n$ ），覆盖张量所有元素
- $+$ ：逐元素加法运算符号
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
## 2. fused_rope_fwd
### 支持的产品型号
- Metax C500/C550/C588/C600 系列
### 层次组织
- LMDeploy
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
  对 $QKV$ 张量中的 Query（ $Q$ ）和 Key（ $K$ ）分别执行旋转位置编码变换，核心公式如下：

$$
  \begin{cases}
  q'_0 = q_0 \cdot \cos(\theta) - q_1 \cdot \sin(\theta) \\
  q'_1 = q_0 \cdot \sin(\theta) + q_1 \cdot \cos(\theta) \\
  k'_0 = k_0 \cdot \cos(\theta) - k_1 \cdot \sin(\theta) \\
  k'_1 = k_0 \cdot \sin(\theta) + k_1 \cdot \cos(\theta)
  \end{cases}
$$

  其中：
- $qkv \in \mathbb{R}^{\text{seq} \times \text{qkv\\_num} \times \text{num\\_head} \times \text{head\\_dim}}$ ：输入的 $QKV$ 融合张量
- $q_0, q_1 \in \mathbb{R}^{\text{seq} \times \text{num\\_head} \times \text{head\\_dim\\_half}}$ ： $Q$ 张量在 $\text{head\\_dim}$ 维度拆分后的两部分（ $\text{head\\_dim\\_half} = \text{head\\_dim}/2$ ）
- $k_0, k_1 \in \mathbb{R}^{\text{seq} \times \text{num\\_head} \times \text{head\\_dim\\_half}}$ ： $K$ 张量在 $\text{head\\_dim}$ 维度拆分后的两部分
- $\cos (\theta), \sin (\theta) \in \mathbb{R}^{\text{seq} \times \text{head\\_dim\\_half}}$ ：对应位置的余弦、正弦位置编码张量
- $\text{seq}$ ：序列长度， $\text{qkv\\_num}$ ： $Q/K/V$ 的数量（通常为 $3$ ）， $\text{num\\_head}$ ：注意力头数， $\text{head\\_dim}$ ：单头维度
  变换后合并结果并更新至原 $QKV$ 张量：

$$
  \text{qkv}[..., :\text{head\\_dim\\_half}] = q'_0, \quad \text{qkv}[..., \text{head\\_dim\\_half}:] = q'_1
$$



$$
  \text{qkv}[..., :\text{head\\_dim\\_half}] = k'_0, \quad \text{qkv}[..., \text{head\\_dim\\_half}:] = k'_1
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
## 3. fused_rope_bwd
### 支持的产品型号
- Metax C500/C550/C588/C600 系列
### 层次组织
- LMDeploy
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
  对 $QKV$ 梯度张量中的 Query 梯度（ $\nabla q$ ）和 Key 梯度（ $\nabla k$ ）执行反向旋转变换，核心公式如下：

$$
  \begin{cases}
  \nabla q'_0 = \nabla q_0 \cdot \cos(\theta) + \nabla q_1 \cdot \sin(\theta) \\
  \nabla q'_1 = -\nabla q_0 \cdot \sin(\theta) + \nabla q_1 \cdot \cos(\theta) \\
  \nabla k'_0 = \nabla k_0 \cdot \cos(\theta) + \nabla k_1 \cdot \sin(\theta) \\
  \nabla k'_1 = -\nabla k_0 \cdot \sin(\theta) + \nabla k_1 \cdot \cos(\theta)
  \end{cases}
$$

  其中：
- $\nabla \text{qkv} \in \mathbb{R}^{\text{seq} \times \text{qkv\\_num} \times \text{num\\_head} \times \text{head\\_dim}}$ ：输入的 $QKV$ 融合梯度张量
- $\nabla q_0, \nabla q_1 \in \mathbb{R}^{\text{seq} \times \text{num\\_head} \times \text{head\\_dim\\_half}}$ ： $\nabla q$ 在 $\text{head\\_dim}$ 维度拆分后的两部分
- $\nabla k_0, \nabla k_1 \in \mathbb{R}^{\text{seq} \times \text{num\\_head} \times \text{head\\_dim\\_half}}$ ： $\nabla k$ 在 $\text{head\\_dim}$ 维度拆分后的两部分
- $\cos (\theta), \sin (\theta) \in \mathbb{R}^{\text{seq} \times \text{head\\_dim\\_half}}$ ：对应位置的余弦、正弦位置编码张量（与前向一致）
- $\text{seq}$ ：序列长度， $\text{qkv\\_num}$ ： $Q/K/V$ 的数量， $\text{num\\_head}$ ：注意力头数， $\text{head\\_dim}$ ：单头维度
  变换后合并结果并更新至原 $QKV$ 梯度张量：

$$
  \nabla \text{qkv}[..., :\text{head\\_dim\\_half}] = \nabla q'_0, \quad \nabla \text{qkv}[..., \text{head\\_dim\\_half}:] = \nabla q'_1
$$



$$
  \nabla \text{qkv}[..., :\text{head\\_dim\\_half}] = \nabla k'_0, \quad \nabla \text{qkv}[..., \text{head\\_dim\\_half}:] = \nabla k'_1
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
## 4. fused_bias_swiglu_fwd
### 支持的产品型号
- Metax C500/C550/C588/C600 系列
### 层次组织
- LMDeploy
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
- $\text{input} \in \mathbb{R}^{N \times M \times 2d}$ 是 CUDA 设备上的半精度（half/bfloat16）连续张量， $N$ 为 batch 维度， $M$ 为序列长度维度
- $d = \frac{\text{input.size (-1)}}{2}$ ，即输入最后一维长度的 1/2（hidden_size 的 1/2）
- $x_1$ 是输入张量沿最后一维拆分的前半部分， $x_2$ 是拆分的后半部分
- $b_1, b_2$ 为对应维度的偏置项（当前实现中暂未启用，默认为 0）
- $\sigma (z)$ 是 sigmoid 激活函数
- $\odot$ 表示逐元素乘法
- $\text{output} \in \mathbb{R}^{N \times M \times d}$ 是输出张量，与输入同设备、同数据类型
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
## 5. fused_bias_swiglu_bwd
### 支持的产品型号
- Metax C500/C550/C588/C600 系列
### 层次组织
- LMDeploy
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
- $d = \frac{\text{input.size (-1)}}{2}$ ，与前向计算中 $d$ 的定义一致
- $x_1, x_2$ 是输入张量沿最后一维拆分的两部分， $b_1, b_2$ 为偏置项（暂未启用，默认为 0）
- $\sigma (z)$ 是 sigmoid 函数， $\sigma' (z)$ 是 sigmoid 函数的导数
- $\nabla x_1$ 是拆分前半部分 $x_1$ 的梯度， $\nabla x_2$ 是拆分后半部分 $x_2$ 的梯度
- $\odot$ 表示逐元素乘法， $\text{concat}(\cdot, \cdot, \text{dim}=-1)$ 表示沿最后一维拼接
- $\nabla \text{input} \in \mathbb{R}^{N \times M \times 2d}$ 是输出的输入梯度张量，与原始输入 $\text{input}$ 维度、设备、数据类型完全一致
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
- Metax C500/C550/C588/C600 系列
### 层次组织
- LMDeploy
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
\text{input} \in \mathbb{R}^{\text{seq} \times \text{bs} \times \text{partition} \times (\text{q\\_num\\_head} + 2 \cdot \text{kv\\_num\\_head}) \cdot \text{head\\_dim}}
$$

输出张量形状：

$$
\text{output} \in \mathbb{R}^{\text{seq} \times \text{bs} \times 3 \times \text{q\\_num\\_head} \times \text{head\\_dim}}
$$

拆分输入为 Q、K、V 分量：

$$
\begin{cases}
\text{Q}_{\text{input}} = \text{input}[..., :\text{q\\_num\\_head} \cdot \text{head\\_dim}] \\
\text{K}_{\text{input}} = \text{input}[..., \text{q\\_num\\_head} \cdot \text{head\\_dim} : (\text{q\\_num\\_head} + \text{kv\\_num\\_head}) \cdot \text{head\\_dim}] \\
\text{V}_{\text{input}} = \text{input}[..., (\text{q\\_num\\_head} + \text{kv\\_num\\_head}) \cdot \text{head\\_dim} :]
\end{cases}
$$

KV 头重复次数：

$$
\text{repeat} = \frac{\text{q\\_num\\_head}}{\text{kv\\_num\\_head}}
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
\text{output}[..., 0, :, :] = \text{reshape}(\text{Q}_{\text{input}}, [\text{seq}, \text{bs}, \text{q\\_num\\_head}, \text{head\\_dim}]) \\
\text{output}[..., 1, :, :] = \text{reshape}(\text{K}_{\text{repeated}}, [\text{seq}, \text{bs}, \text{q\\_num\\_head}, \text{head\\_dim}]) \\
\text{output}[..., 2, :, :] = \text{reshape}(\text{V}_{\text{repeated}}, [\text{seq}, \text{bs}, \text{q\\_num\\_head}, \text{head\\_dim}])
\end{cases}
$$

其中：
- $\text{seq}$ 是序列长度
- $\text{bs}$ 是 batch 大小
- $\text{partition}$ 是张量在头维度的分片数
- $\text{q\\_num\\_head}$ 是查询头总数
- $\text{kv\\_num\\_head}$ 是键/值头总数
- $\text{head\\_dim}$ 是单个注意力头的维度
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
## 7. fused_repeat_kv_bwd
### 支持的产品型号
- Metax C500/C550/C588/C600 系列
### 层次组织
- LMDeploy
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
\text{input} \in \mathbb{R}^{\text{seq} \times \text{bs} \times 3 \times \text{q\\_num\\_head} \times \text{head\\_dim}}
$$

输出张量形状（前向输入梯度）：

$$
\text{output} \in \mathbb{R}^{\text{seq} \times \text{bs} \times \text{partition} \times \frac{(\text{q\\_num\\_head} + 2 \cdot \text{kv\\_num\\_head}) \cdot \text{head\\_dim}}{\text{partition}}}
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
\text{repeat} = \frac{\text{q\\_num\\_head}}{\text{kv\\_num\\_head}}
$$

累加 KV 梯度至原始头数：

$$
\begin{cases}
\text{K}_{\text{grad\\_agg}} = \text{sum}\left( 
    \text{reshape}(\text{K}_{\text{grad}}, [\text{seq}, \text{bs}, \text{repeat}, \text{kv\\_num\\_head}, \text{head\\_dim}]), 
    \text{dim}=2 
\right) \\
\text{V}_{\text{grad\\_agg}} = \text{sum}\left( 
    \text{reshape}(\text{V}_{\text{grad}}, [\text{seq}, \text{bs}, \text{repeat}, \text{kv\\_num\\_head}, \text{head\\_dim}]), 
    \text{dim}=2 
\right)
\end{cases}
$$

将各梯度分量展平为 2D（最后一维合并）：

$$
\text{Q}_{\text{grad\\_flat}} = \text{reshape}(\text{Q}_{\text{grad}}, [\text{seq}, \text{bs}, \text{q\\_num\\_head} \cdot \text{head\\_dim}])
$$



$$
\text{K}_{\text{grad\\_agg\\_flat}} = \text{reshape}(\text{K}_{\text{grad\\_agg}}, [\text{seq}, \text{bs}, \text{kv\\_num\\_head} \cdot \text{head\\_dim}])
$$



$$
\text{V}_{\text{grad\\_agg\\_flat}} = \text{reshape}(\text{V}_{\text{grad\\_agg}}, [\text{seq}, \text{bs}, \text{kv\\_num\\_head} \cdot \text{head\\_dim}])
$$

拼接展平后的梯度分量（沿最后一维）：

$$
\text{concat\\_grad} = \text{concat}(\text{Q}_{\text{grad\\_flat}}, \text{K}_{\text{grad\\_agg\\_flat}}, \text{V}_{\text{grad\\_agg\\_flat}}, \text{dim}=-1)
$$

分片输出梯度（还原为输入张量的形状）：

$$
\text{output} = \text{reshape}(\text{concat\\_grad}, [
    \text{seq}, \text{bs}, \text{partition}, \\
    \frac{(\text{q\\_num\\_head} + 2 \cdot \text{kv\\_num\\_head}) \cdot \text{head\\_dim}}{\text{partition}}
])
$$

约束条件：

$$
(\text{q\\_num\\_head} + 2 \cdot \text{kv\\_num\\_head}) \cdot \text{head\\_dim} \quad \text{必须能被} \quad \text{partition} \quad \text{整除}
$$

其中：
- $\text{seq}$ 是序列长度
- $\text{bs}$ 是 batch 大小
- $\text{partition}$ 是张量在头维度的分片数（用于张量并行）
- $\text{q\\_num\\_head}$ 是查询头总数
- $\text{kv\\_num\\_head}$ 是键/值头总数
- $\text{head\\_dim}$ 是单个注意力头的维度
- $\text{repeat}$ 是 KV 头在前向过程中重复的次数（必须为整数）
- $\text{concat\\_grad}$ 是拼接后的梯度张量（展平状态）
- $\text{K}_{\text{grad\\_agg}}$ 、 $\text{V}_{\text{grad\\_agg}}$ 是累加后的 KV 梯度（还原至原始 KV 头数）
- $\text{Q}_{\text{grad\\_flat}}$ 、 $\text{K}_{\text{grad\\_agg\\_flat}}$ 、 $\text{V}_{\text{grad\\_agg\\_flat}}$ 是各梯度展平后的中间变量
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
## 8. fused_gelu_fwd
### 支持的产品型号
- Metax C500/C550/C588/C600 系列
### 层次组织
- LMDeploy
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
- $\text{input} \in \mathbb{R}^{B \times S \times H}$ 为输入张量（ $B$=batchsize， $S$=序列长度， $H$=hidden 维度）；  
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
## 9. fused_gelu_bwd
### 支持的产品型号
- Metax C500/C550/C588/C600 系列
### 层次组织
- LMDeploy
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
\text{gelu\\_deriv}_{b, s, h} = 0.5 \cdot \left(1 + \text{erf}\left(\frac{T_{b, s, h}}{\sqrt{2}}\right)\right) + \frac{T_{b, s, h}}{\sqrt{2\pi}} \cdot \exp\left(-\frac{T_{b, s, h}^2}{2}\right)
$$

输入张量 $\text{input}$ 的梯度，链式法则传递上游梯度：  

$$
\text{output}_{b, s, h} = \text{input1}_{b, s, h} \cdot \text{gelu\\_deriv}_{b, s, h}
$$

其中：  
- $\text{input} \in \mathbb{R}^{B \times S \times H}$ 为前向输入张量；  
- $\text{input1} \in \mathbb{R}^{B \times S \times H}$ 为上游传递的梯度张量（对应前向输出 $\text{output}$ 的梯度）；  
- $\text{bias} \in \mathbb{R}^H$ 为前向使用的偏置张量；  
- $T$ 为前向加偏置后的中间张量（形状与 $\text{input}$ 一致）；  
- $\text{gelu\\_deriv}$ 为 GELU 函数在 $T$ 处的导数张量（形状与 $\text{input}$ 一致）；  
- $\text{output} \in \mathbb{R}^{B \times S \times H}$ 为最终输出张量（对应前向输入 $\text{input}$ 的梯度，形状与 $\text{input}$ 一致）；  
- $\text{erf}(\cdot)$ 为误差函数， $\exp (\cdot)$ 为指数函数。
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
## 10. moe_swiglu_dynamic_quantize
### 支持的产品型号
- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM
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
对于第 $k$ 个专家（ $k \in \{0, 1, ..., K-1\}$ ， $K = \text{total\\_experts\\_num}$ ）：

$$
X_k = \text{scatter\\_tokens}[s_k : s_k + c_k, :]
$$

其中：
- $s_k = \text{experts\\_tokens\\_start}[k]$ ：第 $k$ 个专家的 tokens 在 $\text{scatter\\_tokens}$ 中的起始索引
- $c_k = \text{experts\\_tokens\\_count}[k]$ ：第 $k$ 个专家包含的 tokens 数量
平滑缩放处理，对专家 $k$ 的 tokens 子集应用平滑缩放因子：

$$
X_k' = X_k \odot S_k
$$

其中：
- $S_k = \text{smooth\\_scale}[k, :] \in \mathbb{R}^D$ （ $D = \text{hidden\\_size}$ 为隐藏层维度）
- $\odot$ 表示逐元素乘法（ $S_k$ 广播至 $X_k$ 的形状 $[c_k, D]$ ）
逐 token 动态缩放因子计算，对于 $X_k'$ 中的第 $i$ 个 token $x'_i \in \mathbb{R}^D$ （ $i \in \{0, 1, ..., c_k-1\}$ ），计算其缩放因子：

$$
\text{scale}_i = \max_{j=1..D} |x'_{i,j}|
$$

动态量化输出，将缩放后的 token 值归一化到缩放因子范围内，得到量化结果：

$$
y_{s_k + i, :} = \frac{x'_{i, :}}{\text{scale}_i}
$$

同时记录该 token 对应的缩放因子：

$$
\text{per\\_tokens\\_scale}[s_k + i] = \text{scale}_i
$$

融合操作的单步表达式：

$$
\text{moe\\_swiglu\\_dynamic\\_quantize}(\text{scatter\\_tokens}, \text{smooth\\_scale}, \text{experts\\_tokens\\_start}, \text{experts\\_tokens\\_count}, K) = \left( y, \text{per\\_tokens\\_scale} \right)
$$

其中，
- $K = \text{total\\_experts\\_num}$ ：混合专家架构的专家总数
- $\text{scatter\\_tokens} \in \mathbb{R}^{N \times D}$ ：所有专家的分散 tokens 集合（ $N$ 为总 token 数）
- $D = \text{hidden\\_size}$ ：tokens 的隐藏层维度
- $y \in \mathbb{R}^{N \times D}$ ：量化后的输出张量（结果写入出参）
- $\text{per\\_tokens\\_scale} \in \mathbb{R}^N$ ：每个 token 对应的动态缩放因子（结果写入出参）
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
## 11. moe_softmax_topk
### 支持的产品型号
- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM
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
对于第 $k$ 个专家（ $k \in \{0, 1, ..., K-1\}$ ，其中 $K = \text{total\\_experts\\_num}$ ），从输入张量 scatter_tokens 中提取属于该专家的 tokens 子集 $X_k$ ：

$$
X_k = \text{scatter\\_tokens}[s_k : s_k + c_k, :]
$$

其中：
- $s_k = \text{experts\\_tokens\\_start}[k]$ ：第 $k$ 个专家的 tokens 在 scatter_tokens 中的起始索引。
- $c_k = \text{experts\\_tokens\\_count}[k]$ ：第 $k$ 个专家包含的 tokens 数量。
- 提取后， $X_k$ 的形状为 $[c_k, D]$ ，其中 $D = \text{hidden\\_size}$ 是隐藏层维度。
对提取出的专家 $k$ 的 tokens 子集 $X_k$ 应用平滑缩放因子 $S_k$ ：

$$
X_k' = X_k \odot S_k
$$

其中：
- $S_k = \text{smooth\\_scale}[k, :] \in \mathbb{R}^D$ ：第 $k$ 个专家的平滑缩放因子，其形状为 $[D]$ 。
- $\odot$ ：表示逐元素（element-wise）乘法。由于 $S_k$ 的形状为 $[D]$ ，它会被广播（broadcast）到与 $X_k$ 相同的形状 $[c_k, D]$ 后再进行乘法运算。
- 运算后， $X_k'$ 的形状仍为 $[c_k, D]$ 。
对于 $X_k'$ 中的第 $i$ 个 token（ $i \in \{0, 1, ..., c_k-1\}$ ），即向量 $x'_i \in \mathbb{R}^D$ ，计算其动态缩放因子 $\text{scale}_i$ ：

$$
\text{scale}_i = \max_{j=1..D} |x'_{i,j}|
$$

其中 $x'_{i, j}$ 是向量 $x'_i$ 的第 $j$ 个元素。 $\text{scale}_i$ 是该 token 在所有维度上绝对值的最大值。
使用计算出的缩放因子 $\text{scale}_i$ 对 token $x'_i$ 进行量化，并将结果写入输出张量 y 的对应位置。同时，记录该 token 的缩放因子。
量化输出：

$$
y_{s_k + i, :} = \frac{x'_{i, :}}{\text{scale}_i}
$$

这个操作将 $x'_i$ 的每个元素值归一化到 $[-1, 1]$ 的范围内（假设原始数据为浮点型）。结果写入 y 中从索引 $s_k + i$ 开始的行。
记录缩放因子：

$$
\text{per\\_tokens\\_scale}[s_k + i] = \text{scale}_i
$$

将计算出的 $\text{scale}_i$ 存入 per_tokens_scale 张量的对应位置，以便后续可能的反量化操作。
算子对所有专家（从 $k=0$ 到 $k=K-1$ ）重复上述步骤 1 到步骤 4。最终，y 张量将包含所有量化后的 tokens，per_tokens_scale 张量将包含每个 token 对应的缩放因子。
整个过程可以概括为：

$$
(\text{y}, \text{per\\_tokens\\_scale}) = \text{moe\\_swiglu\\_dynamic\\_quantize}(\text{scatter\\_tokens}, \text{smooth\\_scale}, \text{experts\\_tokens\\_start}, \text{experts\\_tokens\\_count}, K)
$$

其中：
- $\text{scatter\\_tokens} \in \mathbb{R}^{N \times D}$ ：输入，所有专家的 tokens 分散存储， $N$ 为总 token 数。
- $\text{y} \in \mathbb{R}^{N \times D}$ ：输出，量化后的 tokens，与 scatter_tokens 形状相同。
- $\text{per\\_tokens\\_scale} \in \mathbb{R}^N$ ：输出，每个 token 对应的动态缩放因子。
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
## 12. rms_norm_dynamic_per_token_quant
### 支持的产品型号
- Metax C500/C550/C588/C600 系列
### 层次组织
- LMDeploy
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
\text{after\\_res}_{b,s,h} = 
\begin{cases} 
\text{input}_{b,s,h} + \text{residual}_{b,s,h}, & \text{residual} \neq \text{None} \\
\text{input}_{b,s,h}, & \text{residual} = \text{None}
\end{cases}
$$

其中： $\text{after\\_res} \in \mathbb{R}^{B \times S \times H}$ ， $B$ 为 batch size， $S$ 为序列长度， $H$ 为单个 Token 的特征维度。
逐 Token 计算平方和, 对 after_res 的每个 Token（即每个 $(b, s)$ 位置），计算特征维度上的平方和：  

$$
\text{sum\\_sq}_{b,s} = \sum_{h=0}^{H-1} \text{after\\_res}_{b,s,h}^2
$$

其中： $\text{sum\\_sq} \in \mathbb{R}^{B \times S}$ 。
逐 Token 计算平方均值, 将平方和除以特征维度 $H$ ，得到每个 Token 的平方均值：  

$$
\text{mean\\_sq}_{b,s} = \frac{\text{sum\\_sq}_{b,s}}{H}
$$

其中： $\text{mean\\_sq} \in \mathbb{R}^{B \times S}$ 。
计算逐 Token RMS 值, 为避免除零，给平方均值加上数值稳定小量 var_epsilon 后开根号，得到每个 Token 的 RMS（Root Mean Square）值：  

$$
\text{rms}_{b,s} = \sqrt{\text{mean\\_sq}_{b,s} + \text{var\\_epsilon}}
$$

其中： $\text{rms} \in \mathbb{R}^{B \times S}$ ， $\text{var\\_epsilon} > 0$ （通常取 $10^{-6}$ ）。
逐 Token 量化缩放因子, 计算每个 Token 的缩放因子（用于后续量化），即 RMS 值的倒数：  

$$
\text{scales}_{b,s} = \frac{1}{\text{rms}_{b,s}}
$$

其中： $\text{scales} \in \mathbb{R}^{B \times S}$ （需保留该张量用于后续反量化）。
RMS 归一化, 将 after_res 除以逐 Token 的 RMS 值（通过广播匹配维度），实现逐 Token 的 RMS 归一化：  

$$
\text{normed}_{b,s,h} = \frac{\text{after\\_res}_{b,s,h}}{\text{rms}_{b,s}}
$$

其中： $\text{normed} \in \mathbb{R}^{B \times S \times H}$ （ $\text{rms}$ 通过`unsqueeze (-1)`扩展为 $B \times S \times 1$ ，与 $\text{after\\_res}$ 广播）。
权重与平滑缩放, 用 weight（特征维度权重）和 smooth_scale（特征维度平滑因子）对归一化结果做缩放，得到最终归一化中间结果：  

$$
\text{after\\_norm}_{b,s,h} = \text{normed}_{b,s,h} \cdot \text{weight}_h \cdot \text{smooth\\_scale}_h
$$

其中： $\text{weight} \in \mathbb{R}^H$ ， $\text{smooth\\_scale} \in \mathbb{R}^H$ （均通过广播匹配 $B \times S \times H$ 维度）。
逐 Token 动态量化, 将 after_norm 按逐 Token 的 scales 缩放到 int8 范围（ $-128 \sim 127$ ）: 

$$
\text{out}_{b,s,h} = \text{clamp}\left( \text{round}\left( \text{after\\_norm}_{b,s,h} \cdot \text{scales}_{b,s} \right), -128, 127 \right)
$$

其中： $\text{out} \in \mathbb{Z}^{B \times S \times H}$ （int8 类型），round () 为四舍五入函数，clamp () 为区间限制函数。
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
- Metax C500/C550/C588/C600 系列
### 层次组织
- LMDeploy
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
多头隐藏状态拆分，设输入 hidden_states 的形状为 $B \times S \times N \times D$ （ $B$=batch size， $S$=序列长度， $N$=总 Head 数， $D$=单个 Head 的特征维度），或展平形状 $B \times S \times (N \times D)$ 。算子首先按 Head 维度拆分，得到单个 Head 的隐藏状态张量：  

$$
\text{head\\_hidden}_{b,s,:} = \text{hidden\\_states}_{b,s,\text{head\\_idx} \times D : (\text{head\\_idx}+1) \times D}
$$

其中： $\text{head\\_idx}$ 为当前处理的 Head 索引（范围 $0 \sim N-1$ ）， $\text{head\\_hidden} \in \mathbb{R}^{B \times S \times D}$ 。
对每个 Head 的隐藏状态，在特征维度（ $D$ 维）上计算平方和：  

$$
\text{sum\\_sq}_{b,s} = \sum_{d=0}^{D-1} \text{head\\_hidden}_{b,s,d}^2
$$

其中： $\text{sum\\_sq} \in \mathbb{R}^{B \times S}$ 。
将平方和除以特征维度 $D$ ，得到每个 Token（ $b, s$ 位置）在该 Head 下的平方均值：  

$$
\text{mean\\_sq}_{b,s} = \frac{\text{sum\\_sq}_{b,s}}{D}
$$

其中： $\text{mean\\_sq} \in \mathbb{R}^{B \times S}$ 。
为避免除零，给平方均值加上数值稳定小量 var_epsilon 后开根号，得到每个 Token 的 RMS 值：  

$$
\text{rms}_{b,s} = \sqrt{\text{mean\\_sq}_{b,s} + \text{var\\_epsilon}}
$$

其中： $\text{rms} \in \mathbb{R}^{B \times S}$ ， $\text{var\\_epsilon} > 0$ （通常取 $10^{-6}$ ）。
将该 Head 的隐藏状态除以其 RMS 值，通过广播匹配维度，实现归一化：  

$$
\text{normed}_{b,s,d} = \frac{\text{head\\_hidden}_{b,s,d}}{\text{rms}_{b,s}}
$$

其中： $\text{normed} \in \mathbb{R}^{B \times S \times D}$ （ $\text{rms}$ 扩展为 $B \times S \times 1$ 后与 $\text{head\\_hidden}$ 广播）。
获取当前 Head 对应的权重，head_offset 定位，对归一化结果做缩放：  

$$
\text{scaled}_{b,s,d} = \text{normed}_{b,s,d} \times \text{weight}_{\text{head\\_idx},d}
$$

其中： $\text{weight} \in \mathbb{R}^{N \times D}$ （ $N$ 为总 Head 数）， $\text{scaled} \in \mathbb{R}^{B \times S \times D}$ 。
将所有 Head 的缩放后结果按原 Head 顺序拼接，得到最终输出张量：  

$$
\text{out}_{b,s,:} = \text{concat}\left( \text{scaled}_{\text{head\\_idx}=0}, \text{scaled}_{\text{head\\_idx}=1}, \dots, \text{scaled}_{\text{head\\_idx}=N-1} \right)
$$

其中： $\text{out} \in \mathbb{R}^{B \times S \times (N \times D)}$ ，与输入 hidden_states 形状一致）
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
## 14. rms_norm
### 支持的产品型号
- Metax C500/C550/C588/C600 系列
### 层次组织
- LMDeploy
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
\text{after\\_res}_{b,s,h} = 
\begin{cases} 
\text{input}_{b,s,h} + \text{residual}_{b,s,h}, & \text{residual} \neq \text{None} \\
\text{input}_{b,s,h}, & \text{residual} = \text{None}
\end{cases}
$$

其中： $\text{after\\_res} \in \mathbb{R}^{B \times S \times H}$ （ $B$=batch size， $S$=序列长度， $H$=特征维度），若`after_res`为 None 则仅在内部使用该融合结果。
对残差融合后的张量（记为 $X$ ，即 $\text{after\\_res}$ 或内部融合结果），在**特征维度（ $H$ 维）** 计算每个 $(b, s)$ 位置的平方和：  

$$
\text{sum\\_sq}_{b,s} = \sum_{h=0}^{H-1} X_{b,s,h}^2
$$

其中： $\text{sum\\_sq} \in \mathbb{R}^{B \times S}$ 。
将平方和除以特征维度 $H$ ，得到每个 $(b, s)$ 位置的平方均值：  

$$
\text{mean\\_sq}_{b,s} = \frac{\text{sum\\_sq}_{b,s}}{H}
$$

其中： $\text{mean\\_sq} \in \mathbb{R}^{B \times S}$ 。
为避免除零，给平方均值加上数值稳定小量 var_epsilon 后开根号，得到每个 $(b, s)$ 位置的 RMS 值：  

$$
\text{rms}_{b,s} = \sqrt{\text{mean\\_sq}_{b,s} + \text{var\\_epsilon}}
$$

其中： $\text{rms} \in \mathbb{R}^{B \times S}$ ， $\text{var\\_epsilon} > 0$ （通常取 $10^{-6}$ ）。
根据 rms_div 参数选择归一化计算方式（核心差异为“除法”或“乘法”，乘法更适配硬件指令优化）：  
- 当 $\text{rms\\_div} = \text{True}$ （除法模式）：  

$$
  \text{normed}_{b,s,h} = \frac{X_{b,s,h}}{\text{rms}_{b,s}}
$$

- 当 $\text{rms\\_div} = \text{False}$ （乘法模式，硬件友好）：  

$$
  \text{normed}_{b,s,h} = X_{b,s,h} \cdot \frac{1}{\text{rms}_{b,s}}
$$

  其中： $\text{normed} \in \mathbb{R}^{B \times S \times H}$ （ $\text{rms}$ 通过`unsqueeze (-1)`扩展为 $B \times S \times 1$ ，与 $X$ 广播匹配）。
  将归一化结果乘以特征维度的权重 weight，最终结果存入 out：  

$$
\text{out}_{b,s,h} = \text{normed}_{b,s,h} \cdot \text{weight}_h
$$

其中： $\text{weight} \in \mathbb{R}^H$ （通过广播匹配 $B \times S \times H$ 维度）。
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
## 15. all_reduce_max
### 支持的产品型号
- Metax C500/C550/C588/C600 系列
### 层次组织
- Common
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
    \text{all\\_reduce\\_max}(\mathbf{X}) = \left[ \max_{j=1}^D X_{i,j} \right]_{i=1}^N
$$

  其中：
- $\mathbf{X} \in \mathbb{R}^{N \times D}$ 是输入张量（形状为 [num_tokens, hidden_size]）
- $\text{all\\_reduce\\_max}(\mathbf{X}) \in \mathbb{R}^N$ 是输出张量（形状为 [num_tokens]）
- $V \in \mathbb{R}^{B \times H_k \times D \times S}$ 是分页值缓存
- $N$ 是 token 数量，对应代码中的 $\text{num\\_tokens}$
- $D$ 是隐藏维度，对应代码中的 $\text{hidden\\_size}$
- $X_{i, j}$ 表示输入张量 $\mathbf{X}$ 中第 $i$ 个 token 对应的第 $j$ 个隐藏维度元素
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
## 16. all_reduce_sum
### 支持的产品型号
- Metax C500/C550/C588/C600 系列
### 层次组织
- Common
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
    \text{all\\_reduce\\_sum}(\mathbf{X}) = \left[ \sum_{j=1}^D X_{i,j} \right]_{i=1}^N
$$

  其中：
- $\mathbf{X} \in \mathbb{R}^{N \times D}$ 是输入张量（形状为 [num_tokens, hidden_size]）
- $\text{all\\_reduce\\_sum}(\mathbf{X}) \in \mathbb{R}^N$ 是输出张量（形状为 [num_tokens]）
- $N$ 是 token 数量，对应代码中的 $\text{num\\_tokens}$
- $D$ 是隐藏维度，对应代码中的 $\text{hidden\\_size}$
- $X_{i, j}$ 表示输入张量 $\mathbf{X}$ 中第 $i$ 个 token 对应的第 $j$ 个隐藏维度元素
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
## 17. moe_gather
### 支持的产品型号
- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM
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
  \text{convergent\\_tokens}[\text{offset}_i, :] = \text{scatter\\_tokens}[i, :] \quad (i = 0, 1, ..., \text{num\\_tokens} - 1)
$$

  其中：
- $i$ ：分散令牌的索引，范围为 $[0, \text{num\\_tokens} - 1]$
- $\text{num\\_tokens}$ ：分散令牌的总数，即 $\text{scatter\\_tokens}$ 的第一维长度（ $\text{scatter\\_tokens.size}(0)$ ）
- $\text{hidden\\_size}$ ：令牌的隐藏层维度，即 $\text{scatter\\_tokens}$ 的第二维长度（ $\text{scatter\\_tokens.size}(1)$ ）
- $\text{offset}_i$ ：第 $i$ 个分散令牌对应的聚合位置偏移，即 $\text{scatter\\_tokens\\_offset}[i]$ ，需满足 $0 \leq \text{offset}_i < \text{convergent\\_tokens.size}(0)$ （聚合后令牌数）
- $\text{scatter\\_tokens}[i, :]$ ：第 $i$ 个分散令牌的完整向量（维度为 $[\text{hidden\\_size}]$ ）
- $\text{convergent\\_tokens}[\text{offset}_i, :]$ ：聚合后张量中对应偏移位置的令牌向量（维度为 $[\text{hidden\\_size}]$ ）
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
## 18. concat_and_cache_mla_grouped

### 支持的产品型号

- Metax C500/C550/C588/C600/C600U/C600UL 系列
### 层次组织
- vLLM

### 接口原型

```python
def concat_and_cache_mla_grouped(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache_ptrs: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
    block_stride: int,
    entry_stride: int
) -> None
```

### 功能描述

concat_and_cache_mla_grouped 算子是面向 MLA（Multi-head Latent Attention）架构的分层分组 KV 缓存融合算子，将多层（Layer-wise）的 KV 压缩表示（`kv_c`）与位置编码分量（`k_pe`）沿特征维度拼接，并根据槽位映射（`slot_mapping`）写入对应层的分页 KV 缓存中。该算子通过单步 CUDA 核函数完成多层的特征拼接与缓存定向插入，减少解码阶段的内存读写开销与 kernel 启动次数，提升大模型推理效率。

* 计算公式：

特征拼接，将 `kv_c` 与 `k_pe` 沿最后一维（特征维度）拼接，生成完整的 KV 缓存条目：

$$
\mathrm{kv}_{entry}[l, t, :] = \mathrm{concat}\left(\mathrm{kv}_{c}[l, t, :], \mathrm{k}_{pe}[l, t, :]\right)
$$

其中拼接后特征维度满足：

$$
d_{entry} = d_{kv c} + d_{k pe} = \mathrm{kv lora rank} + \mathrm{pe dim}
$$

缓存写入，根据 `slot_mapping` 提供的缓存槽位索引，将拼接后的 KV 条目写入对应层的分页缓存：

$$
\mathrm{kv}_{cache}(l)\left[\left\lfloor \frac{\mathrm{slot}_{mapping}[l, t]}{\mathrm{block}_{size}} \right\rfloor, \mathrm{slot}_{mapping}[l, t] \bmod \mathrm{block}_{size}, :\right] = \mathrm{concat}\left(\mathrm{kv}_{c}[l, t, :], \mathrm{k}_{pe}[l, t, :]\right)
$$

其中：

* `l ∈ [0, L)`：层索引，`L` 为层数（num_layers）
* `t ∈ [0, T)`：token 索引，`T` 为 token 数（num_tokens）
* `kv_c` 维度为 `[L, T, d_kv_c]`：KV 压缩表示（LoRA 低秩投影后的特征），bf16
* `k_pe` 维度为 `[L, T, d_pe]`：键位置编码分量，bf16
* `kv_cache_ptrs` 维度为 `[L]`：各层 KV 缓存的基地址指针数组（int64, 设备端）
* `slot_mapping` 维度为 `[L, T]`：缓存槽位映射张量，指定每个 token 在对应层缓存中的线性槽位索引
* `block_size`：单个缓存块的槽位数量（分页大小）
* `block_stride`：缓存块之间的步长（用于计算块基址偏移）
* `entry_stride`：单个缓存条目的步长（用于计算条目内存偏移）

缓存地址计算，通过 `kv_cache_ptrs` 获取第 `l` 层缓存的基地址，结合槽位索引计算最终写入地址：

$$
\mathrm{addr} = \mathrm{kv}_{cache ptrs}[l] + \left\lfloor \frac{\mathrm{slot}_{mapping}[l, t]}{\mathrm{block}_{size}} \right\rfloor \times \mathrm{block}_{stride} + (\mathrm{slot}_{mapping}[l, t] \bmod \mathrm{block}_{size}) \times \mathrm{entry}_{stride}
$$

### 参数说明

* `kv_c` (torch.Tensor, 入参): KV 压缩表示张量，形状为 `[num_layers, num_tokens, kv_lora_rank]`，数据类型为 bfloat16，存储各层待写入的 KV 特征（LoRA 低秩投影结果）
* `k_pe` (torch.Tensor, 入参): 键位置编码分量张量，形状为 `[num_layers, num_tokens, pe_dim]`，数据类型为 bfloat16，存储各层待拼接的键位置特征
* `kv_cache_ptrs` (torch.Tensor, 入参): 各层 KV 缓存基地址指针张量，形状为 `[num_layers]`，数据类型为 int64，存储设备端各层缓存的内存起始地址
* `slot_mapping` (torch.Tensor, 入参): 缓存槽位映射张量，形状为 `[num_layers, num_tokens]`，数据类型为 int64，指定每个 token 在对应层缓存中的线性槽位索引
* `block_size` (int, 入参): 单个缓存块的槽位数量（分页大小）
* `block_stride` (int, 入参): 缓存块之间的步长（用于计算块基址偏移）
* `entry_stride` (int, 入参): 单个缓存条目的步长（用于计算条目内存偏移）

### 返回值

无返回值，计算结果直接写入 `kv_cache_ptrs` 指向的各层 KV 缓存中。

### 约束与调用

* 所有输入张量必须位于 CUDA 设备上
* 支持的数据类型：bfloat16 (at::ScalarType::BFloat16)
* `kv_c` 必须为 3 维张量，形状为 `[num_layers, num_tokens, kv_lora_rank]`
* `k_pe` 必须为 3 维张量，形状为 `[num_layers, num_tokens, pe_dim]`，且第一维（num_layers）与第二维（num_tokens）需与 `kv_c` 完全匹配
* `kv_cache_ptrs` 必须为 1 维张量，形状为 `[num_layers]`，数据类型为 int64，存储设备端有效的缓存基地址
* `slot_mapping` 必须为 2 维张量，形状为 `[num_layers, num_tokens]`，数据类型为 int64，其元素值需满足：

$$
0 \leq \mathrm{slot}_{mapping}[l, t] < \mathrm{max}_{cache size}
$$

* `block_size`、`block_stride`、`entry_stride` 必须为正整数，且满足内存布局一致性约束
* 算子内部通过 PDL (Programmatic Dependent Launch) 机制优化 kernel 启动延迟
* 当 `num_tokens` 为 0 时，算子直接返回，不执行任何计算


### 调用示例

```python
import torch
import mcoplib.op as op

# 定义运行设备
device = "cuda"

# 定义算子所需的参数
num_layers = 4          # L
num_tokens = 8          # T
kv_lora_rank = 512      # kv_c 特征维度
pe_dim = 64             # k_pe 特征维度
block_size = 16         # 分页缓存块大小
num_blocks = 128        # 缓存块数量

# 创建输入张量：KV 压缩表示
kv_c = torch.randn(
    num_layers, num_tokens, kv_lora_rank,
    dtype=torch.bfloat16, device=device
)

# 创建输入张量：键位置编码分量
k_pe = torch.randn(
    num_layers, num_tokens, pe_dim,
    dtype=torch.bfloat16, device=device
)

# 创建各层 KV 缓存（模拟分页缓存）
entry_dim = kv_lora_rank + pe_dim  # 576
kv_caches = [
    torch.zeros(num_blocks, block_size, entry_dim, dtype=torch.bfloat16, device=device)
    for _ in range(num_layers)
]

# 创建缓存基地址指针张量（存储各层缓存的起始地址）
# 注意：实际使用中应使用 torch.data_ptr() 获取设备端地址
kv_cache_ptrs = torch.tensor(
    [cache.data_ptr() for cache in kv_caches],
    dtype=torch.int64, device=device
)

# 创建槽位映射张量（线性槽位索引）
slot_mapping = torch.randint(
    0, num_blocks * block_size,
    (num_layers, num_tokens),
    dtype=torch.int64, device=device
)

# 计算步长参数（以元素为单位）
block_stride = block_size * entry_dim  # 块内总元素数
entry_stride = entry_dim               # 单条目元素数

# 调用 concat_and_cache_mla_grouped 算子
op.concat_and_cache_mla_grouped(
    kv_c,
    k_pe,
    kv_cache_ptrs,
    slot_mapping,
    block_size,
    block_stride,
    entry_stride
)

print("concat_and_cache_mla_grouped computation completed")
print(f"kv_c shape: {kv_c.shape}, dtype: {kv_c.dtype}")
print(f"k_pe shape: {k_pe.shape}, dtype: {k_pe.dtype}")
print(f"kv_cache_ptrs shape: {kv_cache_ptrs.shape}, dtype: {kv_cache_ptrs.dtype}")
print(f"slot_mapping shape: {slot_mapping.shape}, dtype: {slot_mapping.dtype}")
print(f"block_size: {block_size}, block_stride: {block_stride}, entry_stride: {entry_stride}")
```
## 19. store_kv_cache_cuda_interface
### 支持的产品型号
- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM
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
\text{k\\_cache}[b, h_k, \text{cache\\_slot\\_ids}[i], d] = \text{packed\\_K}[i, h_q, d] \times \text{k\\_scale}[h_k]
$$



$$
\text{v\\_cache}[b, h_k, \text{cache\\_slot\\_ids}[i], d] = \text{packed\\_V}[i, h_q, d] \times \text{v\\_scale}[h_k]
$$

packed_qkv 为打包的 Q/K/V 复合张量，首先拆分出参与缓存写入的 K、V 分量（Q 分量不写入 KV 缓存）：

$$
\text{packed\\_K} = \text{packed\\_qkv}[..., 0:d_k],\quad \text{packed\\_V} = \text{packed\\_qkv}[..., d_k:2d_k]
$$

其中单头特征维度 $d_k$ 满足：

$$
d_k = \frac{\text{packed\\_qkv}.\text{size}(-1)}{3}
$$

（packed_qkv 最后一维维度为 $3d_k$ ，分别对应 Q、K、V 各占 $d_k$ 维度）
查询头（ $h_q$ ）与 KV 头（ $h_k$ ）的映射关系（适配 GQA/MQA 配置）：

$$
h_k = h_q \times \frac{\text{kv\\_head\\_num}}{\text{q\\_head\\_num}}
$$

其中：
- $h_q \in [0, \text{q\\_head\\_num}-1]$ ：查询头索引
- $h_k \in [0, \text{kv\\_head\\_num}-1]$ ：KV 头索引
MQA 是 GQA 的特例（ $\text{kv\\_head\\_num}=1$ ），此时所有查询头映射到同一个 KV 头。
对于第 $b$ 个 batch（ $b \in [0, \text{batch\\_size}-1]$ ），其对应的 token 索引范围由累积长度和查询长度确定：

$$
i \in [\text{accum\\_q\\_lens}[b], \text{accum\\_q\\_lens}[b] + \text{q\\_lens}[b])
$$

所有 batch 的 token 总数满足：

$$
\sum_{b=0}^{\text{batch\\_size}-1} \text{q\\_lens}[b] = \text{packed\\_K}.\text{size}(0) = \text{packed\\_V}.\text{size}(0)
$$

cache_slot_ids 的元素值需满足缓存长度边界约束：

$$
0 \leq \text{cache\\_slot\\_ids}[i] < \text{k\\_cache}.\text{size}(2)
$$

且单 batch 缓存写入后长度需匹配：

$$
\text{cache\\_lens}[b] + \text{q\\_lens}[b] = \max(\text{cache\\_slot\\_ids}[i \in \text{batch}_b]) + 1
$$

其中：
- $b$ ：批维度索引， $b \in \mathbb{Z}, 0 \leq b < \text{batch\\_size}$
- $h_q$ ：查询头维度索引， $h_q \in \mathbb{Z}, 0 \leq h_q < \text{q\\_head\\_num}$
- $h_k$ ：KV 头维度索引， $h_k \in \mathbb{Z}, 0 \leq h_k < \text{kv\\_head\\_num}$
- $d$ ：单头特征维度索引， $d \in \mathbb{Z}, 0 \leq d < d_k$
- $i$ ：packed_K/packed_V 的 token 维度索引， $i \in \mathbb{Z}, 0 \leq i < T$ （ $T$ 为总 token 数）
- $d_k$ ：单头特征维度（键/值头维度）， $d_k = \frac{\text{模型总特征维度}}{\text{q\\_head\\_num}}$
- $\text{packed\\_K} \in \mathbb{R}^{T \times \text{q\\_head\\_num} \times d_k}$ ：拆解后的键数据张量
- $\text{packed\\_V} \in \mathbb{R}^{T \times \text{q\\_head\\_num} \times d_k}$ ：拆解后的值数据张量
- $\text{k\\_cache} \in \mathbb{R}^{\text{batch\\_size} \times \text{kv\\_head\\_num} \times L_{\text{max}} \times d_k}$ ：K 缓存张量（ $L_{\text{max}}$ 为缓存最大长度）
- $\text{v\\_cache} \in \mathbb{R}^{\text{batch\\_size} \times \text{kv\\_head\\_num} \times L_{\text{max}} \times d_k}$ ：V 缓存张量
- $\text{cache\\_slot\\_ids} \in \mathbb{Z}^T$ ：缓存槽位索引张量（指定每个 token 写入缓存的位置）
- $\text{k\\_scale} \in \mathbb{R}^{\text{kv\\_head\\_num}}$ ：K 缓存数据缩放张量（支持广播至 $\mathbb{R}^{1 \times \text{kv\\_head\\_num} \times 1 \times 1}$ ）
- $\text{v\\_scale} \in \mathbb{R}^{\text{kv\\_head\\_num}}$ ：V 缓存数据缩放张量（支持广播至 $\mathbb{R}^{1 \times \text{kv\\_head\\_num} \times 1 \times 1}$ ）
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
### 调用示例
```python
import torch
import mcoplib.op as op
# 定义运行设备
device = "cuda"
# 定义算子所需的参数
batch_size = 4
q_head_num = 32
kv_head_num = 8      
head_dim = 128
seq_len = 128        
total_tokens = batch_size * seq_len
max_cache_size = 4096 
#  关键修正点 
# 1. 创建输入张量
# 必须显式展开 Head 维度，使 shape 变为 [Total_Tokens, Num_Heads, Head_Dim]
# 这样算子读取 size(2) 时才能得到正确的 128 (head_dim)，而不是 6144 (hidden_dim)
num_all_heads = q_head_num + 2 * kv_head_num  # 32 + 8 + 8 = 48
packed_qkv = torch.randn(total_tokens, num_all_heads, head_dim, dtype=torch.float16, device=device)
# 
# q_lens: 保持 int32
q_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)
# accum_q_lens: 保持 int32
accum_q_lens = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
accum_q_lens[1:] = torch.cumsum(q_lens, dim=0)
# cache_lens: 保持 int32
cache_lens = torch.randint(0, 100, (batch_size,), dtype=torch.int32, device=device)
# cache_slot_ids: 保持 int32，一维扁平索引
cache_slot_ids = torch.randperm(max_cache_size, device=device)[:total_tokens].to(torch.int32)
# 2. 创建输出/Cache张量
# 保持 int8 (量化存储)
k_cache = torch.zeros(max_cache_size, kv_head_num, head_dim, dtype=torch.int8, device=device)
v_cache = torch.zeros(max_cache_size, kv_head_num, head_dim, dtype=torch.int8, device=device)
k_scale = torch.ones(max_cache_size, kv_head_num, dtype=torch.float32, device=device)
v_scale = torch.ones(max_cache_size, kv_head_num, dtype=torch.float32, device=device)
# 为了确保能捕捉到异步错误，加入同步操作
torch.cuda.synchronize()
print("Calling store_kv_cache_cuda_interface...")
# 3. 调用算子
op.store_kv_cache_cuda_interface(
    packed_qkv,
    q_lens,
    accum_q_lens,
    cache_lens,
    cache_slot_ids,
    k_cache,      
    v_cache,      
    k_scale,
    v_scale,
    batch_size,
    q_head_num,
    kv_head_num
)
# 再次同步，确保算子真正执行完毕且无报错
torch.cuda.synchronize()
print("store_kv_cache_cuda_interface computation completed successfully.")
print(f"Packed QKV shape: {packed_qkv.shape}")
print(f"K Cache shape: {k_cache.shape}")
```
## 20. moe_scatter_dynamic_quant
### 支持的产品型号
- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM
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
\text{scatter\\_tokens}[e, t, :] = \text{dequantize}\left(\text{quantize}\left(\text{hidden\\_status}[i, :] \times \text{moe\\_weights}[i, e] \times \text{smooth\\_scale}[i], s_q^{(i,e)}\right), s_q^{(i,e)}\right)
$$



$$
\text{scatter\\_per\\_token\\_scale}[e, t] = s_q^{(i,e)} \times \text{moe\\_weights}[i, e] \times \text{smooth\\_scale}[i]
$$



$$
\text{experts\\_token\\_count}[e] = \sum_{i=0}^{N-1} \mathbb{I}\left(\text{selected\\_experts}[i] = e\right)
$$



$$
\text{experts\\_token\\_start}[e] = \sum_{e'=0}^{e-1} \text{experts\\_token\\_count}[e']
$$



$$
\text{scatter\\_tokens\\_offset}[e] = \text{experts\\_token\\_start}[e]
$$

动态量化缩放因子计算：

$$
s_q^{(i,e)} = \frac{\max\left(|\text{hidden\\_status}[i, :] \times \text{moe\\_weights}[i, e] \times \text{smooth\\_scale}[i]|\right)}{127}
$$

量化/反量化操作定义：

$$
\text{quantize}(x, s) = \text{clip}\left(\lfloor \frac{x}{s} \rfloor, -128, 127\right) \quad (\text{int8动态量化})
$$



$$
\text{dequantize}(x_q, s) = x_q \times s \quad (\text{int8反量化})
$$

其中：
- $i$ : 全局 token 索引， $i \in [0, N-1]$ ，其中 $N$ 为输入总 token 数量
- $e$ : 专家索引， $e \in [0, E_{\text{rank}}-1]$ ，其中 $E_{\text{rank}} = \text{experts\\_per\\_rank}$ （单 rank 专家数）
- $t$ : 专家 $e$ 内的局部 token 索引， $t \in [0, C_e-1]$ ，其中 $C_e = \text{experts\\_token\\_count}[e]$ （专家 $e$ 分配到的 token 数）
- $\text{hidden\\_status}[i, :] \in \mathbb{R}^{D}$ : 第 $i$ 个 token 的浮点型隐藏状态张量， $D$ 为特征维度
- $\text{selected\\_experts}[i] \in \mathbb{N}$ : 第 $i$ 个 token 选中的目标专家索引
- $\text{moe\\_weights}[i, e] \in \mathbb{R}$ : 第 $i$ 个 token 对应专家 $e$ 的权重系数
- $\text{smooth\\_scale}[i] \in \mathbb{R}$ : 第 $i$ 个 token 的数值平滑缩放因子
- $s_q^{(i, e)} \in \mathbb{R}$ : 第 $i$ 个 token 分配到专家 $e$ 时的动态量化缩放因子（int8 量化）
- $\mathbb{I}(\cdot)$ : 指示函数，条件为真时返回 1，否则返回 0
- $E_{\text{shared}} = \text{shared\\_experts\\_per\\_rank}$ : 单 rank 部署的共享专家数量
- $T_{\text{shared}} = \text{shared\\_tokens\\_per\\_sp}$ : 单个共享专家支持的最大 token 数量
- $\text{clip}(\cdot, a, b)$ : 裁剪函数，将输入值限制在 $[a, b]$ 范围内
- $\lfloor \cdot \rfloor$ : 向下取整函数
对于共享专家 $e \in [E_{\text{rank}} - E_{\text{shared}}, E_{\text{rank}} - 1]$ ，需满足 token 数量上限约束：

$$
\text{experts\\_token\\_count}[e] \leq T_{\text{shared}}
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
