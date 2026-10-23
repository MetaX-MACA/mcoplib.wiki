

## 21. scale_dynamic_quant

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- LMDeploy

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
  \text{scales} = \frac{\max(|\text{hidden\\_states}|, \epsilon)}{\text{qmax} \times \text{smooth\\_scales}}
$$



$$
  \text{quantized\\_tensor} = \text{clip}\left(\text{round}\left(\frac{\text{hidden\\_states}}{\text{scales}}\right), \text{qmin}, \text{qmax}\right)
$$

  其中：

- $\text{hidden\\_states} \in \mathbb{R}^{B \times S \times D}$ 是输入隐藏状态张量， $B$ 为批次大小， $S$ 为序列长度， $D$ 为特征维度
- $\text{smooth\\_scales} \in \mathbb{R}^{D}$ 是平滑尺度张量（与特征维度对齐）
- $\text{scales} \in \mathbb{R}^{D}$ 是计算得到的量化尺度张量（与特征维度对齐）
- $\text{quantized\\_tensor} \in \mathbb{Z}^{B \times S \times D}$ 是量化后的整数张量，数据类型由 $\text{dst\\_dtype}$ 指定
- $\epsilon$ 是数值稳定性参数（默认取 $10^{-8}$ ），避免分母为 0
- $\text{qmin}$ 和 $\text{qmax}$ 是目标数据类型 $\text{dst\\_dtype}$ 的取值范围边界：
- 若 $\text{dst\\_dtype} = \text{int8}$ ，则 $\text{qmin} = -128$ ， $\text{qmax} = 127$
- 其他整数类型按对应 dtype 的固有范围确定
- $\max (|\text{hidden\\_states}|)$ 表示对 $\text{hidden\\_states}$ 在 $B \times S$ 维度上取绝对值后的最大值（按特征维度 $D$ 独立计算）
- $\text{round}(\cdot)$ 表示四舍五入取整操作
- $\text{clip}(\cdot, \text{qmin}, \text{qmax})$ 表示将数值裁剪到 $\text{qmin}$ 和 $\text{qmax}$ 之间，确保符合目标 dtype 范围
	补充说明：
- 当 $\text{smooth\\_scales}$ 为标量时，自动广播为 $\mathbb{R}^{D}$ 维度（所有特征维度使用相同平滑系数）
- 量化尺度计算采用"特征维度独立"策略，每个特征维度对应一个独立的量化尺度
- 输入 $\text{hidden\\_states}$ 的数据类型支持 $\text{float16}$ 、 $\text{bfloat16}$ 、 $\text{float32}$ ，计算过程中统一转换为 $\text{float32}$ 进行精度保证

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
## 22. rotary_pos_emb_forward

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- LMDeploy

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
  \text{rotary\\_pos\\_emb\\_forward}(\mathbf{X}, \sin, \cos, \text{cumsum\\_len}, B, D_{cut}) = \mathbf{X}'
$$

  其中 $\mathbf{X}'$ 的元素计算遵循旋转位置编码（RoPE）规则：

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

  批次中第 $b$ 个样本第 $l$ 个位置的绝对位置：

$$
  pos_{b,l} = \text{cumsum\\_len}[b] + l
$$

  其中：

- $\mathbf{X} \in \mathbb{R}^{B \times L \times H \times D}$ 是输入张量（ $B$ 为批次大小， $L$ 为序列长度， $H$ 为注意力头数， $D$ 为头维度）
- $\sin \in \mathbb{R}^{L_{max} \times D'/2}$ 是预计算的正弦位置编码张量（ $L_{max}$ 为最大序列长度）
- $\cos \in \mathbb{R}^{L_{max} \times D'/2}$ 是预计算的余弦位置编码张量
- $\text{cumsum\\_len} \in \mathbb{Z}^B$ 是批次中各样本的累积长度张量，用于确定局部位置的绝对偏移
- $D_{cut} \in \mathbb{N}$ 是裁剪的头维度长度，默认值为 0
- $D'$ 是参与旋转编码的有效头维度长度
- $pos_{b, l}$ 是第 $b$ 个样本第 $l$ 个位置的绝对序列位置
- $\theta_{m, pos}$ 是位置 $pos$ 下第 $m$ 组维度对的旋转角度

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
## 23. rotary_pos_emb_backward

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- LMDeploy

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
  \text{rotary\\_pos\\_emb\\_backward}(\mathbf{G}, \sin, \cos, \text{cumsum\\_len}, B, D_{cut}) = \nabla \mathbf{X}
$$

  其中梯度 $\nabla \mathbf{X}$ 的元素由输出梯度 $\mathbf{G}$ 反向推导得到：

$$
  \begin{cases}
  \nabla x_{b,l,h,d} = g_{b,l,h,d}, & d < D_{cut} \\
  \nabla x_{b,l,h,2m} = g_{b,l,h,2m} \cdot \cos(\theta_{m, pos_{b,l}}) + g_{b,l,h,2m+1} \cdot \sin(\theta_{m, pos_{b,l}}), & d = 2m \geq D_{cut} \\
  \nabla x_{b,l,h,2m+1} = -g_{b,l,h,2m} \cdot \sin(\theta_{m, pos_{b,l}}) + g_{b,l,h,2m+1} \cdot \cos(\theta_{m, pos_{b,l}}), & d = 2m+1 \geq D_{cut}
  \end{cases}
$$

  角度参数 $\theta_{m, pos}$ 和绝对位置 $pos_{b, l}$ 的定义与前向过程一致：

$$
  \theta_{m, pos} = \frac{pos}{10000^{2m/D'}}, \quad pos_{b,l} = \text{cumsum\\_len}[b] + l, \quad D' = D - D_{cut}
$$

  其中：

- $\mathbf{G} \in \mathbb{R}^{B \times L \times H \times D}$ 是旋转编码输出的梯度张量（即损失函数对前向输出 $\mathbf{X}'$ 的梯度）
- $\nabla \mathbf{X} \in \mathbb{R}^{B \times L \times H \times D}$ 是损失函数对前向输入 $\mathbf{X}$ 的梯度张量（算子返回值）
- $\sin \in \mathbb{R}^{L_{max} \times D'/2}$ 是与前向过程一致的预计算正弦位置编码张量
- $\cos \in \mathbb{R}^{L_{max} \times D'/2}$ 是与前向过程一致的预计算余弦位置编码张量
- $\text{cumsum\\_len} \in \mathbb{Z}^B$ 是与前向过程一致的批次累积长度张量
- $B \in \mathbb{N}$ 是批次大小（与前向过程一致）
- $D_{cut} \in \mathbb{N}$ 是裁剪的头维度长度（与前向过程一致）
- $D'$ 是参与旋转编码的有效头维度长度
- $pos_{b, l}$ 是第 $b$ 个样本第 $l$ 个位置的绝对序列位置
- $\theta_{m, pos}$ 是位置 $pos$ 下第 $m$ 组维度对的旋转角度
- $g_{b, l, h, d}$ 是梯度张量 $\mathbf{G}$ 在 $(b, l, h, d)$ 位置的元素
- $\nabla x_{b, l, h, d}$ 是梯度张量 $\nabla \mathbf{X}$ 在 $(b, l, h, d)$ 位置的元素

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
## 24. fused_add_rms_norm_dynamic_per_token_quant_padding_output

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- LMDeploy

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

  其中 $\text{Quant}(x, S_n)$ 表示按缩放因子 $S_n$ 对 $x$ 执行量化操作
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

- $X \in \mathbb{R}^{N \times D}$ 是输入 Token 特征张量（ $N$=num_tokens， $D$=hidden_size）
- $W \in \mathbb{R}^{D \times D}$ 是隐藏层权重张量
- $R \in \mathbb{R}^{N \times D}$ 是残差连接张量，维度与输入一致
- $P \in \mathbb{R}^{N \times D}$ 是乘加+残差后的中间结果张量
- $\mathbf{P}_{n, v}$ 是向量优化版中间结果（ $v$ 为向量索引，向量长度 $L$=vec_len）
- $X_n$ 是输入第 $n$ 个 Token 的特征向量（ $1 \times D$ ）， $W_d$ 是权重第 $d$ 列向量（ $D \times 1$ ）
- $X_{n, v}/W_v/R_{n, v}$ 是长度为 $L$ 的向量， $\odot$ 表示逐元素乘法， $\cdot$ 表示向量点积
- $M_n$ 是第 $n$ 个 Token 中间结果的最大绝对值（块内归约得到）
- $S \in \mathbb{R}^N$ 是 Token 级动态量化缩放因子张量
- $Q_{\text{max}}$ 是量化类型最大值
- $\epsilon$ 是防止除零的小值（默认 $10^{-6}$ ）
- $\hat{Y} \in \mathbb{Z}^{N \times D}$ 是量化后的输出张量（整数类型）
- $\text{clamp}(x, a, b)$ 表示将 $x$ 截断到 $[a, b]$ 范围， $\text{round}(x)$ 表示四舍五入取整
	算子优化目标：

$$
  \min_{\hat{Y}} \sum_{n=1}^N \sum_{d=1}^D \left| P_{n,d} - \hat{Y}_{n,d} \cdot S_n \right|^2
$$

  量化误差约束：

$$
  \max_{n,d} \left| P_{n,d} - \hat{Y}_{n,d} \cdot S_n \right| \leq Q_{\text{max}} \cdot \epsilon
$$

  其中 $\hat{Y}_{n, d} \cdot S_n$ 是量化结果的反量化值，约束量化前后的最大绝对误差不超过阈值。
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
import torch
import mcoplib.op as op
device = "cuda"
# 1. 定义维度
batch_size = 1      # 或者是 num_tokens 的维度，视具体实现而定
seq_len = 128
hidden_size = 4096
pad_size = 0        # 根据业务需求设置，通常为0或者对齐所需的padding
epsilon = 1e-6      # RMS Norm 的 epsilon
# 2. 准备输入数据 (Inputs)
# 注意：residual 通常需要与 input 形状一致
input_tensor = torch.randn(batch_size, seq_len, hidden_size, dtype=torch.bfloat16, device=device)
residual = torch.randn(batch_size, seq_len, hidden_size, dtype=torch.bfloat16, device=device)
weight = torch.randn(hidden_size, dtype=torch.bfloat16, device=device) # RMS Norm Gamma
# 3. 准备输出容器 (Outputs)
# output: BF16 (用于存放非量化的 Add 结果，或者 Padding Output)
output = torch.empty_like(input_tensor)
# output_rms: BF16 (RMS Norm 后的结果)
output_rms = torch.empty_like(input_tensor)
# output_quant_int8: Int8 (量化结果)
output_quant_int8 = torch.empty(batch_size, seq_len, hidden_size, dtype=torch.int8, device=device)
# out_scales: Float32
out_scales = torch.empty(batch_size, seq_len, 1, dtype=torch.float32, device=device)
# 4. 调用算子 (修改顺序)
print("Calling fused_add_rms_norm_dynamic_per_token_quant_padding_output...")
# 这里的关键修改是：将 Int8 张量作为第一个参数传入
op.fused_add_rms_norm_dynamic_per_token_quant_padding_output(
    output_quant_int8,      # [Arg 0] 此时传入 Int8，满足 "Expected output.dtype() == kInt8"
    output_rms,             # [Arg 1] RMS 输出 (BF16)
    output,                 # [Arg 2] 剩下的这个 BF16 输出放在这里 (原签名中的 output_quant_int8 位置)
    out_scales,             # [Arg 3] Scales
    input_tensor,           # [Arg 4] Input
    residual,               # [Arg 5] Residual
    weight,                 # [Arg 6] Weight
    pad_size,               # [Arg 7] Pad Size
    epsilon                 # [Arg 8] Epsilon
)
torch.cuda.synchronize()
print("Call successful.")
print(f"Quantized Output Shape: {output_quant_int8.shape}")
```
## 25. rms_norm_dynamic_per_token_quant_custom

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- LMDeploy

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
  \text{input\\_merged} =
  \begin{cases}
  \text{input} + \text{residual}, & \text{residual} \neq \text{None} \\
  \text{input}, & \text{residual} = \text{None}
  \end{cases}
$$

  

$$
  \text{rms} = \sqrt{\frac{1}{D} \sum_{d=1}^D \text{input\\_merged}_{(\cdot, d)}^2 + \text{var\\_epsilon}}
$$

  

$$
  \text{scale\\_dynamic} =
  \begin{cases}
  \text{scales}, & \text{scale\\_ub} = \text{None} \\
  \min(\text{scales}, \text{scale\\_ub}), & \text{scale\\_ub} \neq \text{None}
  \end{cases}
$$

  

$$
  \text{out} = \frac{\text{input\\_merged}}{\text{rms}} \odot \text{weight} \odot \text{scale\\_dynamic}
$$

  其中：

- $\text{input} \in \mathbb{R}^{B \times L \times D}$ 是输入张量， $B$ 为批次大小， $L$ 为序列长度， $D$ 为特征维度（hidden_size）
- $\text{residual} \in \mathbb{R}^{B \times L \times D}$ （可选）是残差张量，与 input 形状一致，用于元素级叠加
- $\text{input\\_merged} \in \mathbb{R}^{B \times L \times D}$ 是输入与残差叠加后的中间张量
- $\text{weight} \in \mathbb{R}^D$ 是 RMS 归一化的权重张量，沿特征维度缩放
- $\text{var\\_epsilon} \in \mathbb{R}^+$ 是数值稳定性参数，避免均方根计算时分母为零（通常取 $10^{-6}$ 量级）
- $\text{scales} \in \mathbb{R}^{B \times L}$ 是动态逐 token 量化尺度张量，为每个 token 提供独立的量化尺度
- $\text{scale\\_ub} \in \mathbb{R}^{B \times L}$ （可选）是尺度上界张量，约束动态尺度的最大值
- $\text{scale\\_dynamic} \in \mathbb{R}^{B \times L}$ 是经过上界约束后的最终动态量化尺度
- $\text{rms} \in \mathbb{R}^{B \times L}$ 是输入合并张量的均方根值，沿特征维度 $D$ 计算
- $\text{out} \in \mathbb{R}^{B \times L \times D}$ 是最终输出张量，存储量化后的 RMS 归一化结果
- $\odot$ 表示元素级乘法（Hadamard 积），维度不匹配时自动广播（如 $D$ 维 $\text{weight}$ 广播至 $B \times L \times D$ ， $B \times L$ 维 $\text{scale\\_dynamic}$ 广播至 $B \times L \times D$ ）
- $D$ 需满足对齐约束（如 $D \% 4 = 0$ ），以保证 CUDA 设备上的计算效率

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

- 设备约束：所有入参（input、weight、out 等）必须分配在 GPU 显存中。如果数据在 CPU 上，请先使用 .to('cuda') 或相应的设备转移指令搬到显存
- 内存连续性约束：所有张量必须是内存连续的。
- 支持的数据类型：float16、bfloat16、float32
- 当 residual 存在时，其形状需与 input 匹配以支持元素级相加
- hidden_size 需与输入张量的特征维度匹配，且需满足向量对齐要求, 如代码中提到的 hidden_size % 4 == 0 等对齐约束

### 调用示例

```Python
import torch
import mcoplib.op as op
device = "cuda"
# 1. 定义维度
batch_size = 1
seq_len = 128
hidden_size = 4096
epsilon = 1e-6
# 2. 准备输入数据
# input: [Batch, Seq, Hidden]
input_tensor = torch.randn(batch_size, seq_len, hidden_size, dtype=torch.bfloat16, device=device)
# weight: [Hidden] (RMS Norm 的 Gamma 参数)
weight = torch.randn(hidden_size, dtype=torch.bfloat16, device=device)
# 3. 准备输出容器
# out: 根据函数名含有 "quant"，且是第一个参数，通常这里存放 Int8 结果
out = torch.empty(batch_size, seq_len, hidden_size, dtype=torch.int8, device=device)
# scales: 注释说是 [num_tokens]，即 [Batch * Seq] 或者 [Batch, Seq]
# 为了保险，我们创建与 Batch, Seq 对应的形状。Float32 是量化 scale 的标准类型。
scales = torch.empty(batch_size, seq_len, dtype=torch.float32, device=device)
# 4. 准备可选参数 (Optional Arguments)
# 如果不需要 residual 或 scale_ub，直接传 None
# 如果需要 residual，通常需要传入一个形状与 input 相同的 Tensor
residual = None 
# residual = torch.randn_like(input_tensor) # 如果需要测试 residual add
scale_ub = None
# 5. 调用算子
print("Calling rms_norm_dynamic_per_token_quant_custom...")
# 确保内存连续
if not input_tensor.is_contiguous(): input_tensor = input_tensor.contiguous()
if not weight.is_contiguous(): weight = weight.contiguous()
# 参数顺序必须严格对应 C++ 签名：
# (out, input, weight, scales, epsilon, scale_ub, residual)
op.rms_norm_dynamic_per_token_quant_custom(
    out,            # at::Tensor& out
    input_tensor,   # at::Tensor const& input
    weight,         # at::Tensor const& weight
    scales,         # at::Tensor& scales
    epsilon,        # double const var_epsilon
    scale_ub,       # c10::optional<at::Tensor> scale_ub
    residual        # c10::optional<at::Tensor> residual
)
torch.cuda.synchronize()
print("Call successful.")
print(f"Output (Int8) shape: {out.shape}")
print(f"Scales shape: {scales.shape}")
# 简单验证一下数据是否被写入 (不全为0)
print(f"Output max val: {out.max().item()}, Output min val: {out.min().item()}")
```
## 26. recv_from_attention_node_post_process

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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
\text{new\\_index}[i] = \text{ori\\_index}[\text{topk\\_ids}[i]] \quad (0 \leq i < \text{valid\\_idx\\_size})
$$



$$
\text{expert\\_cnt}[e] = \text{expert\\_cnt}[e] + \sum_{i=0}^{\text{valid\\_idx\\_size}-1} \mathbb{I}\left(
    \text{topk\\_ids}[i] \in [\text{begin\\_expert\\_id} + e \cdot \text{max\\_index\\_size}, \text{begin\\_expert\\_id} + (e+1) \cdot \text{max\\_index\\_size} - 1]
\right)
$$



$$
\text{hidden\\_status}[j] = \text{hidden\\_status}[j] + \sum_{i=0}^{\text{valid\\_idx\\_size}-1} \text{topk\\_weights}[i] \cdot \text{hidden\\_status}[\text{new\\_index}[i]]
$$



$$
\text{deeper\\_topk\\_weights}[i] = \text{deeper\\_topk\\_weights}[i] \cdot \text{topk\\_weights}[i] \cdot \frac{1}{\text{work\\_count}}
$$



$$
\text{deep\\_hidden\\_status}[j] = \text{deep\\_hidden\\_status}[j] + \sum_{i=0}^{\text{valid\\_idx\\_size}-1} \text{deeper\\_topk\\_weights}[i] \cdot \text{hidden\\_status}[\text{new\\_index}[i]]
$$

其中：

- $\text{hidden\\_status} \in \mathbb{R}^{M \times D_h}$ ：隐藏状态张量， $M$ 为序列维度， $D_h$ 为隐藏层特征维度
- $\text{topk\\_ids} \in \mathbb{Z}^{K \times 1}$ ：注意力机制输出的 topk 索引张量， $K$ 为 topk 候选数量
- $\text{topk\\_weights} \in \mathbb{R}^{K \times 1}$ ：注意力机制输出的 topk 权重张量
- $\text{ori\\_index} \in \mathbb{Z}^{T \times 1}$ ：原始索引映射张量， $T$ 为总索引数量
- $\text{new\\_index} \in \mathbb{Z}^{K \times 1}$ ：映射后的新索引张量
- $\text{deep\\_hidden\\_status} \in \mathbb{R}^{M \times D_{dh}}$ ：深层隐藏状态张量， $D_{dh}$ 为深层隐藏层特征维度
- $\text{deeper\\_topk\\_weights} \in \mathbb{R}^{K \times 1}$ ：更深层 topk 权重张量
- $\text{expert\\_cnt} \in \mathbb{Z}^{E \times 1}$ ：专家计数张量， $E$ 为本地专家总数（ $E = \text{num\\_local\\_experts}$ ）
- $\text{valid\\_idx\\_size} \in \mathbb{Z}$ ：有效索引数量（标量），满足 $0 < \text{valid\\_idx\\_size} \leq \text{max\\_index\\_size}$
- $\text{begin\\_expert\\_id} \in \mathbb{Z}$ ：起始专家 ID（标量）
- $\text{num\\_local\\_experts} \in \mathbb{Z}$ ：本地专家数量（标量）
- $\text{max\\_index\\_size} \in \mathbb{Z}$ ：单专家最大索引容量（标量）
- $\text{work\\_count} \in \mathbb{Z}$ ：工作任务计数（标量），用于权重归一化
- $\mathbb{I}(\cdot)$ ：指示函数，满足条件时取值为 1，否则为 0
- $e$ ：专家索引，满足 $0 \leq e < \text{num\\_local\\_experts}$
- $i$ ：索引遍历维度，满足 $0 \leq i < \text{valid\\_idx\\_size}$
- $j$ ：隐藏状态序列维度，满足 $0 \leq j < M$
	补充约束公式：

$$
\text{valid\\_idx\\_size} \leq \text{max\\_index\\_size}, \quad \text{begin\\_expert\\_id} + \text{num\\_local\\_experts} \leq E_{\text{total}}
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
## 27. send_to_attention_node_pre_process

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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

$$
\text{output}[i] = 
\begin{cases} 
\text{moe\\_hidden\\_status}[\text{new\\_index}[i]] \times \text{deep\\_topk\\_weights}[\text{new\\_index}[i]], & 0 \leq i < \text{valid\\_idx\\_size}[0] \text{ 且 } \text{new\\_index}[i] < \text{max\\_index\\_size} \\
0, & \text{其他情况}
\end{cases}
$$

其中：

- $\text{moe\\_hidden\\_status} \in \mathbb{R}^{M \times D_h}$ 是混合专家模型的隐藏状态张量， $M$ 为隐藏状态的样本数量， $D_h$ 为隐藏状态的特征维度
- $\text{deep\\_topk\\_weights} \in \mathbb{R}^{M \times 1}$ 是深度 TopK 选择的权重张量， $M$ 与 $\text{moe\\_hidden\\_status}$ 的样本数量一致
- $\text{ori\\_index} \in \mathbb{Z}^{I}$ 是原始索引张量， $I$ 为索引总数，元素为非负整数，表征数据的原始位置
- $\text{new\\_index} \in \mathbb{Z}^{I}$ 是新索引张量，维度与 $\text{ori\\_index}$ 完全一致，满足索引映射关系：

$$
  \text{new\\_index}[i] = \text{ori\\_index}[i] - \min(\text{ori\\_index}) \quad (0 \leq i < \text{valid\\_idx\\_size}[0])
$$

- $\text{output} \in \mathbb{R}^{\text{max\\_index\\_size} \times D_h}$ 是预处理输出张量，第一维度由最大索引大小约束，第二维度与 $\text{moe\\_hidden\\_status}$ 的特征维度一致
- $\text{valid\\_idx\\_size} \in \mathbb{Z}^{1}$ 是有效索引大小张量，仅包含一个标量元素（记为 $V = \text{valid\\_idx\\_size}[0]$ ），表示参与有效计算的索引数量
- $\text{max\\_index\\_size} \in \mathbb{Z}^+$ 是最大索引大小，为正整数，用于约束索引的合法范围，满足：

$$
  V \leq \text{max\\_index\\_size}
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
import torch
import mcoplib.op as op
# 定义运行设备
device = "cuda"
# 定义算子所需的参数
num_local_experts = 8  # 专家数量
num_tokens = 128       # Token 数量
hidden_size = 4096     # Hidden Dimension
max_index_size = num_tokens * 2 # Grid size
# 1. 创建输入张量
# moe_hidden_status: [Experts, Tokens, Hidden]
# 必须是 BFloat16
moe_hidden_status = torch.randn(num_local_experts, num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
# deepep_topk_weights: [Experts * Tokens]
# 必须是 Float32
deepep_topk_weights = torch.randn(num_local_experts * num_tokens, dtype=torch.float32, device=device)
#  关键修正点开始 
# 构造 new_index: [max_index_size, 2]
# 第0列是 Expert Index，必须小于 num_local_experts (8)
# 第1列是 Token Index，必须小于 num_tokens (128)
new_index_col0 = torch.randint(0, num_local_experts, (max_index_size, 1), dtype=torch.int32, device=device)
new_index_col1 = torch.randint(0, num_tokens, (max_index_size, 1), dtype=torch.int32, device=device)
new_index = torch.cat([new_index_col0, new_index_col1], dim=1).contiguous()
# 构造 ori_index: [max_index_size, 2]
# Kernel 中使用了 ori_index[... + 1] 作为 output 的 row index
# 所以第1列必须小于 num_tokens (output 的第0维)
ori_index_col0 = torch.randint(0, num_local_experts, (max_index_size, 1), dtype=torch.int32, device=device)
ori_index_col1 = torch.randint(0, num_tokens, (max_index_size, 1), dtype=torch.int32, device=device)
ori_index = torch.cat([ori_index_col0, ori_index_col1], dim=1).contiguous()
#  关键修正点结束 
# valid_idx_size: 实际要处理的任务数量
# 必须 <= max_index_size
valid_idx_size = torch.tensor([num_tokens], dtype=torch.int32, device=device)
# 2. 创建输出张量
# output: [Tokens, Hidden]
output = torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
# 同步以捕获之前的异步错误
torch.cuda.synchronize()
print("Calling send_to_attention_node_pre_process...")
# 3. 调用算子
op.send_to_attention_node_pre_process(
    moe_hidden_status,    # Input (BFloat16)
    deepep_topk_weights,  # Input (Float32)
    ori_index,            # Input (Int32)
    new_index,            # Input (Int32)
    output,               # Output (BFloat16)
    valid_idx_size,       # Input (Int32 scalar tensor)
    max_index_size        # Int scalar
)
# 再次同步确保完成
torch.cuda.synchronize()
print("send_to_attention_node_pre_process computation completed successfully.")
print(f"MoE Hidden Status shape: {moe_hidden_status.shape}")
print(f"Output shape: {output.shape}")
```
## 28. fused_silu_mul_dq_mask_quant

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- LMDeploy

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
\text{temp\\_h}[i] = (\text{SiLU}(\text{input}[i]_{0:D_h}) \odot \text{input}[i]_{D_h:2D_h}) \odot \text{mask}[i]
$$



$$
\text{scale}[i] = \frac{\max_{j}(|\text{temp\\_h}[i, j]|)}{127.0}
$$



$$
\text{out}[i, j] = \text{Clamp}\left(\text{Round}\left(\frac{temp\_h[i, j]}{\text{scale}[i]}\right), -128, 127\right)
$$

其中：

- $\text{input} \in \mathbb{R}^{N \times 2D_h}$ 是输入张量， $N$ 为 Token 数量， $2D_h$ 为两倍的隐藏层维度（包含 Gate 和 Up 两部分投影）
- $\text{mask} \in \mathbb{R}^{N \times 1}$ 是专家掩码张量，用于指示 Token 是否激活对应专家，支持广播
- $\text{temp\\_h} \in \mathbb{R}^{N \times D_h}$ 是激活与掩码后的中间状态张量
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
## 29. fused_silu_mul_dq_reorder_quant

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- LMDeploy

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

### 功能描述

fused_silu_mul_dq_reorder_quant 算子实现了 SiLU 激活函数、乘法、反量化（dequantization）、量化（quantization）以及基于 TopK 的重排序操作的融合。通过将多个操作融合为一个算子，减少了中间结果的内存读写次数，提升了计算效率，适用于需要高效处理量化模型中多步计算的场景（如 Transformer 模型的专家系统等）

- 计算公式：

$$
  \text{out}[i] = \text{quant}\left( \text{mul}\left( \text{SiLU}\left( \text{dq}\left( \text{input}[\text{reorder\\_topk\\_ids}[i]] \right) \right), \text{w2\\_scale} \right) \right), \quad \forall i \in [0, L)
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
  \text{quant}(y) = \text{clip}\left( \text{round}\left( \frac{y}{\text{quant\\_scale}} \right), \text{quant\\_min}, \text{quant\\_max} \right) \quad (\text{量化操作})
$$

  计算范围由专家 ID 限定（仅有效专家维度参与计算）：

$$
  \text{input}_{\text{valid}} = \text{input}[..., e] \quad \text{其中} \ \text{start\\_expert\\_id} \leq e < \text{end\\_expert\\_id}
$$

  变量说明：

- $\text{input} \in \mathbb{R}^{B \times T \times D \times E}$ ：输入张量，其中 $B$ 为批量大小， $T$ 为序列长度， $D$ 为特征维度， $E$ 为专家总数；
- $\text{scale} \in \mathbb{R}^{D}$ ：反量化缩放因子张量，用于输入张量的反量化数值校准；
- $\text{w2\\_scale} \in \mathbb{R}^{D}$ ：权重缩放因子张量，参与乘法阶段的逐元素数值调整；
- $\text{reorder\\_topk\\_ids} \in \mathbb{Z}^{L}$ ：TopK 重排序索引张量， $L$ 为输出张量总元素数，索引值范围为 $[0, B \times T \times D \times E)$ ；
- $\text{out} \in \mathbb{Z}^{L}$ （或 $\mathbb{R}^{L}$ ）：输出张量，存储融合操作的最终结果，数据类型由量化策略决定；
- $\sigma (x) = \frac{1}{1 + e^{-x}}$ ：Sigmoid 激活函数，是 SiLU 操作的核心子函数；
- $\text{quant\\_scale} \in \mathbb{R}^{+}$ ：量化缩放因子，用于将浮点结果映射为量化值；
- $\text{quant\\_min} \in \mathbb{Z}$ 、 $\text{quant\\_max} \in \mathbb{Z}$ ：量化值的上下限，用于裁剪超出范围的量化结果；
- $\text{start\\_expert\\_id} \in \mathbb{Z}$ 、 $\text{end\\_expert\\_id} \in \mathbb{Z}$ ：专家范围边界，满足 $0 \leq \text{start\\_expert\\_id} < \text{end\\_expert\\_id} \leq E$ ， $e$ 为专家维度的索引；
- $i \in [0, L)$ ：输出张量的元素索引，遍历所有输出元素以完成逐元素计算；
- $\text{round}(\cdot)$ ：四舍五入函数，将浮点值转换为整数；
- $\text{clip}(x, \text{min}, \text{max})$ ：裁剪函数，将 $x$ 限制在 $[\text{min}, \text{max}]$ 范围内。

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
## 30. gptq_marlin_gemm_legacy

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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
- 激活矩阵： $A \in \mathbb{R}^{\text{size\\_m} \times \text{size\\_k}}$
- 量化权重分组块： $B_q^g \in \mathbb{Z}^{\text{group\\_size} \times \text{size\\_n}}$ （ $\text{group\\_size}$ 为分组维度，由 $\text{g\\_idx}$ 决定）
- 分组缩放因子： $S_g \in \mathbb{R}^{1 \times \text{size\\_n}}$ （第 $g$ 个分组对应的缩放因子）
	量化权重还原，对每个权重分组 $g$ ，将量化权重块乘以对应缩放因子，还原为浮点权重：

$$
B^g = B_q^g \cdot S_g
$$

其中 $B^g \in \mathbb{R}^{\text{group\\_size} \times \text{size\\_n}}$ ，完整权重矩阵 $B$ 是所有分组块的拼接：

$$
B = \left[ B^1; B^2; \dots; B^{\text{num\\_groups}} \right] \in \mathbb{R}^{\text{size\\_k} \times \text{size\\_n}}
$$

矩阵乘法，激活矩阵与还原后权重矩阵执行矩阵乘法，得到输出：

$$
C = A \cdot B
$$

其中 $C \in \mathbb{R}^{\text{size\\_m} \times \text{size\\_n}}$ ，即算子的返回张量。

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
## 31. gptq_marlin_gemm

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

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
- 激活矩阵： $A \in \mathbb{R}^{\text{size\\_m} \times \text{size\\_k}}$
- 量化权重分组块： $B_q^g \in \mathbb{Z}^{\text{group\\_size} \times \text{size\\_n}}$ （ $\text{group\\_size}$ 为分组维度，由 $\text{g\\_idx}$ 决定）
- 分组缩放因子： $S_g \in \mathbb{R}^{1 \times \text{size\\_n}}$ （第 $g$ 个分组对应的缩放因子）
	量化权重还原，对每个权重分组 $g$ ，将量化权重块乘以对应缩放因子，还原为浮点权重：

$$
B^g = B_q^g \cdot S_g
$$

其中 $B^g \in \mathbb{R}^{\text{group\\_size} \times \text{size\\_n}}$ ，完整权重矩阵 $B$ 是所有分组块的拼接：

$$
B = \left[ B^1; B^2; \dots; B^{\text{num\\_groups}} \right] \in \mathbb{R}^{\text{size\\_k} \times \text{size\\_n}}
$$

矩阵乘法，激活矩阵与还原后权重矩阵执行矩阵乘法，得到输出：

$$
C = A \cdot B
$$

其中 $C \in \mathbb{R}^{\text{size\\_m} \times \text{size\\_n}}$ ，即算子的返回张量。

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
## 32. fused_moe_gate_deepseek

### 支持的产品型号

- Metax C500/C550/C588/C600 系列
### 层次组织
- vLLM

### 接口原型

```python
def fused_moe_gate_deepseek(
    gating_outputs: torch.Tensor,
    correction_bias: torch.Tensor,
    out_routing_weights: torch.Tensor,
    out_selected_experts: torch.Tensor,
    topk: int,
    renormalize: bool,
    num_expert_group: int,
    topk_group: int,
    num_fused_shared_experts: int,
    scale_factor: float,
    moegate_type: Optional[int] = None
) -> None
```

### 功能描述

fused_moe_gate_deepseek 是 DeepSeek 混合专家（MoE）模型的融合门控算子，集成了门控输出校正、TopK 专家选择、路由权重计算及重归一化等步骤。该算子通过融合 MoE 门控阶段的多个子操作，减少内存交互开销，提升大模型 MoE 层门控阶段的计算效率，是 MoE 模型推理中的核心门控计算组件。

- 计算公式：
	输入门控对数概率张量定义, 算子核心输入为 MoE 专家的门控对数概率张量，无额外残差输入：

$$
    \text{gate\\_logits}_{b,s,e} \in \mathbb{R}^{B \times S \times E}
$$

    其中： $B$ 为 batch size， $S$ 为序列长度， $E$ 为 MoE 结构的专家总数， $b \in [0, B-1], s \in [0, S-1], e \in [0, E-1]$ 。算子超参包含： $K$ 为激活专家数 $\text{top\\_k}$ （正整数， $K \ll E$ ）， $\epsilon$ 为数值稳定小量（ $\epsilon>0$ ，通常取 $10^{-6}$ ）。
    逐 Token 筛选 Top-K 门控对数概率与专家索引, 对每个 Token（即每个 $(b, s)$ 位置），在专家维度 $E$ 上筛选出数值最大的 $K$ 个门控对数概率值，同时获取其对应的专家索引：

$$
    \begin{cases}
    \text{topk\\_logits}_{b,s,k} = \text{TopK}(\text{gate\\_logits}_{b,s,:}, K) \\
    \text{topk\\_indices}_{b,s,k} = \text{ArgTopK}(\text{gate\\_logits}_{b,s,:}, K)
    \end{cases}
$$

    其中： $\text{topk\\_logits} \in \mathbb{R}^{B \times S \times K}$ ，为筛选后的 Top-K 门控对数概率； $\text{topk\\_indices} \in \mathbb{Z}^{B \times S \times K}$ ，为对应 Top-K 概率的专家编号（整数类型）， $k \in [0, K-1]$ 。
    逐 Token 数值稳定的 Top-K Softmax 归一化, 为避免指数运算数值溢出，对每个 Token 的 Top-K 门控对数概率做去中心化处理后，执行 Softmax 计算，得到原始专家权重，同时加入稳定小量防止除零：

$$
    \begin{align}
    \text{shifted\\_logits}_{b,s,k} &= \text{topk\\_logits}_{b,s,k} - \max_{k'=0}^{K-1}\text{topk\\_logits}_{b,s,k'} \\
    \text{exp\\_logits}_{b,s,k} &= \exp(\text{shifted\\_logits}_{b,s,k}) \\
    \text{raw\\_weights}_{b,s,k} &= \frac{\text{exp\\_logits}_{b,s,k}}{\sum_{k'=0}^{K-1}\text{exp\\_logits}_{b,s,k'} + \epsilon}
    \end{align}
$$

    其中： $\text{raw\\_weights} \in \mathbb{R}^{B \times S \times K}$ ，为 Softmax 归一化后的原始专家权重，权重取值范围 $[0,1]$ ， $\exp (\cdot)$ 为自然指数函数， $\max (\cdot)$ 为取最大值函数。
    逐 Token 门控权重归一化校准, 对原始专家权重做二次归一化，保证每个 Token 的激活专家权重之和严格为 1，是 DeepSeek-MoE 门控的核心融合逻辑，进一步提升数值稳定性：

$$
    \text{gate\\_weights}_{b,s,k} = \frac{\text{raw\\_weights}_{b,s,k}}{\sum_{k'=0}^{K-1}\text{raw\\_weights}_{b,s,k'} + \epsilon}
$$

    其中： $\text{gate\\_weights} \in \mathbb{R}^{B \times S \times K}$ ，为算子最终输出的专家门控权重，满足 $\sum_{k=0}^{K-1}\text{gate\\_weights}_{b, s, k} \approx 1$ 。
    算子最终双输出, 该融合算子为**双输出张量**，无额外中间张量输出，最终输出为：

$$
    \text{outputs} = (\text{gate\\_weights}, \text{topk\\_indices})
$$

    其中：主输出 $\text{gate\\_weights}$ 为浮点型专家权重，用于后续 MoE 专家输出的加权融合；辅输出 $\text{topk\\_indices}$ 为整型专家索引，用于筛选激活的 MoE 专家计算结果。

### 参数说明

- **gating_outputs** (torch.Tensor, 入参): 门控网络的输出张量，形状通常为（B, num_experts）（B 为批大小，num_experts 为专家总数），支持数据类型为 float16/bfloat16
- **correction_bias** (torch.Tensor, 入参): 门控输出的校正偏置张量，形状为（num_experts），支持数据类型为 float16/bfloat16
- **out_routing_weights** (torch.Tensor, 出参): 输出的专家路由权重张量，形状为（B, num_selected_experts）（num_selected_experts 为单样本选中的专家数），数据类型为 float16/bfloat16
- **out_selected_experts** (torch.Tensor, 出参): 输出的选中专家索引张量，形状为（B, num_selected_experts），数据类型为 int32
- **topk** (int, 入参): 单样本全局选择的专家数量
- **renormalize** (bool, 入参): 是否对路由权重执行重归一化的标志位
- **num_expert_group** (int, 入参): 专家的分组数量
- **topk_group** (int, 入参): 每个专家分组内选择的专家数量
- **num_fused_shared_experts** (int, 入参): 融合的共享专家数量
- **scale_factor** (float, 入参): 路由权重的缩放因子
- **moegate_type** (Optional[int], 入参): MoE 门控类型标识，仅支持取值 0（DEEPSEEK）或 1（SOFTMAX）；默认值为 0

### 返回值

该算子无返回值，所有输出（路由权重、选中专家索引）均通过指定的出参张量（out_routing_weights、out_selected_experts）返回。

### 约束与调用

- 所有输入/出参张量必须部署在 CUDA 设备上
- gating_outputs 的形状需与 correction_bias 的形状（num_experts）匹配，即 gating_outputs 最后一维为 num_experts
- out_routing_weights、out_selected_experts 的形状需为（B, num_selected_experts），其中 num_selected_experts 由 topk、topk_group 等参数共同确定
- 数据类型约束：gating_outputs、correction_bias 支持 float16/bfloat16；out_routing_weights 支持 float16/bfloat16；out_selected_experts 必须为 int32 类型
- moegate_type 仅允许取值 0 或 1，传入其他值会触发参数校验错误
- topk 的取值需符合逻辑约束（如 num_fused_shared_experts>0 时，topk 需为 0），具体以代码内的 TORCH_CHECK 校验规则为准
- scale_factor 需为有效的浮点数值，用于路由权重的缩放计算

### 调用示例

```python
import torch
import mcoplib.op as op
# 设置计算设备
device = "cuda"
# 1. 定义超参数 
batch_size = 4
seq_len = 1024
num_tokens = batch_size * seq_len
num_experts = 256    
num_expert_group = 8      
topk = 8                  
topk_group = 3           
num_shared_experts = 0    
moegate_type = 0     
# 2. 创建输入张量
gating_outputs = torch.randn(
    num_tokens, num_experts,
    dtype=torch.float16,
    device=device,
    requires_grad=True
)
# correction_bias: [num_experts], 用于修正 gating 的偏置
correction_bias = torch.zeros(
    num_experts,
    dtype=torch.float16,
    device=device
)
# 3. 预分配输出张量 (根据 C++ 签名，需要传入 output buffer)
out_routing_weights = torch.empty(
    num_tokens, topk,
    dtype=torch.float32,
    device=device
)
# out_selected_experts: [tokens, topk], 索引必须是 int32
out_selected_experts = torch.empty(
    num_tokens, topk,
    dtype=torch.int32,
    device=device
)
# 其他标量参数
renormalize = True
scale_factor = 1.0 # 缩放因子，moegate_type=0 时通常配合使用
# 4. 调用算子
op.fused_moe_gate_deepseek(
    gating_outputs,         # 输入：门控分数
    correction_bias,        # 输入：偏置
    out_routing_weights,    # 输出：路由权重 (In-place 修改)
    out_selected_experts,   # 输出：选中专家索引 (In-place 修改)
    topk,                   # int: TopK 数量
    renormalize,            # bool: 是否重新归一化
    num_expert_group,       # int: 专家组数
    topk_group,             # int: 组内 TopK
    num_shared_experts,     # int: 共享专家数
    scale_factor,           # float: 缩放因子
    moegate_type            # int: Gate 类型 (0=DeepSeek)
)
print("fused_moe_gate_deepseek computation completed")
print(f"Input shape: {gating_outputs.shape}")
print(f"Output Weights shape: {out_routing_weights.shape}, dtype: {out_routing_weights.dtype}")
print(f"Output Indices shape: {out_selected_experts.shape}, dtype: {out_selected_experts.dtype}")
# 结果验证
print(f"\nExample output (first token):")
print(f"Selected Experts: {out_selected_experts[0].tolist()}")
print(f"Routing Weights: {out_routing_weights[0].tolist()}")
```
## 33. get_cuda_view_from_cpu_tensor

### 支持的产品型号

- Metax C500/C550 系列
### 层次组织
- Common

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

- Metax C500/C550 系列
### 层次组织
- vLLM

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
    \begin{aligned} \text{block\\_idx} &= \text{block\\_tables}[q, \lfloor l / S \rfloor] \\ \text{offset} &= l \bmod S \\ K_l &= \text{key\\_cache}[\text{block\\_idx}, \dots, \text{offset}] \end{aligned}
$$

    其中 `...` 代表头和维度的索引。

- 对于 GQA / MQA 配置：
	算子通过 num_heads ($H$) 和 num_kv_heads ($H_k$) 两个不同的参数来原生支持 GQA 和 MQA。查询头 $h_q$ 会被映射到对应的键值头 $h_k$ ：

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

- Metax C500/C550 系列
### 层次组织
- vLLM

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
    \begin{aligned} \text{block\\_idx} &= \text{block\\_tables}[q, \lfloor l / S \rfloor] \\ \text{offset} &= l \bmod S \\ K_l &= \text{key\\_cache}[\text{block\\_idx}, \dots, \text{offset}] \end{aligned}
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

- Metax C500/C550 系列
### 层次组织
- vLLM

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
	设前缀 LSE 为 $L_p$ ，后缀 LSE 为 $L_s$ ，计算过程如下：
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
	算子内置了针对 Split-KV 边缘情况的保护逻辑。例如，当分块请求没有命中的前缀时（ $L_p = L_s = -\infty$ ），算子会直接传递前缀输出（通常为全 0）和前缀 LSE，避免计算过程中出现 NaN。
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
- `output`, `prefix_output`, `suffix_output` 的最后两个维度必须在内存中连续（即 stride 满足 `stride (-2) == head_size` 且 `stride (-1) == 1`）。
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

- Metax C500/C550 系列
### 层次组织
- SGLang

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
\text{range\\_start} = S_{idx} - \text{BLOCK\\_SIZE\\_M}
$$



$$
\text{range\\_end} = S_{idx}
$$

其中 $S_{idx}$ 会根据因果关系 causal 进行调整。
若开启因果掩码，则需确保索引满足 

$$
S_{idx} \le \text{end\\_m} + (\text{kv\\_seqlen} - \text{q\\_seqlen})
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

- Metax C500/C550 系列
### 层次组织
- SGLang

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
    \text{Effective\\_NNZ}_V[h] = \text{vertical\\_indices\\_count}[h]
$$



$$
    \text{Effective\\_NNZ}_S[h] = \text{slash\\_indices\\_count}[h]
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

- Metax C500/C550 系列
### 层次组织
- vLLM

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
	算子首先将输入张量在最后一个维度上平分为两部分 $x$ 和 $y$ ，然后计算 SiLU 激活后的 $x$ 与 $y$ 的逐元素乘积：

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

- Metax C500/C550 系列
### 层次组织
- vLLM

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
	输入张量 input 在最后一个维度上被分为两部分 $x$ 和 $y$ （各占一半维度 $d$ ）。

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
