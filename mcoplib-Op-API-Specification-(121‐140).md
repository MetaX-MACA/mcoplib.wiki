## 120. segment_packbits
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
## 121. transfer_kv_per_layer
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
## 122. transfer_kv_per_layer_pf_lf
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
## 123. transfer_kv_per_layer_ph_lf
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
## 124. transfer_kv_all_layer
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
- 设备限制: 所有输入张量必须位于 CUDA 设备上（由 `m.impl(..., torch::kCUDA, ...)` 决定）。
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
## 125. transfer_kv_all_layer_lf_pf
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
- `src_k_layers`的 layer 数量必须等于`num_layers`（代码包含`DCHECK_EQ(src_k_layers.size(0), num_layers)`检查）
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
## 126. transfer_kv_all_layer_lf_ph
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
## 127. transfer_kv_per_layer_mla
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
## 128. transfer_kv_per_layer_mla_pf_lf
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
## 129. transfer_kv_all_layer_mla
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
- `num_layers`必须与`src_layers.size(0)`（即源层张量的层数）完全一致，否则会触发参数合法性校验失败。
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
## 130. transfer_kv_all_layer_mla_lf_pf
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
- `num_layers`必须与`src_layers.size(0)`（即源层张量的层数）完全一致，否则会触发参数合法性校验失败。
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
## 131. transfer_kv_direct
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
## 132. transfer_kv_per_layer_direct_pf_lf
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
 - **MLA 支持**：代码中包含针对 MLA（Multi-Head Latent Attention）的逻辑判断（通过检查 `src_ptrs.size() == 1`），如果不是 MLA (`!is_mla`)，则会进行额外的 `transfer_page_direct` 调用来处理后续数据。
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
## 133. transfer_kv_all_layer_direct_lf_pf
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
def transfer_kv_all_layer_direct_lf_pf(
    src_ptrs: List[torch.Tensor],
    dst_ptrs: List[torch.Tensor],
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    page_size: int
) -> None
```
### 功能描述
该算子是 `transfer_kv_page_first_direct_impl` 的特化封装版本，专门用于执行 **Layer First 到 Page First (LF to PF)** 的数据布局转换与传输。
具体逻辑如下：
1. **调用路径**：内部直接调用了 `transfer_kv_page_first_direct_impl<true>(..., 0, page_size)`，其中模板参数 `true` 激活了 `IsLf2Pf`（Layer First to Page First）的代码分支。
2. **核心逻辑**：
 - **MLA 判断**：通过检查 `dst_ptrs.size() == 1` 来判断是否为 MLA（Multi-Head Latent Attention）模式。
 - **层数计算**：如果是 MLA，层数等于 `src_ptrs.size()`；否则等于 `src_ptrs.size() / 2`（暗示非 MLA 模式下 src 包含 K 和 V 两部分层数据）。
 - **遍历与传输**：
 - 算子遍历所有页（Pages）和层（Layers）。
 - 从 CPU 端的索引张量中获取源索引和目标索引。
 - **K Cache 传输**：将 `src_ptrs[j]`（Layer First）的数据传输到 `dst_ptrs[0]`（Page First，通过 `.select` 选定层）中。
 - **V Cache 传输**（非 MLA 模式）：将 `src_ptrs[j + num_layers]` 的数据传输到 `dst_ptrs[1]` 中。
- 计算公式：

$$
  \text{dst\\_ptrs}[j][\text{d\\_index} + t] = \text{src\\_ptrs}[j][\text{s\\_index} + t], \quad t \in [0, \text{page\\_size})
$$

  其中页批次的索引计算规则：

$$
  \begin{cases}
  \text{s\\_index} = \frac{\text{src\\_indices}[i \times \text{page\\_size}]}{\text{page\\_size}} \\
  \text{d\\_index} = \frac{\text{dst\\_indices}[i \times \text{page\\_size} + \text{num\\_layers} \times \text{page\\_size}]}{\text{page\\_size}} \\
  \text{num\\_pages} = \frac{\text{src\\_indices.numel()}}{\text{page\\_size}}
  \end{cases}
$$

  算子执行前的合法性约束：

$$
  \begin{cases}
  \text{src\\_indices.numel()} = \text{dst\\_indices.numel()} \\
  \text{page\\_size} > 0 \\
  \text{src\\_indices.numel()} \% \text{page\\_size} = 0
  \end{cases}
$$

  各变量的维度与含义：
- $\text{src\\_ptrs} \in \mathbb{List}[\mathbb{T}^{*}]$ ：所有层的源 KV 缓存张量列表，每个张量为对应层的 KV 数据，数据类型为 $\mathbb{T}$
- $\text{dst\\_ptrs} \in \mathbb{List}[\mathbb{T}^{*}]$ ：所有层的目标 KV 缓存张量列表，维度、数据类型与 $\text{src\\_ptrs}$ 一致，用于接收传输后的数据
- $\text{src\\_indices} \in \mathbb{Z}^{\text{src\\_indices.numel()}}$ ：源 KV 缓存的位置索引张量，元素为整数类型，用于定位源数据位置
- $\text{dst\\_indices} \in \mathbb{Z}^{\text{dst\\_indices.numel()}}$ ：目标 KV 缓存的位置索引张量，元素为整数类型，用于定位目标存储位置
- $\text{page\\_size} \in \mathbb{Z}^+$ ：批量处理的页大小，为正整数
- $\text{num\\_pages} \in \mathbb{Z}^+$ ：页批次的总数量，满足 $\text{num\\_pages} = \frac{\text{src\\_indices.numel()}}{\text{page\\_size}}$
- $\text{num\\_layers} \in \mathbb{Z}^+$ ：KV 缓存的层数，满足 $\text{num\\_layers} = \frac{\text{src\\_ptrs.size()}}{2}$ （由代码中`src_ptrs.size() / 2`推导）
- $i$ ：页批次的遍历索引，范围为 $0 \leq i < \text{num\\_pages}$
- $j$ ：KV 层的遍历索引，范围为 $0 \leq j < \text{num\\_layers}$
- $\text{s\\_index} \in \mathbb{Z}$ ：当前页批次在源 KV 缓存中的起始位置（按页划分后的索引）
- $\text{d\\_index} \in \mathbb{Z}$ ：当前页批次在目标 KV 缓存中的起始位置（按页划分后的索引）
- $t$ ：当前页批次内的 token 偏移量，范围为 $0 \leq t < \text{page\\_size}$
### 参数说明
- **src_ptrs** (const std::vector<at::Tensor>&, 入参): 源 KV Cache 张量列表（Layer First 布局，通常每个元素代表一层）
- **dst_ptrs** (std::vector<at::Tensor>, 入参/出参): 目标 KV Cache 张量列表（Page First 布局，通常包含 K 和 V 的张量）
- **src_indices** (const at::Tensor&, 入参): 源数据的页索引张量
- **dst_indices** (const at::Tensor&, 入参): 目标数据的页索引张量
- **page_size** (int64_t, 入参): 页大小，用于计算页数和校验索引
### 返回值
- 无返回值 (void)。计算结果直接写入 `dst_ptrs` 指向的内存中
### 约束与调用
- 底层校验（继承自实现函数）：
- `src_indices` 和 `dst_indices` 的元素数量必须相等
- `page_size` 必须大于 0
- `src_indices` 的元素总数必须能被 `page_size` 整除
- 输入输出布局假设：
- 源数据 (`src_ptrs`) 被假定为按层分开的 Vector 结构（Layer First）
- 目标数据 (`dst_ptrs`) 被假定为紧凑的 Tensor 结构，通过 `select` 操作访问特定层（Page First）
- 参数传递：调用底层实现时，`layer_id` 被硬编码为 `0`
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
# total_tokens = total_pages * page_size (这个变量在定义dst时暂时用不到)
# 1. 构造 KV Cache
# === Source: Layer First (LF) ===
# 保持之前的扁平化处理，因为读取时是按 Token 索引读取的
src_layers = []
for _ in range(num_layers):
    s = torch.randn(total_pages, num_heads, page_size, head_dim, dtype=torch.float16, device=device)
    src_layers.append(s)
# [Total_Tokens, Num_Heads, Head_Dim]
src_layers_flat = [t.view(-1, num_heads, head_dim) for t in src_layers]
# === Destination: Page First (PF) / Fused ===
# 【关键修改】必须定义为 5D 张量，显式包含 Page_Size 维度
# 结构: [Total_Pages, Num_Layers, Page_Size, Num_Heads, Head_Dim]
dst_fused = torch.zeros(
    total_pages, num_layers, page_size, num_heads, head_dim,
    dtype=torch.float16, device=device
)
# 算子要求 dst_ptrs 是 vector<Tensor>
dst_ptrs = [dst_fused]
# 2. 构造索引 (Indices)
# 示例：Source Page 5 -> Dest Page 10
src_page_ids = [5, 6]
dst_page_ids = [10, 11]
src_indices_list = []
dst_indices_list = []
for s_id, d_id in zip(src_page_ids, dst_page_ids):
    # 生成 Token 级索引
    src_indices_list.append(torch.arange(s_id * page_size, (s_id + 1) * page_size, device=device))
    dst_indices_list.append(torch.arange(d_id * page_size, (d_id + 1) * page_size, device=device))
src_indices = torch.cat(src_indices_list).to(dtype=torch.int64)
dst_indices = torch.cat(dst_indices_list).to(dtype=torch.int64)
# 3. 调用算子
# C++签名: transfer_kv_all_layer_direct_lf_pf(src_ptrs, dst_ptrs, src_indices, dst_indices, page_size)
torch.ops.sgl_kernel.transfer_kv_all_layer_direct_lf_pf(
    src_layers_flat,
    dst_ptrs,
    src_indices,
    dst_indices,
    page_size
)
print("transfer_kv_all_layer_direct_lf_pf computation completed")
#  打印维度信息 
print("\n=== Tensor Dimensions Info ===")
print(f"Source Layer 0 Shape (Flat):   {src_layers_flat[0].shape}")
# 这里的 shape 应该是 5 维的
print(f"Dest Fused Tensor Shape:       {dst_fused.shape}") 
print(f"Source Indices Shape:          {src_indices.shape}")
```
## 134. store_kv_cache
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def store_kv_cache(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out_loc: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor
) -> None
```
### 功能描述
store_kv_cache 算子用于将输入的 Key (k) 和 Value (v) 张量根据给定的索引位置 (out_loc) 存储到预分配的 KV 缓存（k_cache 和 v_cache）中。该算子通过 CUDA kernel 并行处理内存拷贝，支持高效的非连续缓存更新，是 LLM 推理框架中处理 KV Cache 动态存储的核心操作。
- 计算公式：
  对于键缓存与输入键张量的元素，满足：

$$
  \text{k\\_cache}[b, \text{out\\_loc}[b] + s, h, c] = \text{k}[b, s, h, c]
$$

  对于值缓存与输入值张量的元素，满足：

$$
  \text{v\\_cache}[b, \text{out\\_loc}[b] + s, h, c] = \text{v}[b, s, h, c]
$$

  各变量的维度与含义：
- $\text{k\\_cache} \in \mathbb{T}^{M \times L \times H \times C}$ ：键缓存张量，数据类型为 $\mathbb{T}$ ，维度为[batch 数, 缓存最大序列长度, 注意力头数, 单头维度]
- $\text{v\\_cache} \in \mathbb{T}^{M \times L \times H \times C}$ ：值缓存张量，数据类型与 $\text{k\\_cache}$ 一致，维度与 $\text{k\\_cache}$ 相同
- $\text{out\\_loc} \in \mathbb{Z}^M$ ：每个 batch 在缓存中的起始序列位置张量，维度为[batch 数]
- $\text{k} \in \mathbb{T}^{M \times S \times H \times C}$ ：输入键张量，数据类型与 $\text{k\\_cache}$ 一致，维度为[batch 数, 当前序列长度, 注意力头数, 单头维度]
- $\text{v} \in \mathbb{T}^{M \times S \times H \times C}$ ：输入值张量，数据类型与 $\text{v\\_cache}$ 一致，维度与 $\text{k}$ 相同
- $b$ ：batch 索引，范围为 $0 \leq b < M$
- $s$ ：当前序列的步索引，范围为 $0 \leq s < S$
- $h$ ：注意力头索引，范围为 $0 \leq h < H$
- $c$ ：单头维度索引，范围为 $0 \leq c < C$
- $M$ ：batch 的数量（ $\text{k\\_cache.size(0)} = \text{k.size(0)} = M$ ）
- $L$ ：缓存的最大序列长度（ $\text{k\\_cache.size(1)} = L$ ）
- $S$ ：当前输入序列的长度（ $\text{k.size(1)} = S$ ）
- $H$ ：注意力头的数量（ $\text{k\\_cache.size(2)} = \text{k.size(2)} = H$ ）
- $C$ ：每个注意力头的维度（ $\text{k\\_cache.size(3)} = \text{k.size(3)} = C$ ）
### 参数说明
- **k_cache** (torch.Tensor, 入参/出参): 全局 Key 缓存张量，形状通常为 [max_tokens, num_heads, head_size]
- **v_cache** (torch.Tensor, 入参/出参): 全局 Value 缓存张量，形状与 k_cache 一致
- **out_loc** (torch.Tensor, 入参): 一维整数张量（int32 或 int64），包含了当前输入 token 在缓存中对应的存储索引位置
- **k** (torch.Tensor, 入参): 待存储的新 Key 张量
- **v** (torch.Tensor, 入参): 待存储的新 Value 张量
### 返回值
无返回值，计算结果直接写入 k_cache 和 v_cache 张量对应的内存地址中
### 约束与调用
- 所有输入张量（k_cache, v_cache, out_loc, k, v）必须位于 CUDA 设备上
- out_loc 必须是 1D 连续张量，且数据类型必须为 int32 或 int64
- k 和 v 的最后一维字节数（size_bytes）必须至少能被 128 整除，以满足算子的内存访问粒度要求
- k 和 v 必须具有相同的形状和步长（strides）
- k_cache 和 v_cache 必须具有相同的形状和步长
- k 的 head size 必须与 k_cache 的 head size 一致
- 支持的数据类型：float16, bfloat16, float32
### 调用示例
```python
import torch
# 1. 基础配置
device = "cuda"
dtype = torch.bfloat16
max_tokens, num_tokens, head_dim = 128, 4, 128
# 2. 准备张量
# Cache 模拟预分配的大显存
k_cache = torch.zeros(max_tokens, head_dim, dtype=dtype, device=device)
v_cache = torch.zeros(max_tokens, head_dim, dtype=dtype, device=device)
# 输入数据 (待存储的 K 和 V)
k = torch.randn(num_tokens, head_dim, dtype=dtype, device=device)
v = torch.randn(num_tokens, head_dim, dtype=dtype, device=device)
# 存储位置索引 (int32)，例如存储到索引 0, 5, 10, 15
out_loc = torch.tensor([0, 5, 10, 15], dtype=torch.int32, device=device)
# 3. 调用算子
import mcoplib.sgl_kernel 
torch.ops.sgl_kernel.store_kv_cache(k_cache, v_cache, out_loc, k, v)
# 4. 打印结果
print("="*40)
print(f"k_cache shape: {k_cache.shape}")
print(f"v_cache shape: {v_cache.shape}")
print(f"Input k shape: {k.shape}")
print(f"Indices used:  {out_loc.tolist()}")
print("-" * 40)
# 验证第一个位置的数据 (索引 out_loc[0])
target_idx = out_loc[0].item()
is_match = torch.allclose(k_cache[target_idx], k[0], atol=1e-3)
print(f"Verification at index {target_idx}: {'PASS' if is_match else 'FAIL'}")
print(f"K_cache snippet: {k_cache[target_idx, :4].tolist()}")
print(f"Original K snippet: {k[0, :4].tolist()}")
print("="*40)
```
## 135. apply_token_bitmask_inplace_cuda
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```python
def apply_token_bitmask_inplace_cuda(
    logits: torch.Tensor,
    bitmask: torch.Tensor,
    indices: Optional[torch.Tensor] = None
) -> None
```
### 功能描述
apply_token_bitmask_inplace_cuda 算子实现了基于位掩码（bitmask）的 Logits 原地屏蔽操作。该算子根据 bitmask 中对应位的状态（0 或 1），将 logits 张量中非法 token 的分值原地修改为负无穷（-INFINITY）。这种操作通过位运算（Bitwise operations）高效地实现了对词表（Vocabulary）的大规模并行过滤，常用于大语言模型推理中的受限解码（Grammar-guided decoding）或结构化输出约束。
- 计算公式：
  对于 logits 张量中位置为 $(b, t, v)$ 的元素，依据 bitmask 张量对应位的取值做 inplace 修改：

$$
  \text{logits}[b, t, v] = 
  \begin{cases} 
  \text{NegInf}(\mathbb{T}), & \text{当 } \text{bitmask}[b, t, \lfloor v / K \rfloor] \text{ 的第 } (v \mod K) \text{ 位为 } 0 \\
  \text{logits}[b, t, v], & \text{当 } \text{bitmask}[b, t, \lfloor v / K \rfloor] \text{ 的第 } (v \mod K) \text{ 位为 } 1
  \end{cases}
$$

  其中元素的线性索引与三维位置的映射关系为：

$$
  n = b \times S_{BT} + t \times S_{TV} + v
$$

  各变量的维度与含义：
- $\text{logits} \in \mathbb{T}^{B \times T \times V}$ ：待掩码处理的 logits 张量（inplace 修改），数据类型为 $\mathbb{T}$ （float/half 等），维度为[批量数, 序列长度, 词表大小]
- $\text{bitmask} \in \mathbb{U}^{B \times T \times \lceil V / K \rceil}$ ：掩码张量，数据类型为无符号整数 $\mathbb{U}$ ，每个元素存储 $K$ 位掩码，维度为[批量数, 序列长度, $\lceil V / K \rceil$]
- $\text{indices}$ （可选） $\in \mathbb{Z}^{B \times T}$ ：指定待处理位置的索引张量，维度与 $\text{logits}$ 前两维匹配
- $K$ ：每个 bitmask 元素对应的位数（即代码中 $\text{BITS\\_PER\\_BLOCK}$ ，如 75、256）
- $\text{NegInf}(\mathbb{T})$ ：数据类型 $\mathbb{T}$ 对应的负无穷值（如 float 的极小值）
- $n$ ： $\text{logits}$ 元素的线性索引，范围为 $0 \leq n < B \times S_{BT}$
- $b$ ：批量索引，范围为 $0 \leq b < B$
- $t$ ：序列位置索引，范围为 $0 \leq t < T$
- $v$ ：词表索引，范围为 $0 \leq v < V$
- $S_{BT}$ ： $\text{logits}$ 在批量维度的步长，即 $S_{BT} = T \times S_{TV}$
- $S_{TV}$ ： $\text{logits}$ 在序列维度的步长（词表维度的内存步长，满足 $S_{TV} \geq V$ ）
### 参数说明
- **logits** (torch.Tensor, 入参/出参): 输入的原始得分张量（通常为 2D），计算完成后，被屏蔽位置的值会被原地替换为负无穷
- **bitmask** (torch.Tensor, 入参): 位掩码张量，数据类型必须为 int32。每个 int32 元素包含 32 个 token 的掩码位
- **indices** (torch.Tensor, 可选入参): 索引张量，数据类型为 int32。若提供，算子将仅根据索引对指定的行应用掩码；若为 None，则顺序处理所有行
### 返回值
无返回值，计算结果直接写入 logits 张量中
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- logits 和 bitmask 必须是连续张量（contiguous）
- bitmask 的数据类型必须为 int32
- logits 的词表维度（vocab_size）应与 bitmask 提供的总位数匹配
- 支持的数据类型：float16, bfloat16, float32
### 调用示例
```python
import torch
# 1. 基础配置
device = "cuda"
batch_size = 2
vocab_size = 64
dtype = torch.float32  # 源码支持 float32, float16, bfloat16
# 2. 准备张量
# logits 必须是 CUDA 且连续的张量
logits = torch.randn(batch_size, vocab_size, dtype=dtype, device=device)
# bitmask 必须是 int32 类型
# 使用 -1 修复 0xFFFFFFFF 导致的溢出报错
# 每行 bitmask 的长度应为 (vocab_size + 31) // 32
bitmask = torch.tensor([
    [-1,  0], # Batch 0: 前 32 个 token 保留 (1)，后 32 个屏蔽 (0)
    [ 0, -1]  # Batch 1: 前 32 个 token 屏蔽 (0)，后 32 个保留 (1)
], dtype=torch.int32, device=device)
# 3. 调用算子
import mcoplib.sgl_kernel
print("="*40)
print(f"Input Logits Shape:  {logits.shape}")
print(f"Input Bitmask Shape: {bitmask.shape}")
print("-" * 40)
try:
    # 算子签名: (logits, bitmask, indices=None)
    torch.ops.sgl_kernel.apply_token_bitmask_inplace_cuda(logits, bitmask)
    # 4. 打印输出信息 (原地操作，logits 已被修改)
    print("Execution Status: SUCCESS")
    print(f"Logits shape after call: {logits.shape}")
    # 验证 Batch 0 的后半部分是否变为负无穷
    print(f"Batch 0 (index 31-32): {logits[0, 31:33].tolist()}")
    print(f"Logits Min Value: {logits.min().item()}")
except RuntimeError as e:
    print(f"Execution Status: FAILED")
    print(f"Error Detail: {e}")
    # 根据您的图片 05721ec6...png，如果 CUDA < 12.4，这里必然报错
    if "CUDA version must be >= 12.4" in str(e):
        print("\n[提示] 您的源码强制要求 CUDA 12.4+ 环境才能运行此特定内核。")
print("="*40)
```
## 136. causal_conv1d_update
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias_: Optional[torch.Tensor] = None,
    silu_activation: bool = False,
    cache_seqlen_: Optional[torch.Tensor] = None,
    conv_state_indices_: Optional[torch.Tensor] = None,
    pad_slot_id: int = 0
) -> None
```
### 功能描述
causal_conv1d_update 实现了**因果一维卷积的状态更新操作**，主要用于序列模型中因果卷积的状态维护：结合输入、卷积状态、权重（及可选偏置）完成计算，支持 SiLU 激活（可选），同时处理缓存序列长度、卷积状态索引与填充槽位，实现因果卷积过程中状态的高效更新。
- 计算公式：

$$
  \text{ConvOut}(x) = \text{Conv1d}_{\text{causal}}(x, \text{conv\\_state}_{\text{prev}}, W) + b \quad (\text{若} \ bias\_ \text{存在})
$$



$$
  \text{ConvOut}_{\text{act}}(x) =
  \begin{cases}
  \text{SiLU}(\text{ConvOut}(x)) & \text{若} \ \text{silu\\_activation} = \text{True} \\
  \text{ConvOut}(x) & \text{否则}
  \end{cases}
$$

  

$$
  \text{conv\\_state}_{\text{curr}} = \text{UpdateState}(\text{conv\\_state}_{\text{prev}}, \text{ConvOut}_{\text{act}}(x), \text{conv\\_state\\_indices}, \text{cache\\_seqlen}, \text{pad\\_slot\\_id})
$$

  其中各变量的维度与含义：
- $x \in \mathbb{R}^{B \times C \times L}$ ：输入张量， $B$ 为批量大小， $C$ 为通道数， $L$ 为输入序列长度
- $\text{conv\\_state}_{\text{prev}} \in \mathbb{R}^{B \times C \times K}$ ：更新前的卷积状态张量， $K$ 为因果卷积核大小
- $\text{conv\\_state}_{\text{curr}} \in \mathbb{R}^{B \times C \times K}$ ：更新后的卷积状态张量（覆盖原 conv_state）
- $W \in \mathbb{R}^{C_{\text{out}} \times C \times K}$ ：因果一维卷积权重张量， $C_{\text{out}}$ 为输出通道数（通常 $C_{\text{out}}=C$ ）
- $b \in \mathbb{R}^{C_{\text{out}}}$ ：可选偏置张量（仅当 $bias$ 存在时参与计算）
- $\text{SiLU}(z) = z \cdot \sigma(z)$ ：Sigmoid Linear Unit 激活函数， $\sigma(\cdot)$ 为 Sigmoid 函数
- $\text{silu\\_activation} \in \{True, False\}$ ：是否启用 SiLU 激活函数的布尔标识
- $\text{cache\\_seqlen} \in \mathbb{Z}^{B}$ （可选）：批量中每个样本的缓存序列长度张量
- $\text{conv\\_state\\_indices} \in \mathbb{Z}^{B \times K}$ （可选）：卷积状态更新的索引张量，用于定位状态更新位置
- $\text{pad\\_slot\\_id} \in \mathbb{Z}$ ：填充槽位标识，用于修正填充位置的缓存序列长度和状态索引取值
- $\text{Conv1d}_{\text{causal}}(\cdot)$ ：因果一维卷积操作，输出仅依赖当前及之前的输入和卷积状态
- $\text{UpdateState}(\cdot)$ ：卷积状态更新函数，根据激活后输出、索引、缓存长度和填充槽位更新卷积状态
  补充单样本维度的状态更新细节公式：

$$
  \text{conv\\_state}[i, c, k] =
  \begin{cases}
  \text{ConvOut}_{\text{act}}[i, c, l] & \text{若} \ k = (\text{cache\\_seqlen}[i] + l) \mod K \\
  \text{conv\\_state}[i, c, k] & \text{否则}
  \end{cases}
$$

  其中：
- $i \in [0, B-1]$ ：批量索引
- $c \in [0, C-1]$ ：通道索引
- $k \in [0, K-1]$ ：卷积核维度索引
- $l \in [0, L-1]$ ：输入序列维度索引
### 参数说明
- **x** (at::Tensor, 入参): 参与因果一维卷积计算的输入张量
- **conv_state** (at::Tensor, 入参/出参): 卷积状态张量，存储因果卷积的状态信息，计算后会被更新
- **weight** (at::Tensor, 入参): 因果一维卷积的计算权重张量
- **bias_** (std::optional<at::Tensor>, 入参): 可选偏置张量，若提供则参与因果卷积的偏置计算
- **silu_activation** (bool, 入参): 是否启用 SiLU 激活函数，控制计算中是否添加 SiLU 操作
- **cache_seqlen_** (std::optional<at::Tensor>, 入参): 可选缓存序列长度张量，记录缓存对应的序列长度信息
- **conv_state_indices_** (std::optional<at::Tensor>, 入参): 可选卷积状态索引张量，用于定位卷积状态的目标位置
- **pad_slot_id** (int64_t, 入参): 填充槽位标识，用于处理缓存/状态中的填充位置
### 返回值
无返回值，变换结果直接写入输出张量中
### 约束与调用
- 所有张量必须部署在 CUDA 设备上
- 若提供`bias_`/`cache_seqlen_`/`conv_state_indices_`，其维度、数据类型需与其他张量匹配
- 支持的数据类型：兼容 float16、bfloat16、float32（需与实际计算场景适配）
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
device = "cuda" if torch.cuda.is_available() else "cpu"
# 核心参数
bs = 2 
C = 256  # dim
K = 4    # width (卷积核大小)
pad_slot_id = -1 # 通常默认为 -1 或具体索引
silu_activation = True 
x = torch.randn(bs, C, 1, dtype=torch.float32, device=device)
weight = torch.randn(C, K, dtype=torch.float32, device=device)
conv_state = torch.randn(bs, C, K, dtype=torch.float32, device=device)
bias = torch.randn(C, dtype=torch.float32, device=device)
cache_seqlens = torch.zeros(bs, dtype=torch.int32, device=device) 
conv_state_indices = torch.arange(bs, dtype=torch.int32, device=device)
# 调用算子
torch.ops.sgl_kernel.causal_conv1d_update(
    x,
    conv_state,
    weight,
    bias,
    silu_activation,
    cache_seqlens,        
    conv_state_indices,   
    pad_slot_id
)
print("Computation completed successfully!")
```
## 137. causal_conv1d_fwd
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
def causal_conv1d_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias_: Optional[torch.Tensor] = None,
    conv_states: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    silu_activation: bool = False,
    pad_slot_id: int = 0
) -> None
```
### 功能描述
causal_conv1d_fwd 算子实现**因果一维卷积的前向计算**，适用于时序类任务（如 Transformer 模型）。它在卷积过程中保证“因果性”（不利用未来时序的信息），同时集成了卷积状态缓存（conv_states）、初始状态标识（has_initial_state）、可选 SiLU 激活等逻辑，还支持缓存索引管理与填充槽位处理，减少时序任务中卷积计算的冗余操作，提升效率。
- 计算公式：

$$
  d\text{ConvOut} = 
  \begin{cases}
  d\text{ConvOut}_{\text{act}} \cdot \left( \sigma(z) + z \cdot \sigma(z) \cdot (1 - \sigma(z)) \right) & \text{若} \ \text{silu\\_activation} = \text{True} \\
  d\text{ConvOut}_{\text{act}} & \text{否则}
  \end{cases}
$$

  其中 $z = \text{ConvOut}(x)$ ， $\sigma(\cdot)$ 为 Sigmoid 函数， $d\text{ConvOut}_{\text{act}}$ 为激活后输出的上游梯度。

$$
  dW = \sum_{b=0}^{B-1} \sum_{t=0}^{L-1} d\text{ConvOut}[b, t, :] \otimes x[b, t-K+1:t+1, :]
$$

  

$$
  db = \sum_{b=0}^{B-1} \sum_{t=0}^{L-1} d\text{ConvOut}[b, t, :] \quad (\text{若} \ bias\_ \text{存在})
$$

  

$$
  dx[b, t, :] = \sum_{k=0}^{K-1} \sum_{c_{\text{out}}=0}^{C_{\text{out}}-1} d\text{ConvOut}[b, t+k, c_{\text{out}}] \cdot W[c_{\text{out}}, k, :]
$$

  

$$
  d\text{conv\\_states}[b, k, :] = \sum_{c_{\text{out}}=0}^{C_{\text{out}}-1} d\text{ConvOut}[b, 0, c_{\text{out}}] \cdot W[c_{\text{out}}, K-1-k, :] \quad (\text{若} \ t-k < 0)
$$

  其中各变量的维度与含义：
- $dx \in \mathbb{R}^{B \times C_{\text{in}} \times L}$ ：输入张量 $x$ 的梯度，与 $x$ 维度一致， $B$ 为批量大小， $C_{\text{in}}$ 为输入通道数， $L$ 为输入序列长度
- $dW \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times K}$ ：权重张量 $W$ 的梯度，与 $W$ 维度一致， $C_{\text{out}}$ 为输出通道数， $K$ 为因果卷积核大小
- $db \in \mathbb{R}^{C_{\text{out}}}$ ：偏置张量 $b$ 的梯度（仅当 $bias$ 存在时计算），与 $b$ 维度一致
- $d\text{ConvOut} \in \mathbb{R}^{B \times L \times C_{\text{out}}}$ ：卷积输出（未激活）的梯度
- $d\text{ConvOut}_{\text{act}} \in \mathbb{R}^{B \times L \times C_{\text{out}}}$ ：激活后卷积输出的梯度，为反向传播的上游梯度
- $d\text{conv\\_states} \in \mathbb{R}^{B \times C_{\text{in}} \times K}$ ：卷积状态张量的梯度，与 $\text{conv\\_states}$ 维度一致
- $x \in \mathbb{R}^{B \times C_{\text{in}} \times L}$ ：前向传播的输入张量
- $W \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times K}$ ：前向传播的卷积权重张量
- $b \in \mathbb{R}^{C_{\text{out}}}$ ：前向传播的可选偏置张量
- $\text{silu\\_activation} \in \{True, False\}$ ：前向传播是否启用 SiLU 激活的布尔标识
- $\sigma(z) = \frac{1}{1 + e^{-z}}$ ：Sigmoid 激活函数， $z \in \mathbb{R}$
- $\otimes$ ：互相关运算（卷积反向传播的核心运算）
- $B$ ：批量大小，取值范围 $B \geq 1$
- $C_{\text{in}}$ ：输入通道数，取值范围 $C_{\text{in}} \geq 1$
- $C_{\text{out}}$ ：输出通道数，通常 $C_{\text{out}} = C_{\text{in}}$
- $K$ ：因果卷积核大小，取值范围 $K \geq 1$
- $L$ ：输入序列长度，取值范围 $L \geq 1$
- $b \in [0, B-1]$ ：批量索引
- $t \in [0, L-1]$ ：序列长度索引
- $k \in [0, K-1]$ ：卷积核维度索引
- $c_{\text{in}} \in [0, C_{\text{in}}-1]$ ：输入通道索引
- $c_{\text{out}} \in [0, C_{\text{out}}-1]$ ：输出通道索引
### 参数说明
- **x** (at::Tensor, 入参): 因果卷积的输入数据张量
- **weight** (at::Tensor, 入参): 卷积核对应的权重张量
- **bias_** (std::optional<at::Tensor>, 入参): 可选的卷积偏置张量
- **conv_states** (std::optional<at::Tensor>, 入参): 可选的卷积状态缓存张量，用于存储/读取历史时序的卷积状态
- **query_start_loc** (std::optional<at::Tensor>, 入参): 可选的查询起始位置张量，定位时序数据中当前查询的起始点
- **cache_indices** (std::optional<at::Tensor>, 入参): 可选的缓存索引张量，用于管理卷积状态缓存的索引映射
- **has_initial_state** (std::optional<at::Tensor>, 入参): 可选的标识张量，指示是否存在初始卷积状态
- **silu_activation** (bool, 入参): 是否在卷积后启用 SiLU 激活函数
- **pad_slot_id** (int64_t, 入参): 填充槽位的 ID，用于处理缓存中的填充区域
### 返回值
无返回值，变换结果直接写入输出张量中
### 约束与调用
- 所有参与计算的张量（若存在）必须部署在 CUDA 设备上
- conv_states（若使用）需满足因果卷积的状态缓存形状要求（与输入、卷积核维度匹配）
- query_start_loc（若使用）的取值需处于合法的时序范围之内
- 支持的数据类型：float16、bfloat16、float32
### 调用示例
```python
import torch
import mcoplib.sgl_kernel
# 设置计算设备
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "causal_conv1d_fwd only supports CUDA devices"
# 核心参数
batch_size = 1      
C_in = 128          
L = 64             
K = 16            
C_out = 128         
pad_slot_id = 0      
silu_activation = True 
# 1. 构造符合算子要求的张量
x = torch.randn(
    batch_size, C_in, L, 
    dtype=torch.float32, device=device, requires_grad=False
)
# 这是一个 depthwise 卷积操作，输入通道和输出通道通常是一致的
weight = torch.randn(
    C_out, K,  # 形状改为 (128, 16)
    dtype=torch.float32, device=device, requires_grad=False
)
# 可选偏置
bias = torch.randn(
    C_out,
    dtype=torch.float32, device=device, requires_grad=False
)
# 形状应为 (batch_size, dim, kernel_size)
conv_states = torch.randn(
    batch_size, C_in, K,
    dtype=torch.float32, device=device, requires_grad=False
)
# 非必要的可选参数
query_start_loc = None
cache_indices = None
has_initial_state = None
# 调用算子
torch.ops.sgl_kernel.causal_conv1d_fwd(
    x=x,
    weight=weight,
    bias_=bias,
    conv_states=conv_states,
    query_start_loc=query_start_loc,
    cache_indices=cache_indices,
    has_initial_state=has_initial_state,
    silu_activation=silu_activation,
    pad_slot_id=pad_slot_id
)
# 输出结果
print("causal_conv1d_fwd computation completed successfully!")
print(f"Input tensor x shape: {x.shape}")
print(f"Conv weight tensor shape: {weight.shape}")
print(f"Conv states tensor shape: {conv_states.shape}")
```
## 138. fused_mla_RMS_rotary_emb
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
def fused_mla_RMS_rotary_emb(
    q: torch.Tensor,
    latent_cache: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    norm_weight: torch.Tensor,
    kv_a: torch.Tensor,
    q_len: int,
    num_local_heads: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    qk_nope_head_dim: int
) -> int
```
### 功能描述
融合多项操作：对输入张量`q`执行旋转位置编码（rotary_emb），对`latent_cache`执行 RMS 归一化，更新`latent_cache`与`kv_a`，最后再对`latent_cache`执行旋转位置编码。
- 计算公式：

$$
  \begin{align*}
  &\text{latent\\_cache}_{norm} = \text{norm\\_weight} \odot \frac{\text{latent\\_cache}_{:,0:kv\_lora\_rank}}{\sqrt{\frac{1}{\text{kv\\_lora\\_rank}} \sum_{i=0}^{\text{kv\\_lora\\_rank}-1} \text{latent\\_cache}_{:,i}^2 + \epsilon}} \\
  &\text{q}_{rope} = \text{RoPE}(\text{q}_{:,:,\text{qk\\_nope\\_head\\_dim}:}, \cos\_\sin\_\text{cache}, \text{positions}) \\
  &\text{latent\\_cache}_{update} = [\text{latent\\_cache}_{norm} + \text{kv}_a, \text{latent\\_cache}_{:,\text{kv\\_lora\\_rank}:}] \\
  &\text{latent\\_cache}_{final} = \text{RoPE}(\text{latent\\_cache}_{update}, \cos\_\sin\_\text{cache}, \text{positions})
  \end{align*}
$$

  其中：
- $\text{latent\\_cache} \in \mathbb{R}^{q\_len \times (\text{kv\\_lora\\_rank} + \text{qk\\_rope\\_head\\_dim})}$ 是缓存张量，dtype=bf16
- $\text{norm\\_weight} \in \mathbb{R}^{\text{kv\\_lora\\_rank}}$ 是 RMS 归一化权重，dtype=bf16
- $\text{q} \in \mathbb{R}^{q\_len \times \text{num\\_local\\_heads} \times (\text{qk\\_nope\\_head\\_dim} + \text{qk\\_rope\\_head\\_dim})}$ 是查询张量，dtype=bf16
- $\text{kv}_a \in \mathbb{R}^{q\_len \times \text{kv\\_lora\\_rank}}$ 是待更新张量，dtype=bf16
- $\cos\_\sin\_\text{cache} \in \mathbb{R}^{\text{max} \times \text{qk\\_rope\\_head\\_dim}}$ 是 RoPE 的 cos/sin 缓存，dtype=float
- $\text{positions} \in \mathbb{Z}^{bs}$ 是位置索引张量，dtype=int64
- $\text{RoPE}(\cdot)$ 是旋转位置编码函数，定义为：

$$
    \begin{cases}
    x_{rot,i} = x_i \cdot \cos(\theta_{pos,i}) - x_{i+\frac{d}{2}} \cdot \sin(\theta_{pos,i}) \\
    x_{rot,i+\frac{d}{2}} = x_i \cdot \sin(\theta_{pos,i}) + x_{i+\frac{d}{2}} \cdot \cos(\theta_{pos,i})
    \end{cases}
$$

    其中 $d=\text{qk\\_rope\\_head\\_dim}$ ， $\theta_{pos,i} = \cos\_\sin\_\text{cache}[\text{positions}[b],i]$ （ $b$ 为 batch 索引）
- $\epsilon$ 是 RMS 归一化的数值稳定性参数（默认极小正值）
- $q\_len$ 是序列长度， $\text{num\\_local\\_heads}$ 是本地注意力头数， $\text{kv\\_lora\\_rank}$ 是 LoRA 秩， $\text{qk\\_rope\\_head\\_dim}$ 是启用 RoPE 的头维度， $\text{qk\\_nope\\_head\\_dim}$ 是不启用 RoPE 的头维度
- $\odot$ 表示逐元素乘法， $[:,a:b]$ 表示张量沿第二维度取 $a$ 到 $b$ 的切片， $+$ 表示逐元素加法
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
### 返回值
返回值为 int64_t 类型
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- 各张量形状需满足代码中`TORCH_CHECK`的校验规则（如`q.size(0) == q_len`、`latent_cache.size(1) == kv_lora_rank + qk_rope_head_dim`等）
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
## 139. fused_mla_normal_kv_element_wise
### 支持的产品型号
- Metax C500/C550/C588/C600
### 接口原型
```cpp
def fused_mla_normal_kv_element_wise(
    kv: torch.Tensor,
    latent_cache: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_len: int,
    num_local_heads: int,
    kv_lora_rank: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int
) -> int
```
### 功能描述
在 prefill 阶段完成融合操作：包含数据拷贝、张量维度变换及逐元素运算，用于处理`kv`、`latent_cache`、`k`、`v`之间的数值交互逻辑。
- 计算公式：

$$
  \begin{align*}
  &\text{kv}_{reshape} = \text{reshape}(\text{kv}, [\text{bs}, \text{num\\_local\\_heads}, \text{qk\\_nope\\_head\\_dim} + \text{v\\_head\\_dim}]) \\
  &\text{kv}_{k\_part} = \text{kv}_{reshape}[:,:,0:\text{qk\\_nope\\_head\\_dim}] \\
  &\text{kv}_{v\_part} = \text{kv}_{reshape}[:,:,\text{qk\\_nope\\_head\\_dim}:] \\
  &\text{kv}_{final} = \text{concat}([\text{kv}_{k\_part} + \text{latent\\_cache}_{:,\text{kv\\_lora\\_rank}:}, \text{kv}_{v\_part} \odot \text{k}_{:,:,\text{qk\\_rope\\_head\\_dim}:}], 2) \\
  &\text{kv} = \text{reshape}(\text{kv}_{final}, [\text{bs}, \text{num\\_local\\_heads} \times (\text{qk\\_nope\\_head\\_dim} + \text{v\\_head\\_dim})])
  \end{align*}
$$

  其中：
- $\text{kv} \in \mathbb{R}^{\text{bs} \times (\text{num\\_local\\_heads} \times (\text{qk\\_nope\\_head\\_dim} + \text{v\\_head\\_dim}))}$ 是输出张量，dtype=bf16
- $\text{latent\\_cache} \in \mathbb{R}^{q\_len \times (\text{kv\\_lora\\_rank} + \text{qk\\_rope\\_head\\_dim})}$ 是缓存张量，dtype=bf16
- $\text{k} \in \mathbb{R}^{\text{bs} \times \text{num\\_local\\_heads} \times (\text{qk\\_nope\\_head\\_dim} + \text{qk\\_rope\\_head\\_dim})}$ 是键张量，dtype=bf16
- $\text{v} \in \mathbb{R}^{\text{bs} \times \text{num\\_local\\_heads} \times \text{v\\_head\\_dim}}$ 是值张量，dtype=bf16
- $\text{reshape}(\cdot, [d_1,d_2,...])$ 表示张量维度重塑操作
- $\text{concat}([T_1,T_2], dim)$ 表示沿 $dim$ 维度拼接张量 $T_1$ 和 $T_2$
- $\text{bs}$ 是 batch 大小， $\text{num\\_local\\_heads}$ 是本地注意力头数， $\text{kv\\_lora\\_rank}$ 是 LoRA 秩， $\text{qk\\_rope\\_head\\_dim}$ 是启用 RoPE 的头维度， $\text{qk\\_nope\\_head\\_dim}$ 是不启用 RoPE 的头维度， $\text{v\\_head\\_dim}$ 是值头维度
- $\odot$ 表示逐元素乘法， $+$ 表示逐元素加法， $[:,a:b]$ 表示张量沿指定维度取 $a$ 到 $b$ 的切片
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
### 返回值
返回值为 int64_t 类型
### 约束与调用
- 所有张量必须位于 CUDA 设备上
- 各张量形状需匹配参数维度要求（如`k.size(2) == qk_nope_head_dim + qk_rope_head_dim`、`v.size(2) == v_head_dim`等）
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
## 140. per_token_cast_to_fp8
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