# BF16 核函数优化总结报告（InfiniTrain）

> 任务：提升 InfiniTrain 在 GPT2 / Llama3 BF16 训练下的核函数与端到端性能
> （尤其 BinaryBackward），FP32 性能不得明显下降，对照基准 PyTorch。
> 测试环境：RTX 5060（sm_120，8GB，峰值显存带宽 ~448GB/s），WSL2，
> CUDA 12.9 / 驱动 CUDA 13.2，InfiniTrain 构建为 Release + PROFILE_MODE。

## 1. 问题描述

InfiniTrain 已支持 GPT2 / Llama3 的 BF16 训练（autocast 模式：参数保持
FP32，Matmul/Linear 降为 BF16，部分算子强制 FP32 执行）。但实测 BF16
训练并不比 FP32 快——见第 2 节基线。本工作定位 BF16 路径上的额外开销
（cast 风暴、被 FP32 化的算子链、病态的广播反向 kernel 等），逐一优化，
并以 PyTorch 作为 kernel 级与端到端的对照基准。

## 2. 优化前性能记录与分析

### 2.1 端到端基线

GPT2 124M，`--batch_size 4 --sequence_length 64 --num_iteration 10`
（overfit 单 batch），训练步时取第 5–10 步中位数：

| 精度 | 步时中位 | 吞吐 |
|---|---:|---:|
| BF16 | ~136.6 ms | ~1870 tok/s |
| FP32 | ~129.3 ms | ~1980 tok/s |

**BF16 比 FP32 还慢约 5%**——BF16 路径的额外开销完全吃掉了低精度红利。

### 2.2 kernel 级热点（内置 profiler，Step_8 device 时间）

| kernel                    | 次数/步 | device 总计 |  占比 | 分析                                                                                                                     |
|---------------------------|--------:|------------:|------:|--------------------------------------------------------------------------------------------------------------------------|
| LinearBackwardWeight      |      49 |     10.2 ms | 11.7% | cuBLAS GEMM，空间小                                                                                                      |
| Cast                      |     123 |     10.0 ms | 11.4% | autocast 无缓存：每步重 cast 全部 FP32 权重（含 lm_head 单次 ~2.9ms）+ kFP32Ops 输入 cast + GEMM 梯度 FP32 输出的回 cast |
| AccumulateGrad            |     221 |      8.7 ms |  9.9% | 逐元素未向量化；SGD 每参数一次 launch                                                                                    |
| MulForward                |      12 |      7.2 ms |  8.2% | GELU 链被 Pow 的 FP32 规则拖成 FP32 多 pass                                                                              |
| EmbeddingBackward         |       2 |      4.3 ms |  5.0% | 仅 1 个 block / 256 线程，每线程 768 次串行 atomicAdd                                                                    |
| SliceForward/Backward     |      84 |      5.3 ms |  6.1% | 每次调用 cudaMallocAsync+多次 memcpy 传 strides；逐元素 int64 div/mod                                                    |
| TransposeForward/Backward |     120 |      5.6 ms |  6.5% | 同上；转置写不合并                                                                                                       |
| CrossEntropyBackward      |       1 |      2.1 ms |  2.4% | 三遍读 logits，~49GB/s                                                                                                   |

### 2.3 BinaryBackward 微基准（对 PyTorch）

bench：`InfiniTrain/bench/binary_backward_bench`（200 次迭代平均），
PyTorch 对照 `bench/torch_binary_backward_bench.py`（torch 2.11.0+cu128）。

> 注：首轮基线数字受 PROFILE_MODE 逐 kernel 同步 + WSL2 默认 mempool
> threshold=0（同步后显存物理页 unmap、下次迭代重映射 ~5.5ms）污染；
> 下表"基线"列为原始测量，优化后数字在 pin 住 mempool threshold 后测得，
> 反映 kernel 真实水平。该 mempool 问题本身也影响真实训练，见 3.2。

| 用例                                        |     基线 | PyTorch |  差距 |
|---------------------------------------------|---------:|--------:|------:|
| mul bwd bf16 无广播 [65536,768]             |  6678 µs | 2330 µs |  2.9× |
| mul bwd bf16 行广播 b=[768]                 | 22349 µs | 2276 µs |  9.8× |
| mul bwd bf16 行广播 b=[3072]（[8192,3072]） | 40468 µs | 1134 µs | 35.7× |
| mul bwd bf16 列广播 b=[8192,1]              |  3391 µs |       — |     — |
| mul bwd fp32 无广播 [65536,768]             | 13352 µs | 4766 µs |  2.8× |
| mul bwd fp32 行广播 [65536,768]             |  9136 µs | 4273 µs |  2.1× |

诊断：BF16 行广播走 TwoPassHist——grid = ceil(numel/256)（[65536,768]
即 196608 个 block），每 block 维护 K 桶共享直方图并整体写入
`work[grid, K]` 全局工作区，工作区流量达真实数据的 6–12 倍，叠加每元素
两次 int64 除法链，有效带宽仅 6–23GB/s。

## 3. 优化方法与结果

### 3.1 BinaryBackward：广播路径重写

改动：`infini_train/src/kernels/cuda/elementwise.cu`

- 删除 BF16 TwoPassHist/BlockReduce 分级（`DecideBF16Path` 等）。
- 新增主机端广播形态分类 `ClassifyBackwardBroadcast`：按 b 的非 1 维
  是输出后缀（行广播）、前缀（列广播）还是一般情形分派。
- 行广播：固定 grid（SM×4）+ grid-stride，block 内共享内存 FP32 直方图
  （K≤12288，48KB 内），每 block 每桶一次全局 FP32 atomicAdd；
  128-bit 向量化（bf16×8 / fp32×4，对齐与不整除时回退标量）。
- 列广播：一个 warp 处理一行，`__shfl_down` FP32 归约，直接写无需原子。
- 无广播路径不变（实测 kernel 本身已达 ~390GB/s，此前慢是测量污染）。

结果（bench，两次运行稳定值，正确性检查 40/40 PASS 误差为 0）：

| 用例                        | PyTorch |     基线 |                 优化后 | 结论            |
|-----------------------------|--------:|---------:|-----------------------:|-----------------|
| mul bf16 无广播 [65536,768] | 2330 µs |  6678 µs | **1413 µs（356GB/s）** | 1.6× 于 PyTorch |
| mul bf16 行广播 b=[768]     | 2276 µs | 22349 µs | **1133 µs（444GB/s）** | 2.0× 于 PyTorch |
| mul bf16 行广播 b=[3072]    | 1134 µs | 40468 µs |  **598 µs（421GB/s）** | 1.9× 于 PyTorch |
| mul bf16 列广播 [8192,3072] |       — |  3385 µs |             **581 µs** | 5.8×            |
| add bf16 行广播 [8192,3072] |       — | 40826 µs |             **467 µs** | 87×             |
| mul fp32 无广播 [65536,768] | 4766 µs | 13352 µs | **2707 µs（372GB/s）** | 1.8× 于 PyTorch |
| mul fp32 行广播 [65536,768] | 4273 µs |  9136 µs | **2224 µs（450GB/s）** | 1.9× 于 PyTorch |

FP32 全面优于基线，无回退。14 种形状 × mul/add × bf16/fp32 的随机数据
模糊测试全部通过。

### 3.2 Cast 机制与 runtime 修复

四个子项，均构建 + 10 步训练逐一验证：

**(a) mempool release threshold（cuda_guard_impl.cc）。** 根因：框架所有
tensor 走 `cudaMallocAsync` 默认 mempool，其 release threshold 默认为 0；
profiler 每个 kernel 前同步，同步即触发缓存块 unmap 回 OS，下次分配在
WSL2 下重新映射物理页实测 ~5.5ms/次。修复：设备首次初始化 stream 时对
默认 mempool 设 `cudaMemPoolAttrReleaseThreshold = UINT64_MAX`（原生
Linux 无副作用）。效果：BF16 步时 139.9→95.3ms（-32%），FP32
126.0→88.6ms（-30%），同二进制重跑 loss 逐位复现，确认无数值影响。
这是单项收益最大的改动。

**(b) Cast kernel 向量化（cast.cu）。** 原实现逐元素、实测大 cast 仅
~80GB/s。重写为 128-bit 宽 load/store（fp32↔bf16 每线程 4 元素）+
grid-stride，元素转换仍走原有 `Cast` helper（逐位语义不变），非对齐回退
标量。10 步 BF16 loss 与基线逐位一致；Cast 设备耗时 ~10.5-11ms/步 →
~4.2-5.0ms/步（约 2.3×）。

**(c) autocast 权重 cast 缓存（autocast.h、function.cc、tensor.cc、
optimizer.cc、distributed_optimizer.cc）。** 对齐 PyTorch autocast 的
weight cache：对 `is_leaf && requires_grad` 的 FP32 参数缓存其 BF16 cast
副本（thread_local map，weak_ptr 防地址复用假命中）；失效钩子挂在
`Tensor::CopyFrom/Fill/SetData`（覆盖 checkpoint/LoRA 加载）、
`SGD::Step`/`Adam::Step`、ZeRO 的 `DistributedOptimizer::Step`。
**如实记录一个结论**：默认配置 `total_batch_size=256` 即
grad_accum_steps=1，optimizer 每步更新权重 → 缓存每步失效 → Cast 次数
不降（正确性要求如此）；用 `--total_batch_size 512`（accum=2）验证缓存
生效：Cast 246→173 次/步，第二个 micro-batch 的 97 次参数 cast 全部命中
消除。即在梯度累积场景（更大 batch 训练）该缓存有效。

**(d) GEMM 梯度直接输出 BF16（linear.cu、matmul.cu、accumulate.cc、
normalization.cc）。** 删掉 `FIXME(cx): temporary hack`：cuBLAS
`cublasGemmEx` 本就支持 compute=FP32 + C 输出 BF16（gemm 封装无需改），
Linear/Matmul 反向直接产出 BF16 梯度，消掉反向回 cast。两个必要配套修复：
`autograd/accumulate.cc` 原来对 dtype 不匹配仅 warning 后照用（会把 FP32
梯度缓冲按 BF16 重解释，数据损坏），改为进入时把梯度 `.To(param dtype)`
（对齐 PyTorch AccumulateGrad 语义）；`autograd/normalization.cc` 的 LN
backward kernel 有全输入同 dtype CHECK，在 autograd 层把 grad_output 提升
回保存输入的 dtype。数值影响（唯一改数值的子项）：BF16 10 步 loss 最大
漂移 3.2e-2（0.65%），与同二进制运行间抖动（2.4e-2）同量级；FP32 路径
结构性不变，loss 逐位级一致。

四子项合计：BF16 步时中位 ~139.9ms → ~97-105ms（-28%），FP32
~126ms → ~109ms（-14%）。profiler 报告里 Cast 顶层计数 123→209/步，
这不是退化：子项 (d) 消掉的反向 promote cast（约 146 次/步）原本嵌套在
GEMM 反向内部、profiler 不记录；而 AccumulateGrad 的 BF16→FP32 主权重
升格现在才是顶层可见（61 次，~2.8ms，这是 FP32 主权重语义的固有代价，
PyTorch 同样付出）。Cast 设备总耗时 ~10.5-11ms/步 → ~5.2-6.4ms/步。

### 3.3 融合 NewGELU kernel

GPT2 的 NewGELU 原为 `0.5x(1+Tanh(√(2/π)(x+0.044715·Pow(x,3))))` 手写链；
因 Pow/Tanh 在 autocast 的 FP32 名单，整条链（[B,T,3072] 约 7 个
elementwise pass + 首尾 cast，×12 层）全部在 FP32 上执行。新增
`autograd::NewGELU`（`autograd/activations.{h,cc}`）+ 融合 CUDA kernel
（`kernels/cuda/gelu.cu`，CPU 兜底 `kernels/cpu/gelu.cc`），
`nn::NewGELU` 改为直接调用该 Function：

- 前向/反向各一个 kernel，内部 FP32 算术（tanh 近似解析导数），唯一舍入
  点在输出 store（round-to-nearest-even），与 PyTorch `gelu(tanh)` CUDA
  kernel 逐项对齐（含 `x*x*x` 而非 powf）。
- 128-bit 向量化（bf16×8/fp32×4）+ grid-stride，尾部/非对齐回退标量。
- autocast 下 BF16 直通，链上 cast 全部消失。

正确性：kernel 级 11/11 PASS——bf16 [4,64,3072] 前向 786432/786432 逐位
一致，反向 max_rel 7.8e-3；fp32 前向 max_abs 2.4e-7；解析导数对双精度
中心差分 max_rel 1.4e-5；奇数长度与非对齐 view 均覆盖。e2e：BF16 loss
最大漂移 2.2e-2（同运行间抖动量级），FP32 最大漂移 3e-6。

性能：步时中位 ~95ms（同会话旧链 126.9ms，↓~25-30ms）；FP32 95.5ms
（↓~13ms，FP32 下同样省掉 7 个 pass）。profiler Step_0 device 合计
163.6→147.4ms；Tanh/Pow/AddScalar/MulBackward 等 GELU 链行全部归零，
新增 NewGELUForward 12 次 ~2.4ms + NewGELUBackward ~0.3ms。

### 3.4 EmbeddingBackward 并行化

原实现按 token 数给并行度（`ceil(num_tokens/256)` 个 block），GPT2 配置
B=4,T=64 → 全 GPU 只有 1 个 block / 256 线程，每线程对 embed_dim=768 串行
768 次 atomicAdd。重写（仅 embedding.cu）：一个 block 负责一个 token 行，
block 内 256 线程对维度并行；fp32 且 dim%4==0 且 16B 对齐时走 float4
向量化 + sm_90+ 的 `atomicAdd(float4*)`（有 `__CUDA_ARCH__` 回退 guard）；
`grad_weight->Fill(0)` 保留（未触及行必须置零，无可省带宽）。

正确性 11/11 PASS（新旧对比 max_abs ≤2.7e-5，CPU double 参考核对）；e2e
BF16 多轮运行 step1-3 逐位等于基线，其余在原子序抖动邻域内；FP32 无异常。

性能：EmbeddingBackward 每步 ~4.6ms → ~0.41ms（11×；其中 154MB Fill
~0.35ms 已是主要残留，kernel 本体 4470µs→~50µs，约 20-90×）。

### 3.5 各阶段步时演进（GPT2 124M，batch 4×seq 64，PROFILE_MODE 构建）

| 阶段 | BF16 步时中位 | FP32 步时中位 |
|---|---:|---:|
| 基线 | ~136.6 ms | ~129.3 ms |
| 3.1 BinaryBackward | ~131.1 ms | （噪声内持平，kernel 级全面更快） |
| 3.2 Cast 机制 + mempool | ~97-105 ms | ~109 ms |
| 3.3 融合 GELU | ~95 ms | ~95.5 ms |
| 3.4 EmbeddingBackward | ~96 ms（省 4ms 小于运行间抖动） | ~95.3 ms |

注：WSL2 同二进制运行间存在 ±10ms 时钟抖动，上表为多次运行中位；
每阶段 loss 序列均已对照验证（见各小节）。

## 4. 优化后端到端性能

公平对照：优化前数字来自同 commit（3b9e3da）干净克隆的同参数构建；
优化后数字来自含全部改动的构建。训练步时取 step2 起中位数。

### 4.1 默认配置（batch 4 × seq 64 = 256 tok/步，30 步）

| 构建 | 精度 | 优化前 | 优化后 | 变化 |
|---|---|---:|---:|---:|
| PROFILE_MODE=OFF | BF16 | 39.7 ms（6455 tok/s） | **36.5 ms（7008 tok/s）** | -7.9% / +8.6% |
| PROFILE_MODE=OFF | FP32 | 45.3 ms（5655 tok/s） | **41.8 ms（6120 tok/s）** | -7.6% / +8.2% |
| PROFILE_MODE=ON | BF16 | 136.6 ms | **99.8 ms** | -27% |
| PROFILE_MODE=ON | FP32 | 129.3 ms | **97.0 ms** | -25% |

要点：

- **优化前 BF16 相对 FP32 的优势被 profiler 掩盖**：noprof 下基线
  BF16 已比 FP32 快 12.3%（39.7 vs 45.3），但 profiler 开启时 BF16
  反而慢 5%（136.6 vs 129.3）——cast 风暴产生的额外 kernel 数量 ×
  profiler 逐 kernel 同步 + mempool 重映射，把 BF16 的开销放大了。
  这正是"BF16 整体性能需要提升"的直接体现。
- 优化后 BF16 比 FP32 快 12.6%，且两种精度、两种构建都更快，
  **FP32 无任何回退**（noprof -7.6%，收益来自 mempool 修复与融合
  GELU 减少的 kernel 数）。
- profiler on/off 改善幅度差异（27% vs 8%）的原因：本次优化大量
  削减的是 kernel 数量与同步点（cast、GELU 7-pass、mempool 重映射），
  profiler 的逐 kernel 同步恰好放大了这类开销。

### 4.2 加大配置（batch 8 × seq 128 = 1024 tok/步，20 步，noprof）

| 精度 | 优化前 | 优化后 | 变化 |
|---|---:|---:|---:|
| BF16 | 90.5 ms（11317 tok/s） | **72.2 ms（14192 tok/s）** | **-20.3% / +25.4%** |

batch 放大 4 倍后改善幅度显著上升：此时内存带宽敏感的 elementwise/
cast/embedding 路径占比更高，优化效果充分显现。

### 4.3 数值一致性

- 30 步训练 loss：优化后与优化前 step1 完全一致（BF16 5.335555、
  FP32 5.356194）；step30 BF16 4.5079 vs 基线 4.5280、FP32
  4.538363 vs 4.538362——漂移在同二进制运行间的原子加顺序抖动
  量级内（BF16 同代码两次运行 step10 抖动可达 2.4e-2）。
- kernel 级：BinaryBackward 微基准 40/40 正确性检查 PASS（误差为
  0）；融合 GELU bf16 前向与旧链 786432/786432 逐位一致；
  EmbeddingBackward 新旧实现 max_abs ≤2.7e-5。

### 4.4 kernel 级汇总（对 PyTorch）

| kernel | 优化前 | 优化后 | PyTorch 对照 |
|---|---:|---:|---:|
| mul bwd bf16 行广播 [8192,3072] | 40468 µs | **598 µs** | 1134 µs（快 1.9×） |
| mul bwd bf16 行广播 [65536,768] | 22349 µs | **1133 µs** | 2276 µs（快 2.0×） |
| mul bwd bf16 无广播 [65536,768] | 6678 µs* | **1413 µs** | 2330 µs（快 1.6×） |
| mul bwd fp32 无广播 [65536,768] | 13352 µs* | **2707 µs** | 4766 µs（快 1.8×） |
| EmbeddingBackward（wte，e2e 内） | ~4470 µs/步 | **~390 µs/步** | — |
| GELU 链（12 层合计，Step_0） | ~15.4 ms | **~2.7 ms** | — |
| Cast（每步合计） | ~10.5-11 ms | **~5.2-6.4 ms** | — |

\* 带星号的基线受 profiler 同步 + mempool 重映射污染（详见 2.3 注），
kernel 本体真实基线约 391GB/s（无广播）；优化后 ~356-450GB/s 均为
实测有效带宽。

## 5. 未来可继续提升的地方

- **LayerNorm backward 直接输出 BF16 grad_input**（对齐 PyTorch 的舍入点），
  可消掉每步 25 次边界 cast；lm_head 反向仍有 2 次 12.9M 元素的
  promote cast 可消除。
- **Slice/Transpose 的 host 开销与 kernel 改进**：每次调用
  cudaMallocAsync + 多次 memcpy 仅为传 strides（可照搬 elementwise 的
  BroadcastMeta 参数传值方案）；qkv 切片实为末维连续段拷贝可加 fast
  path；4D 转置可用 shared-memory tile 化（两端合并访问，典型 3-5×）。
- **CrossEntropy**：前向的 D2H 同步均值改为 GPU 上 reduce（代码里已有
  FIXME）；反向三遍读 logits（~49GB/s）可改 online-softmax 单遍 +
  向量化（约 1.5ms/步空间）。
- **AccumulateGrad**：SGD::Step 每参数一次 launch（~150 次/步）可改
  multi-tensor-apply 单 kernel；bf16 梯度缓冲统一 FP32 算术。
- **autocast 权重缓存在梯度累积下收益明显**（accum=2 实测 Cast
  246→173 次/步），大 batch 训练时值得启用更大 total_batch_size。
- **行广播 K>12288 仍走旧回退路径**，超大词表维广播可再优化。
- **Llama3 验证**：本机无 gated HF 权重未跑通；注意 RoPE 的 Sin/Cos
  目前在 autocast FP32 名单，同 GELU 思路有优化空间。
- **ncu 分析**见下节；Transpose/Slice 等 kernel 的占用与合并度分析
  值得在原生 Linux 上用 ncu 做一轮。

## 6. ncu 使用与分析

本机为 WSL2,GPU 性能计数器不暴露（`ncu` 报 ERR_NVGPUCTRPERM 级错误，
与前序项目实测一致），kernel 级计数器分析需在训练营服务器或原生
Linux 环境执行。本报告的性能论据来自：内置 profiler 的逐 kernel
device 时间（已注明其同步开销）、CUDA event 微基准（pin 住 mempool
后测得真实 kernel 带宽）、以及端到端步时。后续在服务器上拟对
Cast、NewGELU、EmbeddingBackward 三个改动最大的 kernel 补做 ncu
分析（重点：memory throughput、占用率、原子加冲突）。
