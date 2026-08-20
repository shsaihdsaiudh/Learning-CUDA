# CUDA Hadamard 变换加速与融合量化总结报告

## 1. 目标与结论

本项目实现了 FP16/BF16、`head_dim=64/128/256` 的归一化快速 Hadamard
变换，并融合逐行 FP8 E4M3/INT8/INT4 动态量化。主核使用每行一个 warp 的寄存器蝶形，
另提供共享内存基线和 cuBLAS Tensor Core GEMM 对照。

在 RTX 5060 Ti（sm_120）上，输入形状 `[4,128,32,D]`：

- warp 主核相对共享内存基线为 **1.31–3.67×**；维度越大，同步消除的收益越明显。
- D=128/256 时，`O(D log D)` warp 主核通常比 Tensor Core 的 `O(D²)` GEMM
  快 **1.39–2.65×**（FP16；以 TC 时间/warp 时间计）。
- D=64 时，大批量 Tensor Core GEMM 快于当前 warp 核，说明小矩阵 batched GEMM
  仍有值得保留的调度区间。
- 融合 FP8/INT4 与“先变换后量化”的输出逐字节一致，同时避免中间张量写回和第二次
  kernel launch。

## 2. 背景

QuaRot 使用计算等价的旋转消除隐藏状态异常值，使权重、激活和 KV cache 的
4-bit 量化成为可能。SpinQuant 进一步学习旋转矩阵，说明旋转选择也会影响最终
精度。FlashAttention-3 把随机符号与 Hadamard 组合为 incoherent processing，
利用 `O(D log D)` 变换降低 FP8 注意力量化误差。这些工作的共同工程问题是：
旋转本身必须足够便宜，最好融合在原有的内存受限算子中。

参考资料：

1. [QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs](https://arxiv.org/abs/2404.00456)
2. [SpinQuant: LLM Quantization with Learned Rotations](https://arxiv.org/abs/2405.16406)
3. [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608)
4. [NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)

## 3. 算法与数据布局

采用 Sylvester Hadamard：

```text
H_1 = [1]
H_2n = [ H_n  H_n ]
       [ H_n -H_n ]
y = H_D x / sqrt(D)
```

归一化使 `H_D/sqrt(D)` 正交。若指定非零 seed，输入加载时融合确定性的
Rademacher 对角矩阵，计算 `H_D D_sign x / sqrt(D)`，不额外访问 sign 数组。

输入的前三维展平为 `rows=batch×sequence×heads`。最后一维连续，每个 warp
负责一行。lane `l` 持有 `x[l+32k]`：

- stride 1/2/4/8/16 的蝶形通过 `__shfl_xor_sync` 交换 lane；
- stride 32 以上的蝶形在同一线程的寄存器数组内完成；
- 每个元素只读一次、写一次，不使用 shared memory，也没有 block 级同步。

一个 block 放 8 个 warp，在本次 64–256 维范围内兼顾占用率与 launch 数量。
sm_120 的 ptxas 编译信息显示，纯 warp FHT 随 D=64/128/256 分别使用
16/19/29 个寄存器/线程，0 barrier、0 spill；融合量化的最重实例为 34 个寄存器，
同样没有 spill。共享内存基线使用 256/512/1024 bytes shared memory 和 1 个
硬件 barrier（源代码在每一级多次到达该 barrier）。

## 4. 融合量化

FWHT 结束后，融合核继续执行：

1. 按输出类型舍入到 FP16/BF16，以严格复现显式 `FHT -> quantize` 的语义；
2. 每个线程计算其寄存器局部 absmax；
3. `__shfl_down_sync` 完成 warp 最大值归约；
4. lane 0 写行 scale；所有 lane 并行 round、clamp、写量化结果；FP8 E4M3
   使用 finite 最大值 448；
5. INT4 中偶数 lane 通过 shuffle 取得相邻奇数 lane 的值，并写一个 packed byte。

对零行，scale 定义为 1，输出为 0，避免除零。INT4 不使用 `-8`，保持对称范围
`[-7,7]`；INT8 对称范围为 `[-127,127]`。

融合核不写中间 FP16/BF16 结果，因此理论最少流量从：

```text
独立：read(T) + write(T) + read(T) + write(Q) + write(scale)
融合：read(T) + write(Q) + write(scale)
```

减少为一次输入读取与一次低比特输出。

## 5. Tensor Core 路径为何不是主路径

Tensor Core 擅长矩阵乘加，因此项目用 `cublasGemmEx` 实现
`[rows,D] × [D,D]` 的 FP16/BF16 Hadamard GEMM，并启用 Tensor Op math mode。
这条路径是可移植且容易由 ncu 验证 Tensor Pipe 的对照，但其操作数为 `O(D²)`；
蝶形 FWHT 只有 `O(D log D)`，而且 Hadamard 系数只是 ±1，不需要真正乘法。

实测表明没有单一赢家：D=64 且 rows 足够大时 cuBLAS 的调度与 Tensor Core
吞吐占优；D 增大后冗余计算迅速超过收益。因此推荐运行时策略是小 D/超大 rows
可评估 GEMM，常见 D=128/256 走 warp FWHT；若能把 FWHT 融进上游 QKV/rope
或下游量化，则优先融合路径。

## 6. 正确性

测试输入先转换为真实 FP16/BF16，再以 FP32 CPU 蝶形作为参考，避免把输入
舍入误差错误计入内核误差。测试覆盖 18 个 dtype/dim/quant 组合，且使用 37 行
检查尾 block。

本机自测结果：

```text
FP16: D=64/128/256 × FP8/INT8/INT4 PASS
BF16: D=64/128/256 × FP8/INT8/INT4 PASS
All 18 correctness cases passed.
```

完整 benchmark 中观测到：

- FP16 最大绝对误差：`1.95e-3` 至 `3.89e-3`（阈值 `1e-2`）；
- BF16 最大绝对误差：`2.22e-2` 至 `3.12e-2`（阈值 `5e-2`）；
- fused FP8/INT8/INT4 的量化 bytes 与 scales 均和独立组合完全一致。

## 7. 性能方法与结果

平台：NVIDIA GeForce RTX 5060 Ti 16 GB，compute capability 12.0；CUDA 12.9
编译器，`sm_120`；每个 kernel warmup 50 次、CUDA event 计时 500 次平均。
输入为 `[4,128,32,D]`，即 16384 行。GPU 未锁频，结果应视为本机单次工程测量，
提交评测机应重新运行 `scripts/run_benchmarks.sh`。

### FP16（毫秒）

| D | warp FHT | shared baseline | baseline/warp | fused INT4 | TC GEMM | TC/warp |
|---:|---:|---:|---:|---:|---:|---:|
| 64  | 0.017514 | 0.023329 | 1.33× | 0.012583 | 0.010501 | 0.60× |
| 128 | 0.015911 | 0.048110 | 3.02× | 0.018889 | 0.022172 | 1.39× |
| 256 | 0.024608 | 0.090306 | 3.67× | 0.041040 | 0.065119 | 2.65× |

### BF16（毫秒）

| D | warp FHT | shared baseline | baseline/warp | fused INT4 | TC GEMM | TC/warp |
|---:|---:|---:|---:|---:|---:|---:|
| 64  | 0.017384 | 0.022744 | 1.31× | 0.011237 | 0.013817 | 0.79× |
| 128 | 0.019943 | 0.044817 | 2.25× | 0.017921 | 0.019556 | 0.98× |
| 256 | 0.024970 | 0.078362 | 3.14× | 0.028959 | 0.061212 | 2.45× |

FP8 E4M3 的融合路径也使用 50/500 设置单独复测，D=64/128/256 时 FP16 输入
分别为 0.012136/0.015259/0.038079 ms，BF16 输入分别为
0.012400/0.025064/0.031463 ms；所有 case 均与独立组合逐字节一致。

原始 CSV 位于 `results/performance_sm120.csv`。CUDA event 只包围 launch；不包含
内存分配、拷贝、CPU 参考以及 Tensor Core 常量矩阵构造。

计时处于几十微秒量级，受 boost clock、温度和其他进程影响明显。尤其 FP16
D=128 的短时 spot run 曾出现 0.035 ms，而完整 warmup 后为 0.016 ms，说明正式
报告应采用多轮中位数并锁频；当前 CSV 保留的是统一 50/500 设置的一轮结果。

## 8. ncu / nsys 分析入口

当前机器未安装 `ncu`/`nsys`，因此不伪造 profiler 指标。项目提供：

- `scripts/profile_ncu.sh`：过滤 `warp_fht_kernel`，采集一个 launch 的 full set；
- `scripts/profile_nsys.sh`：采集 CUDA、NVTX、cuBLAS timeline。

建议在评测机重点检查：

- `dram__bytes_*` 与 L2 hit rate，确认主核接近一次读写；
- achieved occupancy、registers/thread 与 local-memory spill；
- warp stall 中 instruction dependency 与 memory throttle 的占比；
- shared baseline 的 barrier stall；
- cuBLAS kernel 的 Tensor Pipe 利用率，以确认目标架构实际选择 Tensor Core 算法。

## 9. 优化历程与发现

初版基线让每个蝶形 stage 都经过 shared memory，并在 stage 间同步。它容易验证，
但同步成本随 `log2(D)` 增长。将索引改成 lane 加寄存器分片后，前 5 级变成 shuffle，
高阶变成线程内交换，完全消除了 shared memory 与 `__syncthreads()`。

融合量化的第一次实现直接量化 FP32 寄存器值，这与显式路径先写 FP16/BF16 再读
的舍入位置不同，少量边界值会得到不同整数。最终在融合核中显式执行一次目标类型
round-trip；由此获得逐字节一致，而不是仅仅数值接近。这一细节对定义“融合等价”
非常重要。

另一个发现是“Tensor Core 必然更快”不成立。Hadamard 的代数结构能把乘法矩阵
降成蝶形；是否用 Tensor Core 应由尺寸、batch 和是否能融合决定，而不是硬件标签。

## 10. 后续工作

1. 把 FWHT epilogue 直接嵌入 QKV GEMM、RoPE 或 attention kernel，进一步消除
   独立 launch 和输入读写。
2. 对 D=64 增加 half2/bfloat162 向量化及多个 row/warp 的布局实验，缩小与 cuBLAS
   的差距。
3. 使用 CUDA Graph 或 persistent kernel 优化 rows 很少时的 launch latency。
4. 在 Hopper/Blackwell 上用 CUTLASS/CuTe 实验 Tensor Core 分块 Hadamard，并建立
   D、rows 到实现选择的 autotune 表。
5. 扩展 per-group scale 和下游 FP8/INT4 GEMM 直接消费接口；当前提交已经生成
   scaled FP8 E4M3 与 packed INT4，但没有把量化输出继续融合进矩阵乘。
6. 国产平台适配可把 warp shuffle、BF16 转换和 launch wrapper 抽象成后端 traits，
   再移植到 HIP/昇腾等环境；本提交只验证 NVIDIA CUDA。
