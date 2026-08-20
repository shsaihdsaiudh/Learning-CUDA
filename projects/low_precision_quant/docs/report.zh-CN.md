# MXFP8 / NVFP4 低精度软件模拟与反量化总结报告

## 1. 范围与结论

本实现只使用常规 CUDA kernel，在 GPU 上完成 scale 计算、编码、NVFP4 nibble
打包、解包和 FP16/BF16/FP32 反量化。基础路径没有使用 CUDA 原生 FP8/FP4 类型、
Tensor Core、Transformer Engine 或 cuDNN，因而不以 Hopper/Blackwell 为前提。
代码已为 SM75（T4）成功编译；本文实测机器为 NVIDIA GeForce RTX 5060 Ti，
CUDA 12.9，编译目标 SM120，但仍运行相同的软件模拟 kernel。

格式语义主要依据 OCP 的
[Microscaling Formats (MX) v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
和 NVIDIA Transformer Engine 的
[MXFP8](https://nvidia.github.io/TransformerEngine/features/low_precision_training/mxfp8/mxfp8.html)、
[NVFP4](https://nvidia.github.io/TransformerEngine/features/low_precision_training/nvfp4/nvfp4.html)
说明。

## 2. 数据表示

### 2.1 FP8 E4M3

元素为 1-bit sign、4-bit exponent、3-bit mantissa，指数 bias 为 7。非规格化数
按 `mantissa × 2^-9` 解码；规格化数按
`(-1)^sign × (1 + mantissa/8) × 2^(exponent-7)` 解码。`0x7e/0xfe`
为最大有限值 `±448`，`0x7f/0xff` 为 NaN。本实现量化有限溢出时饱和到
`±448`。

### 2.2 E8M0 scale

E8M0 只有 8-bit exponent，`byte=e` 解码为 `2^(e-127)`；`255` 保留为 NaN。
因此 MXFP8 的 scale 是 2 的整数次幂。全零分组使用 byte 0，元素仍编码为零，
不会产生除零。

### 2.3 FP4 E2M1 与 packed layout

E2M1 的正值 codebook 为：

| 低 3 bit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 值 | 0 | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 6 |

最高 bit 为 sign，因此完整范围为 `{-6,-4,-3,-2,-1.5,-1,-0.5,-0,
0,0.5,1,1.5,2,3,4,6}`。每个 byte 严格保存两个元素：

```text
packed[i] = (q[2i] & 0x0f) | ((q[2i+1] & 0x0f) << 4)
```

即 row-major 线性下标的偶数元素位于低 nibble，奇数元素位于高 nibble。总字节
数为 `ceil(N/2)`；当 N 为奇数时，最后一个未使用的高 nibble 固定为 0。

## 3. 缩放、量化与反量化公式

令 `Q_E4M3`、`Q_E2M1` 分别表示向对应有限 codebook 取整并饱和，`amax(G)`
为分组 G 的绝对值最大值。

### 3.1 MXFP8

canonical block mode 中 `|G|=32`，本项目也支持配置其他 block size。解码
scale 采用向上取 2 的幂，避免最大元素因 scale 向下舍入而越界：

```text
s_G = 2 ^ ceil(log2(amax(G) / 448))
q_i = Q_E4M3(x_i / s_G)
x_hat_i = decode_E4M3(q_i) * s_G
```

`scale_mode=tensor` 时 `G` 是整个张量，磁盘中只有一个 E8M0 scale；block mode
则每 `block_size` 个连续 row-major 元素保存一个 scale。

### 3.2 NVFP4

NVFP4 使用两级 scale。首先由整张量的最大值计算 FP32 全局 scale：

```text
s_global = amax(tensor) / (448 * 6)
```

然后每个局部分组（canonical 大小 16）计算并保存一个 E4M3 scale：

```text
s_block = Q_E4M3((amax(G) / 6) / s_global)
q_i = Q_E2M1(x_i / (decode_E4M3(s_block) * s_global))
x_hat_i = decode_E2M1(q_i) * decode_E4M3(s_block) * s_global
```

全零张量令 `s_global=1`、局部 scale 和所有元素均为零。局部 E4M3 scale 用最近
偶数舍入；scale 量化后极少量边界溢出由 E2M1 饱和处理。tensor mode 仍保留
NVFP4 的两级结构，但全张量只使用一个 E4M3 局部 scale；这是为了完成参数文件
要求的 per-tensor scaling，canonical NVFP4 应使用 block mode。

### 3.3 舍入

`nearest` 在相邻 codepoint 距离相同时选择最低有效 mantissa bit 为 0 的编码。
`stochastic` 找到输入两侧相邻 codepoint，以线性距离作为选择上界的概率；每个
元素使用 `seed + linear_index` 经 SplitMix64 风格散列得到可复现随机数。Scale
始终采用上述确定性规则，随机舍入只作用于元素。

## 4. CUDA 实现

量化按以下 kernel 流水执行：

1. tensor-wide amax 用 grid-stride loop、warp shuffle 和 `atomicMax` 归约；
2. block amax 每个逻辑分组对应一个 CUDA block，用共享内存归约；
3. scale 立即编码为真实 E8M0/E4M3 byte，而不是保留 FP32 替代品；
4. MXFP8 每线程编码一个 byte；NVFP4 每线程读取两个元素并完成 packed store，
   从而没有两个线程更新同一 byte 的竞争；
5. 反量化采用 grid-stride loop，NVFP4 用 shift/mask packed load，再写目标类型。

E4M3 编码器在单调正 codebook 上二分查找相邻值，避免遍历全部 127 个正编码。
反量化只含位运算、少量整数判断和乘法，是主要优化路径。所有 launch API 接收
CUDA stream 且异步；CLI 用 CUDA event 计时，不包含分配、H2D/D2H、文件 I/O
和 CPU 误差统计。

有效带宽不是 profiler 的 DRAM 实测值，而是按算法最少字节量定义：

```text
quant_GB/s   = (input + packed + scales + global) / quant_time
dequant_GB/s = (packed + scales + global + output) / dequant_time
```

## 5. 文件格式

`quantized.lpq` 由固定 88-byte packed header、packed data、scale bytes 顺序组成。
header 保存 magic `LPQBIN1`、版本、格式、scale mode、rounding、输入 dtype、二维
shape、元素数、block size、scale 编码、两个 payload 长度和 FP32 global scale。
scale 编码 1 表示 E8M0，2 表示 E4M3。当前 interchange 文件按 little-endian
主机布局生成。

`dequantized.bin` 不带 header，完全由 row-major 输出元素组成。`metrics.json`
记录足够的信息来解释该文件。header 不参与 payload 压缩率，以免小张量被固定
元数据大小主导；NVFP4 的 4-byte global scale 参与计算。

以 FP32 输入和 canonical block size 计，理论/实测 payload 压缩率为：

```text
MXFP8: 4 / (1 + 1/32)       = 3.8788x
NVFP4: 4 / (1/2 + 1/16)     ≈ 7.1111x（另有每张量 4 bytes）
```

若输入为 FP16，基线字节数减半，相应压缩率也约减半。

## 6. 正确性与性能结果

测试矩阵为 `1024×1024 FP32`，输出 FP32，nearest rounding，canonical block
scaling；每项 warmup 20 次、计时 200 次。异常值分布主体为 `N(0,0.1)`，每
4093 个元素插入 `20/-16`。原始 JSON 位于 `results/`。

| 分布 | 格式 | max abs | MAE | MSE | 压缩率 | 量化 ms | 反量化 ms | 量化 GB/s | 反量化 GB/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | MXFP8 | 0.03125 | 0.010437 | 0.000187 | 3.8788 | 0.2717 | 0.0261 | 19.42 | 202.10 |
| uniform | NVFP4 | 0.16667 | 0.044310 | 0.003448 | 7.1111 | 0.8223 | 0.0776 | 5.82 | 61.67 |
| normal | MXFP8 | 0.24428 | 0.017959 | 0.000704 | 3.8788 | 0.2932 | 0.0201 | 17.99 | 262.09 |
| normal | NVFP4 | 0.58459 | 0.071372 | 0.009029 | 7.1111 | 0.8059 | 0.0439 | 5.94 | 108.91 |
| outlier | MXFP8 | 0.01562 | 0.001791 | 0.00000696 | 3.8788 | 0.2955 | 0.0181 | 17.85 | 291.17 |
| outlier | NVFP4 | 0.36814 | 0.007442 | 0.000135 | 7.1111 | 0.7792 | 0.0668 | 6.14 | 71.57 |

结果符合预期：MXFP8 以约一半于 NVFP4 的压缩收益换来明显更小误差。Block
scaling 把异常值影响限制在 16/32 元素内，所以含稀疏异常值数据的大多数普通值
仍保持很低 MAE。NVFP4 量化明显慢于反量化，主要来自 tensor amax、block amax、
E4M3 scale 编码和 E2M1 打包的多阶段开销，而反量化接近纯内存流操作。

CTest 的 12 组主要分布/格式/mode 组合全部通过；此外还通过了已知编码逐 byte
对比、全零张量、stochastic rounding 可复现性测试。CLI 测试验证了 FP16 输入、
BF16/FP16 输出和 35 元素 NVFP4 的 18-byte packed payload。

## 7. Nsight 与限制

仓库提供 `profile_ncu.sh`（限定一个 dequantize kernel launch）和
`profile_nsys.sh`（CUDA timeline）脚本。本次环境没有安装 `ncu/nsys`，因此不
虚构 profiler 指标；上表全部来自 CUDA event。安装 Nsight 后应重点检查：

- dequantize 的 global load/store throughput 和 load efficiency；
- NVFP4 packed load 是否形成连续 transaction；
- block scale kernel 的 occupancy、同步开销和尾 block 利用率；
- 多 kernel 之间的 launch gap，以及小张量是否应做融合。

当前实现是一维连续 block scaling，不包含 Transformer Engine 权重使用的可选
16×16 二维 scale layout，也没有原生 Blackwell Tensor Core 对照。其他限制包括：
E4M3 编码二分查找仍偏计算密集；tensor amax 使用单个 global atomic 目标；磁盘
header 尚未做跨大端主机转换。

后续可增加 warp-specialized block reduction、查表/整数位级 E4M3 encoder、
scale+encode 融合、向量化 packed load/store、CUDA Graph 小张量路径，并在有
Blackwell 的环境中与 cuDNN block scaling、CUDA Math API 或 Transformer Engine
逐编码和逐性能对照。国产平台可在保持文件格式与 host API 不变的前提下替换
kernel runtime 层。
