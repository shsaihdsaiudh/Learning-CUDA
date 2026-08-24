# BF16 核函数优化（CUDA + 训练）

InfiniTrain 中支持 GPT2 / Llama3 BF16 训练的核函数性能优化。

- 代码仓库：`~/src/InfiniTrain`（InfiniTensor/InfiniTrain，本地 clone）；
  优化代码已整理为提交 `663b9f2`，依赖可配置 CUDA 架构等构建设置提交
  `a3a44b8`，待推送并发起 PR【训练营】BF16 Kernel 优化
- 性能对照基准：PyTorch（kernel 级微基准对照见 `results/baseline/`）
- 总结报告：[`docs/report.zh-CN.md`](docs/report.zh-CN.md)

## 优化内容概览（InfiniTrain 侧改动）

1. **BinaryBackward 广播路径重写**（`elementwise.cu`）：删除病态的
   TwoPassHist（工作区流量达真实数据 6-12 倍），改为形态分类 +
   共享内存 FP32 直方图行广播 kernel + warp 归约列广播 kernel，
   128-bit 向量化。bf16 行广播 19.5-86×，反超 PyTorch 约 2×。
2. **runtime mempool 修复**（`cuda_guard_impl.cc`）：pin
   `cudaMemPoolAttrReleaseThreshold=UINT64_MAX`，消除 profiler 同步后
   WSL2 物理页重映射（单项 BF16 步时 -32%）。
3. **Cast 机制**：Cast kernel 128-bit 向量化（2.3×）；autocast 权重
   cast 缓存（梯度累积下 Cast 246→173 次/步）；GEMM 梯度直接输出
   BF16（删除 FIXME 的 FP32 promote hack，消掉反向回 cast）。
4. **融合 NewGELU**（新增 `gelu.cu` + `autograd::NewGELU`）：消灭被
   FP32 化的 7-pass GELU 链，与 PyTorch `gelu(tanh)` 舍入点对齐，
   bf16 前向与旧链逐位一致。
5. **EmbeddingBackward**（`embedding.cu`）：1 block → block-per-token
   + float4 原子加，4.6ms → 0.41ms/步（11×）。

## 端到端结果（GPT2 124M，batch 4×seq 64，30 步中位）

| 构建 | 精度 | 优化前 | 优化后 |
|---|---|---:|---:|
| PROFILE_MODE=ON | BF16 | 136.6 ms | 99.8 ms（-27%） |
| PROFILE_MODE=ON | FP32 | 129.3 ms | 97.0 ms（-25%，无回退） |
| PROFILE_MODE=OFF | BF16 | 39.7 ms | 36.5 ms（7008 tok/s，-7.9%） |
| PROFILE_MODE=OFF | FP32 | 45.3 ms | 41.8 ms（6120 tok/s，-7.6%） |
| PROFILE_MODE=OFF，batch 8×seq 128 | BF16 | 90.5 ms | 72.2 ms（14192 tok/s，**+25.4% 吞吐**） |

优化前 profiler 开启时 BF16 反而比 FP32 慢 5%（cast 风暴 × 逐 kernel
同步的开销放大）；优化后各配置下 BF16 均快于 FP32。详细数据与分析见报告。

## results/ 目录

- `baseline/`：优化前微基准（InfiniTrain + PyTorch 对照）、BF16/FP32
  profiler 报告与训练日志
- `binary_backward_after.txt`：BinaryBackward 优化后微基准（含正确性
  检查全 PASS）
- `opt1_binary/`、`opt2_cast_verify/`：阶段复测训练日志与 profiler 报告
- `final/`：最终 30 步复测（profiler on/off × BF16/FP32 + 基线对照）
