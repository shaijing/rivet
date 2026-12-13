# Rivet 神经网络 CUDA 训练性能 TODO

目标是在保持数值、梯度和模块状态语义的前提下，缩短 ResNet-18 训练单步耗时，降低临时显存峰值。先做 BatchNorm、逐元素运算和输出分配，每项独立测量。完成 P0 后重新采集 Nsight，再按剩余耗时调整 P1、P2 顺序。

## 进度与基线

- [x] `f667fe3` 将 batch 和输出空间位置合并为 GEMM 的一个轴，卷积前向共享权重，反向直接归约出权重梯度。每个参数的 SGD、动量和权重衰减合并为一次 CUDA 启动。
- [x] `1565449` 接入可选 cuDNN 卷积前向、输入梯度和权重梯度，按流缓存算法和复用工作区，保留 GEMM 回退。支持分组、转置卷积、布局选择和卷积混合精度。3D 层沿深度轴复用 2D 卷积。详见 [CUDA 运行时](autograd/cuda_runtime.md)。

### 2026-12-13 短跑记录

RTX 4070 Ti，Release，CIFAR-10，ResNet-18，batch 128，F32。测量时 GPU 还有其他训练任务。下表各行使用各自的对照条件，跨行数据不宜直接相除。

| 对照条件 | 改动前 | 改动后 |
| --- | ---: | ---: |
| 合并卷积 batch 轴，预热后训练单步 | 4.24 s | 1.94 s |
| 同次测量的 Rivet 张量峰值 | 5,781 MiB | 488 MiB |
| 同一二进制，GEMM → cuDNN，4 批训练 + 1 批评估 | 8.37 s | 5.36 s |
| 分段采样，GEMM → cuDNN，预热后反向 | 约 1.25 s | 约 0.66 s |
| 分段采样，驱动池使用峰值，含工作区 | 488 MiB | 369 MiB |
| 默认库路径 → 显式提供 cuDNN，3 批训练 + 1 批评估 | 6.36 s | 4.11 s |

默认环境的进程映射只发现 cuBLAS。设置 cuDNN 搜索路径后确认加载了 cuDNN 9。构建时启用 `nvidia-cuda` 仍需检查运行时分派。PyTorch 使用相同 stem、F32、关闭 TF32、GPU 驻留输入时，预热后训练单步中位数约 60.2 ms。Rivet 的真实数据短跑包含加载和评估，两套测量口径需要在正式对比前统一。

### Nsight 热点

启用 cuDNN 后，3 批训练和 1 批评估共约 4,570 次 GPU kernel 调用。按名称汇总，基础算术占 kernel 时间约 55.7%，名称含 F64 的操作占约 27.7%，两类有重叠。下列统计涵盖多个模块，仍需按层归因。

| Kernel | 时间占比 | Kernel | 时间占比 |
| --- | ---: | --- | ---: |
| mul_f32 | 17.6% | add_f32 | 8.4% |
| mul_f64 | 8.3% | add_f64 | 7.6% |
| select_f32 | 6.9% | sgd_update_f32 | 6.7% |
| sub_f64 | 5.4% | mean_f32 | 4.3% |
| sum_f32 | 4.3% | max_f32 | 4.2% |
| fold_f32 | 3.5% | neg_f64 | 3.2% |

## P0 · 建立可复现的性能对照

- [ ] 在独占 GPU 上固定驱动、CUDA、cuDNN、时钟条件、输入、初始权重、随机种子、精度、TF32、优化器和调度频率。记录提交和启动参数。验证实际分派，分别跑默认环境、显式 cuDNN 和强制 GEMM。
- [ ] 对齐模型。当前 [Rivet ResNet](../crates/rivet-nn/src/models/resnet.rs) 使用 7×7 stride 2 和 MaxPool，[PyTorch CIFAR 示例](../examples/train_support.py) 使用 3×3 stride 1 并去掉 MaxPool。分别对齐这两种 stem 后测量。
- [ ] 分开测 GPU 驻留输入的训练单步和含 DataLoader 的端到端吞吐。固定增强、缓存、worker、预取和尾批策略。单列初始化、库加载与 autotune，用预热后的多轮中位数和分位数报告结果。
- [ ] 正式计时只在测量区间两端同步。诊断时用 CUDA event 或 NVTX 区分加载、上传、卷积、BatchNorm、激活、池化、损失、反向、SGD 和评估。记录 img/s、ms/批、kernel 数、分配次数、传输字节及同步次数。
- [ ] 固定形状，在每批结束并同步、释放临时引用后跟踪 `live_bytes`、`peak_bytes`、`pool_bytes()` 和进程显存。记录跨 epoch、尾批、训练与评估切换时的曲线。活跃量持续增长时检查计算图、保存张量和优化器引用；池占用增长时检查工作区、算法缓存和分配器保留。

## P0 · BatchNorm 专用实现

当前 [BatchNorm2d](../crates/rivet-nn/src/modules/batch_norm.rs) 调用 [通用方差归约](../crates/rivet-core/src/tensor/reductions.rs)，随后分别广播减均值、乘逆标准差、乘权重、加偏置并更新运行统计。CUDA 方差路径还包含重排、F64 转换、中心化、平方和归约。ResNet-18 含 20 个 BatchNorm 层。以单个示意输入 `[128,64,32,32]` 为例，F32 激活为 32 MiB，每份全尺寸 F64 临时张量为 64 MiB，两个 F32 通道统计向量合计仅 512 B。

### 后端选择和状态

- [ ] 在 rivet-core 中建立 BatchNorm 前向、推理和反向入口。rivet-nn 管理 affine 参数、运行统计和 train/eval，Rust 与 PyO3 共享计算和校验。
- [ ] 参考 PyTorch 的 `_select_batch_norm_backend`，按设备、dtype、权重与偏置、eps、布局、索引范围、训练模式、库版本和可用性分派。对 BF16、无 affine、特殊 stride 等情况验证 Native CUDA 或通用回退。
- [ ] 区分训练使用的总体方差与 running_var 使用的样本方差。保持 momentum、统计量更新次数、eval 冻结、状态字典往返及失败时状态一致。覆盖每通道仅一个样本、空批和错误形状。
- [ ] 区分逻辑 NHWC 与 PyTorch channels-last 内存格式。用 shape 和 stride 验证输入、输出、梯度布局，统计为连续化产生的复制。

### cuDNN 路径

- [ ] 训练调用 `cudnnBatchNormalizationForwardTrainingEx`，推理调用 `cudnnBatchNormalizationForwardInference`。为反向保存必要的输入、权重、每通道 mean、invstd 和 reserveSpace。
- [ ] 训练反向调用 `cudnnBatchNormalizationBackwardEx`。按梯度需求处理 dx、dweight 和 dbias，复用已保存统计，支持 eval 模式求导。
- [ ] 用 `cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize` 和 `cudnnGetBatchNormalizationBackwardExWorkspaceSize` 查询临时空间。按流复用有上限的 workspace，reserveSpace 由对应计算图持有至反向结束。验证并发流和同一层多次前向后再反向。
- [ ] 记录实际使用的后端，区分库缺失、签名不支持和执行失败。测试强制回退与真实 cuDNN 命中。

### Native CUDA 路径

- [ ] 用 Welford 计算通道统计。线程维护 count、mean、M2，通过 warp 和 block 合并局部统计。F16/BF16/F32 使用 F32 累加并验证误差，F64 保持双精度。针对连续 NCHW、channels-last 和一般步幅分别选路径。
- [ ] 将去均值、乘 invstd、乘 gamma 和加 beta 合并写入最终输出。避免全尺寸 F64 临时张量和重复读取激活。评估运行统计更新能否并入统计 kernel。
- [ ] 为反向注册专用求导规则。符合布局及索引要求时融合归约与逐元素计算，其余情况分为通道归约和输出写入两阶段。检查冻结参数和只需要部分梯度的分配成本。
- [ ] 对照 CPU、PyTorch Native CUDA 和 cuDNN 的主值、非均匀种子 VJP、JVP、梯度累积及高阶求导。保留可微组合回退，验证 checkpoint、autocast 和 no_grad。

训练时每通道有 `m = N × H × W` 个元素。前向和反向可以共享以下统计量。

```text
Welford 逐样本更新
count += 1
delta = x - mean
mean += delta / count
M2 += delta * (x - mean)

variance = M2 / m
running_variance_sample = M2 / (m - 1)
r = 1 / sqrt(variance + eps)
y = gamma * (x - mean) * r + beta

反向沿 N、H、W 归约
S1 = sum(dy)
S2 = sum(dy * (x - mean))
dbeta  = S1
dgamma = S2 * r
dx = gamma * r * (dy - S1 / m - (x - mean) * r² * S2 / m)
```

## P0 · 逐元素运算和输出分配

- [ ] 参考 TensorIterator，先覆盖 add、sub、mul、ReLU、掩码选择及残差加法。按连续且对齐的向量化、连续线性索引、标量广播、NCHW/NHWC 通道广播和通用 stride 分派。减少通用 View 参数传递和逐元素地址计算。
- [ ] 测试非对齐偏移、向量尾部、零 stride 广播、非连续切片、空张量、NaN、无穷大和大索引。核对前向、反向及 dtype 语义。
- [ ] 审核 [CUDA 输出分配](../crates/rivet-core/src/cuda_backend/storage.rs) 和 GEMM 的 beta=0 路径。对所有元素都能写入的 kernel 使用 `Buffer::for_full_write`，逐项说明完整写入条件。fold、scatter 累加及部分写入保留必要的初始化。
- [ ] 对照 Nsight 的 memset、显存带宽、分配次数和吞吐。验证空输出、提交失败和跨流生命周期，确保未初始化数据不会被读取或发布。

## P1 · 池化、优化器和训练循环

- [ ] 实现 MaxPool2d 专用前向和反向，减少 pad、unfold、max、比较掩码及 fold 开销。按需保存最大值位置或并列信息，保持 Rivet 的并列最大值、NaN、填充和重叠窗口梯度语义。
- [ ] 实现 AvgPool2d 及 AdaptiveAvgPool2d 专用前向和反向。覆盖 `count_include_pad`、不整除的窗口边界、两种布局和分类头全局平均池化。比较 cuDNN 与 Native CUDA 的适用范围。
- [ ] 将现有单参数融合 SGD 扩展到多张量批处理。按设备、流、dtype 和布局分组，处理共享参数、缺失梯度、各自的动量首步、dampening、Nesterov 和权重衰减。验证失败时参数与动量均保持一致。
- [ ] 优化 [ResNet 训练循环](../crates/rivet-nn/examples/resnet/main.rs)。在 GPU 累加 loss 和正确数，减少每批回传和同步，保持按样本加权和非有限值检查。评估索引合法性检查的同步代价并保留错误语义。
- [ ] 对照 pinned memory、异步 H2D、独立传输流和双缓冲。验证 event 依赖、主机内存生命周期、尾批、确定性和实际计算传输重叠。

## P2 · 跨算子融合与执行调度

- [ ] 评估 cuDNN Conv + Bias + Activation 融合。先统计模型中的可融合模式，区分训练与推理。对 Conv → BatchNorm → ReLU 仅在推理统计固定时考虑折叠 BatchNorm。
- [ ] 评估 CUDA Graph 捕获和重放。先解决参数叶子替换、稳定地址、动态尾批、随机数推进、可变状态、工作区分配和捕获期同步。对照 CPU 提交时间与稳态吞吐。
- [ ] 扩展端到端 AMP 和 Tensor Core 路径。分别测 FP16、BF16、TF32，核对 F32 主参数、统计量、梯度、loss scaling 和溢出恢复。报告数值误差和训练收敛。

## 建议源码边界

按实现进度逐步拆分。现有 [cuDNN 卷积](../crates/rivet-core/src/cuda_backend/cudnn.rs) 中的句柄、描述符和工作区管理可以供 BatchNorm 和池化复用。

```text
crates/rivet-core/src/
├── cuda_backend/
│   ├── cudnn/
│   │   ├── mod.rs
│   │   ├── handle.rs
│   │   ├── descriptor.rs
│   │   ├── convolution.rs
│   │   ├── batch_norm.rs
│   │   └── pooling.rs
│   ├── elementwise.rs
│   ├── reductions.rs
│   └── storage.rs
├── tensor/
│   ├── normalization.rs
│   └── spatial_cuda.rs
└── autograd/rules/
    ├── batch_norm.rs
    └── spatial.rs

crates/rivet-kernels/src/kernels/
├── normalization.rs
├── pooling.rs
├── elementwise.rs
└── reduction.rs
```

## 复测与完成条件

先按 [CUDA 构建说明](autograd/cuda_runtime.md) 生成 PTX，并确认动态库路径。下面的短跑用于验证入口。稳态测量增加批数并排除预热，另跑完整 epoch 检查尾批和显存。

```bash
cargo build --release -j 12 -p rivet-nn --features nvidia-cuda --example resnet
args=(--device cuda:0 --offline --epochs 1 --batch-size 128 --max-train-batches 4 --max-test-batches 1 --lr 0.0001)
RIVET_CUDNN=0 target/release/examples/resnet "${args[@]}"
RIVET_CUDNN=1 target/release/examples/resnet "${args[@]}"

nsys profile --trace=cuda,cudnn,cublas --sample=none --cpuctxsw=none \
  --output rivet-resnet target/release/examples/resnet "${args[@]}"
nsys stats --report cuda_gpu_kern_sum,cuda_api_sum rivet-resnet.nsys-rep

cargo test -j 12 -p rivet-core --features nvidia-cuda,autograd --test autograd_cuda
cargo test -j 12 -p rivet-nn --features nvidia-cuda --tests
maturin develop -j 12 --features nvidia-cuda
```

- [ ] 每项改动附提交、复现命令、设备与版本、输入签名、正确性误差、改动前后吞吐、峰值显存和 profiler 摘要。新增公开功能同步交付 Rust、PyO3、Python 类型声明及双端测试。
- [ ] P0 完成后重新采集与基线同口径的 Nsight 报告。按模块核实 F64、通用逐元素运算、内存初始化和归约耗时的变化，再决定 P1、P2 顺序。

## 本地 PyTorch 源码索引

以下路径相对于 `/home/lingyu/ws/gitWS/pytorch`。行号对应本次分析时的本地检出。

| 路径 | 对照重点 |
| --- | --- |
| `torch/nn/modules/batchnorm.py:176` | train/eval、计数、运行统计和 F.batch_norm |
| `aten/src/ATen/native/Normalization.cpp:497` | cuDNN 选择条件和 Native 回退 |
| `aten/src/ATen/native/cudnn/BatchNorm.cpp:215`、`:399` | 前向、反向、workspace 和 reserveSpace |
| `aten/src/ATen/native/cuda/Normalization.cu:577` | backward 融合条件、布局和累加精度 |
| `aten/src/ATen/native/cuda/Normalization.cuh:299`、`:389` | Welford、反向归约和梯度写入 |
| `tools/autograd/derivatives.yaml:1275` | 专用反向注册和保存张量 |
| `aten/src/ATen/native/cuda/Loops.cuh` | TensorIterator 连续、向量化与步幅分派 |
| `aten/src/ATen/native/cuda/AveragePool2d.cu`、`AdaptiveAveragePooling.cu` | 池化边界与归约 |
| `aten/src/ATen/native/cuda/FusedSgdKernel.cu` | 多张量 SGD 和向量化 |
| `aten/src/ATen/native/Convolution.cpp:1288`、`aten/src/ATen/native/cudnn/Conv_v8.cpp:295` | 卷积分派、算法选择和计划缓存 |
