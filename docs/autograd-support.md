# 反向求导支持矩阵

Rust 需启用 `rivet-core/autograd`，Python 扩展已启用。以下各行支持 CPU F32 和 F64，适用于持久叶子的 `backward`、[已有图查询](autograd-gradients.md)、[多输入输出 VJP](autograd-vjp.md) 及选择位置参数的 `grad` 和 `value_and_grad`。矩阵中的名称可直接传给 `Tensor.supports_backward`。对掩码和索引操作，请查询浮点数据分支的 dtype。

| 能力查询名 | 形状及布局 | 反向行为和限制 |
| --- | --- | --- |
| `get`、`get_on_dim`、`narrow` | 连续或跨步视图，允许非零起点 | 按逻辑位置写回，未选中位置为零。索引和范围须合法。 |
| `slice` | 基础切片，包括整数、正负步长、None、Ellipsis 和空选区 | 反转轴后还原父视图。支持独立 flip。Tensor 键见高级索引。 |
| `diagonal` | 不同轴、正负偏移、空对角线 | 梯度回到原对角线。也支持 diag 和 trace。 |
| `index_select`、`gather` | 整数索引，前者一维，后者与输入同秩 | 重复索引相加，索引没有梯度。非索引轴可以选择 gather 支持的前缀。 |
| `unfold` | 跨步或重叠窗口 | 使用 fold 累加贡献，步长必须为正。独立 fold 的梯度通过 unfold 取回。 |
| `where_cond` | U8 条件、广播分支和非连续种子 | 按条件选择 g 或 0，再归约到原分支形状。掩码没有梯度。 |
| `exp`、`log`、`relu` | 逐元素、标量、非连续和空张量 | 分别使用输出、输入和激活结果。ReLU 在零点导数为 0。 |
| `softmax` | 指定单轴，Python 接受负轴 | 沿该轴还原梯度。另见 [log_softmax 和 masked_softmax](autograd-math.md)。 |
| `layer_norm`、`rms_norm` | 非空尾部特征维，允许空批次、跨步输入及广播参数 | 支持输入与权重梯度，LayerNorm 还支持偏置。eps 必须有限且为正。 |

`no_grad` 中允许执行这些操作，输出不带历史。对无历史结果反传会得到 `NoGraph`。种子形状、dtype 或设备不匹配时返回 `SeedMismatch`，旧梯度不变。F16、BF16、整数张量不能创建可求导叶子。前向是否可用需单独查询 `supports`。未注册的操作名在 Python 中触发 ValueError。

```python
from rivet import Tensor

x = Tensor.ones((2, 3), dtype="float32")
assert x.supports_backward("layer_norm")
assert x.supports_backward("layer_norm", order=2)
assert not x.supports_backward("layer_norm", order=3)
assert not x.supports_backward("softmax", "float16")
assert x.supports_backward("log_softmax")
assert not x.supports_backward("floor")
assert x.supports("log_softmax")
```

[逐项验收](../tests/test_autograd_capabilities.py) 检查上表 15 个名字的查询、两种精度、连续与转置布局、记录关闭、错误种子和正常反传。另有[索引与切片](autograd-indexing.md)、[分支与激活](autograd-activation.md)、[特征归一化](autograd-normalization.md)和[辅助结果](autograd-aux.md)的公式和示例。已有算子见[一阶求导指南](autograd-recording.md)。GPU 尚未开放。CPU 可选择[混合精度](autograd-mixed-precision.md)，直接追踪的叶子仍为 F32、F64。


## 数学与组合运算

[数学函数与张量组合](autograd-math.md)覆盖幂、三角与双曲函数、激活、对数概率、累积求和、拼接、拆分、重复、翻转、三角区域和张量收缩。这些入口遵循同样的 CPU F32/F64 限制。用 `x.supports_backward("powf")` 查询 Python 标量浮点幂，张量指数的广播版本查 `"broadcast_pow"`。复合操作的二阶能力还取决于实际执行的原语。

## 空间与频域

| 能力查询名 | 支持范围 | 主要限制 |
| --- | --- | --- |
| `conv1d`、`conv2d`、`conv_transpose1d`、`conv_transpose2d` | CPU F32/F64，通道前置与后置，分组、步幅、膨胀与填充 | 支持输入和权重交叉项，配置参数不可导 |
| `avg_pool2d`、`adaptive_avg_pool2d`、`max_pool2d`、`adaptive_max_pool2d` | CPU F32/F64，重叠窗口累加 | 有限最大值并列取首个，NaN 取最后一个 |
| `fft`、`fft_complex`、`ifft`、`rfft`、`irfft`、`stft` | CPU F32/F64，实虚对、单双边频谱，与前向相同的归一化方式 | 长度和轴不可导，STFT 窗口可导 |

详见[空间算子](autograd-spatial.md)和[频域算子](autograd-spectral.md)。F16/BF16 输入可[先提升为 F32](autograd-precision.md)。两层函数变换的用法见[二阶求导](autograd-higher.md)。

## 按阶数查询

Python 的 `order` 是仅限关键字的整数，省略时为 1。Rust 保留双参数查询，并在 Tensor 与 Device 上提供 `supports_backward_order(op, dtype, order)`。阶数 2 表示嵌套函数变换，持久叶子槽只累积去图结果。未知名称在解析时出错，0 和超过 2 的阶数返回 false。这里查询数据类型和设备上的规则，实际调用仍检查形状、布局、轴、指数类型和选项。离散索引、掩码及配置不参与求导。

```rust
use rivet_core::{BackendOp, DType, Device};
assert!(Device::Cpu.supports_backward_order(BackendOp::Gather, DType::F64, 2));
assert!(!Device::Cpu.supports_backward_order(BackendOp::Gather, DType::F16, 2));
```

[注册表测试](../tests/test_autograd_orders.py)对照实际可查询的名称集合。它与 [Rust 专属入口](../crates/rivet-core/tests/autograd_orders.rs) 和 [空间与频域测试](../tests/test_autograd_spatial_orders.py) 一起执行各阶规则。复合入口中，切分和迭代依赖窄视图，重复与滚动依赖广播、拼接或索引，收缩依赖轴置换、重排和矩阵乘法，卷积一维入口依赖升维与二维内核。对不可微点，二阶结果沿前向选定的分支计算。

## 归约、统计、排序与向量

下列查询名同时支持一阶与二阶，设备和数据类型同上。带索引结果只对值求导。

| 查询名 | 范围与约定 |
| --- | --- |
| `min`、`max`、`min_with_indices`、`max_with_indices` | [归约并列均分与实际索引选择](autograd-extrema.md) |
| `minimum`、`maximum`、`clamp`、`clamp_min`、`clamp_max` | 标量、同形、广播与可导 Tensor 边界。裁剪在相等时传给输入。 |
| `prod`、`var`、`std`、`var_mean`、`std_mean` | [分组乘积和统计量](autograd-statistics.md)，联合输出分别接受种子 |
| `cumprod`、`cummin`、`cummax` | 按指定轴扫描。前缀极值的重复选择累加。 |
| `norm`、`norm_l1`、`vector_norm`、`normalize`、`cosine_similarity` | [范数、向量归一化与相似度](autograd-vector.md) |
| `median`、`median_with_indices`、`quantile`、`percentile` | [稳定秩与插值](autograd-ordering.md)。分位数输出及种子为 F64，梯度还原到输入精度。 |
| `sort`、`sort_with_indices`、`topk`、`topk_with_indices` | 使用前向位置逆散射。纯索引输出不追踪。 |

## 更新、掩码和填充

CPU F32/F64 数据支持以下一阶和二阶规则。索引、掩码、长度和标量填充值始终视为常量。

| 查询名 | 回传行为 |
| --- | --- |
| `scatter_add`、`index_add`、`scatter` | [按位置取回](autograd-indexing.md)，写入覆盖时仅最后一次写入有效 |
| `select_assign`、`scatter_nd`、`gather_nd`、`advanced_index` | [多维坐标](autograd-advanced.md)，重复读取累加，scatter_nd 区分累加与覆盖 |
| `slice_assign`、`slice_fill`、`slice_scatter`、`slice_scatter0` | 原输入在覆盖区为零，写入源收到选区的种子并还原广播 |
| `mask_select`、`masked_sum`、`masked_mean` | [按掩码回填](autograd-masks.md)，全掩码组梯度为零 |
| `pad`、`pad_constant`、`pad_with_zeros`、`pad_with_same` | [裁剪或累加重复位置](autograd-padding.md)，含边界、反射和周期映射 |
| `pad_sequence`、`stack_padded` | 取回各个样本实际占用区域，同一输入的多次贡献累加 |

## 线性代数与采样

下列名称均支持 CPU F32、F64 的两阶反传。Python 的矩阵融合操作、三角求解和对称运算通过 `rivet.linalg` 使用。带选项的 Rust 入口对应 Python 同一函数的关键字选项。独占写入仍要求所有输入无历史。

| 查询名 | 行为 |
| --- | --- |
| `outer`、`addmm`、`addmv`、`addr` | [矩阵与向量乘加](autograd-affine.md)，零系数屏蔽对应路径 |
| `batch_mv`、`batch_addmv`、`batched_addmm`、`addbmm`、`baddbmm` | 按前向批次和归约约定恢复广播输入 |
| `gram`、`gram_update` | 合并输入在乘法两侧的贡献，更新按存储三角投影 |
| `triangular_solve`、`triangular_solve_with_options`、`batch_triangular_solve`、`batch_triangular_solve_vector` | [转置求解与矩阵投影](autograd-structured.md)，单位对角线不回传 |
| `triangular_matmul`、`triangular_matmul_with_options`、`triangular_mv`、`symmetric_matmul`、`symmetric_matmul_with_side`、`symmetric_mv` | 仅存储三角接收梯度，镜像非对角项合并 |
| `cross`、`cov` | 叉积沿指定轴，协方差遵循样本轴和 correction |
| `interpolate1d`、`interpolate2d`、`upsample_nearest1d`、`upsample_nearest2d`、`upsample_bilinear2d` | [插值的转置](autograd-interpolation.md)，沿用前向坐标和滤波权重 |
| `grid_sample_2d` | [网格与图像均可导](autograd-grid.md)，最近邻的坐标导数取零 |
| `fold`、`fold2d` | 通过对应窗口取回种子，重叠窗口分别接收贡献 |
