# CPU 自动混合精度

Rust 开启 `rivet-core/autograd`。Python 从 `rivet.autograd` 导入 `MixedPrecision`、`autocast` 和 `current_autocast`。支持 F16 和 BF16 两种计算格式，Python 默认 BF16。训练参数和梯度保留 F32。F64 输入沿用原精度。

```python
from rivet import Tensor
from rivet.autograd import MixedPrecision, autocast, current_autocast

policy = MixedPrecision("bfloat16")
x = Tensor.ones((2, 3), dtype="float32")
w = policy.master_parameter(Tensor.ones((3, 1), dtype="float16"))
with autocast(policy.compute_dtype):
    prediction = x @ w
    loss = prediction.square().mean()

assert current_autocast() is None
loss.backward()
assert w.grad.dtype == "float32" and prediction.dtype == "float32"
assert w.grad.numpy().tolist() == [[6.], [6.], [6.]]
copy = policy.compute_copy(w)
assert copy.dtype == "bfloat16" and not copy.requires_grad
```

```rust
use rivet_core::{DType, Device, Result, Tensor};
use rivet_core::autograd::{MixedPrecision, autocast, current_autocast};

fn main() -> Result<()> {
    let policy = MixedPrecision::new(DType::F16)?;
    let x = Tensor::ones([2, 3], DType::F32, &Device::Cpu)?;
    let w = policy.master_parameter(&Tensor::ones([3, 1], DType::BF16, &Device::Cpu)?)?;
    let loss = autocast(policy, || x.matmul(&w)?.square()?.mean_all())?;
    assert!(current_autocast().is_none());
    loss.backward()?;
    assert_eq!(w.grad()?.unwrap().to_vec::<f32>()?, [6.; 3]);
    Ok(())
}
```

## 参数、快照与作用域

- `master_parameter(input)` 建立独立叶子。半精度输入先升为 F32，已有 F32 或 F64 值可共享不可变存储，获得新身份和独立梯度槽。更新主参数时应使用完整精度的梯度。需要缩放时见[损失缩放](scaler.md)。
- `compute_copy(input)` 显式返回不带历史的低精度值。输入已经是目标格式时，结果可以共享存储。此接口切断梯度，主参数应直接传给自动混合精度作用域内的算子。原有[显式提升](precision.md)保持可用。
- Rust 的 `compute_dtype()`、`output_dtype()`、`reduction_dtype()`、`gradient_dtype()` 给出策略的四种类型，Python 对应同名只读属性。它们描述混合精度路径。F64 计算、归约、主参数和梯度均维持 F64。
- Rust 用 `AutocastGuard::new(Some(policy))` 安装策略，用 `AutocastGuard::new(None)` 暂时关闭。Python 对应 `with autocast("float16"):` 和 `with autocast(enabled=False):`。嵌套退出或异常时恢复当前线程原策略，其他线程独立。`current_autocast()` 在禁用时返回 None。
- 反传和 JVP 传播阶段自动关闭降精度。调用 `backward` 时不必重新进入作用域。[检查点](checkpoint.md)在重算前恢复其前向使用的策略。普通半精度 Tensor 不能直接调用 `require_grad`，相应的半精度反向能力查询仍为 false。

## 精度策略表

下表适用于参与计算的浮点输入为 F32、F16 或 BF16 的情形。Q 表示按所选低精度格式舍入，F32(Q) 表示将已舍入的值无损提升到 F32。没有自动混合 F64 与其他类型的规则，原有 dtype 匹配检查继续生效。

| 算子 | 计算与舍入 | 训练值与梯度 |
| --- | --- | --- |
| `matmul`、`broadcast_matmul`、`mv`、Python `@` | 乘数先经 Q。F16 收缩长度不超过 512 时走 F16 GEMM，其余 F16 或 BF16 乘数提升后计算。矩阵内积以 F32 累积，输出再经 Q | 返回 F32(Q)，反向用保存的低精度乘数与原始 F32 种子 |
| `dot` | 两个向量先经 Q，使用 CPU 低精度点积的 F64 累加器，输出经 Q | 返回 F32(Q)，反向用 F32 |
| `outer`、`addr`、`addmm`、`addmv`、`batch_mv`、`batch_addmv`、`batched_addmm`、`addbmm`、`baddbmm`、`gram`、`gram_update` | 乘数先经 Q，再交给已有的 F32 融合内核。加数保留 F32 | 输出和反传均为 F32，不对最终融合结果再次降精度 |
| 普通卷积与转置卷积的 1D、2D 入口 | 输入和卷积核经 Q 后升至 F32，偏置保留 F32，沿用 CPU 卷积实现 | 输出和反传均为 F32 |
| 张量间四则、`sum`、`mean`、`cumsum`、`prod`、方差与标准差、`log_sum_exp` | 低精度数据升至 F32，再交给原算子。内部使用 F64 的统计量仍使用 F64 | 输出为 F32，显式空轴列表的恒等路径可保留原类型 |
| `norm`、`norm_l1`、`vector_norm`、`normalize`、`cosine_similarity`、softmax 系列、LayerNorm 和 RMSNorm | 低精度输入和浮点参数先提升为 F32，保留原有的缩放与宽精度统计 | 输出为 F32 |

其他操作沿用现有的单独 dtype 规则。策略不会把所有 CPU 浮点运算都转成半精度。普通矩阵乘法和融合乘加的输出舍入不同。例如两个元素均为 256 的 1×1 矩阵相乘，F16 输出舍入时 65536 溢出，返回的 F32 值也是正无穷。相同运算在 BF16 下返回 65536。在 F16 策略下，F32 的逐元素平方也返回 65536。损失缩放无法修复前向溢出，可在敏感区域显式关闭自动降精度。

## 梯度和精度验证

对 F32 参数 A、B，矩阵乘法的反向在舍入后的乘数处计算 `G @ Q(B).T` 和 `Q(A).T @ G`。形状广播按原输入归约。浮点格式转换的导数按恒等映射处理，切向量和反向种子保留 F32。此约定支持组合二阶求导。直接对阶梯状的舍入输出做微小扰动并不能验证这种训练梯度。测试以真实舍入位模式、舍入后乘数上的解析导数和 PyTorch、JAX 的对应计算为参考。

F32 转 BF16 的中点回归覆盖 `0x3f807fff`、`0x3f808000`、`0x3f808001`。PyTorch 和 JAX 转换后再提升到 F32，位模式为 `0x3f800000`、`0x3f800000`、`0x3f810000`。旧的通用 F64 中转路径在最后一项丢失最低位。现在 F32 输入直接调用 BF16 最近偶数舍入。详见 [Rust 规则测试](../../crates/rivet-core/tests/autograd/precision/autograd_mixed_precision.rs)、[转换回归](../../crates/rivet-core/tests/tensor/tensor_bfloat_rounding.rs)和 [Python 对照](../../tests/autograd/precision/test_autograd_mixed_precision.py)。

## Release 测量

使用 [bench/autograd/autograd_mixed_precision.py](../../bench/autograd/autograd_mixed_precision.py)，在 Intel Core Ultra 7 270K Plus、CPU 4、Rust 1.100.1 上交替测量三个独立进程，每次取七组各 32 次操作的中位数，再取三轮中位数。两个 128×128 矩阵和种子均取自相同的 F32 随机样本，范围为 [−0.25, 0.25]。参考值由相同输入提升为 F64 计算。误差为与 F64 结果差值的 L2 范数除以参考值的 L2 范数，梯度列取两个输入中较大的相对误差。

```bash
RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
  bench/autograd/autograd_mixed_precision.py --cpu 4 --runs 7
```

| 格式 | 未追踪前向 µs | 追踪前向 µs | 重复 VJP µs | 主参数 KiB | 快照 KiB | 梯度 KiB | 输出误差 | 梯度误差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H 版 F32 | 27.443 | 27.564 | 60.019 | 128 | 128 | 128 | 2.01e−7 | 2.03e−7 |
| F64 | 55.139 | 54.745 | 114.963 | 256 | 256 | 256 | 0 | 0 |
| F32 | 27.448 | 27.563 | 60.067 | 128 | 128 | 128 | 2.01e−7 | 2.03e−7 |
| F16 | 87.888 | 87.796 | 78.875 | 128 | 64 | 128 | 3.30e−4 | 1.86e−4 |
| BF16 | 42.160 | 42.299 | 63.163 | 128 | 64 | 128 | 2.65e−3 | 1.50e−3 |

初版在逐元素转换中使用通用布局迭代和类型分派，F16、BF16 前向分别为 185.879 和 288.114 µs。连续数据改用类型化的直接转换后仍有舍入、提升和临时数据的成本。这组 CPU 计算的 F32 路径更快。快照列为图节点保留的操作数存储字节。同精度快照可共享已有参数，低精度快照可能另行分配，因此三列不能直接相加推算常驻内存，也不能据此断言整体训练峰值减半。
