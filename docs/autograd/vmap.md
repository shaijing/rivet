# vmap 与逐样本求导

`vmap` 将一个样本上的函数映射到批次。Rust 调用 `rivet_core::autograd::vmap` 或 `vmap_with`，Python 调用 `rivet.autograd.vmap`。实现按逻辑批次顺序取视图、执行回调并沿指定轴堆叠结果。它可以与嵌套的梯度变换组合。当前会为每个样本调用一次函数，不保证比手写循环更快。

## 按样本与按批次的梯度

```python
from rivet import Tensor
from rivet.autograd import grad, vmap

x = Tensor([[1., 2.], [3., 4.]], dtype="float64")
w = Tensor([2., -1.], dtype=x.dtype)

def loss(row, weight):
    return (row * weight).square().sum()

each = vmap(grad(loss, 1), in_axes=(0, None))(x, w)
assert each.numpy().tolist() == [[4., -8.], [36., -32.]]
total = grad(lambda weight: loss(x, weight))(w)
assert total.numpy().tolist() == [40., -40.]
```

第一个结果保留每行对同一参数 w 的贡献。第二个结果对整个批次的损失求导，等于沿批轴相加。若损失对样本取均值，还需除以样本数。

```rust
use rivet_core::{Device, Result, Tensor};
use rivet_core::autograd::{VmapOptions, grad, vmap, vmap_with};

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3., 4.], [2, 2], &Device::Cpu)?;
    let w = Tensor::from_slice(&[2f64, -1.], 2, &Device::Cpu)?;
    let each = vmap(grad(|row| row.square()?.sum_all()))(&x)?;
    assert_eq!(each.to_vec::<f64>()?, [2., 4., 6., 8.]);
    let options = VmapOptions {
        in_axes: vec![Some(0), None],
        out_axes: vec![0, -1],
        ..Default::default()
    };
    let (scores, columns) = vmap_with(
        |p| Ok((p[0].dot(&p[1])?, p[0].mul(&p[1])?)),
        &[x, w],
        &options,
    )?;
    assert_eq!(scores.to_vec::<f64>()?, [0., 2.]);
    assert_eq!(columns.to_vec::<f64>()?, [2., 6., -2., -4.]);
    Ok(())
}
```

## 输入与输出轴

- Rust 的 `vmap(f)` 和 Python 的 `vmap(f)` 默认映射第 0 轴并沿第 0 轴堆叠。Rust 的 `vmap_with` 接受 `VmapOptions` 和返回 `TensorTree` 的回调。`try_vmap` 还保留回调自身的错误类型。
- Python 的 `in_axes` 可用一个整数指定全部张量的映射轴，也可用与位置参数相匹配的 tuple、list 或字典逐项指定。None 共享整个参数或子树。关键词参数按原值传递。允许负轴，所有映射轴必须等长，至少有一个输入参与映射。
- `out_axes` 用单个整数或按输出张量叶子顺序的整数序列指定批轴位置。负轴按插入后的秩解析，−1 表示末轴。Rust 选项中的单元素轴列表会应用于所有对应叶子。Python 支持 Tensor、tuple、list、字符串键的 dict 与 OrderedDict，允许梯度树的静态位置返回 None。不同样本的结果必须具有匹配的结构、形状、dtype 和设备。
- 嵌套时，内层看到的是外层取出样本后的形状。对零长度批次，回调在零值样本上执行一次以确定结果结构和形状，再返回指定轴长度为零的张量。共享参数不变。回调若无法接受零值样本会报错，应避免依赖 Python 副作用或数据决定输出形状。

## 随机源

策略适用于回调所在调用线程中的 Rivet 张量采样与 Generator 抽取。每次映射仅保存首个样本各采样点的起始状态。不同样本应按相同顺序调用相同的随机操作。共享生成器建议放在闭包内，或作为 `in_axes=None` 的位置参数传入。

| Rust `VmapRandomness` | Python `randomness` | 同一采样点的行为 |
| --- | --- | --- |
| `Error` | `"error"`，默认 | 禁用随机抽取。张量采样返回错误，原始无错误返回值的抽取会在回调结束时报告错误。 |
| `Same` | `"same"` | 各样本从同一状态抽取，父流只按首个样本的消耗前进。 |
| `Different` | `"different"` 或 `"split"` | 按从 0 开始的逻辑批次下标调用 `fork`，每个采样点只推进父流一个字。 |

嵌套映射从外到内依次应用策略。相同随机流表示共享随机数，带权分类采样的最终类别仍取决于各行权重。空批次的形状推断不推进显式生成器。失败或异常会恢复原先的映射上下文，已完成的采样仍会消耗相应随机数。Python 标准库、NumPy 和回调自行启动的其他线程不受此线程局部策略控制。

```python
from rivet import Generator, Tensor
from rivet.autograd import vmap

x = Tensor.zeros((3, 4))
rng = Generator(7)
noise = vmap(lambda t: t.rand_like(generator=rng), randomness="same")(x)
assert noise[0].numpy().tolist() == noise[1].numpy().tolist()
```

[Rust 测试](../../crates/rivet-core/tests/autograd/transforms/autograd_vmap.rs)验证生成器状态、异常展开和嵌套梯度。[Python 测试](../../tests/autograd/transforms/test_autograd_vmap.py)还对照 PyTorch、JAX 与显式循环，检查 F64 中心差分、非连续视图、空轴、结构化参数、JVP、Jacobian 和线程隔离。

## 性能和开销

在 Intel Core Ultra 7 270K Plus、CPU 4、`RAYON_NUM_THREADS=1`、Rust 1.100.1 下运行 Release 版 `python bench/autograd/autograd_vmap.py --cpu 4 --runs 7`。使用 64×128 F32 数据，每项取五轮交替运行的中位数，每轮取七组测量的中位数。单位为 µs。

| 操作 | F 版 | G 版 |
| --- | ---: | ---: |
| Python 逐样本梯度循环 | 159.875 | 178.046 |
| vmap 逐样本梯度 | — | 184.609 |
| 一次 rand | 10.249 | 10.414 |
| 一次 randn | 178.203 | 154.412 |
| 8192 个元素的 randperm | 39.637 | 39.720 |
| 单次 next_u64 | 0.023 | 0.023 |
| vmap 逐行 rand，same | — | 39.844 |
| vmap 逐行 rand，different | — | 39.779 |

首版 G 的 rand 用时 11.039 µs。把随机策略检查移到整次均匀采样入口后，内部每个元素无需再查线程局部状态。当前 Python 的逐样本梯度路径仍有重复进入回调和构建小图的开销。不同形状与不同计算量的结果需要独立测量。
