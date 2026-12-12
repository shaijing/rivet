# 归约、视图和复制的一阶梯度

Rust 启用 `rivet-core/autograd` 后，CPU F32、F64 的这些既有入口可参与反向传播。Python Tensor 委托同一套 [Rust 规则](../../crates/rivet-core/src/autograd/rules/shape.rs)。

## 归约

- Rust `sum`、`mean` 处理单轴，`sum_keepdim`、`mean_keepdim` 保留该轴，`sum_dims`、`mean_dims` 支持多个有符号轴。全量归约可用 `sum_all` 和 `mean_all`。Python 用 `sum(dim=None, keepdim=False)` 和 `mean(dim=None, keepdim=False)` 选择归约方式。
- 反向时将删去的轴按原位置恢复为长度 1，再广播到输入形状。均值会先按每组的元素数缩放上游梯度。上游梯度可为非连续视图。
- 指定空轴列表保留输入。负轴按秩解析，解析后重复或越界仍然报错。空分组求和为 0，输入梯度保留原空形状。归约轴长度为 0 时求均值沿用前向的空归约错误。若只有未归约的轴为空，则允许空输出和空梯度。

```python
import numpy as np
from rivet import Tensor
from rivet.autograd import vjp

x = Tensor.ones((2, 3, 4), dtype="float64")
y, pullback = vjp(lambda t: t.mean((-1, 0)), x)
assert y.shape == (3,)
dx = pullback(Tensor([8., 16., 24.], dtype="float64"))
np.testing.assert_array_equal(dx.numpy(), np.broadcast_to([[[1.], [2.], [3.]]], x.shape))
```

```rust
use rivet_core::{DType, Device, Result, Tensor, autograd::vjp};

fn main() -> Result<()> {
    let x = Tensor::ones([2, 3, 4], DType::F64, &Device::Cpu)?;
    let (y, pullback) = vjp(|t| t.mean_dims(&[-1, 0], false), &x)?;
    assert_eq!(y.dims(), [3]);
    let seed = Tensor::from_slice(&[8f64, 16., 24.], 3, &Device::Cpu)?;
    let dx = pullback.apply(&seed)?;
    assert_eq!(dx.dims(), x.dims());
    assert_eq!(dx.to_vec::<f64>()?, [1., 1., 1., 1., 2., 2., 2., 2., 3., 3., 3., 3.].repeat(2));
    Ok(())
}
```

## 形状、轴和复制

- `reshape`、`view`、展平、插入及移除单例轴都把梯度恢复为原逻辑形状。`reshape` 可以复制，`view` 只接受可共享存储的布局。前向采用哪种路径不改变梯度值。
- `transpose` 与 `swap_dims` 的逆变换是再次交换这两个轴。`permute`、`movedim` 和 `movedims` 用逆置换还原。复制非连续视图时，反向沿逻辑元素顺序传递。
- `copy`、`copy_to`、`copy_many_to`、`contiguous`、`force_contiguous` 和 `to_device` 保留梯度路径。当前设备仅 CPU。重复传给 `copy_many_to` 的同一叶子会接收各个输出分支的贡献。
- 同形 reshape、同设备 to_device 和已经连续的 contiguous 可返回同一逻辑句柄。在 `no_grad` 中，这些快捷路径同样去除历史。上述变换只需形状、轴或设备信息，无需保留输入数值快照。
