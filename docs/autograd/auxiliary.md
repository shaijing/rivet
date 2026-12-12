# 求导时返回辅助结果

训练时常需要同时取得损失、预测值和统计量。开启辅助输出后，回调在一次前向中返回 `(loss, aux)`。只有 CPU F32 或 F64 的标量 loss 接收种子 1。辅助结果可以引用 loss 本身或任意中间量，其值不会额外贡献梯度。

| 结果 | Python | Rust |
| --- | --- | --- |
| `((loss, aux), dx)` | `value_and_grad(f, has_aux=True)` | `value_and_grad_with_aux(f)` |
| `(dx, aux)` | `grad(f, has_aux=True)` | `grad_with_aux(f)` |
| `((loss, aux), grads)` | `value_and_grad(f, argnums=(1, 0), has_aux=True)` | `value_and_grad_wrt_with_aux(f, [1, 0])?` |
| `(grads, aux)` | `grad(f, argnums=(1, 0), has_aux=True)` | `grad_wrt_with_aux(f, [1, 0])?` |

多输入结果按请求位置排列，详见[多输入求导](multi.md)。原输入的梯度槽保持不变。

## Python

```python
from rivet import Tensor
from rivet.autograd import value_and_grad

def objective(x):
    prediction = x.relu()
    return prediction.square().sum(), {"prediction": prediction, "count": 2}

evaluate = value_and_grad(objective, has_aux=True)
((loss, info), dx) = evaluate(Tensor([-1., 3.]))
assert loss.item() == 9.
assert info["prediction"].numpy().tolist() == [0., 3.]
assert not info["prediction"].requires_grad
assert dx.numpy().tolist() == [0., 6.]
```

- 辅助结果允许 Tensor、None、bool、int、float、str 以及内置 tuple、list 和字符串键的 dict、collections.OrderedDict。容器可以嵌套，保留字典顺序，使用和[参数树](parameter-trees.md)相同的结构描述。最大深度为 64 层，拒绝循环引用、非字符串键及任意自定义对象。
- 必须返回两个元素的元组。损失若为向量，仍会触发 `SeedMismatch`。在回调内直接返回要观察的 Tensor 即可，无需为记录指标提前调用 `.item()` 或 `.numpy()`。
- 辅助 Tensor 与原值共享存储，移除历史后可以直接读取。保留一个小切片仍可能延长整块底层存储的寿命。若需要长期保存紧凑数据，可以在取得结果后调用 `copy_to("cpu")`。

## Rust

```rust
use rivet_core::{Device, Result, Tensor, autograd::value_and_grad_with_aux};

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[-1f64, 3.], 2, &Device::Cpu)?;
    let evaluate = value_and_grad_with_aux(|x| {
        let y = x.relu()?;
        Ok((y.square()?.sum_all()?, (y, 2usize)))
    });
    let ((loss, (prediction, count)), dx) = evaluate(&x)?;
    assert_eq!(loss.to_scalar::<f64>()?, 9.);
    assert_eq!(count, 2);
    assert!(!prediction.requires_grad());
    assert_eq!(dx.to_vec::<f64>()?, [0., 6.]);
    Ok(())
}
```

[DetachAux](../../crates/rivet-core/src/autograd/auxiliary.rs) 支持 Tensor、数值标量、布尔值、字符串、单元类型、长度 1 至 4 的元组、Option、Vec、数组和以 String 为键的 BTreeMap。自定义结构实现该 trait 时，需逐字段移除所有嵌套 Tensor 的历史。回调把追踪张量另存到外部变量时，该外部引用仍由调用方管理。

## 其他变换

Python 中 `vjp`、`jvp`、`linearize` 设置 `has_aux=True` 后，返回原来的两个结果并附加第三项 aux。对 `jacrev`、`jacfwd`、`jacobian`、`hessian` 和 `hvp` 设置该选项则返回 (导数结果, aux)。辅助树在本次前向中分离，不接受种子，不计入稠密结果预算。Rivet 的辅助 Tensor 会去掉全部历史，外层也不能通过它继续求导。

```python
from rivet import Tensor
from rivet.autograd import hessian, jvp

def model(x, *, w):
    z = x.square() * w
    return z, {"prediction": z}

x, w = Tensor(2.), Tensor(3.)
blocks, aux = hessian(model, (1, 0), has_aux=True)(x=x, w=w)
assert blocks[0][1].item() == 4. and aux["prediction"].item() == 12.
value, slope, aux = jvp(lambda t: model(t, w=w), x, x, has_aux=True)
assert slope.item() == 24. and not aux["prediction"].requires_grad
```

Rust 对应接口为 `vjp_many_with_aux`、`linearize_many_with_aux`、`jvp_many_with_aux`、`jacrev_many_with_aux`、`jacfwd_many_with_aux`、`hessian_outputs_with_aux`、`hvp_many_with_aux`。自定义结构和树变换可以使用 `transform_with_aux`，该适配器要求成功时只执行一次前向。
