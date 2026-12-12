# 固定与动态损失缩放

`LossScaler` 支持 CPU F32 和 F64 损失与梯度。使用[低精度计算](precision.md)时，先建立主参数，在自动混合精度作用域外对浮点损失调用 `scale`。缩放与反缩放分别使用同一 dtype 的乘法和直接除法。两者均可参与自动微分。

## 一次优化步骤

1. 在同一缩放因子 S 下对各个微批次的损失调用 `scale(loss)`，再执行反传。叶子槽保存的是 S 倍的累积梯度。平均损失需要调用者按实际样本数加权。
2. 将全部待更新参数的**已缩放**梯度交给 `step`。它先检查每个张量是否合法以及是否含有 NaN 或无穷值，再除以 S，随后再次检查。S 小于 1 时，即使原始梯度有限，除法也可能溢出。
3. 仅当全部结果有限时，`step` 才在 `no_grad` 下调用一次更新函数并返回 true。Python 更新函数接收梯度元组，Rust 接收切片。出现非有限值时跳过整个回调，返回 false。输入顺序决定更新顺序，重复参数应先把贡献累积到同一个槽。
4. 无论更新还是跳过，都由调用者清空旧槽。更新回调抛出异常会保留原缩放状态。已发生的外部副作用无法自动回滚，建议先计算所有新参数，再统一替换。

`unscale(g)` 返回独立的反缩放结果，不改变状态。可以用 `all_finite` 单独检查张量或一组梯度。传入 `step` 时仍需使用缩放后的原值，避免重复除法。空维张量合法，空的梯度列表不能形成优化步骤。

```python
from rivet import Tensor
from rivet.autograd import LossScaler

x = Tensor(3., dtype="float32").require_grad()
scaler = LossScaler.dynamic(8., growth_interval=2)
for _ in range(2):
    scaler.scale(x.square()).backward()

next_params = []
def update(gradients):
    (dx,) = gradients
    next_params.append((x - 0.125 * dx).require_grad())

assert scaler.step(x.grad, update)
x.zero_grad()
x = next_params.pop()
assert x.detach().item() == 1.5
snapshot = scaler.state_dict()
resumed = LossScaler.from_state_dict(snapshot)
assert resumed.get_scale() == 8.
assert not resumed.step(Tensor(float("inf")), update)
assert resumed.get_scale() == 4. and not next_params
```

```rust
use rivet_core::{Device, Result, Tensor, autograd::LossScaler};

fn main() -> Result<()> {
    let x = Tensor::full(3f64, (), &Device::Cpu)?.require_grad()?;
    let mut scaler = LossScaler::fixed(16.)?;
    scaler.scale(&x.square()?)?.backward()?;
    let mut next = None;
    let applied = scaler.step(&[x.grad()?.expect("scaled gradient")], |g| {
        next = Some(x.sub(&g[0].mul_scalar(0.125f64)?)?.require_grad()?);
        Ok(())
    })?;
    x.zero_grad()?;
    assert!(applied);
    assert_eq!(next.expect("updated").detach().to_scalar::<f64>()?, 2.25);
    Ok(())
}
```

## 配置与恢复

| 入口 | 行为 |
| --- | --- |
| `LossScaler.fixed(scale)` / `LossScaler::fixed(scale)` | 固定缩放，遇到非有限值仍跳过更新 |
| `LossScaler()` / `LossScaler::default()` | 初始 65536，每 2000 次连续成功更新乘 2，遇到非有限梯度乘 0.5 |
| `LossScaler.dynamic(initial_scale, *, growth_factor, backoff_factor, growth_interval)` / `LossScaler::dynamic(...)` | 自定义动态策略，Python 还可在构造器中用 `dynamic=False` 选用固定缩放 |
| `state_dict`、`from_state_dict`、`load_state_dict` / `state`、`from_state`、`load_state` | 在优化步骤之间保存或恢复完整缩放状态 |

快照包含 `scale`、`dynamic`、`growth_factor`、`backoff_factor`、`growth_interval`、`growth_tracker`。缩放因子必须为有限正数，增长倍数须有限且大于 1，回退倍数介于 0 和 1 之间，增长间隔为正整数。增长或回退都会清空连续成功计数。固定策略的计数始终为零。快照不包含模型参数、累积梯度或优化器的其他状态。

因子转为运算 dtype 后必须仍为有限正数。动态策略以当前梯度中较窄的 dtype 为界，避免增长产生无穷大或回退产生零。达到精度极限后缩放因子可能不再变化。反缩放直接执行除法，可处理倒数不可表示的极小因子。缩放无法恢复前向已经丢失的精度。

Rust 修改状态需要独占借用。Python 调用更新函数时不持有状态锁，回调和其他线程可读取上一次已完成的状态，重入或并发写入会报错。若多个线程共同训练，调用者仍需保证同一累积窗口中的所有反传都使用相同因子。

[Rust 测试](../../crates/rivet-core/tests/autograd/precision/autograd_scaler.rs)与 [Python 测试](../../tests/autograd/precision/test_autograd_scaler.py)检查次正规数、正负零、非连续视图、状态恢复、异常和并发。动态训练步骤与 PyTorch CPU GradScaler 对照，F64 导数及曲率与中心差分和 JAX x64 对照。
