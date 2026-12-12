# 梯度观察、中间结果与异常定位

## Hook 与中间梯度

`register_hook` 在某个节点收到本次所有路径的贡献后、向输入传播前执行。多个回调按注册顺序串联。返回空值表示只读观察，返回 Tensor 会替换后续回调、上游传播和本次提交的梯度。替换值的形状、dtype 和设备必须一致。叶子上一次累积的值不参与本次回调。直接查询也执行沿途的 hook，但不提交。

```python
from rivet import Tensor
from rivet.autograd import backward_many

x = Tensor(2.).require_grad()
z = x.square()
z.retain_grad()
observed = []
watch = z.register_hook(lambda g: observed.append(g.item()))
scale = z.register_hook(lambda g: g * 2.)
backward_many((z.square(), z))
assert observed == [9.]
assert z.grad.item() == 18. and x.grad.item() == 72.
assert scale.remove() and not scale.remove()
z.zero_grad()
assert z.grad is None
assert watch.remove()
```

```rust
use rivet_core::{Device, Result, Tensor};
fn main() -> Result<()> {
    let x = Tensor::full(2f64, (), &Device::Cpu)?.require_grad()?;
    let z = x.square()?;
    z.retain_grad()?;
    let handle = z.register_hook(|g| Ok(Some(g.mul_scalar(2f64)?)))?;
    z.square()?.backward()?;
    assert_eq!(z.grad()?.unwrap().to_scalar::<f64>()?, 16.);
    assert!(handle.remove()?);
    Ok(())
}
```

- 注册和移除只锁定当前节点的回调列表。执行前复制列表，回调可以移除自身，改变从下一次快照生效。并发求导可以同时调用同一个回调，用户共享的可变状态须自行同步。
- `HookHandle` 通过弱引用定位节点。第一次成功移除返回 true，重复移除或节点已释放返回 false。丢弃句柄不会自动注销。避免在闭包里强引用原张量或依赖它的图，否则应显式移除以打破引用环。
- `retain_grad()` 对已有持久叶子无额外影响。普通中间值按需分配槽，累积规则和 `zero_grad()` 与叶子相同。临时函数变换内部的值不可持久保留，使用直接查询即可取得已有图的中间梯度。
- 回调异常、无效替换、递归反传和梯度检查失败均在发布前返回。先前读取的快照保持不变。用户回调自身的外部副作用无法回滚。

## 诊断非有限值

```python
from rivet import Tensor
from rivet.autograd import AutogradError, detect_anomaly

x = Tensor([0., 1.]).require_grad()
try:
    with detect_anomaly():
        x.log().sum().backward()
except AutogradError as error:
    assert error.kind == "Anomaly" and error.op == "log"
    assert "TensorId" in error.reason and "forward" in error.reason
assert x.grad is None
```

在 Rust 中用 `detect_anomaly(|| ...)` 或 `AnomalyGuard::new(AnomalyOptions { check_nan: true, check_inf: false })`。检查种子、hook 替换、局部反传以及累加结果。报告首个检测到的异常及算子、TensorId、梯度形状和精度。在前向就启用诊断，还会记录输入输出元数据、Rust 调用位置及可获得的 Python 文件与行号。已有图只在反传时打开检查，无法回溯未记录的前向位置。

前向记录的诊断选项随节点存活。当前线程显式设置的选项优先，离开作用域后恢复先前状态。例如已知对数在零处产生无穷斜率，可通过 `detect_anomaly(check_inf=False)` 单独排查 NaN。诊断不会把非有限值替换成零。一般运行默认不记录这些信息。

## 开销对照

`RAYON_NUM_THREADS=1 python bench/autograd/autograd_debug.py --cpu 6 --runs 7`，Release，Core Ultra 7 270K Plus。每轮重复 500 次 `sin(x²).sum()` 的构图、反传和清空，单位为每次 µs，取七轮中位数。对照提交 `4b26fe3`。观察列包括注册并调用 Python 观察函数。

| F32 元素数 | 对照 | 默认 | 保留中间梯度 | 观察 | 异常检测 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 2.034 | 2.018 | 2.054 | 2.249 | 5.639 |
| 4096 | 40.780 | 40.802 | 40.871 | 41.110 | 70.118 |
