# 自动微分共享契约样例

> 历史资料。本文记录旧实现，目标设计见[自动微分目录](README.md)，新进度见[路线图](../todo.md)。

对应 [设计第 3、5 节](legacy-design.md) 的契约检查。Rust 和 Python 共用
[autograd_contract.json](../../crates/rivet-core/tests/fixtures/autograd_contract.json)。
两端已用同一份数据验证 [Rivet 一阶反传与函数变换](recording.md)。
多输入位置选择由 [argnums 契约](multi.md) 覆盖。安装 PyTorch 和 JAX 后可额外执行参考对照。

| 数据组 | 调用及验收 |
| --- | --- |
| `energy` | 对 `x` 计算平方和，输出形状严格为 `()`。同一结果连续调用两次 `backward`，检查旧快照、累积值及 `zero_grad` 后的空槽。 |
| `energy.functional` | 预置调用者的梯度，反复调用 `grad` 与 `value_and_grad`。每次执行一次前向，调用者梯度不变。浮点常量和显式 detach 的结果均返回同形零梯度。 |
| `square_vjp` | 对逐元素平方构造一次 VJP。用两组不同的种子调用同一个反向函数，每次独立返回 `2*x*seed`，前向总计执行一次。 |
| `shared_subexpression` | 令 `z=x*x` 并归约 `z+z`，预期梯度为 `4*x`。按节点去重时保留每条输入边的贡献。 |
| `arguments` | 比较同一句柄传给点积的两个位置和同一参数在点积中使用两次。最后一例对 `f(a,b)=sum(a*a)` 按 `(1,0)` 取梯度，未用的 b 先返回零。 |
| `seeds` | output 与 seed 表示形状。null 表示省略，空数组表示标量。默认 CPU float32。种子与输出逐项匹配，不广播。`other` 是设备不匹配的元数据样例。 |
| `errors` | 显式反传无图、无效叶子、缺失规则、高阶求导和锁中毒等场景的类别。发生错误后保留所有叶子的旧梯度。 |

Rivet 的目标行为允许直接重复反传。PyTorch 对照首次调用显式使用
`retain_graph=True` 并复制第一次的梯度快照。PyTorch 的 `grad_and_value`
返回顺序为梯度、值，Rivet 的 `value_and_grad` 约定为值、梯度。

```bash
cargo test -j 12 -p rivet-core --features autograd --test autograd_contract --test autograd_backward --test autograd_transforms --test autograd_rules --test autograd_multi --test autograd_training
.venv/bin/python -m pytest -q tests/autograd/
```

## 数值与资源回归

[方向导数检查](../../tests/autograd/validation/test_autograd_gradcheck.py)使用相同的 F64 输入、方向和上游种子，分别用 1e-5 与 1e-6 的步长比较中心差分和 VJP 内积，并对梯度函数本身再检查一次。非光滑点按约定单独断言。对照框架安装后，测试还验证 PyTorch backward、torch.func.grad、JAX x64 grad 和 vjp。

[Rust 回归测试](../../crates/rivet-core/tests/autograd/validation/autograd_completion.rs)覆盖空收缩、重复边、整数指数边界、失败种子与 256 步训练后的旧存储释放。三种记录配置的计时、分配和内存结果见[自动微分基线](baseline.md)。

```bash
cargo test -j 12 -p rivet-core --features autograd --test autograd_completion
.venv/bin/python -m pytest -q -rs tests/autograd/validation/test_autograd_gradcheck.py
.venv/bin/python bench/autograd/check_autograd.py --runs 3
```
