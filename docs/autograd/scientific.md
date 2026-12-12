# 可微 ODE 与隐式岭回归

Rust 的 `rivet_core::autograd` 与 Python 的 `rivet.autograd` 共享[求解器实现](../../crates/rivet-core/src/autograd/scientific.rs)。输入须为同设备、同精度、非空且有限的 F32 或 F64 张量。以下测试和测量覆盖 CPU。

## 指数增长的参数灵敏度

设初值为 1.5，增长率为 2，求解 y′ = k y 至 t = 1。此时 y(1) = y₀ exp(k)，对初值的导数为 exp(k)，对增长率的导数为 y(1)。

```python
from rivet import Tensor
from rivet.autograd import ode_solve, vjp

def terminal(y0, k):
    sol = ode_solve(
        lambda t, y, rate: rate * y, y0, 0., 1.,
        params=[k], strategy="adjoint", initial_steps=1,
        checkpoint_interval=3, rtol=1e-9, atol=1e-11,
    )
    return sol.value

value, pull = vjp(terminal, Tensor(1.5), Tensor(2.))
dy0, dk = pull(Tensor(1.))
print(value.item(), dy0.item(), dk.item())
```

Rust 调用 `ode_solve(rhs, &initial, t0, t1, &params, options)`，回调接收时间、状态引用与参数切片，返回 `Result<Tensor>`。通过 `OdeOptions` 选择 `OdeStrategy::Unroll` 或 `OdeStrategy::Adjoint`。Python 回调接收 `(time, state, *params)`。将所有待求导系数显式传入 `params`，保证回调纯净、可重放，返回值须保持状态形状、设备和精度。时间端点是常数，允许逆向积分。起止时间相同时原样返回初值。

每次试探以一步 RK4 得到粗解 c，以两个半步得到细解 f。对前一状态 y，逐分量计算

```text
r = max_i |fᵢ − cᵢ| / (15 × (atol + rtol × max(|yᵢ|, |fᵢ|)))
```

当 r ≤ 1 时接受 f。下一步的缩放因子为 0.9 r⁻¹ᐟ⁵，限制在 0.2 到 4 之间。默认 `initial_steps=8` 只决定初始步长，`max_steps=4096` 包含拒绝的试探。默认 `rtol=1e-6`、`atol=1e-8` 控制局部状态误差，终值和导数的全局误差仍需用参考解检查。步长无法推进、超预算或误差估计非有限时求解失败。

两种策略都对**已接受网格上的离散更新**求导，固定时间、步长和接受决策。重新求解时网格可能变化，有限差分会包含控制器对网格的影响。

- 默认 `unroll` 记录接受的 RK4 阶段，反向时直接使用保存的中间量。
- `adjoint` 使用离散伴随。在反向追踪时每 `checkpoint_interval` 个接受步保存一段，默认间隔 8。按逆序重放每段已接受的两个半步并应用局部 VJP，累加参数贡献。每次反向额外调用右端函数 8 × 接受步数次。无需对拒绝试探或粗解重算。对于大参数张量，应计入每段保存参数的成本。

`OdeSolution.value` 是终值。`accepted_steps` 和 `rejected_steps` 统计宏步，`evaluations` 是正向回调次数，等于 12 × 试探次数。`checkpoints` 是实际保存的段数，未追踪时为零。

## 从最优解对正则强度求导

`implicit_ridge` 求使 ½‖Ax − b‖² + ½λ‖x‖² 最小的向量 x。A 的形状为 [m,n]，b 为 [m]，λ 是严格为正的标量。下例计算线性读出 sᵀx 对 λ 的敏感度。

```python
from rivet import Tensor
from rivet.autograd import implicit_ridge, vjp

a, b = Tensor([[1., 0.], [0., 2.]]), Tensor([2., 5.])
x, pull = vjp(implicit_ridge, a, b, Tensor(1.))
da, db, dlambda = pull(Tensor([2., 5.]))
print(x.numpy(), dlambda.item())  # [1., 2.] 和约 -3
```

Rust 调用 `implicit_ridge(&a, &b, &penalty, max_steps, SolveOptions { rtol, atol })`。Python 的关键字默认值为 `max_steps=1024`、`rtol=1e-5`、`atol=1e-7`。令 H = AᵀA + λI，求解 Hx = Aᵀb。使用共轭梯度，按 v ↦ Aᵀ(Av) + λv 应用 H，无需构造稠密正规矩阵。原问题和导数求解都复核无穷范数残差，阈值为 atol + rtol × ‖右端项‖∞。迭代耗尽或残差超限时报错。

一阶 JVP 和 VJP 通过驻点方程计算，迭代轨迹不进入梯度图。对输出种子 s 求 Hq = s，梯度为

```text
∂A = (b − Ax)qᵀ − (Aq)xᵀ
∂b = Aq
∂λ = −qᵀx
```

隐式层沿用 `custom_linear_solve` 的一阶限制，二阶求导报告 `HigherOrderUnsupported`。ODE 则可通过嵌套求导计算增长率二阶导数。

## 精度和成本

[运行脚本](../../bench/autograd/autograd_scientific.py)和[九组原始记录](results/scientific_cpu.jsonl)对应 `bdaac48` 引入的求解器及本次公开导出。Intel Core Ultra 7 270K Plus，Python 3.13.15，Release，单核 F64。每次重新建立 VJP 并施加一个种子，预热后取七次中位数。快照是独立追踪正向图中各节点 `snapshot_bytes` 之和，未计入时间网格、图元数据、临时重算或进程峰值内存。

两例均设 atol = 0.01 × rtol。指数增长取上面的初值与参数。表中成对数字依次为展开和离散伴随。两者的误差在表中精度下一致。

| rtol | 接受 / 拒绝 | 终值绝对误差 | 增长率导数绝对误差 | 快照字节 | 正向加反向 μs |
| --- | --- | --- | --- | --- | --- |
| 1e−3 | 2 / 1 | 2.00e−2 | 6.42e−2 | 256 / 16 | 45.5 / 53.5 |
| 1e−6 | 8 / 2 | 5.28e−5 | 1.82e−4 | 1024 / 48 | 146 / 180 |
| 1e−9 | 31 / 3 | 2.03e−7 | 7.08e−7 | 3968 / 176 | 507 / 648 |

在最紧容限下，伴随保存 11 段，额外执行 248 次回调，快照减少约 96%，耗时增加约 28%。这组小标量问题优先追求耗时时可选展开。

岭回归用 64 个等距样本拟合 exp(−t) cos(3t)，设计矩阵由 0 至 11 阶切比雪夫多项式构成，λ = 0.5。对照 NumPy 稠密求解和上述解析 VJP，报告各张量最大绝对误差。三组图均有 18 个节点，快照 19656 字节。该例在后两档容限已达到双精度舍入误差量级。

| rtol | x | ∂A | ∂b | ∂λ | 正向加反向 μs |
| --- | --- | --- | --- | --- | --- |
| 1e−3 | 1.04e−3 | 4.07e−4 | 9.61e−5 | 7.42e−5 | 71.5 |
| 1e−6 | 7.77e−16 | 1.67e−16 | 5.55e−17 | 4.34e−18 | 87.2 |
| 1e−9 | 7.77e−16 | 1.67e−16 | 5.55e−17 | 4.34e−18 | 87.4 |

## 复现

[Rust 测试](../../crates/rivet-core/tests/autograd/applications/autograd_scientific.rs)通过 3 项，[Python 测试](../../tests/autograd/applications/test_autograd_scientific.py)通过 8 项，覆盖双端共享算例、重复反向、逆时间、多参数、二阶、两种差分步长、单精度及拒绝路径。

```bash
CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_DEV_DEBUG=0 cargo test -j6 -p rivet-core --features autograd --test autograd_scientific
maturin develop --release -j 12
.venv/bin/python -m pytest -q tests/autograd/applications/test_autograd_scientific.py
taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 .venv/bin/python bench/autograd/autograd_scientific.py
```
