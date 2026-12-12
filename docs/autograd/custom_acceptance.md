# 自定义微分的执行边界与复验

[双端调用契约](contract.md) · [线性映射](primitives.md) · [自定义规则示例](custom.md)

## 用一条修改过的导数核对各入口

下例主值取平方，特意把一阶微分指定为 3x dx。这个例子能检测编译器是否错误地对主值求了普通导数。生产规则应另用有限差分核对目标函数。

```python
from rivet import Tensor
from rivet.autograd import custom_jvp, grad, jit, linearize, make_ir

@custom_jvp
def square(t):
    return t.square()

@square.defjvp
def tangent(primals, directions):
    x, = primals
    dx, = directions
    return square(x), 3 * x * dx

x = Tensor(2.)
program = make_ir(square, x)
assert program(x).item() == 4
assert grad(jit(square))(x).item() == 6
assert jit(grad(square))(x).item() == 6
assert program.grad().grad()(x)[0].item() == 3
_, push = linearize(square, x)
checked = push.verified()
assert checked(Tensor(5.)).item() == 30
assert checked.transpose()(Tensor(7.))[0].item() == 42
```

Rust 的 `Program::custom_jvp` 接收另一个受检 Program。方向程序的输入依次为全部主值输入和全部方向。输出为按主值结果顺序排列的切向。Python 的 `program.custom_jvp(rule)` 具有相同的展平协议，也可在 make_ir 和 jit 的回调中使用装饰器。

```rust
use rivet_core::{Device, Result, Tensor, autograd::{TensorSpec, make_ir}};

fn checked() -> Result<()> {
    let x = Tensor::full(2f64, (), &Device::Cpu)?;
    let s = TensorSpec::of(&x);
    let primal = make_ir(|t| Ok(vec![t[0].square()?]), std::slice::from_ref(&s))?;
    let rule = make_ir(
        |t| Ok(vec![t[0].scalar(3.)?.mul(&t[0])?.mul(&t[1])?]),
        &[s.clone(), s],
    )?;
    let f = primal.custom_jvp(&rule)?;
    let gradient = f.grad()?.compile()?.run(&[x])?;
    assert_eq!(gradient[0].to_scalar::<f64>()?, 6.);
    Ok(())
}
```

## 规则、残差与符号零

- Rust 用 CustomVjp::Saved 保存不可变残差。Python 的 forward 返回主值及残差树，支持字典、元组、列表、注册节点、静态元数据和固定整数索引。程序追踪时把动态残差保留为可重放的系数表达式。eager 嵌套允许外层张量参与构造系数。SSA 中跨轨迹的动态 Expr 必须显式传入。
- 程序形式的 `custom_vjp(rule, supports_higher_order)` 接收按主值输入、结果种子排列的参数，返回输入余切。Python 用同名关键字控制高阶支持。默认仅允许一次反向。声明支持高阶并通过种子齐次性验证后，Rivet 可转置该反向程序得到 JVP。JAX 的 custom_vjp 入口拒绝直接前向模式。声明高阶支持时仍需确保残差与反向计算都能被当前解释器追踪。
- Rust 的 CustomJvp 可实现 jvp 或 jvp_symbolic。后者允许返回 Tangent::Zero。Python 可以在浮点导数叶子返回 Tangent.Zero 或 None。整数操作数作为固定参数保留，Rust 的方向切片跳过整数，Python 在原位置传入 None。整数余切必须为 None。外部符号线性化若没有活跃方向或种子，可跳过整个规则。数值等于零的 Tensor 仍然是具体方向。
- 程序验证器逐个区分贴近求值点的系数、零和线性值。在方向或种子路径上允许线性视图、索引、加减、矩阵单侧乘法和系数缩放。拒绝方向相乘、方向经 stop_gradient 后成为系数、非零仿射偏移及规格错误。可通过 Expr.zeros_like() 表示不依赖输入数值的零。含随机抽样、动态分支和嵌套自定义调用的规则体暂不接受。普通 eager 的显式 VJP 会直接调用用户反向函数，只有自动转置或主动冻结才要求受检线性程序。

## 复用和生命周期

编译与解释均从同一份规则程序生成各输入输出块，转置与方向执行复用其验证结果。首次追踪之后不需保留用户的 Python 算术回调。已验证的映射同样不保留自定义求导回调。对多结果映射，eager 共享打包根，冻结时用逐段放置和读取恢复每个输出的原始形状与类型。

在顶级 Python vjp、linearize 和 linearize_symbolic 中，所有者随句柄存活，Rust 自定义节点通过弱引用使用回调，Python 循环收集器可遍历回调和残差树。正在执行的 apply 会独立持有所有者，即使其他别名调用 apply_once 也可运行完毕。多个外层投影或命令式 Tensor 可能持有同一记录，不能把这些引用全部归给一个 Python 句柄。此时应避免让回调反向强持有原图。可选用已验证的冻结映射或编译程序解开此依赖。

## 复现

```bash
cargo test -j 8 -p rivet-core --features autograd --test autograd_staged_custom --test autograd_custom --test autograd_checked_custom
source .venv/bin/activate
maturin develop --release -j 12
JAX_PLATFORMS=cpu python -m pytest -q \
  tests/autograd/custom/test_autograd_staged_custom.py \
  tests/autograd/custom/test_autograd_custom.py \
  tests/autograd/custom/test_autograd_checked_custom.py \
  tests/autograd/custom/test_autograd_custom_vmap.py \
  tests/autograd/compiler/test_autograd_remat_composition.py \
  tests/autograd/compiler/test_autograd_symbolic.py \
  tests/autograd/transforms/test_autograd_registered_trees.py \
  tests/autograd/runtime/test_autograd_consumption.py \
  tests/autograd/runtime/test_autograd_linear_lifetime.py \
  tests/autograd/compiler/test_autograd_checkpoint.py \
  tests/autograd/compiler/test_autograd_ir.py \
  tests/autograd/compiler/test_autograd_ir_mapping.py \
  tests/autograd/compiler/test_autograd_native.py \
  tests/autograd/transforms/test_autograd_parameter_trees.py \
  tests/autograd/linear/test_autograd_linear_transpose.py
```

Python 完整对照需要安装 JAX、jaxlib 和 PyTorch。新回归见 [Rust](../../crates/rivet-core/tests/autograd/custom/autograd_staged_custom.rs) 与 [Python](../../tests/autograd/custom/test_autograd_staged_custom.py)。覆盖重复位置、符号零、单向限制、错误规则、混合精度多输出、并发、循环所有权、checkpoint 与并行回放。
