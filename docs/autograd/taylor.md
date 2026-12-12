# Taylor 模式

参考本地 JAX 的 `jax/experimental/jet.py`。设输入为一条经过 x 的曲线。程序只保留从常数项到 K 阶的系数，高于 K 阶的项不会影响所求结果。每个位置参数都提供 K 个与其形状、设备、dtype 相同的张量。允许 K 为零，表示只计算主值。

- 默认 `factorial_scaled=True`。第 k 个槽保存曲线在 0 的 k 阶导数，幂级数的 tᵏ 项为该值除以 k!。
- `factorial_scaled=False` 时直接传入和返回 tᵏ 的普通系数。`jet2` 提供相同的未缩放约定。
- 两种坐标都直接计算，不先生成阶乘。乘积在导数坐标下按二项式权重卷积，普通系数下使用卷积。商从分母乘商等于分子逐阶解出。非线性函数通过链式法则求解，k 阶结果只使用局部斜率至 k−1 阶的系数。局部斜率复用直接线性化的规则。
- 仅第一阶输入方向非零时，默认约定返回同方向各阶导数。若更高阶输入也非零，结果还包含输入曲线的弯曲贡献。

## Python

`rivet.autograd.jet(f, primals, series, *, factorial_scaled=True)` 接受以 Tensor 或 Expr 为参数的可追踪函数。顶层调用可用列表或元组提供参数和逐参数的系数序列。一次调用只追踪一次函数。输出为主值和逐叶高阶序列。

```python
from rivet import Tensor
from rivet.autograd import jet, jet2, make_ir

x, d, z = Tensor(2.), Tensor(1.), Tensor(0.)
def cube(t):
    return t * t * t

y, series = jet(cube, (x,), ((d, z, z),))
assert y.item() == 8
assert [t.item() for t in series] == [12, 12, 6]
_, coefficients = jet2(cube, (x,), ((d, z, z),))
assert [t.item() for t in coefficients] == [12, 6, 1]
p = make_ir(cube, x).jet(3)
assert p((x,), ((d, z, z),))[0].item() == 8
```

`Program.jet(order, *, factorial_scaled=True)` 返回可再次变换的程序。调用时传入两个元组，分别为原始位置参数和对应的系数树。每个张量叶子替换为按升阶排列的元组，静态位置使用 None。

## Rust

`rivet_core::autograd::{jet, jet2}` 接受回调、主值切片、每个参数的升阶系数向量切片。jet 的第四个参数选择是否使用导数坐标。`Program::jet(order, factorial_scaled)` 返回验证过的普通 SSA 程序。展平输入顺序为全部主值，然后是每个输入叶子的全部高阶槽。输出以相同方式排列。

```rust
use rivet_core::{Device, Result, Tensor, autograd::jet};

fn example() -> Result<()> {
    let x = Tensor::full(2f64, (), &Device::Cpu)?;
    let terms = vec![x.ones_like()?, x.zeros_like()?, x.zeros_like()?];
    let (y, series) = jet(
        |a| Ok(vec![a[0].square()?.mul(&a[0])?]),
        &[x], &[terms], true,
    )?;
    assert_eq!(y[0].to_scalar::<f64>()?, 8.);
    assert_eq!(series[0][2].to_scalar::<f64>()?, 6.);
    Ok(())
}
```

## 递推、组合和边界

对同一自变量 t，记 A、B 为两条输入曲线，Y 为局部非线性函数的输出。k 从 1 起。普通系数模式下，乘积第 k 项为 ∑ᵢ AᵢBₖ₋ᵢ，i 从 0 至 k。若 S 是局部导函数沿输入曲线的展开，则 Yₖ = ∑ᵢ (i/k) AᵢSₖ₋ᵢ，i 从 1 至 k。多元函数逐输入相加。导数模式的对应权重分别为 C(k,i) 和 C(k−1,i−1)。矩阵乘法保持原有操作数次序。

分支选择器、显式随机抽样和 stop_gradient 没有高阶项。分支体分别变换，循环边界检查仍运行。经过验证的自定义微分规则作用于整条曲线的导数，禁止前向微分的规则继续报错。checkpoint 的纯重计算区域在 Taylor 改写前展开。高阶槽的数值域沿用原语本身的限制，例如变量指数对非正底数的实数导数不保证有定义。

乘积的系数对数量随 K 平方增长。公共斜率子式在生成高阶项之前共享。没有预设求导阶数上限，指令数、内存和浮点动态范围仍限制可行的阶数。静态阶数、形状与类型确定后可重复运行或编译返回的 Program。顶层函数要求各个位置参数为数组叶子。对嵌套输入请显式构造 Program 后调用其 jet 方法。

## 复验

```bash
cargo test -j 8 -p rivet-core --features autograd --test autograd_jet
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/autograd/transforms/test_autograd_jet.py
```

JAX 参考需要安装 JAX 和 jaxlib。测试将 F64 曲线在两套系数约定下的 1、3、6 阶截断与 JAX experimental.jet 对照。另以解析多项式、非零十二阶导数和逐层嵌套的 JVP 独立复核，覆盖 F32、矩阵乘法、显式随机键、树形结果和不合法输入。
