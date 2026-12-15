# SSA、线性指令与验证器

[目录](README.md) · [贯穿样例](design.md) · [执行策略](execution.md)

## 程序和环境分离

一般 `Program` 在 arena 中存放输入、常量、操作、结果和返回值。每个 SSA 值只定义一次，操作引用先前定义的值。每个结果有独立规格，操作携带属性、源位置、效果及注册身份。首期使用单基本块，控制流扩展为有显式参数和返回值的区域，检查支配关系及分支、循环携带值的签名。

线性化一般程序得到 `P(x) -> (y,r)` 与 `L(r,v) -> dy`。前者可有非线性操作，后者只有受限指令。残差签名记录槽位、规格和用途，实际值由每次调用的环境拥有。程序检查和缓存都能在不持有训练数据的情况下工作。

```rust
enum LinearOp {
    Zero(TangentSpec),
    Add(TangentId, TangentId),
    Scale(ResidualId, TangentId),
    MatMulLeft(ResidualId, TangentId),
    MatMulRight(TangentId, ResidualId),
    ReduceSum(TangentId, Axes),
    Broadcast(TangentId, Shape),
    Reshape(TangentId, Shape),
}

fn verify(p: LinearProgram) -> Result<VerifiedLinearProgram, Error>;
fn transpose(p: &VerifiedLinearProgram) -> Result<VerifiedLinearProgram, Error>;
```

枚举只展示首批指令。验证态的字段和构造器私有，程序通过验证后不可变。普通 `Program` 和未验证的草稿在 Rust 中无法传给 `transpose`。Python 接口也检查句柄类型和状态。对外的 `linear_transpose` 接受已验证的映射，若允许传函数，先用受限输入追踪并验证线性性。对非线性函数必须显式指定求值点做线性化，不能暗中在零点取导。

## 多结果操作

`Program` 和 `FrozenProgram` 都提供按操作排列的 `operations` 和按 SSA 值编号排列的 `values`。Rust 用同名方法，Python 用属性。操作的 `operands` 和 `results` 保存值 ID，`outputs` 则记录整个程序的返回顺序，允许重复引用。每个值都有独立的 `spec` 和 `producer`。参数的来源是入口参数序号，其他值的来源是操作序号和该操作的结果序号。所有编号从 0 开始，只在当前程序内有效。不要根据操作序号推算值 ID。

例如，下面的 `scan` 只执行一次。两个输入占据 ID 0、1，最终状态和历史序列分别占据 ID 2、3。返回顺序与循环体的产出顺序可以不同。

```python
from rivet import Tensor
from rivet.autograd import FrozenBuilder, make_ir, scan

def run(c, xs):
    carry, ys = scan(lambda a, x: (a + x, a * x), c, xs)
    return ys, carry

args = Tensor(1.0), Tensor([2.0, 3.0])
p = make_ir(run, *args).freeze()
assert p.instruction_count == 1
assert p.operations[0].results == [2, 3]
assert p.outputs == [3, 2]
assert p.values[3].producer.operation == 0
assert p.values[3].producer.result == 1

builder = FrozenBuilder(p.input_specs)
history, final = builder.call(p, [0, 1])
q = builder.finish([final, history, final])
assert [v.item() for v in q(*args)[::2]] == [6, 6]
```

`FrozenBuilder` 组合已冻结的 CPU 程序。每次 `call` 创建一个闭合的 `rivet.call` 区域，操作数按输入叶子的顺序传入。可选参数 `outputs` 指定被调程序的返回位置，允许重排和重复。传入空列表时仍执行区域内的检查等效果，不分配结果 ID。`finish` 按值 ID 选取结果，Python 返回平坦元组。再次追加调用不会改变已冻结的快照。`as_program()` 和原生编译会内联调用，变换后应重新读取值 ID。

```rust
use rivet_core::{Device, Result, Tensor, autograd::{FrozenBuilder, TensorSpec, make_ir}};

fn example() -> Result<()> {
    let x = Tensor::full(2.0f64, (), &Device::Cpu)?;
    let body = make_ir(
        |a| Ok(vec![a[0].square()?, a[0].neg()?]),
        &[TensorSpec::of(&x)],
    )?.freeze(false)?;
    let mut b = FrozenBuilder::new(body.inputs())?;
    let ids = b.call(&body, &[0], None)?;
    let p = b.finish(&[ids[1], ids[0]])?;
    assert_eq!(p.operations().len(), 1);
    assert_eq!(p.run(&[x])?[0].to_scalar::<f64>()?, -2.0);
    Ok(())
}
```

底层 `rivet_core::ir::portable::Builder::push_many` 一次插入整条操作，在分配 ID 前校验结果签名。`ExecutionPlan.steps` 每项为一个 `FrozenOp`，`values` 保留 `ValueInfo` 表。`slots` 单独保存执行时的存储槽，未使用的结果可以没有槽。单结果兼容接口 `Program.instructions` 的规格字段只描述第一个结果，检查所有结果应按 `operations` 中的 ID 查询 `values`。

## 验证顺序

1. 检查所属程序、编号范围、定义唯一性、先定义后使用、参数及返回签名。检查残差绑定数量、shape、dtype 和设备。
2. 残差来源只能是主值计算或独立于本层方向的捕获。构造器禁止方向写入残差槽。拒绝 `v*v`、`v+r`、依赖方向的分支和可观察写入。选择掩码可以取自残差。
3. 逐指令推断切空间，检查广播相容、归约轴合法、重排元素数一致、矩阵收缩维相等。拒绝无转置定义的扩展指令。错误携带变换栈、操作位置和冲突规格。
4. 转置、改写、反序列化和外部导入创建新的草稿，重新验证后才能执行或发布。降级到一般 SSA 后保留输入输出签名，重新检查一般 SSA 的不变量。

## 转置算法

给返回位置注入余切种子，重复返回同一值时先求和。逆序遍历指令，取出结果余切，对每个操作数位置发出贡献，用新的 SSA 加法合并。无贡献的值使用符号零。最终按原方向输入顺序返回余切，残差仍是只读参数。以下记结果余切为 `c`。

| 线性运算 | 输入方向收到的贡献 |
| --- | --- |
| `a+b` | 两个位置各收 `c` |
| `r*v`，同形逐元素 | `r*c` |
| `R @ v` 或 `v @ R`，实矩阵 | `Rᵀ @ c` 或 `c @ Rᵀ`，残差转置用只读视图或转置属性表达 |
| sum | 恢复删去的轴，再广播至输入形状 |
| broadcast | 沿新增轴及扩展的单例轴求和，再恢复原形状 |
| reshape | 按原逻辑顺序恢复输入形状 |
| gather，索引固定 | scatter-add，重复索引累加 |

可在构造时记录原形状和规范化轴，避免反向猜测。双转置要求数值等价，允许 SSA 编号和加法顺序变化。验收覆盖空维、重复输出、共享中间值和非方形映射，并对照[内积恒等式](design.md)。

## 受检映射的调用

`Program.validate()` 校验一般程序的拓扑、规格和使用次数。`verify_linear()` 再逐个操作区分系数与方向。检查成功后得到已绑定的 LinearMap。Rust 的 `transpose` 只接受 `&VerifiedLinearProgram`，可由 `map.program()` 借用。验证器和可变草稿不对外开放。程序的 `residual_specs` 给出槽位规格，`residual_uses` 以零为起点列出每个槽的使用位置。`bind` 在规格相符时产生独立句柄。

```python
from rivet import Tensor
from rivet.autograd import make_ir, linear_transpose

d = Tensor([1., 2.], dtype="float64")
mapping = make_ir(lambda v: (2 * v).sum(), d).verify_linear()
assert mapping.apply(d).item() == 6
(cx,) = linear_transpose(mapping).apply(Tensor(3., dtype="float64"))
assert cx.numpy().tolist() == [6., 6.]
```

```rust
use rivet_core::{Device, Result, Tensor, autograd::{make_ir, TensorSpec, transpose}};
fn main() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2.], 2, &Device::Cpu)?;
    let p = make_ir(|xs| Ok(vec![xs[0].sum_all()?]), &[TensorSpec::of(&x)])?;
    let map = p.verify_linear()?;
    let adjoint = transpose(map.program())?.bind(map.residuals())?;
    let g = adjoint.apply_once(&[Tensor::full(3f64, (), &Device::Cpu)?])?;
    assert_eq!(g[0].to_vec::<f64>()?, [3., 3.]);
    Ok(())
}
```

对一般非线性计算，应在求值点做直接线性化。当前受限语言支持方向相加、系数缩放、取负、广播、求和、重排和轴置换。对未纳入的指令明确拒绝认证。

## 直接线性化的两个入口

`Program.linearize()` 按指令生成一对可复用程序。Python 的 `pair.primal(*inputs)` 返回主值树和按槽排列的残差元组，`pair(*inputs)` 返回主值树和绑定到该点的 LinearMap。Rust 的 `pair.primal().run(inputs)` 先返回主值叶子再返回残差，`pair.run(inputs)` 将结果分为主值向量和 LinearMap。反复调用同一对程序不会替换旧映射的残差。

```python
from rivet import Tensor
from rivet.autograd import linearize, linear_transpose, make_ir

def loss(x, b):
    z = x + b
    return (z * z).sum()

x = Tensor([[1., 2.], [3., 4.]])
b = Tensor([1., -1.])
value, eager = linearize(loss, x, b)
pair = make_ir(loss, x, b).linearize()
y, staged = pair(x, b)
assert value.item() == y.item() == 30.
assert eager.verified().residual_uses == staged.residual_uses == [[2, 3]]
cx, cb = linear_transpose(staged).apply(Tensor(2.))
assert cb.numpy().tolist() == [24., 16.]
```

即时路径在执行 add、broadcast、mul 和 sum 时记录小段线性操作。冻结时从返回位置裁剪，按照形参位置确定方向输入。一般 SSA 按主值编号保留系数，跳过没有可微使用者的指令。两者通过同一套线性动作和转置表解释这些原语。尚未迁移的原语在显式请求验证时会报错。
