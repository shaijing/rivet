# 高阶函数求导与追踪层

## 范围与验收标准

CPU F32/F64，纯函数变换按调用嵌套，追踪层没有固定阶数上限。内层求标量函数的梯度，外层对该梯度的标量投影求导。对向量 x 和常量方向 v，计算 `grad(lambda x: (grad(f)(x) * v).sum())` 得到 Hᵀv。二阶连续可微时它等于 Hv。持久叶子槽继续只保存去图的一阶梯度。

以解析多项式和 F64 中心差分为基准。良态解析样例误差预算为 F64 绝对与相对误差 1e-10、F32 为 2e-5。方向差分的步长取 1e-5 与 1e-6，允许相对 1e-5 和绝对 1e-7。非光滑点单独约定。

基线见[推理基线](baseline.md)。普通未追踪张量不分配节点，Tensor 句柄占 8 B，开启 feature 后内联元数据为 88 B。嵌套时允许每个有外层依赖的内层节点建立一个投影节点，保存的数值使用 Arc 共享。内层反传产生的外层算子按实际调用计入空间。用弱引用检查外层退出后的释放，禁止把带历史的梯度写进叶子槽。

## 用法

Rust 启用 `rivet-core/autograd`，Python 扩展已启用。单元素向量仍有一个轴。内层梯度为向量时，外层需要先得到标量，例如与指定方向点积。嵌套 `grad` 不需要调用 `require_grad()`。

```python
from rivet import Tensor
from rivet.autograd import grad, value_and_grad

def cube(t):
    return t.square() * t

x = Tensor(2., dtype="float64")
assert grad(grad(cube))(x).item() == 12.
assert grad(grad(grad(cube)))(x).item() == 6.

def quartic(t):
    return t**4

f = quartic
for expected in (32, 48, 48, 24, 0, 0):
    f = grad(f)
    assert f(x).item() == expected
assert grad(grad(lambda t: 7 * t - 1))(x).item() == 0.
slope, curvature = value_and_grad(grad(cube))(x)
assert slope.item() == curvature.item() == 12.

p = Tensor([1., 2.], dtype="float64")
v = Tensor([3., -1.], dtype="float64")
df = grad(lambda t: cube(t).sum())
hv = grad(lambda t: df(t).dot(v))(p)
assert hv.numpy().tolist() == [18., -12.]

# 固定 y 对 x 求导，再对 y 求混合偏导。
dx = grad(lambda x, y: x.square() * y, argnums=0)
assert grad(dx, argnums=1)(x, Tensor(3.)).item() == 4.
```

```rust
use rivet_core::{Device, Result, Tensor, autograd::{grad, grad_wrt}};

fn main() -> Result<()> {
    let x = Tensor::full(2f64, (), &Device::Cpu)?;
    let cube = |t: &Tensor| t.square()?.mul(t);
    assert_eq!(grad(grad(cube))(&x)?.to_scalar::<f64>()?, 12.);
    let dx = grad_wrt(|p| p[0].square()?.mul(&p[1]), [0])?;
    let mixed = grad_wrt(|p| Ok(dx(p)?.remove(0)), [1])?;
    let y = Tensor::full(3f64, (), &Device::Cpu)?;
    assert_eq!(mixed(&[x, y])?[0].to_scalar::<f64>()?, 4.);
    Ok(())
}
```

## 追踪层和释放

[多层架构](legacy-architecture.md)说明调用帧如何共享祖先。实际深度仍受调用栈、内存和数值范围限制。[对照记录](parity.md)列出已测阶数及误差。

1. [记录模式](../../crates/rivet-core/src/autograd/mode.rs) 为每次变换生成一个独立 id，0 表示普通求值。线程局部状态只标记当前层和是否正在反传。作用域退出或展开时，局部 DropGuard 恢复先前状态。
2. 内层临时输入有新的逻辑身份和指向外层历史的边。内层未选中的参数仍可参与外层求导。若内层运算依赖外层输入，记录时为其生成外层节点，按位置连接外层父节点。没有外层依赖时跳过该节点。
3. 内层反传只收集内层选中的梯度。在外层记录乘法、除法、矩阵乘法及其他反向表达式。对非嵌套 exp 正规输出、log_softmax 等保存输出值的规则，从当前节点取得输出的外层历史，再绑定到只读数值快照。快照本身没有回到节点的引用。
4. 内层主输出离开作用域后仅带外层历史。显式 `detach()` 切断全部历史，辅助结果也按已有约定去图。最外层反传关闭记录，返回的值和梯度均可直接读取。内层 pullback 仅在其父变换中可用。独立创建的顶层 pullback 仍可重复使用或跨线程共享。

## 边界

| 路径 | 支持程度 |
| --- | --- |
| 浮点四则、平方、点积、矩阵乘法、广播、求和、均值、重排与复制 | 支持多层函数变换，包括多参数位置和闭包捕获 |
| exp、log、softmax、[初等函数和激活](math.md) | 使用带外层历史的输入或输出计算二阶导数 |
| ReLU、where_cond | 选择条件固定，ReLU 在零点的一阶导数按 0 处理。边界处的结果遵循实现约定 |
| 索引、归一化、卷积、池化和傅里叶变换 | 支持二阶。索引与池化固定位置，归一化、卷积和 STFT 支持参数混合偏导 |
| 递归 backward、跨层复用逸出临时输入 | 报告 HigherOrderUnsupported。跨调用复用数值时可显式 detach |

用 [按阶数查询](support.md) 检查规则可用性。当前没有为 `backward` 增加 `create_graph`。叶子持有梯度槽，若槽中保存的梯度图又引用原叶子，Arc 可能形成环。以后如需保留反向图，优先采用返回独立结果并显式管理生命周期的接口，同时验证共享根、异常和跨线程销毁。

## 仅有种子依赖时

```python
from math import cos, isclose
from rivet import Tensor
from rivet.autograd import grad

z = Tensor(0.5, dtype="float64")
mixed = grad(lambda a: grad(lambda b: b.sin() * a)(z))
assert isclose(mixed(Tensor(2., dtype="float64")).item(), cos(0.5))
```

内层输入 z 可以是常量。对局部乘积 `g f′(z)`，外层方向 h 分别贡献 `h g f″(z)` 与 `h f′(z)`。计算数值后按需记录这两条边，只有输入需要梯度时才为一元规则保存内层种子。两者都不依赖外层时无需节点。

| 规则 | 外层依赖及常量分支 |
| --- | --- |
| 四则、幂、点积与矩阵乘法 | 根据操作数位置投影快照，乘法两条别名边分别累积。空收缩、零系数的局部导数恒零。 |
| 视图、归约、拼接和累积和 | 通过种子上的重排、广播、切片和反向扫描传播。空选区和从 1 扩展到 0 的轴对原值贡献零。 |
| 激活与条件选择 | 对数用输入，指数按数值范围保留输入或输出，Softmax 常规路径使用概率和种子，饱和路径从输入重算。Where 与 ReLU 固定布尔条件。 |
| 索引和空间 | 散射的伴随读取原位置，卷积在种子与另一操作数间交换角色，最大池化使用原输入选点。 |
| 归一化 | 重新绑定输入和权重，偏置直接归约种子。逆标准差沿原输入记录导数。 |
| 频谱 | 线性伴随对种子重放前向，STFT 还保留窗口与信号的交叉依赖。空帧的导数恒零。 |
