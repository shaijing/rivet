# Python 参数树与函数变换

`rivet.autograd` 支持在嵌套参数中选择浮点张量，并将结果放回对应字段。Rust 的类型化协议和动态树见 [Rust 参数树](rust-trees.md)。Python 包装器只处理参数选择、配置和容器，方向传播、反传和矩阵构造都由 Rust 执行。

## 结构与别名

`tree_flatten(tree)` 返回按遍历顺序排列的 Tensor 列表和一个 `TreeSpec`。用 `spec.unflatten(leaves)` 恢复结构。支持内置 tuple、list、字符串键 dict 及 `collections.OrderedDict`，沿用容器当前的迭代顺序。容器最多嵌套 64 层，拒绝循环引用。静态配置可用 None、bool、int、float、str 表示。

- `spec.paths` 用 `$` 表示根，序号表示序列位置，双引号内为字典字段。路径仅列出 Tensor 叶子。
- `spec.aliases[i]` 是与位置 i 具有相同逻辑张量身份的首个位置。独立视图即便共享存储也保留各自的身份。展开时同一 Tensor 出现几次就占几个位置。还原时按传入的叶子逐项填充，可以为原先相同的两个位置提供不同的值。
- 结构描述保留静态配置，无需持有张量或用户回调。修改原容器不会影响已保存的描述。

```python
from collections import OrderedDict
from rivet import Tensor
from rivet.autograd import tree_flatten

x = Tensor(2.)
p = OrderedDict(weights=[x, x], scale=2., unused=Tensor(3.))
leaves, spec = tree_flatten(p)
assert spec.paths == ('$["weights"][0]', '$["weights"][1]', '$["unused"]')
assert spec.aliases == (0, 0, 2)
restored = spec.unflatten(leaves)
assert restored["weights"][0] is restored["weights"][1]
assert restored["scale"] == 2.
```

## 梯度、VJP 与方向

`grad`、`value_and_grad` 和 `vjp` 接受参数树。每个 Tensor 位置独立求导。没有参与计算的叶子获得同形零梯度，静态配置的梯度为 None。若同一参数需要合并多个贡献，在函数内反复引用同一个字段即可。传递[辅助结果](auxiliary.md)时，配置保留，张量历史移除。

`jvp(f, primals, tangents)` 返回前向结果与方向导数。`hvp(f, primals, tangents)` 计算标量函数的 Hessian 向量积。单个 Tensor、字典或列表可以直接传入。多个参数用元组分别包装原始值和方向。若函数只有一个元组参数，两者都需再套一层单元素元组。每个方向树的静态字段填 None。张量方向与参数逐叶匹配形状、设备和 dtype。

```python
from rivet import Tensor
from rivet.autograd import grad, hvp, jvp, vjp

def loss(p):
    x, y = p["weights"]
    return p["scale"] * (x * y + 0.5 * x.square())

x = Tensor(2.)
p = {"weights": [x, x], "scale": 2., "unused": Tensor(3.)}
v = {"weights": [Tensor(3.), Tensor(5.)], "scale": None, "unused": Tensor(1.)}
g = grad(loss)(p)
assert [z.item() for z in g["weights"]] == [8., 4.]
assert g["unused"].item() == 0. and g["scale"] is None
value, tangent = jvp(loss, p, v)
assert (value.item(), tangent.item()) == (12., 44.)
assert [z.item() for z in hvp(loss, p, v)["weights"]] == [16., 6.]
_, pb = vjp(loss, p)
assert [z.item() for z in pb(Tensor(2.))["weights"]] == [16., 8.]
```

`linearize(f, *primals)` 返回前向值和一个固定在该点的 `Linearization`。用 `linear(*tangents)` 传入每个位置的方向。顶层线性化可多次调用并跨线程共享。返回值容器或输入字典随后被修改也不会改变已记录的映射。前向函数只执行一次。

## Jacobian 与 Hessian 的块顺序

`jacrev(f, argnums=0, *, chunk_size=16)` 和 `jacfwd` 返回可调用对象。前者按输出方向构造行，后者按输入方向构造列。给定输出树和选中参数树，结果先保留输出结构，再将每个输出张量替换为选中参数的块结构。块形状为输出轴后接输入轴。静态字段对应 None。

`hessian(f, argnums=0, *, chunk_size=16, max_bytes=1<<30)` 为每个张量输出叶子构造两层参数树，块轴按输出、第一输入、第二输入排列。默认 1 GiB 限额只计算稠密输出所需字节。图和临时工作区另占内存。前向确定输出大小后检查限额。只需要乘以一个方向时可使用 `hvp`。

```python
from rivet import Tensor
from rivet.autograd import jacfwd, jacrev, hessian, linearize

def features(a, b):
    return {"product": a * b, "sum": a + b}

a, b = Tensor(2.), Tensor(3.)
values, linear = linearize(features, a, b)
assert values["product"].item() == 6.
assert linear(Tensor(1.), Tensor(0.))["product"].item() == 3.
assert linear(Tensor(0.), Tensor(1.))["product"].item() == 2.
for transform in (jacrev, jacfwd):
    blocks = transform(features, (1, 0), chunk_size=1)(a, b)
    assert [v.item() for v in blocks["product"]] == [2., 3.]
h = hessian(lambda a, b: a * b, (0, 1))(a, b)
assert [[v.item() for v in row] for row in h] == [[0., 1.], [1., 0.]]
```

[回归测试](../../tests/autograd/transforms/test_autograd_parameter_trees.py)覆盖别名、未用字段、非张量配置、辅助输出、错误恢复、回调释放和并发调用。方向导数和曲率同时核对解析值、F64 中心差分、PyTorch 和 JAX。

## 注册自定义节点

按确切类型注册拆分与还原方法，子项顺序决定导数的顺序。元数据可为 None、布尔值、整数、浮点数、字符串、字节或它们组成的不可变元组。需要求导的值放在子项中。元数据在导数节点上保留。容器中的普通静态字段在梯度树上仍为 None。

```python
from dataclasses import dataclass
from rivet import Tensor
from rivet.autograd import grad, register_pytree_node, unregister_pytree_node

@dataclass
class Weights:
    kernel: object
    bias: object
    name: str

register_pytree_node(
    Weights,
    lambda w: ((w.kernel, w.bias), w.name),
    lambda name, xs: Weights(*xs, name),
)
try:
    p = Weights(Tensor(2.), Tensor(3.), "output")
    g = grad(lambda w: w.kernel.square() * w.bias)(p)
    assert (g.kernel.item(), g.bias.item(), g.name) == (12., 4., "output")
finally:
    unregister_pytree_node(Weights)
```

注册表属于当前 Python 解释器。禁止重复注册或覆盖内置节点。已有结构规格、pullback 和线性化持有创建时的回调，在注销或更换注册后仍按原规则执行。种子的注册类型、元数据和子项结构都必须匹配。注册回调应保持纯函数语义。参见[回归用例](../../tests/autograd/transforms/test_autograd_registered_trees.py)。

## 空容器

空列表、空元组、空字典和仅含这些容器的树有零个动态位置。对空参数树的梯度保留空容器结构。空输出接受同结构的空种子，返回各输入的零余切。此时无法从种子推断批长，批量反传显式报错。只含普通静态配置值且没有张量的参数不等于空容器。Rust 的树接口与 try_vjp_leaves 可处理零个动态位置，原 vjp_many 仍要求存在输入和输出。
