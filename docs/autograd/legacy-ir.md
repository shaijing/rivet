# 数组程序、形状推断和批量求导

> 历史资料。本文记录旧实现，目标设计见[自动微分目录](README.md)，新进度见[路线图](../todo.md)。

`make_ir` 在符号输入上执行一次回调，保存输入规格、指令和输出位置。以后调用程序无需重新执行原回调。`eval_shape` 只返回结果规格。Python 可用 TensorSpec、Tensor 或嵌套树作为输入示例，普通静态字段按类型和值校验。Rust 回调接收 Expr 切片，输出按顺序排列。当前支持 CPU F32/F64 静态形状，构图至少需要一个动态输入。

```python
from rivet import Tensor
from rivet.autograd import TensorSpec, eval_shape, make_ir

def loss(x, weights):
    return (x * weights).square().sum()

lane = TensorSpec((3,), dtype="float64")
assert eval_shape(loss, lane, lane).shape == ()
p = make_ir(loss, lane, lane)
batch = p.grad().vmap(2, in_axes=(0, None)).optimized()
x = Tensor([[1., 2., 3.], [2., 1., 0.]], dtype="float64")
w = Tensor([1., 2., 3.], dtype="float64")
dx, dw = batch(x, w)
assert dw.numpy().tolist() == [[2., 16., 54.], [8., 4., 0.]]
```

```rust
use rivet_core::{DType, Device, Result, Tensor, autograd::{TensorSpec, make_ir}};
fn main() -> Result<()> {
    let s = TensorSpec::new([3], DType::F64, Device::Cpu)?;
    let p = make_ir(|xs| Ok(vec![xs[0].mul(&xs[1])?.square()?.sum_all()?]), &[s.clone(), s])?;
    let batch = p.grad()?.vmap(2, &[Some(0), None], &[Some(0)])?.optimized()?;
    let x = Tensor::ones([2, 3], DType::F64, &Device::Cpu)?;
    let w = Tensor::ones(3, DType::F64, &Device::Cpu)?;
    let result = batch.run(&[x, w])?;
    assert_eq!(result[1].to_vec::<f64>()?, [2.; 6]);
    Ok(())
}
```

## 原语与程序检查

`Primitive.infer` 验证抽象输入，`Primitive.execute` 调用已有的可微张量运算，`Expr.bind` 追加原语。Rust 使用同名枚举和方法。Python 的 `instructions` 按顺序返回 (原语, 操作数编号, 结果规格)。编号从输入开始，随后每条指令占用一个位置，`outputs` 给出最终结果位置。同一结果可以多次返回。

| 原语 | 参数和行为 |
| --- | --- |
| constant、scalar | 无历史的张量捕获或有显式 dtype 的标量 |
| add、sub、mul、div、pow、matmul | 相同 dtype，按尾轴广播，矩阵乘法另处理向量升维和批前缀 |
| neg、sin、cos、exp、log、tanh、sqrt、sigmoid、powf | 逐元素，powf 的指数属于静态参数 |
| sum、mean、reshape、permute、broadcast | 轴和形状为静态参数，均值不能沿零长度轴归约 |
| stop_gradient | 数值不变，切断导数路径 |

用 `x.weighted_squared_error(target, weight)` 将平方差、广播权重和标量归约分解成现有原语。表达式可捕获无历史 Tensor，需对其求导的参数必须显式传入。表达式跨调用使用、按动态数值进入 Python 分支、导出为 NumPy 或在纯追踪中使用有状态 Rivet 随机采样会报错。Python 的其他副作用仅发生于追踪期间，调用者应使用纯函数。

## 程序变换

- `p.jvp()` 的参数是原参数后追加对应方向。Python 返回 (原结果, 切向树)，Rust 按相同顺序拼接两组叶子。
- `p.vjp()` 在原参数后追加输出种子，`p.grad()` 对单个标量输出自动传入单位种子。两者均按输入位置返回梯度，Python 的单输入也保留元组。
- `p.vmap(size, in_axes, out_axes)` 在每个选中输入插入批轴。可以指定共享轴或每个张量叶子的轴，支持负轴。None 表示共享输入或保持未映射输出。映射输出必须保留批轴。可嵌套，批长零无需原型数据。普通回调的 vmap 路径另见[批量指南](vmap.md)。
- `p.specialize(None, w)` 固定第二个参数，保留第一个动态参数。Rust 的 specialize 按张量叶子指定，Python 按整个位置参数指定。已知子图只求值一次，`residuals` 返回保留的常量位置和值。全部固定后可无参数执行。
- `p.pruned()` 消除死指令。`p.optimized()` 还折叠常量和合并相同表达式，保留浮点位模式与操作数顺序。当前使用 Rust 张量解释器，尚未验证本机代码编译。程序求导生成普通表达式，超出数值范围的中间量、零底数与可变指数的特殊值可能与即时稳定内核不同。
