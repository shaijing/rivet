# 按已知输入切分程序

当参数 `w` 在多次调用中保持不变时，`partial_eval` 可以把 `exp(w)` 提到准备阶段。切分只需要输入规格和布尔掩码，执行准备阶段时再传入实际权重。

```python
from rivet import Tensor
from rivet.autograd import TensorSpec, make_ir, partial_eval

s = TensorSpec((), dtype="float64")
p = make_ir(lambda x, w: x.sin() * w.exp(), s, s)
pair = partial_eval(p, [False, True])
w = Tensor(2.0, dtype="float64")
known_outputs, residuals = pair.known(w)
assert known_outputs == ()
assert len(residuals) == 1

runtime = pair.unknown
for value in (0.5, 1.0):
    x = Tensor(value, dtype="float64")
    (y,) = runtime(residuals, x)
    assert y.item() == p(x, w).item()
```

`p.partial_eval(mask)` 与 `partial_eval(p, mask)` 等价。两个阶段都是可独立编译的 `FrozenProgram`，遵循对应后端的算子限制。更换权重时需要重新调用 `known`。如需直接验证原程序的结果，调用 `pair.run(x, w)`，它每次执行两个阶段并重建原始输出树。

## 输入、输出与残差

- 掩码按展平后的张量叶子排列，静态字段不占位置。两个阶段分别接收按原顺序排列的已知或未知叶子。
- Python 的 `known(*known_leaves)` 返回两个元组，分别保存已知输出和残差。`unknown(residuals, *unknown_leaves)` 返回未知输出元组。没有残差时也要传入空元组。
- `pair.residuals` 列出跨阶段张量的规格。每个跨阶段 SSA 值只占一个残差位置，顺序遵循原始定义顺序。若某值同时是已知输出和残差，两个位置共享张量。
- `pair.output_mapping` 按原输出叶子的顺序记录来源和索引。`known` 和 `unknown` 索引各阶段的输出元组，`forwarded_input` 索引原输入叶子。重复输出复用同一索引。

## Rust 接口

```rust
use rivet_core::autograd::{PartialEvalPolicy, Program, partial_eval};
use rivet_core::{Result, Tensor};

fn evaluate(p: &Program, x: &Tensor, w: &Tensor) -> Result<Vec<Tensor>> {
    let pair = partial_eval(p, &[false, true], &PartialEvalPolicy::Save)?;
    let mut values = pair.known.run(std::slice::from_ref(w))?;
    let mut args = values.split_off(pair.known_output_count());
    args.push(x.clone());
    pair.unknown.run(&args)
}
```

示例对应上面的单一动态输出。Rust 的两个阶段使用扁平张量列表，残差是已知阶段的输出后缀和未知阶段的输入前缀。对于混合输出可用 `pair.run(inputs)` 按 `OutputMapping` 还原顺序。

## 策略与边界

默认策略 `save` 保存运行阶段所需的已知结果。`policy="recompute"` 对应 Rust 的 `PartialEvalPolicy::Recompute`，仅传递需要的已知输入，在运行阶段重新计算纯表达式。两种策略都会删除无用纯计算。

随机操作、循环检查、分支、checkpoint 和自定义求导区域保留在运行阶段。切分只处理当前 SSA 块，静态展开的 scan 可复用已知计算。直接线性化保留独立的求导规则，并与程序切分共用残差签名校验。
