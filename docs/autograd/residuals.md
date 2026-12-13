# 线性化残差、符号零与自动重算

[目录](README.md) · [线性 IR](ir.md) · [显式检查点](checkpoint.md) · [部分求值](partial-eval.md)

## 选择保留的系数

设主程序得到输出和系数 `P(x) = (y, r)`，线性程序计算 `L(r, dx)`。自动重算把接口改为 `P′(x) = (y, s)`，在应用线性程序时从保留值 `s` 恢复系数 `r`。恢复过程只依赖主值，正向和转置使用相同的保留值。每个需要重算的节点在一次应用中最多计算一次，安排在首次使用之前。

Python 的 `Program.linearize`、`linearize_ir`、`linearize_cuda`、`jvp`、`vjp` 和 `grad` 接受关键字参数 `policy`。Rust 在对应方法名后加 `_with_policy`。省略策略保留默认行为。

| RematPolicy | 保存策略 |
| --- | --- |
| `SaveAll` | 保存线性规则实际请求的系数，按 SSA 值去重。 |
| `RecomputeAll` | 从所需输入和不可重放的区域结果重建纯运算。 |
| `SaveMatmul` | 额外保留恢复路径上的矩阵乘结果。 |
| `SaveExpensiveOps` | 额外保留矩阵乘、非线性系数运算、归约及索引累加的结果。 |
| `MemoryBudget(n)` | 将额外保留的激活限制在 n 个逻辑字节以内。优先保留矩阵乘、昂贵运算和复用收益高的结果。 |

随机采样、运行时检查和闭合区域按注册的部分求值规则构成重算边界。若直接保留边界结果超出预算，规划器会寻找可保留的下游值，例如随机向量的标量归约。无法满足预算时在规划阶段报错。已有的显式检查点仍使用自身的重放语义。CUDA 的 `pair(..., remat=True)` 仍可另外选择回放整个主程序。

## 读取残差来源

```python
from rivet import Tensor
from rivet.autograd import RematPolicy, Tangent, make_ir

x = Tensor.ones((1024, 1024), dtype="float32")
p = make_ir(lambda t: t.square().exp(), x)
base = p.linearize()
assert [r.source.kind for r in base.residual_schema.saved] == ["input", "output"]
assert base.residual_schema.activation_bytes == 4 * 1024**2

pair = p.linearize(policy=RematPolicy.MemoryBudget(0))
y, push = pair(x)
assert push.residuals[0].same_storage(x)
assert push.residual_schema.activation_bytes == 0
assert push.residual_bytes == 4 * 1024**2
assert push.apply_symbolic(Tangent.Zero) is Tangent.Zero
assert push.transpose().apply_symbolic(Tangent.Zero) == (Tangent.Zero,)
```

```rust
use rivet_core::{Device, Result, Tensor, autograd::*};

fn example() -> Result<()> {
    let x = Tensor::full(2_f64, (), &Device::Cpu)?;
    let p = make_ir(|a| Ok(vec![a[0].square()?.exp()?]), &[TensorSpec::of(&x)])?;
    let pair = p.linearize_with_policy(RematPolicy::RecomputeAll)?;
    let schema = pair.residual_schema();
    assert_eq!(schema.saved()[0].source, ResidualSource::Input(0));
    assert_eq!(schema.activation_bytes(), 0);
    let (_, push) = pair.run(&[x])?;
    assert!(matches!(push.apply_symbolic(&[Tangent::Zero])?.as_slice(), [Tangent::Zero]));
    Ok(())
}
```

`ResidualSchema.saved` 的顺序与实际传给线性程序的残差前缀一致。`recomputed` 记录通过重算恢复的系数，不占用该前缀的位置。部分求值的 `PartialEvalResult` 也提供该描述。单独验证的线性函数没有主程序来源，绑定后 `LinearMap.residual_schema` 可以为 `None`。

- `source.kind` 和 `source.index` 分别说明来源和编号。输入、输出按展平的位置编号，重复输出取首次出现的位置。常量与中间值使用 SSA 值 ID，重算项使用生产操作 ID。
- `value_id` 属于选择策略前的主值系数图。部分求值使用原程序的 ID。`value_type` 给出抽象类型。
- `consumers` 是线性指令序号，包含经重算间接使用该值的指令。转置后按反向指令重算。部分求值时使用未知程序的操作序号。
- `saved_bytes` 统计保留值的逻辑字节。`activation_bytes` 排除输入和常量，计入映射保留的输出。预算不约束输入、临时工作区或设备分配器。`LinearMap.residual_bytes` 按实际底层存储去重，视图可持有更大的分配。
- `cost.compute_flops` 估算一次完整系数恢复的运算量，共享子图只计一次。逐元素运算按每元素一个单位估算，矩阵乘按每输出元素两倍收缩长度估算。当前恢复区域没有跨设备搬运，`transfer_bytes` 为零。

## 符号零与非有限值

`LinearMap.apply_symbolic`、`IrLinearization.jvp_symbolic` 和 `vjp_symbolic` 接受张量和符号标记。浮点槽可传 `Tangent.Zero` 或 `Tangent.Unused`，整数槽传 `Tangent.NoTangent`。类型与形状由对应槽的签名确定。符号零路径不会执行矩阵乘、缩放或区域调用。加法只有一个活动输入时直接转发它。每个方向最多缓存最近一种活动掩码对应的程序。

具体零张量仍然参与 IEEE 运算，即使数值全为零，乘以无穷大或 NaN 仍会产生 NaN。普通稠密接口在返回时将结构零具体化。冻结接口的 `linear_ir` 和 `transpose_ir` 展示逻辑系数上的线性证明，执行时的重算指令可通过 `linear.pliron_ir()` 和 `transposed.pliron_ir()` 查看。
