# 原语查询与线性映射

Rust 使用 `rivet_core::autograd`，Python 使用 `rivet.autograd`。注册项由名字、注册表分配的身份、递增版本号和一个固定签名的纯 Program 组成。解析扩展时把分解内联到当前轨迹。跨表身份和旧版本都会报错，已经生成的程序仍可使用。

## 用分解注册二次函数

以下示例只定义主值。方向全为 1 时导数为 12，反向种子为 2 时梯度为 [10, 14]。

```python
from rivet import Tensor
from rivet.autograd import PrimitiveRegistry, TensorSpec, make_ir

x = Tensor([2., 3.], dtype="float64")
r = PrimitiveRegistry()
op = r.register("quadratic", 1, make_ir(lambda t: (t.square() + t).sum(), x))
answer = r.query(op, [TensorSpec.of(x)], "linearize")
assert answer.supported, answer.restriction
program = make_ir(lambda t: r.resolve(op)(t), x)
y, push = program.linearize()(x)
assert y.item() == 18 and push(x.ones_like()).item() == 12
pull = push.transpose()
assert pull(Tensor(2., dtype="float64"))[0].numpy().tolist() == [10, 14]
```

```rust
use rivet_core::{Device, Result, Tensor};
use rivet_core::autograd::{PrimitiveRegistry, PrimitiveTransform, TensorSpec, make_ir};

fn quadratic() -> Result<()> {
    let x = Tensor::from_vec(vec![2_f64, 3.], 2, &Device::Cpu)?;
    let specs = [TensorSpec::of(&x)];
    let mut r = PrimitiveRegistry::new();
    let p = make_ir(|t| Ok(vec![t[0].square()?.add(&t[0])?.sum_all()?]), &specs)?;
    let id = r.register("quadratic", 1, p)?;
    let cap = r.query(&id, &specs, PrimitiveTransform::Linearize)?;
    assert!(cap.supported(), "{:?}", cap.restriction);
    let p = make_ir(|t| r.resolve(&id)?.replay(t), &specs)?;
    let (y, push) = p.linearize()?.run(&[x])?;
    assert_eq!(y[0].to_scalar::<f64>()?, 18.);
    let pull = push.transpose()?;
    let g = pull.apply(&[Tensor::full(2_f64, (), &Device::Cpu)?])?;
    assert_eq!(g[0].to_vec::<f64>()?, vec![10., 14.]);
    Ok(())
}
```

## 查询范围

`query` 接受内建 Primitive 或扩展 PrimitiveId 以及展平的 TensorSpec 列表。结果中的 outputs 始终描述主值，restriction 给出不支持的原因。infer 和 execute 检查形状、设备、类型与静态属性，不检查实际数据的数值域。linearize、jvp、vjp、grad 会实际构造对应程序。vmap 探测长度为 2 的首轴批量，compile 会调用本机编译器。

input_tangents 按输入顺序返回 active、zero、unused、no_tangent 或 unknown。zero 表示路径被 stop_gradient 或零次幂截断，unused 表示没有到输出的路径。整数位置没有切空间。无效签名无法推断浮点活性时返回 unknown。变换失败单独报告，不能当作零导数。

## 线性化和所有权

- CPU F32/F64 支持逐元素加减乘除、取负、幂、sin、cos、exp、log、sqrt、tanh、sigmoid、sum、mean、广播、reshape、permute 和两侧矩阵乘法。向量先升为行或列，方向的批轴显式广播，转置时先归约再恢复向量形状。
- Expr 支持 `index_select(indexes, dim)`、`gather(indexes, dim)`、`index_add(indexes, source, dim)` 和 `scatter_add(indexes, source, dim)`。固定整数索引在构造时检查。Rust 用 IndexAction::new 和 transpose，Python 可用 Primitive 的 shape、indexes、dim 和 zero_base 参数指定完整形状与零底散射。重复位置累加。原生编译暂未支持固定索引。
- eager 的 linearize 结果经 verified() 冻结，Program.linearize() 可在多个求值点运行。映射的 apply 复用只读残差，每次执行拥有独立工作区。apply_once 消费当前句柄，Python 对同一对象的所有别名同时失效。独立创建的转置仍可使用。Rust 的 residual_bytes() 和 Python 的 residual_bytes 统计动态残差保留的底层存储字节，按存储身份去重，包含视图未覆盖的区域。静态索引、程序元数据和临时工作区另计。
- 程序预计算浮点系数，在极端值可能先于乘种子出现上溢或下溢。张量指数幂的零底数偏导仍有数值域限制。边界值与专用数值内核的对照归入路线图 07.6。
