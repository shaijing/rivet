# Rust 结构化 VJP 与 TensorTree

`vjp_structured` 接收一组按位置排列的输入 Tensor，执行一次前向，返回原结构的输出和一个 `StructuredPullback<T>`。每次调用 `apply(&seeds)`，返回与输入位置一一对应的 `Vec<Tensor>`。相同句柄传入两个位置时，两者可以有不同的梯度。没有参与输出计算的输入接收同形零。关于 Python 容器、单输入兼容和直接使用多输出列表的方式，见[多输入与多输出 VJP](vjp.md)。

## 对嵌套结果求导

```rust
use rivet_core::{Device, Result, Tensor, autograd::vjp_structured};

fn main() -> Result<()> {
    let x = Tensor::full(2f64, (), &Device::Cpu)?;
    let y = Tensor::full(3f64, (), &Device::Cpu)?;
    let ((product, terms), pb) = vjp_structured(
        |p| Ok((p[0].mul(&p[1])?, vec![p[0].add(&p[1])?])),
        &[x.clone(), y.clone()],
    )?;
    assert_eq!(product.to_scalar::<f64>()?, 6.);
    assert_eq!(terms[0].to_scalar::<f64>()?, 5.);
    let gradients = pb.apply(&(x.clone(), vec![y.clone()]))?;
    assert_eq!(gradients[0].to_scalar::<f64>()?, 9.);
    assert_eq!(gradients[1].to_scalar::<f64>()?, 7.);
    assert!(pb.apply(&(x, vec![])).is_err());
    Ok(())
}
```

对于输出 `(x*y, vec![x+y])` 和种子 `(a, vec![b])`，两个梯度是 `a*y+b` 和 `a*x+b`。所有叶子在一次多根反传中处理，重复输出会累计各自的种子。种子须与对应叶子的形状、dtype 和设备完全匹配，不能隐式广播。树形或种子错误不会改变可重用的反向函数，也不会向输入的持久梯度槽写入值。最外层调用得到的反向函数可跨线程复用，嵌套调用仍受[追踪层生命周期](higher.md)约束。

## 自定义结构

[TensorTree 协议](../../crates/rivet-core/src/autograd/transform/tree.rs)已为 Tensor、1 到 6 元组、定长数组、`Vec`、`Option` 和 `BTreeMap` 实现。容器可以任意嵌套。类型系统校验固定结构，运行时校验各层向量长度、可选分支与映射键。树中须至少有一个 Tensor 叶子。动态结构不同，即使叶子总数相同也会拒绝。

自定义记录类型可直接实现以下契约。

- `type Spec: Send + Sync` 只保留结构信息，例如容器长度与键。避免保存输出 Tensor 或其历史。
- `flatten(self, leaves)` 按确定的字段顺序移动所有叶子到已有缓冲区尾部，返回该值的结构信息。重复位置必须分别追加。
- `unflatten(spec, leaves)` 从迭代器依次取回本子树的叶子并重建值。这些叶子已按当前追踪层处理。缺少叶子或结构不合法时返回错误。
- `visit_tensors(&self, spec, visit)` 核对结构后，以与 `flatten` 相同的顺序访问借用的种子。不要改变顺序或把相同存储的叶子合并。

`try_vjp_structured` 与 `try_vjp_many` 保留回调本身的错误类型。回调失败得到 `TransformError::Callback`，Rivet 参数和输出校验错误得到 `TransformError::Core`。回调与前向返回的容器在反传时都不必继续存活。

[Rust 回归测试](../../crates/rivet-core/tests/autograd/runtime/autograd_vjp_many.rs)覆盖嵌套结构错配、重复输入与输出、祖先根、非连续种子、广播方向差分、并发复用、失败恢复和释放。
