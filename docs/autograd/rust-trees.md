# Rust 参数树

静态容器实现 [TensorTree 协议](vjp-tree.md)。对于带静态字段的异构模型，`Tree` 可表示 Tensor 叶子、元组、列表、按插入顺序排列的键值对和 `Config` 配置。配置可为布尔、整数、浮点、文本或空值。

`tree_flatten` 按深度优先顺序移动叶子，返回叶子数组和 `TreeSpec`。路径从 `$` 开始，别名数组记录同一 TensorId 第一次出现的位置。重建时按位置消费叶子，同一原始句柄作为两个参数会产生两份独立偏导。若需要共享权重的总导数，可在回调内重复使用同一叶子，或按别名位置累加返回值。结构描述本身不持有 Tensor。

```rust
use rivet_core::{Device, Result, Tensor, autograd::{Config, Tree, grad_tree, tree_flatten}};
fn main() -> Result<()> {
    let x = Tensor::full(2f64, (), &Device::Cpu)?;
    let params = Tree::Tuple(vec![
        Tree::Leaf(x.clone()), Tree::Leaf(x), Tree::Static(Config::Bool(true)),
    ]);
    let (xs, spec) = tree_flatten(params);
    assert_eq!(spec.aliases(), [0, 0]);
    assert_eq!(spec.paths(), ["$[0]", "$[1]"]);
    let gradient = grad_tree(|tree| {
        let Tree::Tuple(fields) = tree else { unreachable!() };
        let (Tree::Leaf(a), Tree::Leaf(b)) = (&fields[0], &fields[1]) else { unreachable!() };
        a.square()?.mul(b)
    }, spec.unflatten(&xs)?)?;
    let (g, _) = tree_flatten(gradient);
    assert_eq!(g[0].to_scalar::<f64>()?, 8.);
    assert_eq!(g[1].to_scalar::<f64>()?, 4.);
    Ok(())
}
```

`value_and_grad_tree`、`grad_tree`、`hvp_tree` 按输入树返回结果。未使用的浮点叶子补零，静态字段在导数树中为 `Config::None`。`linearize_tree` 与 `jvp_tree` 按输出结构组织方向结果，`vjp_tree` 将输出种子树映射回输入。`TreePullback` 也能按块应用带批轴的种子。`jacrev_tree` 和 `jacfwd_tree` 把每个输出叶子替换为对应的输入导数树。`hessian_tree` 将每个输出叶子替换为两层输入结构，块轴按输出、第一输入、第二输入排列。

Rust 键值对按顺序匹配。方向或种子在配置位置可以填空，也可以重复相同配置。透过 `DetachAux` 返回辅助树时保留配置并切断 Tensor 历史。Python 端约定见[参数树](parameter-trees.md)。

## 注册 Rust 结构体

`register_pytree_node::<T>(flatten, unflatten)` 在进程内按 TypeId 登记一对线程安全函数。flatten 接收 &T，返回有序子树与 Config。unflatten 接收 &Config 和子树切片，返回 T。用 `Tree::from_custom(&p)?` 转为参数树，运算中用 `t.to_custom::<T>()?` 还原，最后可调用 `unregister_pytree_node::<T>()?`。已有树保留原注册身份。新注册产生的新节点不会被旧的结构规格接受。普通 TensorTree 实现也仍可使用。完整例子见 [Pair 测试](../../crates/rivet-core/tests/autograd/transforms/autograd_registered_trees.rs)。
