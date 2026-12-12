# 切片、索引和重叠窗口的梯度

CPU F32 与 F64 可通过以下操作求导。Rust 启用 `rivet-core/autograd`，Python 使用相同的 [Rust 反向规则](../crates/rivet-core/src/autograd/rules/indexing.rs)。

| Rust | Python | 梯度如何回到输入 |
| --- | --- | --- |
| `narrow`、`get`、`get_on_dim` | `x.narrow(...)`、`x[i]`、`x.get_on_dim(...)` | 将选中坐标的梯度放回原位置，其他位置为零。 |
| `slice(&[TensorIndex])` | 基础 `x[...]` | 支持整数、正负步长、`None`、省略号。反向时先还原反转的轴，再按逻辑坐标散射。 |
| `diagonal(offset, dim1, dim2)` | `x.diagonal(offset, dim1, dim2)` | 沿指定轴对和偏移还原末轴上的对角线。超出矩阵范围的空对角线产生全零梯度。 |
| `index_select`、`gather` | `x.index_select(ids, dim)`、`x.gather(ids, dim)` | 根据整数索引执行散射累加。重复索引的各份贡献相加，索引本身没有梯度。 |
| `unfold` | `x.unfold(dim, size, step)` | 用 fold 累加窗口内的梯度。未覆盖的间隔为零。 |

## 视图的坐标

每一步都按直接输入的逻辑形状还原梯度。这样，即使输入是转置、裁剪或广播得到的视图，计算也不会把底层分配中的物理偏移误当作输入坐标。基础切片和对角线只保存位置计划。负步长前向会复制选中元素。非空的 `gather` 和 `index_select` 保存索引的只读快照。

```python
from rivet import Tensor

x = Tensor.ones((2, 4), dtype="float64").require_grad()
y = x[:, ::-2]
y.backward(Tensor([[1., 2.], [3., 4.]], dtype="float64"))
assert x.grad.numpy().tolist() == [[0., 2., 0., 1.], [0., 4., 0., 3.]]
```

## 重复贡献

一维索引向量会在其余轴上共享。`gather` 允许非索引轴只选取输入的前缀，此时未访问的其余位置也为零。两种操作都使用同一个散射累加内核。公开的 `scatter_add` 仍要求非索引轴长度相同。

```rust
use rivet_core::{DType, Device, Result, Tensor};

fn main() -> Result<()> {
    let x = Tensor::ones(3, DType::F32, &Device::Cpu)?.require_grad()?;
    let ids = Tensor::from_slice(&[2i64, 0, 2], 3, &Device::Cpu)?;
    x.index_select(&ids, 0)?.sum_all()?.backward()?;
    assert_eq!(x.grad()?.expect("leaf").to_vec::<f32>()?, [1., 0., 2.]);
    x.zero_grad()?;
    x.unfold(0, 2, 1)?.sum_all()?.backward()?;
    assert_eq!(x.grad()?.expect("leaf").to_vec::<f32>()?, [1., 2., 1.]);
    Ok(())
}
```

基础切片与数组高级索引有单独的入口。使用 Tensor 作为 `x[ids]` 的键时，高级索引仍会拒绝追踪。对单轴整数选择，请使用 `index_select` 或 `gather`。另支持 [flip、diag、trace、take 和 embedding](autograd-math.md)。独立的 fold 仍未接入。

## 二阶伴随

对逻辑选择矩阵 S，内层返回 Sᵀg。对 g 求导会重新执行 S，按原位置读取外层方向，不对索引求导。切片使用父张量的逻辑连续坐标，外层方向先整理为连续视图并保留起始偏移。负步长的翻转单独反传。重复 gather 在内层累加，在外层重复读取。重叠 unfold 的散射再求导得到相同窗口参数的 unfold。
