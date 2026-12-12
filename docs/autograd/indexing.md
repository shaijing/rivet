# 切片、索引和重叠窗口的梯度

CPU F32 与 F64 可通过以下操作求导。Rust 启用 `rivet-core/autograd`，Python 使用相同的 [Rust 反向规则](../../crates/rivet-core/src/autograd/rules/indexing.rs)。

| Rust | Python | 梯度如何回到输入 |
| --- | --- | --- |
| `narrow`、`get`、`get_on_dim` | `x.narrow(...)`、`x[i]`、`x.get_on_dim(...)` | 将选中坐标的梯度放回原位置，其他位置为零。 |
| `slice(&[TensorIndex])` | 基础 `x[...]` | 支持整数、正负步长、`None`、省略号。反向时先还原反转的轴，再按逻辑坐标散射。 |
| `diagonal(offset, dim1, dim2)` | `x.diagonal(offset, dim1, dim2)` | 沿指定轴对和偏移还原末轴上的对角线。超出矩阵范围的空对角线产生全零梯度。 |
| `index_select`、`gather` | `x.index_select(ids, dim)`、`x.gather(ids, dim)` | 根据整数索引执行散射累加。重复索引的各份贡献相加，索引本身没有梯度。 |
| `scatter_add`、`index_add` | `x.scatter_add(ids, source, dim)`、`x.index_add(ids, source, dim)` | 原张量接收全部种子。写入张量分别用 gather 或 index_select 取回每一份贡献。 |
| `scatter` | `x.scatter(ids, source, dim)` | 原张量仅接收未写入位置的梯度，写入张量每个目标位置仅最后一次写入接收梯度。 |
| `slice_scatter`、`slice_scatter0` | `x.slice_scatter(source, dim, start)`、`x.slice_scatter0(source, start)` | 原张量接收区间外的梯度，写入张量接收区间内的梯度并还原广播。 |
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

基础切片与数组高级索引有单独的入口。单轴整数选择可用 `index_select` 或 `gather`。另支持 [flip、diag、trace、take 和 embedding](math.md)。

## 加法与覆盖

这些操作均返回新张量，保留原输入。整数索引允许 U8、U32、I16、I32 和 I64，负值和越界值报错。`scatter` 和 `scatter_add` 要求索引与写入张量同形，非索引轴的长度须与目标一致。`index_add` 使用一维索引向量，按给定轴添加整个切片。只有写入张量需要梯度时，加法操作才保存索引快照。

对于覆盖写入，按写入张量的逻辑行主序决定每个目标位置的最终来源。转置或广播产生的物理步幅不会改变顺序。重复写入采用 U8 掩码筛选，旧来源即使遇到非有限种子也收到零。原张量和写入张量若共享叶子，梯度贡献会累加。

```python
from rivet import Tensor

x = Tensor([1., 2., 3.], dtype="float64").require_grad()
s = Tensor([5., 3., 4.], dtype=x.dtype).require_grad()
ids = Tensor([2, 1, 2], dtype="int64")
seed = Tensor([7., 11., 13.], dtype=x.dtype)
x.scatter(ids, s, 0).backward(seed)
assert x.grad.numpy().tolist() == [7., 0., 0.]
assert s.grad.numpy().tolist() == [0., 11., 13.]
x.zero_grad()
s.zero_grad()
x.scatter_add(ids, s, 0).backward(seed)
assert x.grad.numpy().tolist() == [7., 11., 13.]
assert s.grad.numpy().tolist() == [13., 11., 13.]
```

`slice_scatter0` 等价于将 `slice_scatter` 的维度设为 0。写入张量的轴从右侧对齐，允许在写入轴以外广播。若缺少写入轴，写入长度为 1。因此向形状为 `[3, 4]` 的张量调用 `slice_scatter0`，传入长度为 4 的向量时替换一行，传入标量时填满一行。标量参数的梯度为该行种子之和。起点须非负，替换区间不得越界。

[Python 数值测试](../../tests/autograd/operators/test_autograd_scatter.py)用 F64 中心差分验证一阶、二阶和种子方向。PyTorch 和 JAX 对照在重复覆盖时使用按序的单次写入，以固定最终来源。[Rust 测试](../../crates/rivet-core/tests/autograd/operators/autograd_scatter.rs)还检查了索引快照释放、非连续布局和有重叠的输入视图。

## 二阶伴随

对逻辑选择矩阵 S，内层返回 Sᵀg。对 g 求导会重新执行 S，按原位置读取外层方向，不对索引求导。切片使用父张量的逻辑连续坐标，外层方向先整理为连续视图并保留起始偏移。负步长的翻转单独反传。重复 gather 在内层累加，在外层重复读取。重叠 unfold 的散射再求导得到相同窗口参数的 unfold。
