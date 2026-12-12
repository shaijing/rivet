# 高级索引和函数式更新的梯度

CPU F32 和 F64 支持以下操作的一阶及二阶求导。Rust 启用 `rivet-core/autograd` 后与 Python 共用[选择和写入规则](../../crates/rivet-core/src/autograd/rules/advanced.rs)。索引和掩码不接收梯度。所有更新均返回新值，原张量和先前读取的梯度快照保持不变。

## 读取

`x.advanced_index(&keys)` 对应 Python 的 `x[key]`。键可以含基本切片、负整数、插入轴、省略号以及整数 Tensor。Python 还可传整数列表、布尔列表和矩形嵌套列表。空列表代表空的整数选择。多个整数数组按广播形状一起取值，连续的高级索引在原位置插入广播轴，分隔的高级索引将广播轴移到最前面。反向按输入逻辑坐标累加所有读取，重复位置不会互相覆盖。

```python
from rivet import Tensor

x = Tensor([1., 2., 3.]).require_grad()
x[[0, 0, 2]].sum().backward()
assert x.grad.numpy().tolist() == [2., 0., 1.]
```

单独使用 U8 掩码时，优先沿用 `mask_select` 的尾轴广播和展平语义。若它不能广播但与输入的前几个轴同形，则选择对应前缀，保留后续维度。布尔列表按 U8 掩码处理。用 `x[mask, ...]` 可明确要求按前缀选取。混合键中的掩码必须匹配所占的连续输入轴，会转换成同一组非零坐标列，再与整数键一起广播。单个 Python 布尔标量仍会报错。

```python
from rivet import Tensor

x = Tensor([[1., 2.], [3., 4.]]).require_grad()
mask = Tensor([1, 0], dtype="uint8")
assert x[mask].detach().numpy().tolist() == [1., 3.]
assert x[mask, ...].detach().numpy().tolist() == [[1., 2.]]
x[mask, [1, 1]].sum().backward()
assert x.grad.numpy().tolist() == [[0., 2.], [0., 0.]]
```

`gather_nd(indexes)` 使用非负整数坐标。若索引形状为 `[..., K]`，输出形状为 `[..., *input.shape[K:]]`。K 为零时每个坐标选择整个输入，坐标组为空时返回空输出。每个切片独立接收种子，重叠部分相加。

## 写入

| Rust 与 Python 操作 | 原值梯度 | 写入值梯度 |
| --- | --- | --- |
| `scatter_nd(indexes, source, add=True)`，Rust 的第三个参数为 `true` | 全部种子 | 用同一组坐标读回各份贡献 |
| `scatter_nd(indexes, source, add=False)`、`select_assign(indexes, source, dim)` | 只保留未覆盖位置 | 重复目标仅最后一次写入接收梯度 |
| `slice_assign(indices, source)` | 选区内为零，选区外保持种子 | 按原切片方向读取，包括负步长 |
| `slice_fill(indices, value)` | 与切片写入相同 | 标量填充值为常量 |

广播的写入值会沿扩展的轴归约回原形状。若同一张量既是原值又是写入值，两条梯度路径的贡献会相加。覆盖位置通过写入零来屏蔽，因此即使对应种子为 NaN，被覆盖的旧值仍接收零。

```rust
use rivet_core::{Device, Result, Tensor};

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, 3.], 2, &Device::Cpu)?.require_grad()?;
    let ids = Tensor::from_slice(&[0i64, 0], [2, 1], &Device::Cpu)?;
    let src = Tensor::from_slice(&[4f64, 5.], 2, &Device::Cpu)?.require_grad()?;
    x.scatter_nd(&ids, &src, false)?.sum_all()?.backward()?;
    assert_eq!(x.grad()?.unwrap().to_vec::<f64>()?, [0., 1.]);
    assert_eq!(src.grad()?.unwrap().to_vec::<f64>()?, [0., 1.]);
    Ok(())
}
```

基本切片只记录布局。高级选择和坐标更新在追踪时每个选中元素保存一个逻辑偏移，不保留输入或索引存储。覆盖模式从最后一次写入逆向标记生效位置，记录时临时使用每个目标元素一位的位图。对这些线性映射的反向再求导时，读与累加散射互为转置，清零操作的转置仍是清零。测试见 [Rust](../../crates/rivet-core/tests/autograd/transforms/autograd_advanced.rs) 与 [Python](../../tests/autograd/transforms/test_autograd_advanced.py)。
