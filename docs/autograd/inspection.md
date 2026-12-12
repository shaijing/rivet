# 计算图检查和导出

Rust 在 `autograd` feature 下提供 `Tensor::graph()` 和 `autograd::graph(&[Tensor])`。Python 使用 `t.graph()` 或 `rivet.autograd.graph(outputs)`。多根调用保留用户给出的顺序和重复项，只遍历一次共享节点。未追踪的根会报告 `NoGraph`。检查本身不会执行反向传播、调用梯度 hook 或修改梯度槽。

```python
import json
from rivet import Tensor
from rivet.autograd import graph

x = Tensor([1., 2.], dtype="float64").require_grad()
y = x * x
loss = y.sum()
report = graph([loss, y, loss])
assert report.roots[0] == report.roots[2]
mul = next(n for n in report.nodes if n.op == "mul")
assert mul.inputs[0] == mul.inputs[1]
assert mul.snapshot_bytes == 16
assert json.loads(report.to_json())["roots"] == list(report.roots)
assert report.to_dot().startswith("digraph autograd")
```

```rust
use rivet_core::{Device, Result, Tensor, autograd::graph};

fn main() -> Result<()> {
    let x = Tensor::full(2f64, (), &Device::Cpu)?.require_grad()?;
    let y = x.sin()?;
    let report = graph(&[x.clone(), y.clone()])?;
    assert_eq!(report.roots(), &[x.id(), y.id()]);
    drop((x, y));
    assert_eq!(report.nodes().len(), 2);
    Ok(())
}
```

## 描述内容

`Graph` 只持有值类型和独立的元数据。它不持有原始反向节点、张量存储、可变梯度槽或回调。Rust 通过 `roots()`、`nodes()` 读取切片，Python 通过 `roots`、`nodes` 读取元组，JSON 使用同名字段。

| GraphNode 字段 | 含义 |
| --- | --- |
| `id` | 进程内的逻辑标识，Rust 使用 `TensorId::as_u64()` 取得数值 |
| `op` | 被记录的反向原语名。多个公开 API 可能共用同一原语，例如平方采用重复输入边的乘法 |
| `inputs` | 依输入顺序列出父节点标识。重复标识保留，常量位置为 null |
| `layer`、`parent_layer` | 当前追踪层和外层的标识。0 表示普通求值层 |
| `outer` | 对应外层投影节点的标识。无投影时为空 |
| `shape`、`dtype` | 根输出必有这两项。其他节点若在异常定位模式下记录了元数据，也会包含这两项 |
| `snapshot_bytes` | 该节点保存的数据字节数。普通张量快照按底层分配大小计，同节点内同一存储只计一次。高级索引计入保存的偏移数组。自定义规则由实现报告其已知的保存数据大小 |

不同节点可以共享同一存储。不能将各节点的快照字节数相加作为整图唯一内存占用。数值不含布局、操作参数、回调对象、分配器开销与工作区。只保留布局的切片可能报告零快照字节。

`to_json()` 返回 JSON 字符串。`to_dot()` 返回 Graphviz DOT，实线从输入指向消费者并标注输入位置，虚线表示外层投影，每个根位置都有独立的输出标记。将字符串保存为 `graph.dot` 后可用 `dot -Tsvg graph.dot -o graph.svg` 渲染。

[实现](../../crates/rivet-core/src/autograd/inspection.rs)使用迭代遍历。[Rust 测试](../../crates/rivet-core/tests/autograd/compiler/autograd_inspection.rs)覆盖深图、投影和底层存储释放。[Python 测试](../../tests/autograd/compiler/test_autograd_inspection.py)另验证只读属性、并发序列化以及 hook 生命周期。
