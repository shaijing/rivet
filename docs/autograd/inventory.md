# Tensor 自动微分入口清单

> 历史资料。本文记录旧实现，目标设计见[自动微分目录](README.md)，新进度见[路线图](../todo.md)。

[分类数据](../../crates/rivet-core/tests/fixtures/autograd_inventory.txt) 是[设计第 4 节](legacy-design.md)的接入计划。当前的[一阶求导与边界保护](recording.md)覆盖 P0a、P0b、[P1 和 P2 的一阶算子](support.md)及[数学与组合运算](math.md)。表中标为原语的操作也要等反向规则、运行时保护和测试交付后才能声明支持。前向 `Tensor.supports` 保留原有语义。

## 读法

每行按空白分隔，依次填写公开范围、计划分类和一个或多个名称。`both` 同时登记 Rust Tensor 和 Python Tensor 的同名入口。`rust`、`exclusive`、`python`、`linalg` 分别单独登记 Rust Tensor、Rust ExclusiveTensor、Python Tensor 和 `rivet.linalg`。名称在各自范围内只能出现一次。

| 分类 | 接入时的要求 |
| --- | --- |
| `primitive` | 在 Rust 原语上记录 VJP 和必要快照。Python 同名方法委托该路径。 |
| `composite` | 由已追踪的内部原语构成。不要在包装层重复记录，逐分支检查内部原语是否支持。 |
| `discrete` | 返回离散值、元数据或无张量结果。此路径不传播切向量或生成梯度边。 |
| `stop` | 独立数据源、只依赖形状的构造，或显式停梯度边界。对导出、标量提取、所有权转移等先要求调用者 detach，禁止静默丢失历史。 |
| `unsupported` | 暂无接入计划或需另定规则。记录开启且任一输入已追踪时应在读写存储前报错。 |

分类粒度是公开名称。实际支持还依赖参数、dtype、布局和阶段。即使入口归为组合，某条分支调用未支持的原语时也必须拒绝。例如 `__getitem__` 区分基础切片和高级索引，后者需单独处理重复索引。Python `sum()` 既支持全轴归约，也支持指定单轴和多轴。PyO3 生成的反向二元运算槽也列入清单。槽存在不保证接受某种操作数。

## 审计重点

以下源文件相对于 [core 的 tensor 目录](../../crates/rivet-core/src/tensor) 和 [PyO3 目录](../../crates/rivet-python/src)。扩展现有规则时需补充相应入口的行为测试。

| 路径 | 必查分支 |
| --- | --- |
| `ops.rs` 的 binary、binary_scalar、unary、reduce_dim、reduce_all | 直接读 storage 再创建结果。按运算类型记录。square 调用 mul(self)，乘法的两条位置边都要保留。broadcast_binary 已调用 broadcast_as，归约一次即可。 |
| `construction.rs`、`convert.rs`、`access.rs` | from_exact_owned_storage、from_parts_checked、with_shared_storage 已丢失部分运算上下文，需由调用处附上历史。copy 复制整个分配，copy_to 只复制逻辑值。检查 cpu_view、weak_storage、原始指针、with_cpu_storage、for_each 和 try_into_exclusive。 |
| `view.rs`、`slice.rs`、`basic.rs`、`index.rs`、`linear.rs` | 使用 layout 或共享存储实现的视图按原逻辑坐标求导。reshape_impl 的视图与复制两条分支、diagonal 的偏移、unfold 的重叠分别检查。 |
| 提前返回同一逻辑句柄 | 覆盖同设备 to_device、同类型 to_dtype、已连续 contiguous、全长 narrow、标量 get、squeeze、同形 reshape、空轴归约、无变化的 roll 和 pad、空输入 affine、elu、powf、cumsum。检查 `no_grad` 下不会泄漏旧历史，未支持运算也不能绕过保护。 |
| 特化 CPU 内核 | `reductions.rs` 的 aggregate_dims 和 scan_dim、`numerics.rs` 的 numeric_unary、numeric_pair 和 normalize_probabilities、`contractions.rs` 的 normalize_features、`linalg.rs` 的 input 和 finish 等直接访问数值。对排序、掩码、计数、量化、空间和频域内核同样在降到 storage 前判断。 |
| 列表、容器、可选输入 | 遍历 cat、stack、stack_padded、pad_sequence、meshgrid、cartesian_grid、einsum、copy_many_to 及存档的每个值。需要测试只有最后一个参数被追踪，另测可选 bias、weight、window、索引中嵌套的 Tensor。 |
| 多输出与惰性返回 | 检查 chunk、split、split_with_sizes、iter_dim、meshgrid，以及 min/max/median/sort/topk 与索引的组合、var_mean、std_mean、unique_with_counts、quantize_dynamic。分别决定每个输出的边，索引和计数不接收梯度。 |
| 独占修改 | 在 ExclusiveTensor 的写入前检查其他 Tensor 实参，例如 axpy 的 x 和 addmm 的两侧矩阵。只检查被写入的接收者会漏掉这些依赖。 |
| Python 入口 | `tensor.rs` 的 tensor_input 会克隆原生句柄或从 NumPy 创建常量，tensor_output 依输入决定返回类型。检查混合输入的 `linalg.rs`、tensor_matmul 的批路径、`tensor/advanced.rs` 的 getitem、标量运算符、`numpy.rs` 与 `dlpack.rs` 导出。Python 的 `py.detach` 只释放解释器锁。 |

## 检查和维护

```bash
cargo test -j 12 -p rivet-core --test autograd_inventory
source .venv/bin/activate
maturin develop -j 12
python -m pytest -q tests/autograd/validation/test_autograd_inventory.py
```

- [Rust 测试](../../crates/rivet-core/tests/autograd/validation/autograd_inventory.rs) 用 syn 遍历 core 的 src，读取显式 impl 中的公开方法、关联函数及 trait 方法，包括引用接收者和 cfg 分支。识别当前生成方法的 unary、pair、reduce_dims 宏，未知的 impl 内宏会使测试失败。新增文件级代码生成、类型别名实现或外部扩展 trait 时需扩展提取器。检查不运行编译器宏展开。
- [Python 测试](../../tests/autograd/validation/test_autograd_inventory.py) 核对已构建扩展的 Tensor 属性、静态方法、运算槽、类型声明与 linalg 导出。更改绑定后需重建扩展，确保测试读取新代码。Python 构造器统一按 `__new__` 登记。
- 新增入口时先写入具体分类，未决定导数语义时用 `unsupported`。删除或重命名入口要同步清理旧记录。现有名称增加重载、改变实现或引入新快捷路径时需要人工复核上表。名称一致性测试无法验证实际反传数值，行为验收见[接口契约](legacy-contract.md)。
