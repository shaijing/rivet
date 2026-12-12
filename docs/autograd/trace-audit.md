# 01.1 追踪与历史审计

> 历史资料。本文记录旧实现，目标设计见[自动微分目录](README.md)，新进度见[路线图](../todo.md)。

以下是 `29a38b4` 的静态审计。路径相对于 `crates/rivet-core/src/`，绑定路径以仓库根目录为准。这里记录基线代码中的依赖和风险，后续支持情况以执行测试为准。复查基线可用 `git grep -nE 'higher_order|layer\.(id|parent)|Node::project|mode::(active|reverse)|detach\(|Tensor::detach|detach_aux|from_saved|save_value|recording\(' 29a38b4 -- crates/rivet-core/src crates/rivet-python/src`。PyO3 的 `py.detach(|| …)` 只释放解释器锁。

## 层数、归属与安全检查

| 位置 | 基线行为 | 修改边界 |
| --- | --- | --- |
| `autograd/mode.rs` 的 `Layer`、`next`、`tracing_tangents` | 身份和父身份各一个 u64，最低位标记前向模式。父层已有父层便拒绝新调用。只检查两个标记会漏掉更远的前向追踪。 | 调用身份须独立于深度，所有祖先的前向需求都须传到记录点。 |
| 同文件的 `reverse`、`local_reverse`、`enter` 与 `GradModeGuard` | `REVERSING` 阻止反传中的重入，反向还要求当前身份等于记录的父身份。内部重放可暂时释放重入保护。 | 重入和过期调用属于安全限制。局部变换要隔离临时槽并在返回、错误或 panic 后恢复线程状态。 |
| `autograd/transform.rs` 的 `check_input`、`project_output`、`Argnums::evaluate_aux` | 只允许直接父层临时输入，返回值另允许本次调用。非选中参数仅保留直接父层历史。常量输出不保留反传根。 | 允许可达祖先，拒绝兄弟、已结束调用和逃逸值。祖先捕获对当前参数可以是常量，同时对外层仍可导。重复实参按形参位置独立建叶。 |
| `tensor/autograd.rs` 的 `temporary_leaf`、`record_inputs` 与 `autograd/graph.rs` 的 `Node::new` | 临时叶无持久槽。记录时只接受同层或直接父子混用，别名构造按最大 id 取层。单独的临时输入不会在这里检测是否已过期。 | 保留跨线程传值能力。不能只凭 id 大小、深度相同或线程本地当前层判断祖先关系。 |
| `autograd/graph.rs` 的 `projection`、`project` | 为可达父层创建投影节点并克隆规则，强制把投影的 parent 清零、outer 设为空。非直接相邻的边投影为 None。 | 这是截断历史的直接原因。投影需保留实际祖先、共享边和重复位置，尤其要覆盖跳过中间层的闭包。 |
| `autograd/mod.rs` 的 `execute_with_plan`、`reject_temporary`，`autograd/query.rs`，`autograd/debug.rs` | 所有输出须同父，父非零时开启反向记录。已有图查询、backward、retain_grad 排除临时值。多种错误共用含两层上限的诊断。 | 分开诊断非法重入、过期上下文和缺少规则。持久梯度槽仍隔离函数变换。 |
| `device.rs`、`tensor/tracking.rs`、`crates/rivet-python/src/tensor/autograd.rs` | Device 只接受 1、2。Tensor 委托 Device，Python 先把 i64 转 usize。 | 阶数零、负数、无规则的 dtype 或设备须保持拒绝。具体算子的可微阶数需要单独核验。 |
| `autograd/inspection.rs`、`autograd/debug.rs` | 图检查导出 layer 与 parent_layer。attach_trace 递归走 outer，run_hooks 校验形状、类型、设备和直接父身份，去掉持久值历史。 | 扩展祖先时复核调试遍历栈深和 hook 返回的跨层依赖，保持错误可恢复。 |

## 保存值、去图与数值内核

`tensor/autograd.rs` 的 snapshot 要求存储由 Rivet 持有。`autograd/graph.rs` 的 SavedTensor 保存 Arc 存储和布局，常量可借用无历史句柄，同布局可共享。输出快照不得反向持有自身。乘积按需要保存对侧操作数，重复输入可共享快照。`autograd/rules/mod.rs` 的 Context 从快照恢复数值，再通过输入位置或输出 outer 恢复历史。局部转置也会要求记录。仅恢复存储不能恢复导数。

下表文件相对于 `autograd/rules/`，覆盖基线的内置规则族。数值内核返回一个新 Tensor 时要追查其调用方是否重新挂边。只保存上一轮种子、直接读 storage 或调用 CPU 内核都需要检查下一次求导对原输入和历史种子的依赖。

| 文件和路径 | 保存值和风险 |
| --- | --- |
| `mod.rs`、`shape.rs`、`arithmetic.rs` 的广播、加减、缩放、乘积与归约 | 保存形状、轴、排列或对侧因子，反向多用 Tensor 运算。加法和恒等路径可能直接传递种子。空积、零系数和未使用输入的常零可以无图，外层仍须能对常量求导。 |
| `unary.rs`、`arithmetic.rs`、`arithmetic/scaled.rs` | 普通 exp 可保存输出，嵌套或极值时保存输入。UnaryRule 重新记录时只保存一个种子，三角函数进一步求导不能重复套二阶公式。幂和除法分母的 Weighted::apply 直接返回 evaluate 的数值，缺少下一层记录。浮点 Tensor 的 Python `x**4` 经 `crates/rivet-python/src/tensor/basic.rs` 的 __pow__ 走 powf。Rust `tensor/basic.rs` 的 powi_scalar 也有 no_grad 后记录完整幂的路径。 |
| `activation.rs`、`activation/softmax.rs` | 掩码和 ReLU 分支选择固定，log 取输入，exp 和普通 softmax 取输出。大种子分支对去图的概率取 log 保存，ScaledSoftmax 只保存一份旧种子。需验证稳定缩放和多次种子求导。 |
| `normalization.rs`、`statistics.rs`、`vector.rs` | 归一化保存输入和可选权重，cast 去图转换后补 Cast 边。Inverse 用归一值与逆标准差快照直接计算。统计和向量规则含专用曲率计算，需继续追查旧种子和原输入的边。 |
| `affine.rs`、`structured.rs` | 按位置保存矩阵、对侧因子或解。Gram 重用同一输入，三角求解通过 Context 读取解的输出边。检查转置和广播混合项。 |
| `extreme.rs`、`mask.rs`、`ordering.rs`、`indexing.rs`、`advanced.rs`、`padding.rs` | 固定选择位、索引、最后写入者、边界映射与几何参数属于分段规则。种子仍可导。排序在散射与插值之间切换，高级索引的 Clear 临时关闭记录复制连续种子，再由调用方记录映射。保留重复位置累积与独占写入检查。 |
| `spatial.rs`、`grid.rs`、`interpolation.rs`、`spectral.rs` | 卷积、网格和 STFT 反向可能需要对侧因子与旧种子。最大池化保存选择依据。FFT 伴随走回原变换。ResizeAdjoint、Columns 直接走 CPU 内核，需检查继续对种子的求导。空帧等恒零路径单独核验。 |

其他去图边界如下。

- `tensor/tracking.rs` 的 untracked_alias 与 `crates/rivet-python/src/tensor.rs` 的构造快捷路径遵守 no_grad。显式 detach、导出前 check_detached、无规则时拒绝记录需保留。`autograd/auxiliary.rs`、`autograd/parameters.rs` 和 `crates/rivet-python/src/autograd/auxiliary.rs` 按现有辅助输出契约去图。主输出独立投影。
- `autograd/precision.rs` 的独立叶和低精度副本有显式去图，MixedRule 通过投影恢复对侧因子。`autograd/scaler.rs` 的更新和 `autograd/check.rs` 的数值探针关闭记录，不能复用于可微更新。
- `autograd/custom.rs` 的 primals 按最大层 id 选父层，依据 higher 标志决定投影或去图。clean 去掉持久历史并检查当前身份。输出重新记录自定义规则，方向线性检查另用去图探针。`crates/rivet-python/src/autograd/custom.rs` 在未启用高阶或无追踪输入时去掉残差历史。克隆包含回调的规则时要核实残差是否仍绑定旧层。
- `autograd/checkpoint.rs` 的前向用去图输入和 no_grad，保存输入、函数、随机记录与精度。反向投影输入，在 local_reverse 内重放 VJP。check_capture 拒绝隐藏的追踪依赖，重放校验输出签名。该限制不能随嵌套上限删除。

## 种子、工作区和释放

| 位置 | 依赖与验收重点 |
| --- | --- |
| `autograd/engine.rs` 的 seed_for、run、traverse | 仅标量隐式生成一。显式种子须匹配形状、类型、设备，持久历史去图，临时种子只允许直接父层。单原语快路与通用计划均需校验。断开的根也校验，重复根先合并。 |
| `autograd/transform/forward.rs` | Linearization 接受顶层计划在新作用域复用，嵌套计划检查原父层。方向仅容许当前临时层或去图的持久输入。每次复制使用计数，最后一次使用后释放切向槽。缺少 Linearized 元数据会报错。局部转置失败或嵌套时逐基收缩，嵌套结果用 stack 保留历史。 |
| `autograd/transform/batched.rs`、`autograd/jacobian.rs` | 空批也验证 pullback 生命周期。普通批量结果直接写对齐缓冲，嵌套用 stack 与 cat。Jacobian 按块构造基，仍逐方向执行。try_hvp_many 对全部带历史的方向调用 detach，会丢失外层方向依赖。标量目标校验和 Hessian 字节预算与阶数无关。 |
| `autograd/parameters.rs`、`autograd/transform/tree.rs`、`crates/rivet-python/src/autograd.rs`、`crates/rivet-python/src/autograd/transforms.rs` | 容器和绑定把参数、方向与种子送入相同内核。检查树顺序、别名及回调异常传回。HVP 对方向的去图风险同时影响绑定和树入口。 |
| `autograd/engine/plan.rs`、`autograd/engine/workspace.rs` | 一次性计划借用节点，PlanCache 用 OnceLock 持有节点和位置映射。每次调用独占梯度槽，线程本地 SPARE 只复用清空后的容量，超过 65536 槽不缓存。DropGuard 在错误和展开时也清空。 |
| `autograd/accumulation.rs`、`tensor/access.rs`、`autograd/engine.rs` 的 commit | 仅无图、连续、同形同类型同设备的浮点贡献可尝试独占复用，带历史时用 Tensor 加法。按 id 锁槽，旧槽保持只读，全部计算成功后再交换。 |
| `autograd/engine/parallel.rs`、`autograd/graph.rs` 的 Drop | 就绪任务安装调用方层、反向保护、记录和异常监测。并行贡献合并后才提交。节点迭代拆除 outer 与普通输入强边。继续用弱引用和深链验证投影、计划、回调残差释放，尤其关注线程切换和失败重试。 |

分层测试应分别命中解析非零高阶值、恒零后再求导、跨过中间层的捕获、种子与方向混合偏导。另保留无关临时值、逃逸 pullback、重入、异常、并行和空批拒绝测试。单个多项式通过无法证明其他规则族已打通。
