# Rivet 可微分编译器设计

**状态**　M0 至 M7 已接入，静态 CPU 程序可以冻结并独立解释执行。下节列出可运行的接口与验证范围。直接线性化与转置通过显式入口提供。make_ir 已直接构造 Pliron，区域可随主函数导出，外部编译器集成仍属后续设计。

[自动微分目录](README.md) · [线性 IR 与验证器](ir.md) · [执行与资源管理](execution.md) · [公开契约](contract.md)

## M0–M7 实现与复现

[rivet_core::ir::portable](../../crates/rivet-core/src/ir/portable/mod.rs) 固定使用 Pliron 0.20.0。[追踪和冻结入口](../../crates/rivet-core/src/ir/staging.rs) 连接现有追踪程序和独立 IR。Rust 调用 `Program::pliron_ir(false)` 导出原始文本，传入 `true` 在导出前执行公共子表达式消除。Python 通过 PyO3 委托同一入口。

~~~python
from rivet import Tensor
from rivet.autograd import TensorSpec, make_ir

program = make_ir(lambda x: x * x + (x * x).sin(), TensorSpec((2,), dtype="float32"))
assert program.pliron_ir().count("rivet.mul") == 2
assert program.pliron_ir(cse=True).count("rivet.mul") == 1

frozen = program.freeze(cse=True)
del program
x = Tensor([1.0, 2.0], dtype="float32")
print(frozen(x).numpy())
~~~

- 单个静态 CPU 函数复用 Pliron 的 builtin.func 和入口块。自定义 rivet.tensor 包含 F32/F64 元素类型和维度，支持标量和零长度维。支持捕获张量常量、标量字面量、add、mul、sin、cos、sum、broadcast、reshape、matmul 和多值 return。add 和 mul 支持隐式广播。未覆盖的操作会报告指令位置和原因。
- 每次追踪或改写结束后验证 Pliron SSA、支配和操作接口。CSE 只合并同操作、同顺序操作数的四种纯操作，使用 Pliron 的使用链替换与删除接口。Passes 依据改写状态使旧分析失效，导出前重新验证。
- 每次导出独立创建并释放 Context。原始值句柄限制在构造函数内，无法通过公开接口传入外部 Context 的值。跨追踪引用在现有 Expr 边界拒绝。测试在新 Context 解析并验证生成的文本，检查重复返回与使用次数、错误类型、失败后原程序可用和并发导出。文本用于诊断和内部往返测试。公开冻结入口读取经过验证的 Pliron 操作。

### M1–M1.5 冻结与参考执行

Rust 使用 `Program::freeze(cse)`，返回 [FrozenProgram](../../crates/rivet-core/src/ir/staging/frozen.rs)。Python 使用 `program.freeze(cse=False)`，保留参数树和输出树。可查询输入输出规格、冻结后指令数，重复执行或跨线程调用。Rust 调用 `frozen.run(&inputs)`，Python 调用 `frozen(*inputs)`。

冻结器遍历 Pliron 的入口块、操作数与返回值，从 SSA 使用关系重新编号。sum 的归约轴和 keepdim 编码为属性，reshape 与 broadcast 的目标形状由结果类型提供。捕获张量按逻辑顺序复制浮点位模式，标量字面量保留 F64 原始位模式及其结果 dtype。常量内联会增加大模型的导出开销。

M1.5 从 Pliron 的 def-use 链计算最后使用位置，生成只读签名、常量池和执行计划。Rust 的 `source_indices()` 与 Python 的 `source_indices` 属性返回执行顺序对应的原始指令编号，从零开始。CSE 合并相同表达式时保留首个定义的编号。当前来源粒度为追踪指令，未记录用户源码行号。

[独立解释器](../../crates/rivet-core/src/ir/staging/frozen/interpreter.rs) 逐条调用 Tensor 运算。冻结阶段复用 Primitive.infer 检查规格；运行时只读快照，每次调用独立持有执行槽。释放槽位只释放本次调用的句柄，保留输出引用及自动微分边。测试中，含共享中间值和重复输出的 128 层 sin 链只需两个执行槽。

### M2 单块 Tensor Dialect 覆盖范围

以 [Primitive 清单](../../crates/rivet-core/src/ir/primitive.rs) 为准。属性编码器穷举匹配 36 个变体，其中 33 个由 M2 支持静态 CPU F32/F64 的单块冻结。M5 补齐了 Remat、Branch 和 Custom 的嵌套区域。这里的覆盖范围是现有追踪原语，Tensor 上的复合 API 需先降为这些操作。

| 变体 | 属性、推断与执行 | 可观察效果 |
| --- | --- | --- |
| Constant、Scalar | 逻辑元素位模式及结果类型，标量保留原始 F64 位模式 | 无 |
| Add、Sub、Mul、Div、Pow、Atan2、Hypot、Less | 尾轴广播；Less 输出与输入同浮点类型的掩码并断开梯度 | 无 |
| Matmul | 向量提升、矩阵收缩与批维广播 | 无 |
| Neg、Sin、Cos、Exp、Log、Tanh、Sqrt、Sigmoid、Powf、Special | 同形计算；Powf 保存指数位模式，Special 保存函数名、阶数或静态实参 | 无 |
| Sum、Mean | 保存轴及 keepdim，复用空轴、空归约和重复轴校验 | 无 |
| Reshape、Permute、Broadcast、Cast、StopGradient | 目标形状与 dtype 来自结果类型；排列保留轴顺序；StopGradient 返回分离的值 | 无 |
| Index、IndexedAdd | 保存完整形状、索引形状、整数类型、逻辑值、轴、选择和转置方向及 placement；恢复时检查范围，重复索引按加法累积 | 无 |
| Random | 保存分布、key 和批轴数量，按原有子流规则在调用时抽样 | 保留每次抽样的位置、key 和 batch_rank |
| LoopIndex、LoopGuard | 检查循环边界可精确表示及最大步数；不涉及区域构造 | 即使结果未使用也顺序执行检查 |

[属性编解码](../../crates/rivet-core/src/ir/staging/attributes.rs) 保留静态参数。冻结时对解码后的原语调用 Primitive.infer，校验每个 SSA 结果和函数签名。执行计划使用独立操作码。Rust 的 `FrozenProgram::effects()` 和 Python 的 `frozen.effects` 按原指令位置返回效果，CSE 不合并随机抽样和循环检查。

[差分测试](../../crates/rivet-core/src/ir/staging/parity.rs) 在新 Context 解析文本，核对冻结结果与原程序的规格、数值、效果及错误。覆盖全部 Special 变体、五种整数索引类型、非连续索引、重复坐标、带批轴抽样、无效载荷及失败后重试。M3 负责在 Pliron 上生成线性化与转置程序。

~~~bash
cargo test --locked -j 12 -p rivet-core --lib ir::staging
.venv/bin/python -m pytest -q tests/autograd/compiler/test_autograd_ir.py -k pliron
~~~

### M3 直接线性化、转置和降级

Rust 的 `Program::linearize_ir()` 和 Python 的 `program.linearize_ir()` 都返回 `IrLinearization`。支持静态 CPU F32/F64 程序。现有 `Program.linearize()`、`Program.jvp()`、`Program.vjp()` 和 `Program.grad()` 共用同一套线性化与转置规则。区域程序的转置与限制见 M5。

~~~python
from rivet import Tensor
from rivet.autograd import TensorSpec, make_ir

def f(x):
    a = x * x
    return (a + a.sin()).sum()

program = make_ir(f, TensorSpec((3,), dtype="float64"))
pair = program.linearize_ir()
x = Tensor([0.25, 0.5, 0.75], dtype="float64")
v = Tensor([1., 0., -1.], dtype="float64")
w = Tensor(1., dtype="float64")
y, dy = pair.jvp((x,), (v,))
(dx,) = pair.vjp((x,), w)
(gradient,) = pair.grad(x)

# 多次使用同一求值点时，只需执行一次主值程序。
y, residuals = pair.run(x)
dy = pair.linear(residuals, (v,))
(dx,) = pair.transposed(residuals, w)
assert pair.residual_count == 2
print(pair.linear_ir, pair.transpose_ir)
~~~

Rust 的 `pair.run(&xs)` 返回主值列表及残差列表。调用 `pair.linear().run(...)` 和 `pair.transposed().run(...)` 时，按顺序将残差与方向或余切拼接成一个 Tensor 切片。Python 绑定保留输入和输出树，位置参数对应元组。grad 要求单个零维输出。

- [直接线性化](../../crates/rivet-core/src/ir/linear/build.rs) 读取 Pliron 定义序号，先从输出逆向标记需要求导的路径，再从输入正向传播活动性。常量、抽样、比较、stop_gradient 和零次幂截断方向。主值保留随机与检查操作的执行顺序。只为活动操作数生成系数，按主值定义复用残差槽，缺失方向在返回处生成零。
- [类型化构造](../../crates/rivet-core/src/ir/portable/linear/mod.rs) 用私有所有者编号和 Pliron Value 区分残差和方向。构造时检查形状、元素类型、索引及收缩维。外部线性函数通过 `Function::verify_linear` 提供残差前缀规格并逐操作复验。跨函数引用、方向乘方向、常量加方向和错误种子都需拒绝。
- [转置与降级](../../crates/rivet-core/src/ir/portable/linear/transform.rs) 逆序遍历 Pliron 操作，累加重复返回和共享边的贡献。矩阵乘法显式提升向量并扩展方向批轴，转置时归约广播轴。固定 gather 与 scatter-add 互为伴随。降级后的三份 Tensor 函数分别冻结，执行期间无需持有原始 Context。
- Rust 测试对照公开 JVP/VJP/grad、伴随内积和双转置，覆盖向量、非方阵、空批、重复索引和广播。[Python 测试](../../tests/autograd/compiler/test_linear_dialect.py) 另查解析梯度、线性叠加、嵌套参数树、并发和失败后重试。

~~~bash
cargo test --locked -j 12 -p rivet-core --lib ir::portable
cargo test --locked -j 12 -p rivet-core --lib ir::staging::differentiate
maturin develop -j 12
.venv/bin/python -m pytest -q tests/autograd/compiler/test_linear_dialect.py
~~~

### M4 直接追踪与公开门面

Rust 的 `make_ir`、`try_make_ir`、`eval_shape` 和 Python 的 `make_ir` 共用[直接追踪入口](../../crates/rivet-core/src/ir/mod.rs)。每次调用拥有独立的 [Trace](../../crates/rivet-core/src/ir/staging/trace.rs)。Expr 只持有弱引用、定义编号、追踪身份与规格。每次 bind 先校验归属和抽象规格，再将操作插入 Pliron 入口块。回调结束时根据实际返回值推断函数签名并验证，失败或异常退出会恢复外层追踪。

- 嵌套 grad_wrt、linearize_expr 和 linear_transpose_expr 从活跃块读取只读前缀。读取不插入 return，后续定义编号继续递增。
- 捕获常量、索引以及包含这些捕获或非 CPU 张量的区域使用 `rivet.bound` 引用调用内绑定表。这样可保留原有设备、别名和非连续视图，追踪大广播常量时无需展开数据。公开文本和独立冻结会复制可移植的常量与索引，并拒绝非 CPU 规格。
- Program 通过 Arc 共享不可变程序体。直接追踪在返回前发布执行快照。变换结果也在发布时生成执行计划。所有运行使用同一槽位解释器，各调用分别读取当前梯度记录模式。
- `instructions()` 首次查询时构造只读描述，`outputs()` 返回冻结定义中的结果编号。无捕获的普通 CPU 程序调用 `freeze(false)` 可直接共享快照。请求 CSE 或便携常量副本时创建独立导出。

验收覆盖重复输入与返回、参数树、跨追踪拒绝、追踪前缀读取、常量存储身份、共享快照在 no_grad 与正常模式间切换及反向梯度累积。

~~~bash
cargo test --locked -j 12 -p rivet-core --lib ir::staging::trace
cargo test --locked -j 12 -p rivet-core --test autograd_ir --test autograd_expr_transforms --test autograd_mode --test autograd_symbolic_tree
.venv/bin/python -m pytest -q tests/autograd/compiler/test_autograd_ir.py tests/autograd/runtime/test_autograd_training_modes.py
~~~

### M5 高级变换与状态

[区域定义](../../crates/rivet-core/src/ir/portable/regions.rs) 使用 Pliron 的隔离单块区域。每个区域只引用块参数和局部定义。构造及读取均检查参数、返回类型、分支数量和选择器批轴。导出文本可在独立 Context 中解析。冻结后，分支、重算及自定义导数只保留子执行计划，执行无需源 Program。

- 标量 cond 和 switch 只执行选中的分支。映射选择器按批计算各分支再逐位置选择。有界 while 和动态 for 沿用条件区域展开，保留循环索引与步数检查。循环上限会影响 IR 大小。
- vmap 在每一层分别处理随机策略。共享参数区域中的随机操作也受 error、same、different 约束。checkpoint 重算复用显式 key。效果路径交替记录指令位置与区域编号，列出可能执行的效果。优化保留重复随机操作和无用结果上的循环检查。
- 所有程序使用 linear 方言。区域、设备索引和一阶限制可以通过 linear.call 引用已检查的局部规则。linear_ir 和 transpose_ir 展示降级前的线性程序。仅一阶 custom_vjp 支持反向求导，前向线性化与高阶求导仍会报错。
- [状态接口](../../crates/rivet-core/src/ir/staging/frozen.rs) 将最后 N 个输入与输出绑定为状态，要求非空且规格一致。Rust 使用 frozen.with_state(&initial) 和 run(&inputs)。Python 使用最后一个参数作为状态树，要求返回二元组，状态叶子路径与顺序一致。运行成功后整体替换状态句柄。失败保留上一次提交的状态。状态保留张量的梯度历史和存储别名，事务范围仅包含句柄替换。

~~~python
from rivet import Tensor
from rivet.autograd import make_ir

x = Tensor(2.0)
initial = Tensor(0.0)
program = make_ir(lambda x, total: (x.square(), total + x), x, initial)
run = program.freeze().with_state(initial)
assert run(x).item() == 4
assert run.state.item() == 2
~~~

验收用例见 [Rust 往返与反向测试](../../crates/rivet-core/src/ir/staging/parity.rs) 和 [Python 变换组合与提交测试](../../tests/autograd/compiler/test_ir_regions.py)。

### M6 Native JIT 与 CUDA

[后端注册表](../../crates/rivet-core/src/ir/backend.rs) 默认注册 interpreter 和 native。启用 nvidia-cuda 时同时注册 cuda。编译器和目标分开选择，CPU 使用 BackendTarget::Cpu，CUDA 使用 BackendTarget::Cuda(device)。同一个冻结程序可以在多个目标上编译。可直接调用 frozen.compile() 或 frozen.compile_cuda(device)，需要跨程序复用时使用同一个注册表。

~~~python
from rivet import Tensor
from rivet.autograd import BackendRegistry, make_ir

x = Tensor([1., 2.], dtype="float64")
p = make_ir(lambda t: (t.square() + t.square().sin()).sum(), x)
registry = BackendRegistry(capacity=16)
gradient = p.grad().freeze(cse=True)
assert registry.capabilities(gradient)["native"] is None
run = registry.compile("native", gradient)
(dx,) = run(x)
~~~

- 冻结契约保留稳定定义编号和独立的解释器槽位。后端可以用 frozen.pliron_ir() 检查程序。Program.compile、Program.compile_cuda 及现有 JIT 通过冻结入口编译。代码生成从冻结定义恢复独立 Pliron 函数，复用已发布的执行快照。
- capabilities 对指定程序和目标逐个检查后端，返回编译器名称到拒绝原因的映射。None 表示通过静态检查。check 单独检查指定编译器。实际编译还需要可用的 clang 或 CUDA 工具链。Native 和 CUDA 均拒绝尚未降级的动态分支与循环检查。CUDA 还拒绝随机抽样。调用方显式选择其他后端，不会自动迁移输入。
- Rust 注册 Arc<dyn CompilerBackend>。Python 使用 register(name, compiler, version)，插件实现 check(frozen, device) 和 compile(frozen, device)。前者成功返回 None，失败抛异常。后者返回 FrozenProgram、CompiledProgram 或 CudaProgram。插件接收按叶子展平的元组签名，注册表校验输出签名和目标，PyO3 在每次取回可执行对象时恢复当前调用者的树结构。改变插件规则或选项需要改变版本。
- 注册表有独立的进程内 LRU，默认容量 32，容量 0 禁用结果保留。键覆盖编译器 ID、版本、完整冻结定义和 CUDA 设备与流。fingerprint 用于快速筛选，命中还需比较结构，包含常量位模式、形状、dtype、索引和嵌套区域。该摘要仅用于当前进程。现有 jit 仍按输入规格与静态参数缓存追踪结果。同键并发构建合并，失败后可重试，同线程递归请求报错。clear_cache 不影响已返回的句柄。
- CUDA 根据 Pliron 使用链预生成槽位和最后使用位置。可执行对象绑定创建它的流。跨流调用前显式使用 copy_to。donation 继续检查独占性、梯度记录与调度安全。主值、线性和转置快照都可以单独编译，运行时残差由调用方传入。

验收见 [Rust 并发特化](../../crates/rivet-core/tests/autograd_jit.rs)、[Python 注册表](../../tests/autograd/compiler/test_backend_registry.py) 和 [CUDA 设备测试](../../tests/cuda/test_cuda_program.py)。

### M7 清退旧 IR

- [冻结定义](../../crates/rivet-core/src/ir/portable/plan.rs) 从已验证的 Pliron 块读取操作、使用链和返回值。Rivet 绑定设备规格、常量及区域。删除 ProgramBody、手工指令构造器和旧解释器入口。公开 Instruction 只在检查时按需生成，JIT、CUDA 和程序变换均无需访问该缓存。
- [Tensor 变换](../../crates/rivet-core/src/ir/staging/trace.rs) 通过同一个 Builder 发布新程序。裁剪、特化、随机输入提取、重算展开、参数树和嵌套表达式均保留 SSA 归属检查。已冻结的定义只读，所有写入发生在任务独占的 Pliron Context 中。
- [AD 组合](../../crates/rivet-core/src/ir/ad.rs) 共享活动性与残差分析。JVP 组合主值与线性程序，VJP 和 grad 组合主值与转置程序。[线性方言](../../crates/rivet-core/src/ir/portable/linear/frozen.rs) 支持构造过程中追加残差，冻结时分离方向和系数编号。转置先恢复经过验证的线性函数，再由 Pliron 逆序遍历。所有后端共享降级规则。普通 eager 操作仍执行轻量 Tape，形状伴随与 Pliron 共享[同一实现](../../crates/rivet-core/src/ir/portable/linear/shape.rs)。
- linear.call 只能与本次构造的绑定表一起降级。独立解析文本不能凭数字绑定编号取得运行时权限。冻结张量程序仍限定静态 CPU F32/F64，目标设备由编译器选择。缓存仅在进程内存在，无旧磁盘格式需要迁移。

#### M7 验收记录

基线为 `94662ad`。环境为 Linux x86_64、Rust 1.100.1、CPython 3.13.15、RTX 4070 Ti，Python 扩展用 nvidia-cuda Release 构建。[差分脚本](../../bench/autograd/ir_migration.py) 在两个版本上生成 100 行相同结果，覆盖 F32/F64、长度 0/1/8/128、分支、重算、Native、JVP、梯度和二阶导。该机输出的 SHA-256 为 `953e3da2e6832e7b8c7337d82c384b8cfa94db11ec019d8379f977eca3d6c848`。跨机器浮点验收仍采用误差容限。

| 同机快照微基准 | 冻结中位数 | 热执行中位数 | 热执行 Rust / Tensor 分配 | VmHWM |
| --- | ---: | ---: | ---: | ---: |
| 94662ad | 11 ns | 719 ns | 17 / 4 | 18,648 KiB |
| M7 | 11 ns | 724 ns | 17 / 4 | 18,172 KiB |

[数值测试](../../tests/autograd/compiler/test_linear_dialect.py) 释放源程序后对照 eager、编译梯度、独立解析公式和中心差分，另测两种嵌套随机映射的摘要与数值。[CUDA 调度测试](../../crates/rivet-core/tests/autograd_cuda.rs) 覆盖 CSE 保留非连续来源编号的场景，执行计划按验证后的定义顺序关联规格，来源编号仅用于诊断。

两次冻结均无分配。热执行相差约 0.7%，单次测量不能推断训练吞吐变化。下方命令在仓库根目录运行。本机合并执行 Torch 与 CUDA 测试时，需为 pytest 进程预加载配套的系统 cuBLASLt，避免不同版本的动态库混用。

~~~bash
cargo test --locked -j 12 -p rivet-core --lib ir::portable
cargo test --locked -j 12 -p rivet-core --features nvidia-cuda --lib --test autograd_ir_ad --test autograd_linear_transpose --test autograd_linear_lifetime --test autograd_jet --test autograd_jit --test autograd_donation --test autograd_cuda
cargo bench --locked -j 12 -p rivet-core-bench --features bench-internals --bench ir_snapshot
VIRTUAL_ENV="$PWD/.venv" maturin develop --release -j 12 --features nvidia-cuda
.venv/bin/python bench/autograd/ir_migration.py | sha256sum
LD_PRELOAD=/usr/local/cuda/targets/x86_64-linux/lib/libcublasLt.so.13 .venv/bin/python -m pytest -q tests/autograd tests/cuda/test_cuda_program.py tests/cuda/test_cuda_mesh.py
~~~

### M1.5 微基准

[测量程序](../../crates/rivet-core/benches/ir_snapshot.rs) 使用 CPU F32、长度 128 的全一向量，计算 a = x × x 和 sum(a + sin(a))，关闭 CSE。先预热 10 次，再取 7 组单次平均耗时的中位数，每组冻结 300 次或执行 10,000 次。历史 M1 测量包含旧程序导入。M7 的无捕获程序会复用已有快照。热执行前释放原程序。分配次数来自单独一次预热后的调用。

| 版本 | 冻结耗时 | 冻结分配（Rust / Tensor） | 热执行耗时 | 热执行分配（Rust / Tensor） | 进程 VmHWM |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1，旧解释器 | 6,064 ns | 163 / 0 | 764 ns | 18 / 4 | 17,348 KiB |
| M1.5，独立计划 | 6,798 ns | 178 / 0 | 720 ns | 17 / 4 | 17,580 KiB |

两版使用同一份测量代码，各运行一个进程。冻结阶段增加来源属性和槽位规划，热执行减少一次 Rust 分配。VmHWM 统计整个进程的历史峰值，包含分配器和编译基础设施。单次短跑只作量级参考。

~~~bash
OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 cargo bench -j 12 -p rivet-core-bench --features bench-internals --bench ir_snapshot
~~~

### M0 构建记录

构建记录（Linux x86_64，Rust 1.100.1，dev，12 个作业）：原工作区缓存下编译 core 用时 9.07 秒；加入依赖首次构建用时 24.21 秒，含依赖解析与编译；依赖已缓存后编译含适配层的 core 用时 8.89 秒。三次为不同缓存状态的单次观测，不能据此估算稳定增量。锁文件新增 22 个包，直接依赖的 debug 产物 pliron.rlib 约 135.1 MiB、pliron-derive 动态库约 12.6 MiB。发布二进制体积需另测。

~~~bash
cargo check --locked -j 12 -p rivet-core --lib
cargo test --locked -j 12 -p rivet-core --lib ir::staging
maturin develop -j 12
.venv/bin/python -m pytest -q tests/autograd/compiler/test_autograd_ir.py -k pliron
~~~

## 1. 目标与依赖方向

Rivet 的编译单元是可验证的张量函数。Tensor、Module 和 backward 提供命令式入口，grad、jvp、jit 和 vmap 提供函数变换入口。两种入口共享原语定义。更换编译器或设备时，上层程序仍使用同一套类型、求导和批处理规则。

~~~mermaid
flowchart TD
    I["Tensor / Module / backward"] --> R["原语注册表"]
    F["grad / jvp / vmap / jit"] --> R
    R --> E["Eager 分派与 Tape"]
    R --> T["追踪与函数式转换"]
    E -->|显式捕获| T
    T --> P["Pliron · func / tensor"]
    P --> A["按请求执行高层变换"]
    A --> L["线性化、验证与转置"]
    L --> V["降级为张量程序、验证、冻结"]
    A --> V
    V --> D["能力检查与编译分派"]
    D --> B["解释器 / Native / 外部编译器"]
    E --> X["设备运行时"]
    B --> X
~~~

| 系统 | 职责 | 边界 |
| --- | --- | --- |
| Semantic Core | 类型、原语、数值约定、效果、线性化与转置规则 | 抽象求值只读规格，禁止依赖具体代码生成器和设备句柄 |
| Compiler | Pliron 构造、验证、变换调度、优化、合法化、编译缓存 | 目标相关分派在高层变换之后进行 |
| Runtime | 设备、存储、流、事件、异步执行和资源释放 | 普通 Tensor 和 Buffer 无需携带 Pliron Context |

首个设计检验是把同一份梯度程序交给解释器和现有 Native 编译器。两者应复用相同的微分结果，并能独立检查支持范围。后端可以选择专用内核实现已定义的操作，不能自行改变梯度、随机性或状态更新语义。

## 2. 重构目标与替换边界

**目标是让 Pliron 成为唯一可改写的高层编译器 IR。** 以 `492ca35` 为迁移基线，允许内部表示发生破坏性变化，保持 Rust 和 Python 的公开接口、数值语义及错误行为兼容。集中推进重构，逐模块验收，最后统一切换。第 9 节列出旧路径的删除条件。

当前追踪、执行与导出分别由 Pliron Builder、[冻结解释器](../../crates/rivet-core/src/ir/staging/frozen/interpreter.rs) 和[可移植导出适配层](../../crates/rivet-core/src/ir/staging.rs) 承担。以下路径记录各阶段的变化。

~~~text
M1     Expr → 手写 Program → Pliron → 重建 Program → Program::run
M1.5   Expr → 手写 Program → Pliron → FrozenProgram → 独立解释器
M4     Expr → Pliron Builder → 验证 → Program 共享快照 → 解释器
M7     Expr → Pliron Builder → 验证与程序变换 → FrozenProgram → 解释器 / Native / CUDA
~~~

| 现有对象 | 替换方式 | 迁移后的约束 |
| --- | --- | --- |
| Instruction、Program.steps | Pliron Operation、Block 和 Region | 移除手写可变指令存储。兼容查询按需投影只读指令描述 |
| Program.uses | Pliron def-use 链 | 冻结时派生执行槽生命周期，改写只维护一套使用关系 |
| ArenaId、ValueId | 带作用域的 Pliron Value 封装 | 保留跨 Context、跨追踪和嵌套层校验 |
| Primitive 大枚举、[注册表](../../crates/rivet-core/src/ir/registry.rs) | Dialect 操作、稳定 ID 和操作接口 | 逐项迁移类型推断、数值、效果和错误规则；公开枚举可保留为兼容描述 |
| LinearOp、Draft、[线性验证器](../../crates/rivet-core/src/ir/linear/verify.rs) | linear 方言、类型化 Builder 和领域验证规则 | 仅验证后的线性程序可转置，保留 bind、apply、apply_once 和残差语义 |
| 手写 SSA 验证、CSE、DCE | Pliron 结构验证和 Pass 管理器 | Rivet 负责张量、线性性和效果约束，改写后重新验证 |
| FrozenProgram 内嵌旧 Program、旧解释循环 | 独立冻结表示和参考解释器 | 解释执行与编译均可脱离源 Program 和 Context |
| 旧追踪器、导入器与后端桥接 | 直接构造 Pliron，后端消费冻结契约 | 调用方迁移完成后删除临时转换层 |

### 复用范围

保留 Tensor、TensorSpec 的公开行为、布局与存储、CPU BLAS/GEMM、CUDA Kernel、cuBLAS、cuDNN，以及 Device、Stream、Event 和 Buffer 管理。沿用已验证的数学规则、残差与高阶求导语义、轻量 eager Tape、PyO3 参数树转换和数值验收体系。每项原语指定唯一的语义定义，专用内核与该定义做差分。

迁移前的数值参照保存在 M7 验收记录中。显式请求新路径时，缺失能力必须返回可定位的诊断。验收记录需要说明实际执行路径，防止回退掩盖缺口。

### Pliron 适配

以 [Pliron 0.20.0](https://docs.rs/pliron/0.20.0/pliron/) 为原型固定版本。其 [Context](https://docs.rs/pliron/0.20.0/pliron/context/struct.Context.html) 实现 Send，未实现 Sync。每个编译任务独占 Context，跨线程共享冻结结果。禁止为共享 Context 人工声明 unsafe Sync。

Pliron 管理操作、类型、属性、SSA 值、块、区域、使用关系与来源位置。Rivet 在私有适配层封装注册、构造、遍历、替换与诊断。优先复用 Pliron 的操作接口、验证和 Pass 基础设施。M0 验证了注册、Context 隔离、改写后使用链、解析打印和分析失效机制。调试文本与磁盘缓存分别版本化。

## 3. Dialect 与原语接口

首期只注册 func、tensor、linear。名称为逻辑命名空间，原型阶段检查与 builtin 操作的冲突。

| Dialect | 典型操作 | 验证重点 |
| --- | --- | --- |
| func | func、call、return | 参数、结果、调用签名、作用域和支配 |
| tensor | constant、add、mul、sin、cos、matmul、sum、reshape、broadcast | 类型提升、轴、广播、矩阵收缩和数值语义 |
| linear | zero、add、scale、contract、reduce、broadcast、reshape | 方向、只读系数、线性性与可转置性 |
| shape | dim、broadcast_shape、assert | 符号约束和运行时 guard |
| ad | linearize、transpose | 可选的延迟变换请求，冻结前消除 |
| scf | if、while、scan、yield | 分支签名、循环携带值和退出条件 |
| effect | token、read、write | 状态提交、可观察顺序和重放 |
| dist | all_reduce、all_gather | mesh、分片和集合通信顺序 |

首期 TensorType 包含静态形状和元素类型。参数和结果签名另存放置约束。逻辑轴顺序由操作定义，实际布局、对齐、SIMD、CUDA 分块、工作区和 launch 参数由后端选择。若用户可观察布局或别名，必须显式记录其约束。

函数可返回多个值，操作的每个结果有独立类型。返回顺序和重复返回属于语义。参数树的展平顺序与恢复结构由前端签名保存。首期遇到动态维度、隐式状态或未支持的区域时返回带位置的错误。

| 操作接口 | 输入与输出 |
| --- | --- |
| ShapeInfer | 操作数类型和属性 → 结果类型、约束 |
| Linearizable | 主值和活动方向 → 主值、残差、线性结果 |
| Transposable | 线性操作及结果余切 → 各操作数位置的贡献 |
| Batchable | 操作数及批轴 → 批处理程序和结果批轴 |
| Effects | 操作及子区域 → 读写、随机、通信与重放条件 |

注册表按操作能力查询接口。缺少规则时允许经过验证的语义分解，否则报告操作、位置、变换栈和缺失能力。显式 stop_gradient 与缺少导数规则必须可区分。自定义原语声明稳定 ID 和规则版本，未注册闭包只允许进程内绑定。

## 4. 直接线性化与转置

对函数 f 生成主值程序 P 和受限线性程序 L。r 是一次主值调用产生的残差环境，v 是输入方向，w 是输出余切。

~~~text
P(x)    = (f(x), r)
L(r, v) = J_f(x) v
T(r, w) = J_f(x)ᵀ w       T = transpose(L)
~~~

以下示例对实数向量逐元素计算，展示共享中间值与重复操作数的梯度累加。

~~~text
f(x):
    a = tensor.mul(x, x)
    b = tensor.sin(a)
    return tensor.add(a, b)

P(x):
    a = x * x
    return a + sin(a), residuals(x, cos(a))

L((x, c), v):
    da = linear.add(linear.scale(x, v), linear.scale(x, v))
    return linear.add(da, linear.scale(c, da))

T((x, c), w):
    bar_a = linear.add(w, linear.scale(c, w))
    return linear.add(linear.scale(x, bar_a), linear.scale(x, bar_a))
~~~

1. 按拓扑顺序推进主值和方向。活动性分析决定保留哪些系数。无贡献的方向用符号零表示。残差签名记录类型、槽位和使用位置，实际值由每次调用独立持有。
2. 转置按返回位置注入余切并逆序遍历。重复返回先合并种子，重复操作数按位置累加。广播的伴随归约扩展轴，固定索引 gather 的伴随用 scatter-add。复数遵循现有实内积及共轭约定。
3. 对 Y = AB 保留高层乘法。方向为 dA B + A dB，实数余切为 dY Bᵀ 与 Aᵀ dY，再将批维广播归约回原形状。后端仍可选择 GEMM。
4. 残差对当前方向为常量，仍可依赖外层主值。保存残差时保留外层依赖。高阶变换可以把验证后的线性操作降回可微 tensor 操作再变换。
5. 绑定与调用分别检查残差、方向和种子签名。一次性消费、失败重试及别名失效遵守[执行契约](execution.md)。

### 类型化 Builder

三个 Newtype 封装 Pliron SSA 引用，构造器和原始句柄私有。生命周期限制存活期，额外使用作用域品牌或所有者检查区分同时存活的 Context、函数与嵌套变换层。

~~~rust,ignore
struct PrimalValue<'ir>(ScopedValue<'ir>);
struct ResidualValue<'ir>(ScopedValue<'ir>);
struct LinearValue<'ir>(ScopedValue<'ir>);

trait LinearBuilder<'ir> {
    fn scale(&mut self, r: ResidualValue<'ir>, v: LinearValue<'ir>)
        -> Result<LinearValue<'ir>, IrError>;
    fn add(&mut self, a: LinearValue<'ir>, b: LinearValue<'ir>)
        -> Result<LinearValue<'ir>, IrError>;
}
~~~

验证器依次检查 SSA 归属和支配、规格推断、残差来源、线性操作白名单及转置能力。拒绝方向相乘、方向加常量、方向控制分支和方向写入残差。构造器、外部导入和反序列化使用同一验证入口。

### M3 线性操作清单

首批覆盖 `linear.zero`、`linear.add`、`linear.scale`、`linear.matmul_left`、`linear.matmul_right`、`linear.reduce_sum`、`linear.broadcast`、`linear.reshape`、`linear.transpose`、`linear.gather` 和 `linear.scatter_add`。其中 transpose 操作只表示轴重排，整个线性程序的伴随由 Transpose Pass 构造。

每个操作需登记类型推断、线性性约束、转置规则、批处理规则或明确的能力限制，以及降回 tensor 方言的实现。分别覆盖矩阵左右系数、广播后归约、固定重复索引与空维。缺少转置规则时在验证阶段拒绝发布。

## 5. 阶段类型与 Pass 管理

~~~text
Module<Raw> ──verify──▶ Module<Verified>
Module<Verified> ──linearize──▶ { primal, VerifiedLinearModule, ResidualSchema }
VerifiedLinearModule ──transpose──▶ VerifiedLinearModule
VerifiedLinearModule ──lower_linear + verify──▶ Module<Verified>
Module<Verified> ──prepare_backend + verify──▶ Module<BackendReady>
Module<BackendReady> ──freeze──▶ FrozenProgram
~~~

验证态只提供只读访问。改写消费原句柄或新建草稿，完成后重新验证。失败时丢弃草稿，只发布完整结果。Python 句柄同样校验阶段、归属和消费状态。只有 VerifiedLinearModule 可以进入通用转置入口。

保留用户变换树及嵌套顺序。vmap(grad(f)) 表示逐样本梯度，grad(lambda x: sum(vmap(f)(x))) 表示对归约后的结果求导。直接对向量输出调用要求标量的 grad 应报告签名错误。

以编译标量梯度为例：

1. 验证输入、形状推断、函数式转换、效果与活动性分析。
2. 直接线性化，验证 L，转置并绑定标量种子，优化残差，降级 linear。
3. 规范化、公共子表达式消除、死代码消除，重新验证并冻结。
4. 按目标检查能力、分解、合法化、优化和代码生成。

按 IR 修订号缓存 shape、activity、dominance、alias、liveness、effects 和 cost 分析。每次改写声明保留的分析，其余失效。禁止跨效果边界移动读写或重放不可重复的随机与外部操作。默认保持 IEEE 求值顺序、NaN、无穷大和有符号零约定。允许重结合等优化时单独记录数值策略。

## 6. 冻结程序和后端契约

### M1.5 独立快照与解释器

以下为简化的类型关系，字段私有。Program 同时保留绑定后的冻结定义和执行计划。

~~~rust,ignore
pub struct FrozenProgram {
    signature: ProgramSignature,
    constants: ConstantPool,
    executable: ExecutionPlan,
}

pub struct Program {
    body: Arc<BoundBlock>,
    execution: FrozenProgram,
    inspection: Arc<OnceLock<Vec<Instruction>>>,
}
~~~

冻结器从已验证的 Pliron 函数提取签名、常量池、操作 ID、类型化属性、输入槽、结果槽和返回顺序。ExecutionPlan 是只读的紧凑执行表示。解释器逐操作调用共享原语实现，每次调用单独分配槽位，按最后使用位置释放临时值。重复返回值、共享中间值和残差引用的存活期必须覆盖全部消费者。

Program 继续提供 run、freeze、instructions、outputs 和变换入口。执行直接读取快照。再次请求变换时，由快照中的无损操作信息在新 Context 恢复 Pliron，验证、变换并重新冻结。目标相关融合、槽位复用和机器码只能作为派生产物，禁止覆盖恢复高层程序所需的信息。往返测试需覆盖操作属性、区域、效果、来源和重复返回。

### 后端输入

FrozenProgram 只保留签名、规范化操作和属性、类型、操作数与返回值引用、常量表、效果顺序、来源映射和版本。允许紧凑编号用于读取，通用改写只发生在 Pliron 中。用编译期断言检查冻结程序和可执行对象的 Send + Sync。

将当前 Primitive::Constant(Tensor)、索引张量、分支子程序和自定义规则按类别处理。可序列化常量记录 dtype、形状、字节序和内容摘要。训练参数、运行统计、随机 key 和外部缓冲区按签名绑定。冻结结果禁止持有 Pliron 指针、设备流、可变梯度槽或本次调用的激活。

| 接口 | 方法与结果 |
| --- | --- |
| CompilerBackend | id、version、capabilities、compile(program, target, options) → Arc<dyn Executable> |
| RuntimeBackend | devices、allocate、transfer、synchronize |
| Executable | signature、execute(context, inputs) → outputs 和 completion event |

CompileRequest 独立携带 compiler、target 和 options。Target 含设备种类、架构、功能集和运行时兼容要求。Registry 按 ID 查找编译器和运行时。一个设备可接受多个编译器，每次执行检查签名、内存空间、目标和 ABI。

### 能力协商

能力表声明操作、dtype、动态形状、控制流、异步执行、donation 和集合通信。编译时继续检查具体形状、布局、对齐、工作区和设备限制。失败时尝试等价分解、显式允许的回退或精确诊断。禁止静默将 GPU 张量搬到 CPU。

例如精确 GELU 可分解为 x × (1 + erf(x / √2)) / 2。近似 GELU 要保留对应的近似公式。分解后继续合法性检查，检测分解环并限制展开规模。

| 后端 | 目标路径 | 首次验收 |
| --- | --- | --- |
| Reference Interpreter | 遍历冻结操作，调用原语参考实现 | 对照 eager 和独立参考数据，逐操作定位差异 |
| 现有 Native / CUDA | 适配已有编译器、运行时和内核 | 同一主值与梯度程序跨后端一致 |
| OpenXLA | StableHLO 导出 → XLA 编译 → PJRT 执行 | 首个外部高性能后端，先做静态 CPU 子集 |
| IREE | MLIR 输入 → IREE 编译 → VMFB | 验证独立编译与运行时组合 |
| CubeCL | 张量分块与融合 → Kernel IR → 设备内核 | Rust GPU 内核和显式内存规划 |
| Cranelift | Loop IR → 标量或向量指令 → CPU JIT | 验证 CPU 原生代码生成 |

StableHLO 和 MLIR 用于交换或降级。各后端按需要选择导出器，可以评估 Melior 或 MLIR C API。每条路径分别实现转换并验证工具链版本、支持矩阵和部署依赖。

初期用 Cargo features 控制外部依赖，进程内通过 Arc 和 trait object 注册。重复 ID 拒绝，加载失败保留原注册表。长期第三方二进制插件采用版本化 C ABI 函数表，进程外插件采用带协议版本的序列化 IR 和 IPC。

## 7. Eager、运行时和缓存

### 双入口共享语义

无历史输入走即时内核分派。需要记录时，Tape 保存原语 ID、输入边、结果槽、残差引用和局部线性模板 ID。模板按操作及签名复用，每次调用绑定自己的残差。专用反向内核用同一线性规则做数值验证。先支持显式 eager 和 compiled 选择，自动选择需要成本数据和可观察的回退原因。

编译路径捕获可追踪的原语和显式状态。BatchNorm 可表达为 (x, state) → (y, new_state)，参数更新同理。随机操作使用显式 key，remat 重用原 key。外部写入、别名写入和回调需要可验证的效果契约，否则在捕获边界拒绝。

### Buffer、事件与所有权

Buffer 是不透明运行时句柄，记录设备、大小、所有者和完成依赖。Tensor 通过 shape、stride、offset、dtype 解释逻辑视图。执行返回输出和完成事件，CPU 同步执行可返回已完成事件。读取、释放、跨流使用和异步错误报告均遵循事件依赖。

Borrowed 输入只读借用。Owned 允许尝试 donation，复用前检查共享分配、重叠视图、存活残差、未完成事件及后端所有权。条件不满足时按约定复制或拒绝。交接失败要明确哪些句柄已消费。跨运行时零拷贝使用 DLPack 等显式协议，并处理生产者与消费者同步。

### 缓存与失效

| 层级 | 缓存对象 | 键的主要组成 |
| --- | --- | --- |
| L1 | 进程内 Executable | 程序摘要、输入特化、编译器、目标和运行时兼容性 |
| L2 | 持久编译产物 | L1 信息、工具链版本、ABI、设备架构、编译选项 |
| L3 | StableHLO、MLIR、Kernel IR | 冻结程序、导出器版本、目标合法化策略 |
| L4 | 线性化、转置、批处理结果 | 规范化程序、变换顺序、活动输入、原语和自定义规则版本 |

程序摘要包含静态参数、常量内容、符号形状约束、dtype 和精度策略。排除 arena 地址、运行时 ValueId、调试名称和动态张量内容。当前[优化器](../../crates/rivet-core/src/ir/optimize.rs)中的对象身份可以服务进程内去重。持久缓存使用独立的稳定编码。

沿用[现有 JIT 缓存](../../crates/rivet-core/src/ir/cache.rs)的同键并发合并、递归检测、失败唤醒与重试行为。缓存设容量和逐出策略，持久化采用原子发布并检查版本和摘要。记录命中、失效、重编译原因及冷启动耗时。

## 8. 工程组织与公开 API

Rust 的追踪、冻结、线性映射、JIT 和 CUDA 程序入口集中在 `rivet_core::ir`，与 `rivet_core::autograd` 平级。原有 `rivet_core::autograd` 路径继续重导出公开 IR 接口。

工作区依赖方向为 `rivet-python / rivet-nn → rivet-core → pliron`。`rivet_core::ir::portable` 不依赖运行时 Tensor、设备句柄或自动微分。所有 Pliron 句柄留在该模块内。上层用逻辑类型、操作属性、输入编号和来源位置构造函数。

~~~text
crates/rivet-core/src/ir/portable/
├── mod.rs                逻辑元素类型、张量类型、错误和公开入口
├── dialect.rs            张量方言、操作注册和静态属性编解码
├── linear/               线性方言、类型化构造、验证、转置和降级
├── function.rs           Context、Builder、结构验证、文本往返和 CSE
└── plan.rs               签名、SSA 使用关系、槽位分配与释放计划

crates/rivet-core/src/ir/
├── staging.rs            方言属性和冻结入口
├── linear/               活动性、残差、线性方言构造与区域绑定
└── staging/
    ├── attributes.rs     索引、随机数和特殊函数的运行时转换
    ├── differentiate.rs  共享线性化和转置的公开入口
    ├── frozen.rs         领域推断、效果与张量快照
    ├── frozen/interpreter.rs  Tensor 解释执行
    └── parity.rs         新旧路径差分测试
~~~

[rivet_core::ir::portable 的冻结计划](../../crates/rivet-core/src/ir/portable/plan.rs) 只描述静态类型、操作及槽位生命周期。[core 冻结器](../../crates/rivet-core/src/ir/staging/frozen.rs) 在绑定时验证原语推断、设备和索引约束，构造常量池和执行操作码。PyO3 继续通过 Program 与 FrozenProgram 提供同一入口。

后续在 rivet_core::ir::portable 扩展 shape、scf、effect 和 dist 方言。编译器的分析、变换、合法化、后端注册和缓存消费 IR 契约。运行时负责 buffer、executable 和 event。M7 已迁移线性化、追踪、JIT 和 CUDA 路径。

~~~bash
cargo test --locked -j 12 -p rivet-core --lib ir::portable
cargo test --locked -j 12 -p rivet-core --lib ir::staging
~~~

保留 Tensor::require_grad、backward、grad、jvp、vmap、jit 及现有 Program 查询。新增后端选择接口可采用 jit(f).backend("openxla").target(target).compile()。优先覆盖编译前向、编译梯度和嵌套变换。公开功能由 Rust 实现，PyO3 委托相同实现，同步交付类型声明及双端测试。用户无需接触 Context 或自行管理 SSA 引用。

## 9. 迁移路线与退出条件

本节采用重构后的编号。M0 至 M7 已交付，后续阶段按依赖顺序推进。优先级表示对最终切换的必要程度，M7 依赖 M2–M6 通过验收。外部编译器接入与删除旧 IR 解耦。

| 阶段 | 优先级 | 交付物与退出条件 |
| --- | --- | --- |
| M0 适配原型 | 已完成 | `5e2e0b1` 验证类型、操作注册、诊断、改写、分析失效和 Context 隔离 |
| M1 计算语言 | 已完成 | `492ca35` 静态 CPU F32/F64 单块子集支持导入、验证、冻结和复用解释器执行 |
| M1.5 独立冻结与解释执行 | 已完成 | FrozenProgram 独立保存签名、常量池和执行计划，按最后使用位置复用槽位 |
| M2 Tensor Dialect 全覆盖 | 已完成 | 按现有 Primitive 清单登记语义、推断和效果。所有张量原语通过规格、数值、错误和冻结往返对照；区域与自定义规则列入 M5 |
| M3 原生线性化与转置 | 已完成 | 落地 linear 方言、活动性、Direct Linearize、Transpose、残差优化和降级。通过 JVP、VJP、grad、双转置与非法程序测试 |
| M4 直接追踪与公开门面 | 已完成 | make_ir 直接构造 Pliron，Program 持有独立快照。迁移调用者后删除旧 SSA Builder，验证 Rust/Python API、参数树、别名和 no_grad |
| M5 高级变换与状态 | 已完成 | 迁移 vmap、remat、分支、循环、custom AD、随机、效果和高阶求导。覆盖嵌套顺序、重算和状态提交 |
| M6 Native JIT 与 CUDA | 已完成 | 后端注册、能力协商、编译缓存和执行器消费冻结契约。验证并发特化、跨流、donation 和编译梯度 |
| M7 清退旧 IR | 已完成 | 完成下方删除检查，移除旧表示、重复验证、旧变换和临时桥接。生产路径统一使用 Pliron |
| M8 外部后端与后续优化 | P2 | 优先验证 StableHLO → OpenXLA/PJRT，再选 IREE 或 CubeCL 验证可插拔性。按需求扩展 Cranelift、动态形状、分布式、融合、内存规划与自动调优 |

### M1.5 首批任务

- [x] 抽出 ProgramSignature、ConstantPool 和 ExecutionPlan，保留输入输出树、常量位模式与源位置。
- [x] 冻结器直接访问验证后的 Pliron 值和操作，生成独立执行槽与最后使用信息。检查冻结结果可跨线程共享。
- [x] 实现独立 Reference Interpreter，复用底层张量运算。检查冻结路径不构造旧 Program，执行路径不调用旧 Program.run。
- [x] 用 M1 全部算子对照新旧解释器，覆盖标量、空维、广播、非连续常量、非方阵、重复输出、错误输入和失败后重试。
- [x] 丢弃源 Program 与 Context 后并发执行快照，验证各次调用的槽位隔离。记录冻结成本、热执行延迟、分配次数和峰值内存。

### M7 删除检查

- [x] 逐项核对旧 IR 调用方，包括导出、图检查、JVP/VJP、线性映射、jet、批处理、重算、控制流、自定义规则、Native 与 CUDA。所有已支持入口均有替代路径和测试证据。
- [x] 对照公开 Rust 签名、Python 类型声明、异常类型和参数树。兼容查询仅提供只读描述，不参与程序变换。
- [x] 移除旧构造器、导入适配、旧解释循环和重复规则。确认编译期变换只读写 Pliron，冻结计划仅用于执行、恢复和后端消费。
- [x] 删除前保存与基线提交的差分结果；删除后用解析公式、有限差分、独立参考数据及第 10 节测试复验。检查 CPU、CUDA、PyO3、图释放和性能回归。
- [x] 清理失效的缓存版本、构建命令和源码链接，记录迁移提交、复现环境及遗留限制。

### M3–M6 贯穿验收样例

- [x] 追踪 f(x) = sum(a + sin(a))，其中 a = x × x。复用共享节点，另测同一值重复返回。
- [x] 通过类型化 Builder 生成 P 和 L，验证后转置，导出可打印的原始、线性及转置程序。释放原 Context 后仍可执行冻结结果。
- [x] 对照迁移前记录、eager 和解析梯度 2x × (1 + cos(x²))。覆盖重复输入贡献、空维、无活动方向和错误种子。
- [x] 拒绝跨 Context 引用、错误广播与 dtype、方向写入残差、方向相乘和未经验证的转置。改写失败后原程序仍可执行。
- [x] 在两个独立 Context 冻结等价程序并核对摘要。改变常量、变换顺序或规则版本时验证缓存失效。
- [x] 记录迁移前后分配与延迟，确认普通 eager 运算不创建编译上下文。默认追踪入口已切换。

## 10. 一致性和性能验收

以参考解释器作为跨后端基准，同时保留解析公式、有限差分与历史基线对照，避免共享规则掩盖错误。使用 proptest 生成合法程序并缩减失败样例，固定随机种子，单独覆盖非法程序。

| 性质 | 判定方式 |
| --- | --- |
| 线性性 | 固定 r，比较 L(r, av + bw) 与 aL(r, v) + bL(r, w) |
| 伴随一致性 | 比较内积 ⟨L(r, v), w⟩ 与 ⟨v, T(r, w)⟩ |
| 双转置 | 比较 transpose(transpose(L)) 与 L 的签名和数值 |
| 前反向一致性 | 对照 JVP、VJP、标量 grad 和有限差分，覆盖重复索引、共享中间值及空维 |
| 执行一致性 | 比较 eager、解释器和各支持后端的值、shape、dtype、放置、错误和状态提交 |
| 生命周期 | 并发编译、跨流读写、donation、一次性消费、失败恢复与缓存逐出 |

按 dtype、归约规模和数值策略声明浮点容差，单独核对 NaN、无穷大和有符号零。用 Criterion 分别测量 eager 未追踪、记录、构图、验证、变换、冷编译、热缓存及稳态执行。GPU 计时记录同步边界，并报告活跃张量、工作区和内存池峰值。结果接入[自动微分验收](acceptance.md)和[神经网络性能计划](../nntodo.md)。
