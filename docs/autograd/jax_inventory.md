# JAX 公开接口与 CPU 导数清单

由 [check_jax_inventory.py](../../bench/validation/check_jax_inventory.py) 重新执行生成。映射及边界逐项登记在 [jax_inventory_scope.py](../../bench/validation/jax_inventory_scope.py)。设备能力声明见[算子表](operator_matrix.md)，这里只给实测签名和已审阅的差距。

## 冻结范围

- JAX 和 jaxlib 均为 0.11.2，CPU 开启 x64。清单 SHA-256 为 `6753bacd4a30f66d295572f85e326589c151415ccf9b71c9a4fb38704981fdec`。
- 本地参考源码固定在 [jax@907b63dcc5](https://github.com/jax-ml/jax/blob/907b63dcc5171b2d2c88ea857a337794878d137a/docs/jax.rst)。该版本的源码文档列出 custom_vjp.defremat 和 execution_options，安装包未导出这两项。运行时可调用的 custom_vjp.defvjp_with_logs 单独列出。更换版本时须审阅新增、移除、别名和语义变化，再更新版本、范围和报告。
- 变换 51 项，等价 0、部分支持 41、缺失 10。核对 jax 顶层函数和自定义 JVP/VJP 注册方法，并显式纳入下表的子模块入口。顶层配置、设备管理、数组构造、类型和诊断工具排除项见 NON_TRANSFORMS。本表不枚举任意第三方扩展和 JAX 的私有实现。
- 公开原语对象 189 个，等价 44、部分支持 93、缺失 52。按导出对象身份去重，同一对象可有多个名字。以首个公开路径标识，另一列列出全部导出所在模块。检查以下模块的公开 Primitive 实例。

`jax.lax`、`jax.lax.linalg`、`jax.extend.core.primitives`、`jax.custom_derivatives`、`jax.random`、`jax.interpreters.ad`、`jax`、`jax.numpy`、`jax.nn`、`jax.scipy.special`、`jax.custom_batching`、`jax.ad_checkpoint`、`jax.tree`、`jax.tree_util`、`jax.ref`、`jax.sharding`、`jax.ffi`、`jax.debug`、`jax.experimental.checkify`、`jax.experimental.jet`

版本不匹配、未分类的新增条目、失效映射、数值偏差和异常类型变化均会使检查失败。通过 --check 还会检测导出路径、别名与组合结果变化。基准主机和误差记录见[独立快照](results/jax_inventory_cpu.json)。

## 读表约定

等价只指列出的输入和变换通过。部分支持表明接口、定义域、精度或变换仍有限制。缺失指没有语义相同的公开入口。未验证表示只核对了接口或实现范围，不能推断数值一致。超出和参考不支持按实际拒绝的调用形式单独记录。命中一个同名方法、底层核或导数注册项都不能单独证明等价。

**S** 使用 [SSA 测量](../../bench/validation/check_autograd_matrix.py) 的 31 组固定签名。每组在 F32/F64 下检查主值、JVP、VJP、vmap、直接映射、双转置、一至三阶方向导数和错误输入规格查询。结果按 dtype、形状和容差核对，具体容差见脚本。只认定参考 Jaxpr 确实包含对应原语对象的样例。分解到多个原语的复合操作不会自动给内部原语记分。

**E** 为 37 组 eager 实测。用 2×2 矩阵 [[0.36,0.12],[0.73,0.61]] 和 NumPy 种子 121203，在 F32/F64 下检查主值、JVP、随机非均匀种子 VJP、两样本 vmap、二三阶方向导数和错误种子。相对和绝对容差 F32 取 5e−5，F64 取 2e−11。**R** 为 5 组同样输入的主值及预期 JVP 拒绝。E 和 R 均检查参考 Jaxpr 中的对象身份。

## 公开变换

专项指 [F64 变换对照](../../bench/validation/jax_transform_checks.py)，覆盖抽象追踪、正反向复用、自定义规则、结构还原、循环与隐式求解。边界见下一表。

| JAX 入口 | 状态 | Rivet 对应 | 证据 | 边界 |
| --- | --- | --- | --- | --- |
| `jax.checkpoint` | 部分支持 | checkpoint | 组合 | 一元重计算，Rivet 显式传入输入 |
| `jax.closure_convert` | 缺失 | — | 未验证 | 将一般闭包环境转换为显式参数的公开接口 |
| `jax.custom_batching.custom_vmap` | 部分支持 | custom_vmap.def_vmap | 专项 | 具体张量的批规则，静态编译和随机策略有限制 |
| `jax.custom_batching.custom_vmap.def_vmap` | 部分支持 | custom_vmap.def_vmap | 专项 | 具体张量的批规则，静态编译和随机策略有限制 |
| `jax.custom_batching.sequential_vmap` | 部分支持 | vmap | 专项 | 具体输入逐样本执行，空批使用原型 |
| `jax.custom_gradient` | 部分支持 | custom_vjp | 组合 | 可组合正反向规则，非内联返回反向闭包的接口 |
| `jax.custom_jvp` | 部分支持 | custom_jvp.defjvp | 组合 | 显式方向和结构检查，参数接口不同 |
| `jax.custom_jvp.defjvp` | 部分支持 | custom_jvp.defjvp | 专项 | 显式方向和结构检查，参数接口不同 |
| `jax.custom_jvp.defjvps` | 缺失 | — | 未验证 | 逐参数独立注册 JVP 的入口 |
| `jax.custom_remat` | 缺失 | — | 未验证 | 合并自定义重算与自定义反向的四回调协议 |
| `jax.custom_vjp` | 部分支持 | custom_vjp.defvjp | 组合 | 支持残差树，自动转置需单独声明 |
| `jax.custom_vjp.defvjp` | 部分支持 | custom_vjp.defvjp | 边界 | 支持残差树，自动转置需单独声明 |
| `jax.custom_vjp.defvjp_with_logs` | 缺失 | — | 未验证 | 反向日志的独立通道 |
| `jax.disable_jit` | 缺失 | — | 未验证 | 控制嵌套编译或强制编译时求值的作用域 |
| `jax.ensure_compile_time_eval` | 缺失 | — | 未验证 | 控制嵌套编译或强制编译时求值的作用域 |
| `jax.eval_shape` | 部分支持 | eval_shape | 专项 | 抽象输入和输出规格，限受检 SSA 范围 |
| `jax.experimental.jet.jet` | 部分支持 | jet / jet2 | 专项 | 可追踪程序的 Taylor 系数，限验证过的算子和静态阶数 |
| `jax.experimental.jet.jet2` | 部分支持 | jet / jet2 | 专项 | 可追踪程序的 Taylor 系数，限验证过的算子和静态阶数 |
| `jax.fwd_and_bwd` | 部分支持 | vjp / linearize | 专项 | 可重用闭包，未提供独立的残差函数对 |
| `jax.grad` | 部分支持 | grad | 组合 | 实标量导数。Rivet 另支持按声明位置选择显式关键字实参 |
| `jax.hessian` | 部分支持 | hessian | 组合 | 标量 Hessian，未推广到任意静态叶子和布局 |
| `jax.jacfwd` | 部分支持 | jacfwd | 组合 | 前向 Jacobian，分块参数属于 Rivet 扩展 |
| `jax.jacobian` | 部分支持 | jacobian | 组合 | 两端均按反向 Jacobian 对照 |
| `jax.jacrev` | 部分支持 | jacrev | 组合 | 反向 Jacobian，分块参数属于 Rivet 扩展 |
| `jax.jit` | 部分支持 | jit | 组合 | CPU 原生专用程序，依赖系统 clang，未宣称 XLA 选项兼容 |
| `jax.jvp` | 部分支持 | jvp | 组合 | 方向 2x，Rivet 单输入直接传 Tensor |
| `jax.lax.associative_scan` | 缺失 | — | 未验证 | 关联操作的并行前缀扫描 |
| `jax.lax.cond` | 部分支持 | cond / switch | 组合 | 受检单结果分支，映射后按样本选择 |
| `jax.lax.custom_linear_solve` | 部分支持 | custom_linear_solve / custom_root | 专项 | 参数显式传入，求解器需满足残差标准，限一阶 |
| `jax.lax.custom_root` | 部分支持 | custom_linear_solve / custom_root | 专项 | 参数显式传入，求解器需满足残差标准，限一阶 |
| `jax.lax.fori_loop` | 部分支持 | fori_loop / while_loop | 组合 | 动态循环需显式预算，见动态反向对照 |
| `jax.lax.map` | 部分支持 | vmap | 组合 | 首轴逐样本回调，不保证 map 的分块和跟踪语义 |
| `jax.lax.scan` | 部分支持 | scan | 组合 | 单张量状态和单步输出，静态展开 |
| `jax.lax.switch` | 部分支持 | cond / switch | 组合 | 受检单结果分支，映射后按样本选择 |
| `jax.lax.while_loop` | 部分支持 | fori_loop / while_loop | 边界 | 动态循环需显式预算，见动态反向对照 |
| `jax.linear_transpose` | 部分支持 | linear_transpose | 组合 | 先在求值点构造线性映射，再转置并代入 x |
| `jax.linearize` | 部分支持 | linearize | 组合 | 一次线性化后代入方向 −x |
| `jax.make_jaxpr` | 部分支持 | make_ir | 专项 | 可观察 SSA 和效果，载体与 Jaxpr 不同 |
| `jax.named_call` | 缺失 | — | 未验证 | 在生成的程序中保留用户命名区间 |
| `jax.named_scope` | 缺失 | — | 未验证 | 在生成的程序中保留用户命名区间 |
| `jax.numpy.vectorize` | 部分支持 | vmap | 组合 | 可提升批轴，未提供广义 ufunc 签名协议 |
| `jax.pmap` | 部分支持 | CudaMesh.compile / shard | 未验证 | 显式设备网格，未验证 JAX 轴名和设备分片约束 |
| `jax.pure_callback` | 缺失 | — | 未验证 | 编译程序调用任意纯宿主函数 |
| `jax.remat` | 部分支持 | checkpoint | 组合 | 映射到 Rivet 的 checkpoint，未覆盖 JAX 的策略参数 |
| `jax.shard_map` | 部分支持 | CudaMesh.compile / shard | 未验证 | 显式设备网格，未验证 JAX 轴名和设备分片约束 |
| `jax.smap` | 部分支持 | CudaMesh.shard | 未验证 | 支持显式分片，未验证 JAX 变换的静态分片规则 |
| `jax.tree_util.register_pytree_node` | 部分支持 | register_pytree_node / tree_flatten | 专项 | 叶子顺序和静态元数据范围需遵循 Rivet 树契约 |
| `jax.tree_util.tree_flatten` | 部分支持 | register_pytree_node / tree_flatten | 专项 | 叶子顺序和静态元数据范围需遵循 Rivet 树契约 |
| `jax.value_and_grad` | 部分支持 | value_and_grad | 组合 | 输出与导数分别求值并相加用于嵌套 |
| `jax.vjp` | 部分支持 | vjp | 组合 | 种子 x²，Rivet 单输入去掉外层元组 |
| `jax.vmap` | 部分支持 | vmap | 组合 | 把标量放入长度一的前轴，映射后求和 |

## 明确的参考边界

动态循环给 JAX JIT 传入运行时边界并验证正向和 JVP。Rivet 的额外反向能力使用显式步数预算。统计与以上接口分类独立，同一入口可有多个不同的调用条件。

| 形式 | 状态 | 观测 |
| --- | --- | --- |
| `jax.grad(f)(z=x)` | 超出 | 仅按关键字提供第零实参。JAX TypeError，Rivet 梯度 4 |
| `jax.jvp(custom_vjp)` | 参考不支持 | JAX TypeError，Rivet 默认同样拒绝，声明可转置后方向导数为 12 |
| `jax.jit(grad(lax.fori_loop))` | 超出 | 动态上界 5，JAX 反向 ValueError，Rivet 有界梯度 32 |
| `jax.jit(grad(lax.while_loop))` | 超出 | 动态谓词，JAX 反向 ValueError，Rivet 有界梯度 4 |
| `jax.grad(f)(int64)` | 参考不支持 | 默认设置下 JAX TypeError，Rivet InvalidLeaf |

## 有序组合

标量 F64，x=1.25，f(x)=x⁷。对每个组合分别核对两端与独立多项式。529 个有序二元组合中 522 个两端均通过，6 个 JAX 拒绝（J），1 个 Rivet 拒绝（R）。行先变换，列后变换，表中的编号与下行一致。另有[非方形组合测试](../../tests/autograd/compiler/test_autograd_jit_structured.py)，检查嵌套编译、结构化参数、辅助输出、捕获的常量和空树。

组合范围为可按本脚本适配成标量函数的 23 个入口，含 remat 别名。cond 使用运行时谓词，switch 固定选择第二条分支。循环、映射和向量化各执行一个元素。自定义规则按内层多项式导数构造，Rivet 显式开启 custom_vjp 的高阶支持。JAX 对 custom_vjp 和 custom_gradient 的前向变换有明确限制。Rivet 的原生 JIT 拒绝动态 cond。CI 同时核对拒绝类型和诊断。其余入口单独列出边界或专项，不能由此推断任意嵌套均支持。

1 grad、2 value_and_grad、3 jacfwd、4 jacrev、5 jacobian、6 jvp、7 vjp、8 linearize、9 linear_transpose、10 hessian、11 vmap、12 jit、13 checkpoint、14 remat、15 lax.cond、16 lax.switch、17 lax.scan、18 lax.fori_loop、19 lax.map、20 numpy.vectorize、21 custom_jvp、22 custom_vjp、23 custom_gradient

| 内层 / 外层 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 grad | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 2 value_and_grad | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 3 jacfwd | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 4 jacrev | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 5 jacobian | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 6 jvp | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 7 vjp | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 8 linearize | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 9 linear_transpose | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 10 hessian | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 11 vmap | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 12 jit | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 13 checkpoint | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 14 remat | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 15 lax.cond | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | R | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 16 lax.switch | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 17 lax.scan | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 18 lax.fori_loop | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 19 lax.map | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 20 numpy.vectorize | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 21 custom_jvp | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 22 custom_vjp | ✓ | ✓ | J | ✓ | ✓ | J | ✓ | J | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 23 custom_gradient | ✓ | ✓ | J | ✓ | ✓ | J | ✓ | J | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

另核对以下三层组合，箭头由内向外。每个组合都要求数值通过。

- grad → grad → grad，结果 512.6953125
- jvp → vjp → jvp，结果 9346.00830078
- vjp → jvp → vjp，结果 6675.72021484
- linearize → grad → vjp，结果 -1401.90124512
- grad → vmap → jit，结果 26.7028808594
- grad → jit → grad，结果 128.173828125
- checkpoint → grad → grad，结果 128.173828125
- jacfwd → jacrev → hessian，结果 1640.625
- linear_transpose → jvp → grad，结果 2616.88232422
- custom_jvp → grad → vmap，结果 26.7028808594
- custom_vjp → grad → grad，结果 128.173828125
- lax.scan → grad → vmap，结果 26.7028808594
- lax.cond → vmap → grad，结果 26.7028808594
- grad → custom_jvp → grad，结果 128.173828125
- lax.fori_loop → checkpoint → grad，结果 26.7028808594

## 公开原语

导出名默认为首列名称。括号记录运行时原语名。模块后带显式后缀时为该模块下的别名。

| 导出名（内部名） | 公开模块 | 状态 | Rivet 样例或候选 | 证据 | 范围或差距 |
| --- | --- | --- | --- | --- | --- |
| `abs_p` (`abs`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.abs | E | 实数非零输入 |
| `acos_p` (`acos`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | Tensor.acos | E | 限表中取样域 |
| `acosh_p` (`acosh`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | acosh(x+1) | E | 限表中取样域 |
| `add_p` (`add`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | add | S | 限表中取样域 |
| `add_jaxvals_p` (`add_any`) | `jax.extend.core.primitives`, `jax.interpreters.ad` | 部分支持 | 转置程序的贡献累加 | 未验证 | 无独立的 JAX 切空间加法对象 |
| `after_all_p` (`after_all`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 可排序外部效果的 token 数据流 |
| `all_gather_p` (`all_gather`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | CudaMesh.all_gather / all_reduce_sum | 未验证 | 显式设备集合，未验证 JAX 具名设备轴及物理多卡 |
| `all_to_all_p` (`all_to_all`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | JAX 具名设备轴和集合通信语义 |
| `and_p` (`and`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.bitwise_* | 未验证 | 仅对整数做位运算，非浮点切空间 |
| `approx_top_k_p` (`approx_top_k`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 近似排序及误差参数 |
| `argmax_p` (`argmax`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.argmax / argmin | 未验证 | 离散索引，不提供浮点导数 |
| `argmin_p` (`argmin`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.argmax / argmin | 未验证 | 离散索引，不提供浮点导数 |
| `asin_p` (`asin`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | Tensor.asin | E | 限表中取样域 |
| `asinh_p` (`asinh`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | Tensor.asinh | E | 限表中取样域 |
| `atan_p` (`atan`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | Tensor.atan | E | 限表中取样域 |
| `atan2_p` (`atan2`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | atan2 | S | 排除原点及非有限值 |
| `atanh_p` (`atanh`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | Tensor.atanh | E | 限表中取样域 |
| `axis_index_p` (`axis_index`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | JAX 具名设备轴和集合通信语义 |
| `bessel_i0e_p` (`bessel_i0e`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 指数缩放的修正 Bessel I，J/Y 族不替代它 |
| `bessel_i1e_p` (`bessel_i1e`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 指数缩放的修正 Bessel I，J/Y 族不替代它 |
| `bitcast_convert_type_p` (`bitcast_convert_type`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 可追踪的逐位重解释转换 |
| `broadcast_in_dim_p` (`broadcast_in_dim`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | broadcast_as | S | 仅右对齐广播 |
| `call_p` (`eval_jaxpr`) | `jax.extend.core.primitives`, `jax.extend.core.primitives.closed_call_p` | 部分支持 | Program.replay | 未验证 | 内联受检程序，非通用 Jaxpr 调用约定 |
| `cbrt_p` (`cbrt`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | 可用实数基础算子分解 | 未验证 | 没有对应直接原语，未验证定义域、舍入或融合 |
| `ceil_p` (`ceil`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | ceil | R | 仅主值。Rivet 拒绝带轨迹输入，JAX 在此点有 JVP |
| `cholesky_p` (`cholesky`) | `jax.lax.linalg`, `jax.extend.core.primitives` | 部分支持 | linalg.cholesky | 未验证 | 只读选定三角，非正主元报错 |
| `cholesky_update_p` (`cholesky_update`) | `jax.lax.linalg` | 缺失 | — | 未验证 | 直接更新 Cholesky 因子 |
| `clamp_p` (`clamp`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | clamp | E | 静态上下界，排除端点 |
| `clz_p` (`clz`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 整数前导零、置位计数或乘积高位 |
| `complex_p` (`complex`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | ComplexTensor | 未验证 | 单独的交错分量类型，VJP 采用实内积，需转换共轭约定 |
| `concatenate_p` (`concatenate`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | cat | E | 限表中取样域 |
| `cond_p` (`cond`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | cond | E | 单结果，按数值选择分支 |
| `conj_p` (`conj`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | ComplexTensor | 未验证 | 单独的交错分量类型，VJP 采用实内积，需转换共轭约定 |
| `conv_general_dilated_p` (`conv_general_dilated`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.conv2d / Expr.conv2d | 未验证 | 已有分组和膨胀，未覆盖任意维度编号 |
| `convert_element_type_p` (`convert_element_type`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | cast | S | 仅 F32 与 F64 互转 |
| `copy_p` (`copy`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | copy | E | 限表中取样域 |
| `cos_p` (`cos`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | cos | S | 限表中取样域 |
| `cosh_p` (`cosh`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | Tensor.cosh | E | 限表中取样域 |
| `create_token_p` (`create_token`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 可排序外部效果的 token 数据流 |
| `cumlogsumexp_p` (`cumlogsumexp`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 累积对数和指数 |
| `cummax_p` (`cummax`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.cummin / cummax | 未验证 | 含离散索引输出，未对照逆序与并列 |
| `cummin_p` (`cummin`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.cummin / cummax | 未验证 | 含离散索引输出，未对照逆序与并列 |
| `cumprod_p` (`cumprod`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | cumprod | E | 限表中取样域 |
| `cumsum_p` (`cumsum`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | cumsum | E | 限表中取样域 |
| `custom_jvp_call_p` (`custom_jvp_call`) | `jax.extend.core.primitives`, `jax.custom_derivatives` | 部分支持 | custom_jvp / custom_vjp | 未验证 | 用户线性规则需满足验证器要求 |
| `custom_lin_p` (`custom_lin`) | `jax.extend.core.primitives` | 部分支持 | custom_jvp / custom_vjp | 未验证 | 用户线性规则需满足验证器要求 |
| `custom_vjp_call_p` (`custom_vjp_call`) | `jax.extend.core.primitives`, `jax.custom_derivatives` | 部分支持 | custom_jvp / custom_vjp | 未验证 | 用户线性规则需满足验证器要求 |
| `device_put_p` (`device_put`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.to_device / CUDA 显式拷贝 | 未验证 | 设备和异步策略不同，未验证分片 |
| `digamma_p` (`digamma`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | digamma | S | 限表中取样域 |
| `div_p` (`div`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | div | S | 限表中取样域 |
| `dot_general_p` (`dot_general`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | matmul | S | 矩阵乘法，未验证任意收缩维和精度选项 |
| `dynamic_slice_p` (`dynamic_slice`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.narrow | 未验证 | 仅宿主索引，缺少可追踪动态起点 |
| `dynamic_update_slice_p` (`dynamic_update_slice`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.slice_assign | 未验证 | 静态下标，未验证动态更新及越界截断 |
| `eig_p` (`eig`) | `jax.lax.linalg`, `jax.extend.core.primitives` | 部分支持 | linalg.eig | 未验证 | 仅简单实谱，不支持一般复特征对 |
| `eigh_p` (`eigh`) | `jax.lax.linalg`, `jax.extend.core.primitives` | 部分支持 | linalg.eigh | 未验证 | 实对称，特征值须可分离，符号约定固定 |
| `empty2_p` (`empty2`) | `jax.extend.core.primitives` | 缺失 | — | 未验证 | 指定内存空间和类型的空标量原语 |
| `eq_p` (`eq`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor 比较 | 未验证 | 结果是掩码，非浮点切空间 |
| `eq_to_p` (`eq_to`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 浮点全序比较，普通比较不保证相同的有符号零与 NaN 顺序 |
| `erf_p` (`erf`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | erf | S | 限表中取样域 |
| `erf_inv_p` (`erf_inv`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | erfinv | S | 限表中取样域 |
| `erfc_p` (`erfc`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | erfc | S | 限表中取样域 |
| `exp_p` (`exp`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | exp | S | 限表中取样域 |
| `exp2_p` (`exp2`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | 可用实数基础算子分解 | 未验证 | 没有对应直接原语，未验证定义域、舍入或融合 |
| `expm1_p` (`expm1`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | Tensor.expm1 | E | 限表中取样域 |
| `fft_p` (`fft`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | ComplexTensor.fft / ifft | 未验证 | 支持单逻辑轴及多种归一化，未验证多维复合 FFT |
| `floor_p` (`floor`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | floor | R | 仅主值。Rivet 拒绝带轨迹输入，JAX 在此点有 JVP |
| `gather_p` (`gather`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | gather | S | 固定整数索引，未验证任意窗口和越界策略 |
| `ge_p` (`ge`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor 比较 | 未验证 | 结果是掩码，非浮点切空间 |
| `get_p` (`get`) | `jax.extend.core.primitives` | 缺失 | — | 未验证 | 可变 Ref 的读取或交换和效果跟踪 |
| `gt_p` (`gt`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor 比较 | 未验证 | 结果是掩码，非浮点切空间 |
| `hessenberg_p` (`hessenberg`) | `jax.lax.linalg`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 显式 Hessenberg、Householder 或正交变换接口 |
| `householder_product_p` (`householder_product`) | `jax.lax.linalg`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 显式 Hessenberg、Householder 或正交变换接口 |
| `igamma_p` (`igamma`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 不完全 Gamma 或其形状参数微分 |
| `igamma_grad_a_p` (`igamma_grad_a`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 不完全 Gamma 或其形状参数微分 |
| `igammac_p` (`igammac`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 不完全 Gamma 或其形状参数微分 |
| `imag_p` (`imag`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | ComplexTensor | 未验证 | 单独的交错分量类型，VJP 采用实内积，需转换共轭约定 |
| `integer_pow_p` (`integer_pow`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | x**3 | E | 静态三次幂 |
| `iota_p` (`iota`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.arange | 未验证 | 一维序列可表示，未验证多轴与分片 |
| `is_finite_p` (`is_finite`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.is_finite | 未验证 | 离散掩码，无浮点输出 |
| `jit_p` (`jit`) | `jax.extend.core.primitives` | 部分支持 | jit | 未验证 | 依赖宿主编译器，特化接口不同 |
| `le_p` (`le`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor 比较 | 未验证 | 结果是掩码，非浮点切空间 |
| `le_to_p` (`le_to`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 浮点全序比较，普通比较不保证相同的有符号零与 NaN 顺序 |
| `lgamma_p` (`lgamma`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | lgamma | S | 限表中取样域 |
| `linear_solve_p` (`custom_linear_solve`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | custom_linear_solve | 未验证 | 矩阵自由求解，限一阶和可验证残差 |
| `log_p` (`log`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | log | S | 限表中取样域 |
| `log1p_p` (`log1p`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | Tensor.log1p | E | 限表中取样域 |
| `log2_p` (`log2`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | 可用实数基础算子分解 | 未验证 | 没有对应直接原语，未验证定义域、舍入或融合 |
| `logistic_p` (`logistic`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | sigmoid | S | 限表中取样域 |
| `lt_p` (`lt`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor 比较 | 未验证 | 结果是掩码，非浮点切空间 |
| `lt_to_p` (`lt_to`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 浮点全序比较，普通比较不保证相同的有符号零与 NaN 顺序 |
| `lu_p` (`lu`) | `jax.lax.linalg`, `jax.extend.core.primitives` | 部分支持 | linalg.lu | 未验证 | 显式 P、L、U，固定主元分支，输出结构不同 |
| `lu_pivots_to_permutation_p` (`lu_pivots_to_permutation`) | `jax.lax.linalg` | 缺失 | — | 未验证 | 单独的主元序列转置换接口 |
| `max_p` (`max`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | maximum | E | 无并列的逐元素选择 |
| `min_p` (`min`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | minimum | E | 无并列的逐元素选择 |
| `mul_p` (`mul`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | mul | S | 限表中取样域 |
| `mulhi_p` (`mulhi`) | `jax.lax` | 缺失 | — | 未验证 | 整数前导零、置位计数或乘积高位 |
| `name_p` (`name`) | `jax.extend.core.primitives` | 缺失 | — | 未验证 | 以名字选择重计算残差 |
| `ne_p` (`ne`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor 比较 | 未验证 | 结果是掩码，非浮点切空间 |
| `neg_p` (`neg`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | neg | S | 限表中取样域 |
| `nextafter_p` (`nextafter`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 沿目标方向取相邻浮点值 |
| `not_p` (`not`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.bitwise_* | 未验证 | 仅对整数做位运算，非浮点切空间 |
| `one_minus_square_p` (`one_minus_square`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | 可用实数基础算子分解 | 未验证 | 没有对应直接原语，未验证定义域、舍入或融合 |
| `optimization_barrier_p` (`optimization_barrier`) | `jax.lax` | 缺失 | — | 未验证 | 显式编译优化屏障 |
| `or_p` (`or`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.bitwise_* | 未验证 | 仅对整数做位运算，非浮点切空间 |
| `ormqr_p` (`ormqr`) | `jax.lax.linalg` | 缺失 | — | 未验证 | 显式 Hessenberg、Householder 或正交变换接口 |
| `pad_p` (`pad`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | pad_constant | E | 静态常数边界，内部填充为零 |
| `pmax_p` (`pmax`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | JAX 具名设备轴和集合通信语义 |
| `pmin_p` (`pmin`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | JAX 具名设备轴和集合通信语义 |
| `polygamma_p` (`polygamma`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | polygamma | S | 静态整数阶 2 |
| `population_count_p` (`population_count`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 整数前导零、置位计数或乘积高位 |
| `pow_p` (`pow`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | pow | S | 限表中取样域 |
| `ppermute_p` (`ppermute`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | JAX 具名设备轴和集合通信语义 |
| `psum_p` (`psum`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | CudaMesh.all_gather / all_reduce_sum | 未验证 | 显式设备集合，未验证 JAX 具名设备轴及物理多卡 |
| `qr_p` (`qr`) | `jax.lax.linalg`, `jax.extend.core.primitives` | 部分支持 | linalg.qr | 未验证 | 仅实数经济型，要求数值列独立 |
| `ragged_all_to_all_p` (`ragged_all_to_all`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | JAX 具名设备轴和集合通信语义 |
| `random_bits_p` (`random_bits`) | `jax.extend.core.primitives` | 缺失 | — | 未验证 | JAX 原始随机位流与算法协议 |
| `random_fold_in_p` (`random_fold_in`) | `jax.extend.core.primitives` | 部分支持 | RandomKey | 未验证 | 使用 SplitMix64，未承诺 JAX 键格式或逐位相同 |
| `random_gamma_p` (`random_gamma`) | `jax.extend.core.primitives`, `jax.random` | 缺失 | — | 未验证 | Gamma 分布随机采样 |
| `random_seed_p` (`random_seed`) | `jax.extend.core.primitives` | 部分支持 | RandomKey | 未验证 | 使用 SplitMix64，未承诺 JAX 键格式或逐位相同 |
| `random_split_p` (`random_split`) | `jax.extend.core.primitives` | 部分支持 | RandomKey | 未验证 | 使用 SplitMix64，未承诺 JAX 键格式或逐位相同 |
| `real_p` (`real`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | ComplexTensor | 未验证 | 单独的交错分量类型，VJP 采用实内积，需转换共轭约定 |
| `reduce_p` (`reduce`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 用户指定的通用归约区域和初值 |
| `reduce_and_p` (`reduce_and`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.all / any | 未验证 | 布尔归约，不覆盖通用整数归约语义 |
| `reduce_max_p` (`reduce_max`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | max | E | 排除并列和 NaN |
| `reduce_min_p` (`reduce_min`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | min | E | 排除并列和 NaN |
| `reduce_or_p` (`reduce_or`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.all / any | 未验证 | 布尔归约，不覆盖通用整数归约语义 |
| `reduce_precision_p` (`reduce_precision`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 按指定位宽降低指数与尾数精度 |
| `reduce_prod_p` (`reduce_prod`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | prod | E | 限表中取样域 |
| `reduce_sum_p` (`reduce_sum`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | sum | S | 限表中取样域 |
| `reduce_window_p` (`reduce_window`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 通用窗口归约或最小值窗口 |
| `reduce_window_max_p` (`reduce_window_max`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | max_pool2d / avg_pool2d | 未验证 | 限池化场景，未覆盖任意归约窗口 |
| `reduce_window_min_p` (`reduce_window_min`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 通用窗口归约或最小值窗口 |
| `reduce_window_sum_p` (`reduce_window_sum`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | max_pool2d / avg_pool2d | 未验证 | 限池化场景，未覆盖任意归约窗口 |
| `reduce_xor_p` (`reduce_xor`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 异或归约 |
| `regularized_incomplete_beta_p` (`regularized_incomplete_beta`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | betainc | S | 静态正参数，仅对 x 求导 |
| `rem_p` (`rem`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | fmod | R | 仅主值。Rivet 拒绝带轨迹输入，JAX 在此点有 JVP |
| `remat_p` (`remat2`) | `jax.extend.core.primitives` | 部分支持 | checkpoint | 未验证 | 单输入重计算，闭包捕获受限 |
| `remat_opt_p` (`remat_opt`) | `jax.custom_derivatives` | 缺失 | — | 未验证 | 自定义 VJP 的重算优化标记 |
| `reshape_p` (`reshape`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | reshape | S | 限表中取样域 |
| `rev_p` (`rev`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | flip | E | 限表中取样域 |
| `rng_bit_generator_p` (`rng_bit_generator`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | JAX 原始随机位流与算法协议 |
| `rng_uniform_p` (`rng_uniform`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | RandomKey.uniform | 未验证 | 均匀实数样本，流与重放策略不同 |
| `round_p` (`round`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | round | R | 仅主值。Rivet 拒绝带轨迹输入，JAX 在此点有 JVP |
| `rsqrt_p` (`rsqrt`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | Tensor.rsqrt | E | 限表中取样域 |
| `scan_p` (`scan`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | scan | 未验证 | 静态展开、单状态单结果 |
| `scatter_p` (`scatter`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.scatter | 未验证 | 具体索引写入，冲突和越界语义未对照 |
| `scatter_add_p` (`scatter-add`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | scatter_add | S | 固定整数索引，重复目标相加 |
| `scatter_max_p` (`scatter-max`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 最大、最小或乘法冲突归并 |
| `scatter_min_p` (`scatter-min`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 最大、最小或乘法冲突归并 |
| `scatter_mul_p` (`scatter-mul`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 最大、最小或乘法冲突归并 |
| `scatter_sub_p` (`scatter-sub`) | `jax.lax` | 部分支持 | Tensor.scatter_add 与 neg | 未验证 | 通过负增量表达，未验证重复和舍入 |
| `schur_p` (`schur`) | `jax.lax.linalg`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 公开 Schur 分解，eig 内部求解不等同于此接口 |
| `select_and_gather_add_p` (`select_and_gather_add`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | 极值池化的局部微分 | 未验证 | 仅池化规则，缺少通用选择和窗口接口 |
| `select_and_scatter_p` (`select_and_scatter`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 可定制的选择与散射归约区域 |
| `select_and_scatter_add_p` (`select_and_scatter_add`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | 极值池化的局部微分 | 未验证 | 仅池化规则，缺少通用选择和窗口接口 |
| `select_n_p` (`select_n`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | where_cond | E | 两个候选，固定布尔掩码 |
| `sharding_constraint_p` (`sharding_constraint`) | `jax.lax`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 编译区域内的分片约束 |
| `shift_left_p` (`shift_left`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.bitwise_*_shift | 未验证 | 符号和 dtype 决定位移行为，未逐宽度对照 |
| `shift_right_arithmetic_p` (`shift_right_arithmetic`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.bitwise_*_shift | 未验证 | 符号和 dtype 决定位移行为，未逐宽度对照 |
| `shift_right_logical_p` (`shift_right_logical`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.bitwise_*_shift | 未验证 | 符号和 dtype 决定位移行为，未逐宽度对照 |
| `sign_p` (`sign`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | sign | R | 仅主值。Rivet 拒绝带轨迹输入，JAX 在此点有 JVP |
| `sin_p` (`sin`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | sin | S | 限表中取样域 |
| `sinh_p` (`sinh`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | Tensor.sinh | E | 限表中取样域 |
| `slice_p` (`slice`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | narrow | E | 静态单位步长 |
| `sort_p` (`sort`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | sort | E | 无并列的单键排序 |
| `split_p` (`split`) | `jax.lax` | 部分支持 | split_with_sizes | E | 仅检查第二段输出 |
| `sqrt_p` (`sqrt`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | sqrt | S | 限表中取样域 |
| `square_p` (`square`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | Tensor.square | E | 限表中取样域 |
| `squeeze_p` (`squeeze`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | unsqueeze / squeeze | E | 限表中取样域 |
| `stack_p` (`stack`) | `jax.lax` | 等价 | stack | E | 限表中取样域 |
| `stage_p` (`stage`) | `jax.lax` | 缺失 | — | 未验证 | 显式提升当前 JAX trace 层级 |
| `stop_gradient_p` (`stop_gradient`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | stop_gradient | S | 限表中取样域 |
| `sub_p` (`sub`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | sub | S | 限表中取样域 |
| `svd_p` (`svd`) | `jax.lax.linalg`, `jax.extend.core.primitives` | 部分支持 | linalg.svd | 未验证 | 经济型实分解，向量梯度要求奇异值分离 |
| `swap_p` (`swap`) | `jax.extend.core.primitives` | 缺失 | — | 未验证 | 可变 Ref 的读取或交换和效果跟踪 |
| `symmetric_product_p` (`symmetric_product`) | `jax.lax.linalg` | 部分支持 | linalg.gram_update | 未验证 | 只覆盖特定对称秩更新形式 |
| `tan_p` (`tan`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | Tensor.tan | E | 限表中取样域 |
| `tanh_p` (`tanh`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | tanh | S | 限表中取样域 |
| `threefry2x32_p` (`threefry2x32`) | `jax.extend.core.primitives` | 缺失 | — | 未验证 | JAX 原始随机位流与算法协议 |
| `tile_p` (`tile`) | `jax.lax` | 等价 | repeat | E | 限表中取样域 |
| `top_k_p` (`top_k`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | topk | E | 只对照值输出，未对照索引槽 |
| `transpose_p` (`transpose`) | `jax.lax`, `jax.extend.core.primitives` | 等价 | permute | S | 限表中取样域 |
| `triangular_solve_p` (`triangular_solve`) | `jax.lax.linalg`, `jax.extend.core.primitives` | 部分支持 | linalg.triangular_solve | 未验证 | 左右与转置实数求解，未验证复共轭 |
| `tridiagonal_p` (`tridiagonal`) | `jax.lax.linalg`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 三对角专用分解或求解 |
| `tridiagonal_solve_p` (`tridiagonal_solve`) | `jax.lax.linalg`, `jax.extend.core.primitives` | 缺失 | — | 未验证 | 三对角专用分解或求解 |
| `unstack_p` (`unstack`) | `jax.lax` | 部分支持 | get_on_dim | E | 仅检查第一个输出 |
| `while_p` (`while`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | while_loop | 未验证 | 显式最大步数，见动态循环对照 |
| `xor_p` (`xor`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | Tensor.bitwise_* | 未验证 | 仅对整数做位运算，非浮点切空间 |
| `zeta_p` (`zeta`) | `jax.lax`, `jax.extend.core.primitives` | 部分支持 | zeta | S | 静态 s=2.5，仅对 q 求导 |

## 复验

在同一个已安装 Rivet 和 JAX CPU 的 Python 环境中运行。更新快照还需安装 PyTorch，并指定扩展构建方式。

```bash
JAX_PLATFORMS=cpu .venv/bin/python bench/validation/check_jax_inventory.py --check
JAX_PLATFORMS=cpu .venv/bin/python bench/validation/check_jax_inventory.py --record --profile release
```
