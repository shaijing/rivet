# Rust 与 Python 的自动微分契约

[目录](README.md) · [数学定义](design.md) · [资源管理](execution.md)

以下是拟议接口。Rust 返回的可失败结果用 `Result` 表示，Python 通过 PyO3 调用同一实现。表中省略命名空间、泛型和可选参数。

| 目的 | Rust 示意 | Python 示意 |
| --- | --- | --- |
| 标量目标 | `value_and_grad(f, &x)?` | `value_and_grad(f)(x)` |
| 单次方向导数 | `jvp(f, &x, &v)?` | `jvp(f, x, v)` |
| 固定点复用 | `let (y, l) = linearize(f, &x)?;` | `y, l = linearize(f, x)` |
| 转置已有映射 | `linear_transpose(&l)?.apply(&w)?` | `linear_transpose(l).apply(w)` |
| 反向函数 | `let (y, pb) = vjp(f, &x)?;` | `y, pb = vjp(f, x)` |
| 一次性执行 | `pb.apply_once(w)?` | `pb.apply_once(w)` |
| 训练 | `loss.backward()?;`、`x.grad()`、`x.zero_grad()?` | `loss.backward()`、`x.grad`、`x.zero_grad()` |

## 调用边界

- `grad` 要求可微标量输出，`value_and_grad` 返回值在前。只有形状为 `()` 的实标量可省略反向种子。显式方向和种子逐叶匹配树、shape、dtype 和设备，禁止隐式广播。`has_aux` 只给主结果播种。
- 函数式参数按位置独立。即使 `f(a,b)=sum(a*b)` 的两个实参是同一个张量，两个位置也分别返回 `b` 和 `a`。命令式 `sum(x*x)` 对同一叶子累计 `2*x`。未使用的浮点位置返回同形零，静态元数据不参与求导。
- `apply` 可重复使用且不会再次调用原始函数，显式 remat 区域可重算。Python 的 `apply_once` 在进入消费调用时取走 Rust 句柄，即使执行失败也保持已消费状态。所有 Python 别名再次访问都报错。
- 首期约定 `backward` 成功提交后消费本次输出的反传记录，同一输出再次调用报已消费。失败时保留记录，允许更正种子后重试。共享前缀的其他输出和独立 pullback 继续有效。需要重复应用时可持有可复用 pullback 或重新前向。累加跨前向保留，`zero_grad` 清空槽。高阶求导走可组合的函数变换。是否保留记录与梯度是否继续可微分别定义。
- 两端错误保留类别、原语、变换栈、叶子路径与预期和实际规格。缺失规则、过期句柄、残差版本冲突及未验证程序分别诊断。禁止把未知导数返回为零。

## 首个双端共享用例

沿用[广播平方和](design.md)，使用 CPU F64。Rust 和 Python 读取相同数据，分别跑 eager、一般 SSA 解释和线性程序解释。以下结果由公式直接计算。

| 项目 | 数值 |
| --- | --- |
| 输入 | `x=[[1,2],[3,4]]`，`b=[1,-1]` |
| 中间值与结果 | `z=[[2,1],[4,3]]`，`y=30` |
| 方向 | `dx=[[1,0],[0,1]]`，`db=[1,0]` |
| JVP | `dz=[[2,0],[1,1]]`，`dy=22` |
| VJP，种子 2 | `cx=[[8,4],[16,12]]`，`cb=[24,16]` |
| 内积 | `2*22 = (8+12)+24 = 44` |
| backward，默认种子 | 两次独立前向各反传一次，第一次梯度是上述 VJP 的一半，第二次累加后等于该 VJP |

预置非零梯度槽再调用所有函数式入口，旧值应保持不变。用同一个 pullback 依次传入 2、0、−1，检查线性缩放和前向计数。再传形状为 `[1]` 的错误种子，检查无部分提交。改变偏置重新求值，验证旧句柄仍对应旧点，新句柄使用新残差。

## M1 函数句柄

`linearize` 返回的即时映射可以通过 Rust `verified()` 和 Python `verified()` 冻结为 LinearMap。Rust 的 `transposed()` 和 Python 的 `linear_transpose(mapping)` 对这一映射执行受检转置。保留接收函数及输入示例的调用形式，检查记录到的操作是否满足齐次线性条件。当前检查拒绝方向的自乘、仿射偏移、非线性原语，以及将方向作为比较条件或经 detach 藏入系数的路径。验证器只能检查 Rivet 可见的操作。

Python 的 pullback 和 pushforward 都可用 `apply` 或直接调用。调用 `apply_once` 时所有别名立即失效，种子树校验失败也不会恢复。已经开始的并发 apply 持有独立引用，可以完成执行。Rust 的同名方法按值消费句柄。可复用调用和一次性调用均不会修改参数的持久梯度槽。

## 命令式记录的生命周期

默认调用成功后，同一输出及其别名再次执行 backward 会收到 `Consumed`。多根调用只保留一份消费状态，同一输出出现多次时仍合并全部种子。种子校验、回调、数值检查或提交准备失败均释放预留，允许重试。并发调用中若记录正被独占，另一调用会收到 `BackwardInProgress`。只有显式根受消费限制，其他输出仍可通过共享边使用前缀。叶子清零不会重置消费状态。

有意多次累积时，Rust 使用 `backward_retain(&loss, None)` 或 `backward_many_retain(&outputs, &seeds)`。Python 使用 `loss.backward(retain_graph=True)` 或 `backward_many(outputs, seeds, retain_graph=True)`。最后一次可以用默认调用消费。保留操作不能复活已消费的记录，也不会让叶子槽保存可微历史。只读梯度查询与写槽的消费状态分开管理，图节点会在最后一个输出或计划句柄释放后回收。

## 结构化变换的签名与诊断

Rust 的 `Linearization::input_specs()` 和 `output_specs()` 分别列出方向和转置种子的规格。单输出 Pullback 与 MultiPullback 都提供 `seed_specs()`。Python 对应只读属性 `input_specs`、`output_specs` 和 `seed_specs`。规格按主值树展平顺序排列，保留重复张量的每个位置。静态配置不占张量槽。批量种子在每个规格前再增加相同长度的批轴。

树结构匹配但方向或种子的 shape、dtype、设备不匹配时，稠密树映射在 SeedMismatch 中给出首个错误路径。例如 `$["weights"][1]` 指向 weights 列表的第二项。Python 接受多个位置参数的映射还会在路径开头列出参数位置。仅在错误路径中创建字符串，正常求导无需展平路径名。一次性句柄的消费规则不受诊断影响。

Python 的 argnums 以声明位置选择显式传入的参数，包括关键词参数，元组按请求顺序返回。未选择的默认配置和闭包捕获不占所选梯度槽。Rust 可使用 Argnums 或 grad_wrt 选择参数，使用闭包传入静态配置。整数索引在符号变换中使用 NoTangent，不能作为普通梯度目标。has_aux 的辅助输出不接收种子。多参数 Hessian 的每个块按输出、第一参数、第二参数的轴顺序排列。

## 公开接口检查

[Python 测试](../../tests/autograd/validation/test_autograd_public_api.py)在安装扩展后读取 `autograd.pyi`，对照 `rivet.autograd.__all__`、别名、公开类的方法和属性。对每条函数重载，按必选参数、全部位置参数和关键词参数三种方式检查运行时签名。PyO3 对部分 Rust 默认表达式仅显示省略号，这些默认值由实际调用覆盖。动态表达式的 `item()` 和 `numpy()` 总是抛出 TypeError，类型声明为 `Never`。

[Rust 测试](../../crates/rivet-core/tests/autograd/validation/autograd_public_api.rs)与 Python 读取[同一份 CPU F64 用例](../../crates/rivet-core/tests/fixtures/autograd_extensions.json)。在 `x=2`、方向 `d=3` 处，平方函数的梯度为 4，二阶导数为 2，沿方向的二阶 Taylor 系数为 9，二阶方向导数为 18。单样本的 Gauss–Newton 与经验 Fisher 乘积均为 48。稀疏 Jacobian 和 Hessian 复用上述梯度与二阶导数。以 2 为初值，常数斜率 2 在单位时间上积分得到 4。单变量岭回归解为 `x*d/(x*x+x)=1`。

```bash
cargo test -j 12 -p rivet-core --features autograd --test autograd_public_api
maturin develop -j 12
.venv/bin/python -m pytest -q tests/autograd/validation/test_autograd_public_api.py
```
