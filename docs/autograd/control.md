# 分支、循环与隐式求解

这些接口在 Rust 中位于 `rivet_core::autograd`，Python 位于 `rivet.autograd`。

## 单结果分支

Rust 用 `cond(&predicate, on_true, on_false)` 和 `switch(&index, branches)` 执行无参闭包。branch_index 也可直接解析选择器。追踪时在 Expr 上调用 cond 或 switch，显式传入分支 Program 和操作数切片。Python 形式为 `cond(pred, true_fun, false_fun, *operands)` 和 `switch(index, branches, *operands)`。至少提供一个操作数。条件为零时走假分支。switch 要求有限整数，超界下标截至首尾。

具体标量只调用选中的函数。符号选择器在独立的作用域中各追踪一次，检查操作数和单结果规格。跨作用域的数据依赖须通过操作数显式传入。可用 Rust 的 Branch::branches() 或 Python 的 Primitive.branches 检查分支体。选择器导数为零，操作数按独立位置求导。标量分支只读取选中分支的系数。映射后的分支计算各分支的整批结果再逐样本选择，保留共享系数的完整形状。当前原生编译拒绝动态分支。

```python
from rivet import Tensor
from rivet.autograd import cond, make_ir, scan

x = Tensor(3.)
choose = make_ir(lambda flag, a: cond(flag, lambda z: z.square(), lambda z: -z, a), x, x)
y, push = choose.linearize()(Tensor(1.), x)
assert y.item() == 9 and push(Tensor(0.), Tensor(2.)).item() == 12
carry, ys = scan(lambda c, a: (c + a, c + a), Tensor(0.), Tensor([1., 2., 3.]))
assert carry.item() == 6 and ys.numpy().tolist() == [1., 3., 6.]
```

## 循环

| 接口 | 执行与微分约定 |
| --- | --- |
| scan、scan_with | 沿首轴遍历。单步返回新状态和单步输出。反向扫描仍按原索引排列输出。空序列不调用回调，单步规格使用 output_spec 或初值规格。Rust 由 ScanOptions 指定选项。 |
| fori_loop | 静态整数上下界，左闭右开。Rust 与 Python 均接收 body(index, carry)。静态循环与 scan 在 SSA 中按步展开，支持 JIT 和高阶变换。 |
| dynamic_fori_loop | Python 用 fori_loop 的整数 Tensor 边界及 max_steps。Rust 用 LoopBound。执行前检查步数，超限拒绝。 |
| while_loop | 必须给出 max_steps。谓词读取脱离当前记录的状态。条件仍成立且已达上限时报告错误。 |

状态的形状、类型和设备必须保持不变。eager 动态循环保存实际执行路径供反向重用，空间随步数增长。不会在反向重跑用户回调。静态 SSA 展开会随步数增加程序大小。

SSA 的有界循环要求单张量状态。Rust 使用 Expr::dynamic_fori_loop 和 Expr::while_loop，传入已追踪的程序。Python 在初值为 Expr 时使用同名函数和 max_steps 选项，条件与循环体各追踪一次。用 Expr.lt 或 lt_scalar 产生数值形式的离散谓词。动态上下界使用与状态同类型的标量，要求是可精确表示的整数，绝对值小于 F32 的 2²⁴ 或 F64 的 2⁵³。JVP 和 VJP 不对边界或条件求导。程序按预算展开为条件区域并在执行时检查是否超限。动态循环可解释和批量执行，暂不支持原生编译。Program.effects 列出显式随机键、流批轴数和运行时循环检查。路径从零计数，交替记录指令序号和区域序号，不记录宿主语言回调的外部副作用。

## 隐式求解

custom_linear_solve 解 A(p)x = b，custom_root 解 F(x,p) = 0。Python 通过 params 传入张量参数，回调分别接收 (x, *params)。Rust 回调接收 x 和参数切片，容差由 SolveOptions 指定。求解器接收一个 ImplicitOperator 和右端或初始猜测，可使用矩阵自由方法。Rust 调用算子的 apply，Python 直接调用对象。调用者需要提供转置求解器，求根另需线性化系统的求解器。

局部雅可比必须可逆。对解方程求一阶导数，求解迭代和初值不参与求导。线性系统的方向方程为 A dx = db − dA x。求根的方向方程为 Fₓ dx = −Fₚ dp。反向求解相应的转置系统。残差无穷范数须不超过 atol + rtol × 参考值，参考值分别取右端和初始残差的无穷范数。非有限值和未收敛会报错。当前不支持二阶隐式微分。

## 重计算、特化与存储移交

checkpoint 在重放时只允许显式输入、由当前回调产生的中间量及自定义微分规则所需的局部方向。外层已追踪的值必须显式传入。同源闭包在回调前计算出的值不会因与参数共享祖先而取得许可。

Rust 的 jit_with_static 可使用 (PrimitiveId, RandomKey) 作为特化键。Python jit 的 static_argnums 可以选择相同的不可变对象。传入新版本身份或新流会分别特化。已经编译的程序保留旧分解。修改闭包中未显式传入的字段不会触发缓存失效。当前按完整形状、类型、设备和静态值分别编译。

Rust 的 `compiled.run_donated(inputs, donor_index)` 取得输入向量的所有权。Python 使用 `compiled.run_donated(*args)`，在一处输入叶子传入 `DonationBuffer(tensor)`。两个接口都返回结果与实际复用标记。Python 可通过 consumed 查看状态，所有别名共享同一次消费，签名检查或执行失败也不能重复使用已消费的移交对象。

仅同步 CPU、单输出、逐元素单循环、无临时存储、规格匹配且完整连续的独占输入可复用。视图、其他引用、残差、外层微分和不满足条件的程序走正常分配路径。仍持有原 Tensor 的 Python 变量会阻止复用。未授权的普通调用不会移交输入。

## 嵌套表达式与受检重计算

Rust 在追踪内部调用 linearize_expr(outputs, targets)，返回 ExprLinearMap。其 apply 接收当前轨迹的方向，transpose 返回经逆序验证的映射。hessian_expr 给出按输出、第一参数、第二参数排列的块，hvp_expr 直接计算单方向曲率积。linear_transpose_expr 对原表达式检查相对于形式参数的齐次性。使用相同值作为多个参数时，可用独立 reshape 恒等表达式区分形式位置。Expr::capture 仅允许在活跃轨迹中引入未追踪常量。

Python 中的 make_ir 和 jit 自动分派 jvp、vjp、linearize、linear_transpose、jacfwd、jacrev、jacobian、hessian 和 hvp。也可直接调用 linearize_expr、hessian_expr 和 Expr.capture。表达式与系数绑定到当前 arena，不能把句柄带出追踪作用域。闭包中的常量参数可提升为独立的形式位置，外层活跃表达式作为系数继续求导。空参数树保留输出结构。Jacobian 逐块生成基向量，Hessian 在构造基之前检查总结果预算。

checkpoint 在 SSA 中接受一个参数和一个结果。Rust 用 x.checkpoint(&body)，Python 用 checkpoint(f, x)。Program.effects 标记区域及其内部的随机键和运行时检查。直接线性化保存区域输入，正向与转置在应用时重算所需系数。生成原生代码前展开重计算区域并重新验证签名。只将纯计算放入该区域，外部写入无法被追踪或回滚。

## 控制流的微分支持

下表针对 CPU，选择器、循环边界和谓词均按离散决策处理。反向只针对可微操作数及状态。动态循环要求给出有限的 max_steps。

| 操作 | JVP | VJP | SSA 执行边界 |
| --- | --- | --- | --- |
| cond | 支持 | 支持 | 区域解释，按条件选择 |
| switch | 支持 | 支持 | 区域解释，按受限下标选择 |
| scan | 支持 | 支持 | 静态步数展开，循环体需支持目标变换 |
| 静态 fori_loop | 支持 | 支持 | 按整数区间展开 |
| 动态 fori_loop | 支持 | 有界 | 解释条件区域，检查最大步数 |
| while_loop | 支持 | 有界 | 按实际终止条件选择路径，超限报错 |

[动态边界对照](../../tests/autograd/compiler/test_autograd_dynamic_loops.py)将上界作为 JIT 的运行时参数传给 JAX 0.11.2，以免常量折叠改变 fori_loop 的实现。两种动态循环的 JVP 都与 JAX 对齐。相同条件下 JAX 拒绝反向，Rivet 另测有界反向结果。[区域测试](../../tests/autograd/compiler/test_autograd_loop_regions.py)覆盖改写后复用、不同批样本的终止条件及预算错误。此处的支持不代表每个区域都能生成原生代码。
