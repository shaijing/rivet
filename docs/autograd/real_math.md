# 实数求解、分解与特殊函数

Rust 的数组接口是 Tensor 方法。Python 在 rivet.linalg 中提供矩阵运算，输入全部为 NumPy 数组时返回 NumPy 结果，包含 Tensor 时保留 Tensor 及其微分历史。下列矩阵接口适用于 CPU F32/F64 的 eager 路径。SSA 的单独覆盖见[差距表](operator_matrix.md)。

## 线性系统

- solve 解 AX=B。Rust 的 solve_with_options 和 Python 的 transpose、vector 选项控制转置及右端类型。默认一维右端为向量，批向量须显式指定。矩阵和右端的批轴可广播。方向满足 A dX=dB−dA X，反向复用转置求解。inverse 以单位阵为右端。
- det 在奇异点使用带符号子式求导，成本可能显著高于可逆情形。空方阵行列式为 1。slogdet 返回符号和绝对值的自然对数，符号无切向。奇异时返回 (0, −∞)，对数项的反向求解报错。
- cholesky 默认只读取下三角，返回 L 使 A=L Lᵀ。upper=true 时只读取上三角，返回 U 使 A=Uᵀ U。F32 输入也使用 F64 工作区。未选三角的值和方向不参与计算。非正或非有限主元导致错误，诊断包含展平批次和主元位置。cholesky_solve 接受分解后的因子和右端。
- sparse_solve 接受一个零基 CSR 方阵的值、列下标、行指针和右端向量或矩阵。转置与重复项累加均受支持。仅值和右端参与求导。F64 部分选主元消元不先构造稠密方阵，填充最坏仍可占平方级空间。

## 分解的有效域

| 接口 | 约定与限制 |
| --- | --- |
| qr | 经济型分解，R 对角线为正。要求前 min(m,n) 列数值独立。 |
| lu | A=P L U，主元选择和 P 视为离散。零主元拒绝，主元并列时跨分支的导数无定义。 |
| lstsq、pinv | 对被求导矩阵要求满数值秩。未追踪秩亏矩阵通过截断奇异值求最小范数解，截断阈值为最大边长乘机器精度乘最大奇异值。 |
| eigh、eigvalsh | 对称实矩阵，读取指定三角，特征值递增。向量按列排列，绝对值最大分量取正。向量导数需要分离的谱和局部稳定的符号选择。 |
| eig | 实 Schur 主值和特征方程的微分，仅限简单实谱。非实、重根、缺陷、病态或不收敛时拒绝。 |
| svd、svdvals | 薄分解返回 U、s、Vh，保留非负奇异值。奇异向量的导数要求非零且数值可分离的奇异值，符号切换点不保证连续。 |
| matrix_power、matrix_exp | 整数负幂要求可逆，零次幂为单位阵。矩阵指数不依赖特征向量的可微性，允许重复特征值。 |

## 特殊函数

Tensor 与 Expr 提供 erf、erfc、erfinv、gamma、lgamma、digamma、polygamma、beta、betainc、bessel_jn、bessel_yn、zeta 和 log_ndtr。lgamma 表示 log|Γ|。polygamma 的阶数为静态非负整数。beta 对两个正实参数求导。x.betainc(a,b) 的形状参数为正的静态常数，仅对 x 求导。q.zeta(s) 为 Hurwitz ζ(s,q)，要求 s>1，s 固定，仅对 q 求导。Bessel 接口使用静态整数阶。域外、极点和端点由[数值回归](../../tests/autograd/operators/test_autograd_special.py)逐项约束。特殊函数的原生编译只支持具有相应 lowering 的操作，显式编译失败时不切回解释器。
