# 复数与混合精度

## 复数存储与运算

Rust 从 `rivet_core` 引入 `ComplexTensor` 和 `ComplexDType`，函数变换位于 `rivet_core::autograd`。Python 从 `rivet` 引入 `ComplexTensor`，从 `rivet.autograd` 引入函数变换。复数数组使用独立类型。CPU 上，complex64 和 complex128 分别用一对 F32 和 F64 分量表示，逻辑形状不包含最后的长度 2 存储轴。构造时若分量轴步长不为 1，则物化交错存储。用 `from_packed` 解释已有分量对，或用 `from_parts` 从实部与虚部构造。后者按逻辑轴广播并提升到较宽的分量类型。

Python 的 `C.from_numpy` 复制到自有存储，支持非连续输入。`z.numpy()` 对已脱离微分记录的值提供保活的只读 NumPy 视图。实张量参与运算时虚部为零，实部精度参与提升。Python 标量沿用接收者的复数精度。矩阵乘法不会自动共轭。Python 的 `z.T` 只交换最后两个逻辑轴，`z.H` 还取共轭，对应 Rust 的 `t()` 与 `hermitian()`。

FFT 沿逻辑轴执行。backward 的正变换不缩放，逆变换除以 n。forward 的正变换除以 n，逆变换不缩放。ortho 的正逆变换均除以 √n。转置传播取复线性变换的共轭转置。改变变换长度时，反向会裁掉前向补零的分量、给前向截断的输入位置补零。

## 求导约定

切向量和余切向量均按实、虚分量顺序打包。配对使用实内积

```text
〈u,v〉 = Re Σ conj(uᵢ) vᵢ
```

复数输出允许非全纯函数。令 z=x+iy，f=u+iv。JVP 使用分块实雅可比 [[uₓ,uᵧ],[vₓ,vᵧ]] 乘以方向的两个实分量，VJP 用同一个矩阵的转置乘以种子的两个实分量。`conj` 的前向方向和反向种子都取共轭。若 f(z)=Az，则转置结果为 Aᴴw。复数输出的命令式 backward 必须提供显式复数种子，形状与精度均须匹配。

| 任务 | Rust / Python 入口 | 返回 |
| --- | --- | --- |
| 在固定点复用 | complex_linearize(f, z) | 主值和线性映射，可用 apply(v)、transpose(w) 和 apply_once(v) |
| 单一方向 | complex_jvp(f, z, v) | 主值和 Jv |
| 复数输出反传 | complex_vjp(f, z) | 主值和可复用的 pullback |
| 实标量目标 | complex_value_and_grad(f)(z)、complex_grad(f)(z) | 梯度为 ∂L/∂x + i∂L/∂y，前者同时给出实标量主值 |
| 全纯复标量 | holomorphic_grad(f)(z) | 复导数，不额外取共轭 |

例如 L=Σ |z|⁴，梯度为 4|z|²z，对方向 d 的 Hessian 向量积为 4|z|²d + 8 Re(conj(z)d)z。这里的乘法均逐元素执行。全纯接口以两次反传检查 VJP(i)=i VJP(1)，再返回 conj(VJP(1))。检查逐个复数坐标进行，用四个实偏导绝对值的最大值归一化，排除非有限偏导。若输入或输出为 complex64，允许误差为 2×10⁻⁵，否则为 2×10⁻¹²。零矩阵通过。这只是当前点的数值检查，不能据此判断邻域内是否全纯。

```python
from rivet import ComplexTensor as C
from rivet.autograd import complex_grad, complex_jvp, holomorphic_grad

z = C(2 + 3j)
assert complex_grad(lambda t: t.abs_square())(z).numpy().item() == 4 + 6j
cube = lambda t: t * t * t
assert holomorphic_grad(cube)(z).numpy().item() == -15 + 36j
_, dy = complex_jvp(lambda t: t.conj(), z, C(1 - 2j))
assert dy.numpy().item() == 1 + 2j
```

JAX 对复数余切使用双线性配对 Re Σ uv。对照时，传给 JAX 的余切先取共轭，再对返回值取共轭。实损失梯度要先把 JAX 结果转为 Rivet 约定，再对转换后的梯度做 JVP。普通 JVP 无需转换。PyTorch 的实损失梯度和带种子的 VJP 直接对照，导出 NumPy 前须解析延迟的共轭视图。

## 混合精度输入

显式 autocast 作用域内，函数变换将选中的 F16/BF16 输入提升到 F32，未选位置保留原值。其方向、累加和返回的梯度使用 F32，退出作用域后复用映射仍遵守追踪时的 F32 规格。Jacobian 和 Hessian 的输出预算也按提升后的精度计算。F64 输入维持 F64。不启用 autocast 时，直接把半精度输入选为普通梯度目标会报错。原半精度对象不会建立持久梯度槽。

- `MixedPrecision.promote_input` 仅提升输入，已有 F32/F64 的外层历史保留。
- `master_parameter` 创建独立叶子。半精度数据使用 F32 主参数，F64 主参数保留精度。`compute_copy` 显式生成脱离记录的低精度副本。
- autocast 的乘法与归约按各自策略执行。低精度乘数先舍入，矩阵乘法以 F32 累加，普通矩阵乘法结果还会舍入到计算精度并提升为 F32。反向保留 F32 种子。详见[混合精度算子规则](mixed-precision.md)。
- LossScaler 在同一轮的微批间共用缩放因子。step 在未缩放的梯度均有限时才调用更新回调，非有限值会跳过整次更新，动态策略同时回退缩放因子。梯度槽不会由 step 自动清空。损失缩放不能恢复前向已经溢出的数值。

## 复验

```bash
cargo test -j 12 -p rivet-core --features autograd --test tensor_complex --test autograd_complex --test autograd_precision_inputs --test autograd_precision --test autograd_mixed_precision --test autograd_scaler
maturin develop --release -j 12
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q -rs \
  tests/tensor/test_tensor_complex.py \
  tests/autograd/precision/test_autograd_complex.py \
  tests/autograd/precision/test_autograd_precision_inputs.py \
  tests/autograd/precision/test_autograd_precision.py \
  tests/autograd/precision/test_autograd_mixed_precision.py \
  tests/autograd/precision/test_autograd_scaler.py
```

Python 参考测试需要 JAX 和 PyTorch。验收时检查跳过数量。复数样例固定 NumPy 种子 2702，采用非方形映射 f(z)=(z²+conj(z))A，比较实部和虚部的显式分块、复数 JVP/VJP、实损失梯度和高阶方向导数。另用矩形 DFT 矩阵核对变换长度变化时的转置。
