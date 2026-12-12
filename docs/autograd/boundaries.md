# 自动微分数值边界

本组回归覆盖 CPU 的 eager、解释执行的导数程序和原生编译路径。数学定义明确时以解析结果为准。定义域外的值、空归约和精度转换分别按各自约定检查。[JAX x64 对照记录](results/boundaries_cpu.json)使用 JAX 0.11.2，非有限数采用字符串编码。

## 张量幂

令 f(x,y) = xʸ。固定 x = 0 时，y > 0 上的函数恒为 0，指数偏导也为 0。旧版 `Program.grad()` 直接计算 xʸ log(x)，产生 0 × (−∞) = NaN。广播共享指数时，一个零基数就可能污染整列的梯度。另一处缺陷发生在 x = y = 0，底数偏导使用 0 × 0⁻¹，违反了 Rivet 对固定零次幂的约定。

[线性化规则](../../crates/rivet-core/src/autograd/ir/linear/nonlinear.rs)现在对零基数且正指数的元素先把对数的参数改为 1。计算底数偏导时仅在 x = y = 0 处把 y − 1 换为 0。比较谓词不求导，逐元素区分两个符号的零和任意非零值。[CPU 代码生成](../../crates/rivet-core/src/autograd/ir/codegen.rs)支持广播的 `Less`，编译导数可执行同一规则。

下表的每个结果均按 (底数偏导, 指数偏导) 排列。正负零在数值比较中视为相等。对负零的一次幂，eager 的指数偏导为 +0，IR、编译与 JAX 为 −0。

| (x, y) | Rivet 三条路径 | JAX | 解释 |
| --- | --- | --- | --- |
| (0, 0.5) | (+∞, 0) | (+∞, 0) | 底数的右侧斜率发散 |
| (−0, 1) | (1, 0) | (1, 0) | 固定一次幂为恒等函数 |
| (0, 2) | (0, 0) | (0, 0) | 平方在原点的一阶导数为零 |
| (0, 0) | (0, −∞) | (NaN, 0) | 按固定零次幂恒为 1 处理底数偏导，指数方向在此不连续 |
| (0, −1) | (−∞, −∞) | (−∞, NaN) | 零的负幂无有限实数值 |
| (−2, 2) | (−4, NaN) | (−4, NaN) | 在负基数上没有连续的实指数邻域 |
| (2, 0) | (0, log 2) | (0, log 2) | 正基数对指数可微 |

表中未定义点的 NaN 和无穷大只描述实现行为。尤其不能把 (0, 0) 处某一个方向的返回值当作函数在该点可微的证据。

## 饱和区的舍入

原有[算子对照](../../bench/validation/check_autograd_matrix.py)使用 0.6、0.9、1.2、1.5，没有覆盖饱和尾部。旧 eager 通过 1 − sigmoid(x) 或 1 − tanh²(x) 计算斜率，主值舍入到 1 或 −1 时会丢掉仍可表示的导数。[一元反向规则](../../crates/rivet-core/src/autograd/rules/unary.rs)改用 σ(x)σ(−x) 与 4σ(2x)σ(−2x)。标量核复用 exp(−|x|)，嵌套反向中的曲率也使用相同的稳定乘积。

| 输入 | Rivet 一阶 | Rivet 二阶 | Rivet 三阶 | JAX 一至三阶 |
| --- | --- | --- | --- | --- |
| sigmoid(+40) | 4.248e−18 | −4.248e−18 | 4.248e−18 | 均为零 |
| sigmoid(−40) | 4.248e−18 | 4.248e−18 | 4.248e−18 | 与 Rivet 一致至表中精度 |
| tanh(+20) | 1.699e−17 | −3.399e−17 | 6.797e−17 | 均为零 |
| tanh(−20) | 1.699e−17 | 3.399e−17 | 6.797e−17 | 均为零 |

这些点的真实导数非零。取主导项 exp(−40) 和相应系数作为参考，高次修正的相对量级约为 1e−17。测试使用相对容差 1e−13、绝对容差 0，避免把零误判为通过。

## 其他边界

- **极值和非有限数**。输入覆盖 ±最大有限数、±∞、NaN、0、F32 的 ±95 和 F64 的 ±720。exp 的正尾溢出到 +∞，负尾在能表示时保留次正规数，在最大负值处下溢为 0。sigmoid 两端的斜率相同，NaN 保持传播。比较时先将参考值舍入到目标精度，绝对容差为 0。
- **空轴**。形状 [2, 0, 3] 沿中轴求和得到 [2, 3] 的零，梯度恢复空形状。空组均值无定义，eager 在执行时报 RuntimeError，IR 在构图时报 ValueError，两者都标明 empty reduction。
- **非连续输入**。转置后按列广播正指数，检查 JVP 和 VJP 的归约结果。零基数的项应贡献零，其他项仍贡献 2ʸ log 2。
- **混合精度**。按[现有乘积舍入规则](mixed-precision.md)，65504 × 2 的 F16 输出溢出，转回 F32 仍为 +∞。BF16 先将 65504 舍入为 65536，因而得到 131072。对两个样本显式传入全一余切，乘数梯度在 F32 中分别累加为 131008 和 131072。此例只检验指定种子下的局部反向，训练中仍需检查非有限损失。

## 复现

[Rust 定向测试](../../crates/rivet-core/tests/autograd/validation/autograd_boundaries.rs)通过 3 项。[Python 边界测试](../../tests/autograd/validation/test_autograd_boundaries.py)通过 14 项。连同科学计算、双输入数学与混合精度用例共通过 54 项，无跳过。使用 Release 扩展和可导入 JAX、PyTorch 的 Python 环境运行[独立对照](../../bench/validation/check_autograd_boundaries.py)。

```bash
CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_DEV_DEBUG=0 cargo test -j6 -p rivet-core --features autograd --test autograd_boundaries
maturin develop --release -j 12
JAX_PLATFORMS=cpu taskset -c 6 .venv/bin/python -m pytest -q \
  tests/autograd/validation/test_autograd_boundaries.py \
  tests/autograd/applications/test_autograd_scientific.py \
  tests/autograd/operators/test_autograd_binary_math.py \
  tests/autograd/precision/test_autograd_mixed_precision.py
JAX_PLATFORMS=cpu taskset -c 6 .venv/bin/python bench/validation/check_autograd_boundaries.py
```
