# 乘积、统计与累积运算的反向传播

在 CPU 上，Rust 开启 `autograd` 后支持 F32 和 F64 的一阶、二阶求导。Python 直接调用同一组 Rust 算子。归约轴可以为负数，按输入的逻辑坐标分组。保留维度时，种子在被归约的轴上长度必须为 1。

| Rust | Python | 约定 |
| --- | --- | --- |
| `prod`、`prod_keepdim`、`prod_all`、`prod_dims` | `prod(dim=None, keepdim=False)` | 空乘积为 1，空轴列表为恒等映射 |
| `var`、`var_keepdim`、`var_with_correction`、`var_dims` | `var(dim=None, keepdim=False, correction=1)` | 分母为样本数减去修正量 |
| `std`、`std_keepdim`、`std_with_correction`、`std_dims` | `std(dim=None, keepdim=False, correction=1)` | 零方差处的一阶和二阶均约定为零 |
| `var_mean`、`var_mean_dims`、`std_mean`、`std_mean_dims` | `var_mean`、`std_mean` | 返回统计量和均值，两条反向路径汇入同一输入 |
| `cumprod` | `cumprod(dim)` | 每个前缀有自己的种子 |
| `cummin`、`cummax` | `cummin(dim)`、`cummax(dim)` | 仅值可求导，返回的 I64 索引决定回传位置 |

## 零值与前缀

乘积对第 i 项的偏导为其余项的乘积。对于有限输入，恰有一个零时，只有该位置接收贡献。出现两个或更多零时一阶梯度为零，但两个零之间的混合偏导仍可能非零。正负零采用同一规则。遇到 NaN 或无穷大时，排除当前因子后按浮点乘法计算，例如 `[2, NaN, 3]` 的乘积梯度为 `[NaN, 6, NaN]`。

令 `p_i` 为第 i 个元素之前所有元素的乘积。对累积乘积，从后向前计算 `q_i = g_i + x_(i+1) q_(i+1)`，最后一项直接取种子。输入梯度是 `p_i q_i`。普通乘积只在最后一个位置设置种子。这两条递推可直接求方向导数，二阶计算也无需除以输入。数值内核沿轴扫描，用独立的二进制指数保存超出 F64 范围的中间乘积。每次反传复用一组临时空间，耗时与总元素数成正比，临时空间与组宽成正比。

```python
from rivet import Tensor
from rivet.autograd import grad, vjp

x = Tensor([2., 0., 3., 0.], dtype="float64")
_, pull = vjp(lambda t: t.cumprod(0), x)
seed = Tensor([1., 2., 3., 4.], dtype="float64")
assert pull(seed).numpy().tolist() == [1., 22., 0., 0.]
assert grad(lambda t: grad(Tensor.prod)(t).sum())(x).numpy().tolist() == [0., 6., 0., 6.]
```

累积最大值和最小值都保留首次命中的位置。出现 NaN 后，该轴后续前缀都选择最早的 NaN。反向将种子按前向索引累加，二阶保持选点固定。在并列边界上，这一约定不等于中心差分。

## 方差、标准差与联合输出

设组宽为 N，`d = N - correction`，中心化输入为 `c = x - mean(x)`，标准差为 s。方差梯度为 `2*g*c/d`，正标准差的梯度为 `g*c/(d*s)`。均值输出单独贡献 `g_mean/N`。使用联合输出时，任一未参与损失的输出都不会引入贡献。零方差处方差的二阶导数仍由中心化投影给出。含 NaN 或无穷大的组，其方差与标准差以及对应一阶梯度均为 NaN，单独使用均值输出仍可按线性规则反传。

空归约组和 `N <= correction` 会在前向报错。若被归约轴长度有效但外部组数为零，则返回空输出，反向保持输入形状。单个标量使用 `correction=0` 时方差为零。

```rust
use rivet_core::{Device, Result, Tensor};

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 3., 5.], 3, &Device::Cpu)?.require_grad()?;
    let (variance, mean) = x.var_mean(0)?;
    variance.add(&mean.mul_scalar(3f64)?)?.backward()?;
    assert_eq!(x.grad()?.unwrap().to_vec::<f64>()?, [-1., 1., 3.]);
    Ok(())
}
```

[Rust 测试](../../crates/rivet-core/tests/autograd/operators/autograd_statistics.rs)覆盖零点混合偏导、极端尺度、重复与并发反传和快照释放。[Python 测试](../../tests/autograd/operators/test_autograd_statistics.py)另以 PyTorch、JAX F64 和双步长中心差分验证梯度和方向导数。
