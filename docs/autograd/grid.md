# 二维网格采样

`Tensor::grid_sample_2d` 和 Python `Tensor.grid_sample_2d` 支持 CPU F32、F64 的图像和坐标梯度，支持多层求导，固定网格单元内的三阶纯坐标偏导为零，图像与两个坐标的混合项仍可非零。输入可以是通道前置或后置，批次可省略。网格末轴始终是 (x, y)。配置参数没有梯度。

## 坐标和边界

设某一轴的像素数为 n，归一化坐标为 t。开启 `align_corners` 时使用 (t+1)(n−1)/2，否则使用 ((t+1)n−1)/2。非有限坐标在该轴上的导数取零，NaN 位置沿用前向的 −1。

- 零填充将越界像素视为常量零。整数位置选取向右、向下的单元计算单侧导数，最右和最下的相邻像素也可以在图外。
- 边界填充把位置限制在有效范围内。位于裁剪端点或外部时，坐标导数为零。
- 反射填充先按周期 4 折返，再裁剪。反向折返区间的坐标斜率改变符号，转折点导数取零。
- 最近邻按最接近的偶数处理半整数并列。图像接收选中位置的全部贡献，坐标导数约定为零。

## 双线性反传

每个方向的两个权重分别是 1−d 和 d，其中 d 是小数部分。将两个方向的权重相乘，把上游种子散射到四个像素。重复位置累加。坐标反传对相应方向的权重求导，乘上归一化和边界映射的斜率，再沿通道求和。沿同一坐标方向的单元内曲率为零，两轴之间保留混合项。求导穿过离散选点边界时，沿当前选中单元传播。

```python
from rivet import Tensor
from rivet.autograd import grad

image = Tensor([[[1., 2.], [3., 8.]]])
grid = Tensor([[[0., 0.]]])
dx, dg = grad(lambda a, q: a.grid_sample_2d(q).sum(), (0, 1))(image, grid)
assert dx.numpy().tolist() == [[[0.25, 0.25], [0.25, 0.25]]]
assert dg.numpy().tolist() == [[[3., 4.]]]
```

[Python 回归](../../tests/autograd/operators/test_autograd_grid.py)用两种布局、两种坐标映射和三种边界规则检查双步长中心差分，对照 PyTorch 一阶和 JAX 组合公式的一二阶结果。[Rust 测试](../../crates/rivet-core/tests/autograd/operators/autograd_grid.rs)覆盖重复坐标、交叉项、空批次和最近邻。
