# Python 与 Rust 测试

从仓库根目录运行。Python 使用当前环境安装的 Rivet 扩展。Rust 集成测试位于 [crates/rivet-core/tests](../crates/rivet-core/tests)，双端共享样例位于 [fixtures](../crates/rivet-core/tests/fixtures)。

| Python 目录 | 范围 |
| --- | --- |
| [api](api/) | 绑定、命名空间、随机数与随机键 |
| [autograd](autograd/) | 自动微分、程序变换与参考对照 |
| [cuda](cuda/) | CUDA 运行时、程序与设备网格，需要 CUDA 硬件 |
| [data](data/) | 数据集、流水线、文本和频谱样本 |
| [tensor](tensor/) | 张量、线性代数、存储与互操作 |
| [vision](vision/) | 图像、视频、体数据与 TorchVision 对照 |

## 自动微分

双端按相同主题归档。算子和精度测试放在 `operators`、`precision`，运行时与线性程序放在 `runtime`、`linear`，函数变换、自定义规则和编译放在 `transforms`、`custom`、`compiler`。跨算子对照放在 `validation`，端到端用例放在 `applications`。Rust 的 CUDA 微分测试位于 `autograd/cuda`。

```bash
.venv/bin/python -m pytest -q tests/autograd/
.venv/bin/python -m pytest -q tests/autograd/transforms/test_autograd_vmap.py
cargo test -j 12 -p rivet-core --features autograd --test autograd_vmap
```

新增嵌套 Rust 集成测试时，在 [Cargo.toml](../crates/rivet-core/Cargo.toml) 中添加对应的 `[[test]]`，沿用文件名作为目标名。pytest 会递归收集 `test_*.py`，文件名应在整个测试树中保持唯一。

更多命令见[自动微分验收记录](../docs/autograd/acceptance.md)和[基准目录](../bench/README.md)。
