# 基准与参考对照

从仓库根目录运行脚本。性能测量使用 `maturin develop --release -j 12` 构建的扩展。

| 目录 | 用途 |
| --- | --- |
| [autograd](autograd/) | 微分性能、规模变化与端到端工作负载，见[测量配置](../docs/autograd/scaling.md) |
| [validation](validation/) | 算子矩阵、JAX 组合、数值误差与参考实现，见[参考环境](../docs/autograd/jax_inventory.md) |
| [vision](vision/) | 生成 TorchVision 数据增强参考样例 |
| [cifar10_benchmark](cifar10_benchmark/) | CIFAR-10 命令行、数据加载与后端实现，见[流水线基线](pipeline_baseline.md) |

```bash
.venv/bin/python bench/autograd/autograd_vmap.py --runs 7
JAX_PLATFORMS=cpu .venv/bin/python bench/validation/check_autograd_matrix.py --check
.venv/bin/python bench/compare_cifar10_torchvision_rivet_decoded.py --offline --batch 128 --workers 4 --epochs 3
```
