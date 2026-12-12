# 梯度检查点与随机重放

`checkpoint(f, x)` 将单个 Tensor 输入映射到一个 Tensor 输出。输入带历史且启用记录时，首遍在关闭记录的作用域里执行，图上只保存检查点输入、重算函数和随机采样记录。每次反传到该节点时，Rivet 在当前线程重算函数并应用局部 VJP。同一轮反传中，多个下游分支先合并贡献，再重算一次。重复调用同一个 pullback 会重新执行重算。

```python
from rivet import Tensor
from rivet.autograd import checkpoint, grad

def block(t):
    return t.square().square()

x = Tensor(2., dtype="float64").require_grad()
y = checkpoint(block, x)
assert y.gradients().get(x).item() == 32.
assert x.grad is None
assert grad(grad(lambda t: checkpoint(block, t)))(x).item() == 48.
```

```rust
use rivet_core::{Device, Result, Tensor};
use rivet_core::autograd::{CheckpointPolicy, CheckpointStage, checkpoint_sequential};

fn main() -> Result<()> {
    let x = Tensor::full(2f64, (), &Device::Cpu)?.require_grad()?;
    let stages = [
        CheckpointStage::new(Tensor::square, 1),
        CheckpointStage::new(Tensor::square, 1),
        CheckpointStage::new(|t| t.affine(3., 0.), 8),
    ];
    let y = checkpoint_sequential(&stages, &x, CheckpointPolicy::Cost(2))?;
    y.backward()?;
    assert_eq!(x.grad()?.unwrap().to_scalar::<f64>()?, 96.);
    Ok(())
}
```

## 分段和成本策略

`checkpoint_sequential` 从前向后执行一组单输入、单输出函数。Python 的 `costs` 为各阶段的非负整数成本，省略时每步为 1。Rust 用 `CheckpointStage::new(f, cost)` 显式给出。成本单位由调用者定义，推荐用同一机器和输入下的相对重算时间。

| Rust 策略 | Python 参数 | 保存与重算 |
| --- | --- | --- |
| `CheckpointPolicy::Save` | `policy="save"` | 按普通计算图保存各步所需的值，反传不重算 |
| `CheckpointPolicy::Fixed(k)` | `policy="fixed", segment_size=k` | 每 k 步合成一段，末段可以较短。k 必须为正，默认 1 |
| `CheckpointPolicy::Cost(b)` | `policy="cost", budget=b` | 在预算 b 内尽可能合并连续步骤。单步成本超限时保留该步的普通图。预算默认 1 |

```python
from rivet import Tensor
from rivet.autograd import checkpoint_sequential

x = Tensor(2., dtype="float64").require_grad()
stages = [Tensor.square, Tensor.square, lambda t: 3 * t]
y = checkpoint_sequential(stages, x, policy="cost", costs=[1, 1, 8], budget=2)
assert y.gradients().get(x).item() == 96.
```

## 重放契约

- Rust 回调需要满足 `Fn(&Tensor) -> Result<Tensor> + Send + Sync + 'static`。Python 绑定持有可调用对象的强引用，反传时重新取得 GIL。计算图或 pullback 存活期间，相应闭包和捕获值也保持存活。避免从闭包中持有检查点输出或包含它的容器，防止形成引用环。
- 回调应为可重复计算的纯函数。只通过显式输入传入可求导依赖。使用有历史的闭包捕获值或直接返回它会被拒绝，常量可显式 `detach()`。原样返回输入保留恒等梯度。输入未追踪时直接调用回调。`no_grad` 作用域内不记录检查点。
- [随机记录](../../crates/rivet-core/src/autograd/checkpoint/streams.rs)按采样点保存 Rivet 生成器状态，包括显式 Generator、种子、熵初始化、原始随机字和张量分布。与 [vmap](vmap.md) 组合时保存已为当前样本选好的流。重算使用局部副本，不回退或推进外部生成器。每次调用有独立游标，允许不同线程同时重算。回调自行启动的线程、Python 或 NumPy 随机源和手工修改生成器状态均不在重放范围内。
- 重放核对随机操作的种类与次序、输出形状、dtype 和设备。不会保存所有输出逐值比较。分支条件、输入以外的状态和副作用仍需调用者保证一致。不要在函数里执行优化器更新、文件写入或依赖调用次数的计算。
- 支持在检查点外组合两层函数变换和 JVP。回调内部不要自行反传或创建新的求导层。Python 异常保留原始类型及回溯，重算失败不会提交部分叶子梯度。异常不会撤销任意用户副作用或已经完成的首遍采样。

[Rust 验证](../../crates/rivet-core/tests/autograd/compiler/autograd_checkpoint.rs)包括中间存储释放、异常展开、分段执行次数和并发重放。[Python 验证](../../tests/autograd/compiler/test_autograd_checkpoint.py)还覆盖层间组合、回调生命周期、不同采样源、中心差分、PyTorch 和 JAX 对照。

## 时间与内存实测

在 Intel Core Ultra 7 270K Plus、CPU 4、Rust 1.100.1、Release 下使用[基准脚本](../../bench/autograd/autograd_checkpoint.py)。共 32 个阶段，输入为 256×256 F32。每八步包含七次 sin 及一个由四个非线性操作组成的高成本阶段，成本分别为 1 和 4。固定段长取 4，成本预算取 3。每种策略在三个独立进程中交替测量，每个进程运行五次，表中报告中位数。

```bash
for policy in save fixed cost; do
  RAYON_NUM_THREADS=1 .venv/bin/python bench/autograd/autograd_checkpoint.py \
    --cpu 4 --runs 5 --policy "$policy"
done
```

| 策略 | 前向 ms | 反向 ms | 快照 MiB | 首轮反向结束前峰值 KiB | 全程峰值 KiB | 释放后 RSS KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 普通保存 | 9.601 | 12.150 | 11 | 56388 | 60376 | 50908 |
| 固定分段 | 7.991 | 20.286 | 2 | 49076 | 49204 | 45548 |
| 成本分段 | 8.656 | 17.446 | 7 | 53104 | 56880 | 51176 |

所有运行的损失为 7264.10595703125，梯度和为 45684.76953125。快照为图中各节点保存的张量存储字节之和。进程峰值还包含运行时和临时内存，释放后的 RSS 包含分配器保留页。这个模型中固定分段节省的快照最多，代价是更多重算。成本策略保留了四个高成本阶段的计算图。
