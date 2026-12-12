# 直接线性化验收记录

起点为路线图提交 `4fe9c85`。暂停前的原生编译改动已隔离在 `d6a3474`。同机 Release 复测（CPU 6、Rayon 单线程、64×128 F32、七轮），未追踪、建图、一阶、二阶与混合中位耗时依次为 46.569、46.208、109.316、186.728、198.800 µs。decoded CIFAR-10 的 4 worker 稳态为 1,295,351 img/s。这些数值只用于后续回归对照。

## M1

### 1.1 · 共享解析样例

`f90dfa4` 中的 [JSON](../../crates/rivet-core/tests/fixtures/direct_ad.json) 由 Rust 与 Python 共同读取。对 z = x + b，方向是 dx + db，损失方向是 2 Σ z dz。种子 2 下 x 收到 4z，b 收到按行求和的 4z。直接用标量算术和 NumPy 分别核对 30、22、44，再检查张量结果、重复形参、无贡献输入、种子错误、已有非零梯度和改变偏置后的旧句柄。两轮训练使用两次独立前向。此处只冻结期望值，后续需检查执行路径和残差签名。

```bash
cargo test -j 12 -p rivet-core --features autograd --test autograd_direct
.venv/bin/python -m pytest -q tests/test_autograd_direct.py
```

两端各 3 项通过，零跳过。Rust 使用 autograd feature，Python 使用 maturin develop --release -j 12 构建的扩展。

### 1.2 · 受限线性程序

`0b6e93e` 增加 ValueId、TangentId、ResidualId 和 arena 所属检查。一般程序检查操作数先定义后使用、结果规格和使用计数。受限程序先推断再整体验证，降级成一般程序后再次验证。公开句柄可检查顺序、残差规格和使用位置，实际系数单独绑定。Rust compile_fail 示例验证不能将一般 Program 直接传给 transpose。运行时测试覆盖跨 arena、未定义切向、错误结果规格、非法广播、方向乘方向、仿射偏移和重绑定错误。

```bash
cargo test -j 12 -p rivet-core --features autograd --lib --test autograd_linear_ir
cargo test -j 12 -p rivet-core --features autograd --doc VerifiedLinearProgram
maturin develop -j 12
.venv/bin/python -m pytest -q tests/test_autograd_linear_ir.py
```

限定 Rust 库与全部 autograd 集成目标共 384 项通过，编译失败测试 1 项通过，Python 自动微分 2348 项通过。Python 测试进程在 sys.path 末尾加上 /home/lingyu/ws/pyWS/rivet-py/.venv/lib/python3.13/site-packages，设置 JAX_PLATFORMS=cpu 运行，零跳过。
