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

### 1.3 · 即时记录和一般程序

`986c5d9` 将 add、broadcast、mul、sum 接入直接线性片段。运行 1.1 命令，两端各 6 项通过。即时冻结和一般程序线性化都得到 broadcast、add、scale、scale、add、sum，一份 F64 [2,2] 残差 z 供位置 2 和 3 共同读取。另验证无活跃用途的中间值不会进入残差签名。相同命令运行 Rust 全部 autograd 与库用例以及 Release Python 自动微分集，分别通过 386 和 2351 项，另补测新增 Rust 失活分支用例。64×128 对照的中位耗时为 47.281、47.136、109.143、186.320、198.701 µs。

### 1.4 · 转置和复用

`899bb1f` 对可调用的线性函数补充结构检查和消费式接口。Rust 用 `cargo test -j 12 -p rivet-core --features autograd --test autograd_direct --test autograd_linear_ir --test autograd_linear_transpose`，Python 用 `.venv/bin/python -m pytest -q tests/test_autograd_direct.py tests/test_autograd_linear_ir.py tests/test_autograd_linear_transpose.py`。验证双转置、重复返回、同一系数两次贡献、未用位置、错误后的重试、一次性调用失败后的全部别名失效。重复调用未再次执行用户函数。库和全部 autograd 集成目标 389 项、Debug Python 2362 项通过。三次函数在 x=2、种子 5 的求值点导数为 60，种子导数为 12。

### 1.5 · 叶子提交和 M1 退出检查

`f07c36b` 按显式输出身份预留，全部梯度准备成功后才消费。新的 [Rust 测试](../../crates/rivet-core/tests/autograd_consumption.rs) 和 [Python 测试](../../tests/test_autograd_consumption.py) 检查共享前缀、已消费别名、重复多根、错误后重试和并发冲突。此前依赖多次提交的用例显式保留记录，原梯度、异常和并发次数断言继续执行。保留只影响复用，叶子槽默认去图。

```bash
cargo check -j 12 -p rivet-core --lib
cargo test -j 12 -p rivet-core --features autograd --test autograd_direct --test autograd_linear_ir --test autograd_consumption
maturin develop --release -j 12
export PYTHONPATH="$PWD/src:$HOME/ws/pyWS/rivet-py/.venv/lib/python3.13/site-packages"
JAX_PLATFORMS=cpu .venv/bin/python bench/check_direct_ad.py
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_autograd_*.py
RAYON_NUM_THREADS=1 .venv/bin/python bench/autograd_transforms.py --cpu 6 --runs 7
.venv/bin/python bench/check_autograd.py --runs 3
```

同机 Rust 1.100.1、CPython 3.13.15、JAX 和 jaxlib 0.11.2、PyTorch 2.14.0+cu130，使用 CPU。上面的参考路径为本机安装位置，实际 pytest 通过 sys.path 末尾追加该目录。Rust 库及 autograd 全部集成目标共 392 项通过，Clippy -D warnings 通过。Release Python 2365 项通过，无跳过。PyTorch 给出一条 torch.jit.script 弃用警告。

[独立脚本](../../bench/check_direct_ad.py) 在 JAX x64、torch.func、Rivet eager 和 SSA 均得到 30、22、44。中心差分步长 1e−5 和 1e−6 的绝对误差为 1.22e−10 和 4.78e−10。PyTorch 两次独立前向与 Rivet 的叶子累加一致。两个 Rivet 入口使用相同线性片段及同一逆序转置表，双转置、种子 2/0/−1、不同求值点交替执行和两轮训练通过。

64×128 F32 七轮中位数为 46.408、46.224、109.413、186.204、198.697 µs。4×4 add、mul、transpose、narrow 在关闭 feature 与未追踪时分配次数均为 5/5/3/3，追踪后为 6/10/4/10。五万节点链起始 RSS 6544 KiB，反向峰值 23836 KiB，释放后 RSS 21680 KiB，RSS 包含分配器保留空间。该结论仅覆盖 M1 的实数纯操作单基本块。其他原语仍在迁移。

## M2

实现和双端测试提交为 `f74a1d8`。用法和支持边界见[原语查询与线性映射](primitives.md)。本阶段限于 CPU 实数静态程序，动态索引和固定索引的原生编译不在本次验收内。

| 项目 | 新增测试文件名（Python 加 test_ 前缀） | 实测结果 |
| --- | --- | --- |
| 2.1 | autograd_primitive_registry | 比对合法与非法轴、整数和浮点规格、非标量 grad、八种变换和实际执行。静态分解的旧身份、跨注册表身份均拒绝，已内联的程序仍可执行。 |
| 2.2 | autograd_linear_nonlinear、autograd_linear_matrix、autograd_linear_index | 两端 F32/F64 对照解析偏导、标量循环或 NumPy 基向量。七组矩阵与向量形状覆盖双侧广播、共享多输出、转置和双转置。重复索引累加，未访问区域为零。自定义 quadratic 只写分解，得到 18、12、[10,14]。 |
| 2.3 | autograd_trace_scope | 异常和 panic 后保留父作用域，兄弟轨迹拒绝逃逸值，捕获外层变量可微，拒绝提交期间重入。Rust 调试版 2×2 F64 乘法普通、禁用记录和记录分配次数为 5、5、8。 |
| 2.4 | autograd_linear_lifetime | 交替使用同一程序的两个求值点。输入 2、−5 和方向 3 的结果为 12、−30、12。转置仍持有原环境，释放后弱引用失效。并发种子、写入拒绝、别名消费、回调异常、panic、循环和深链释放通过。 |
| 2.5 | autograd_commit_atomic | 同一叶子的多条边及重复输出在 hook 前合并。hook 抛错或最后一个叶子累加溢出时所有旧槽保持不变，重试成功。测试图按节点累计的快照为 F32 32 B、F64 64 B。 |

两个 2×2 F64 视图共享 6×2 存储时 LinearMap 统计 96 B。各自 copy 保留完整布局和独立存储，共 192 B。新生成两个紧凑结果共 64 B。50,000 层乘积链的进程峰值为 22,764 KiB，M1 对照为 23,836 KiB。关闭 autograd 与未记录时 add、mul、transpose、narrow 的分配次数分别均为 5、5、3、3。64×128 F32 同机单线程七轮中位数依次为推理 47.869、建图 47.918、一阶 112.045、二阶 189.370、混合 200.681 µs。

```bash
targets=()
for file in crates/rivet-core/tests/autograd*.rs; do
    targets+=(--test "$(basename "$file" .rs)")
done
cargo check -j 12 -p rivet-core --lib
cargo test -j 12 -p rivet-core --features autograd --lib "${targets[@]}" --no-fail-fast
cargo clippy -j 12 -p rivet-core --features autograd --lib "${targets[@]}" -- -D warnings
source .venv/bin/activate
maturin develop --release -j 12
JAX_PLATFORMS=cpu python -c 'import sys; sys.path.append("/home/lingyu/ws/pyWS/rivet-py/.venv/lib/python3.13/site-packages"); import pytest; sys.exit(pytest.main())' -q -rf tests/test_autograd_*.py
python bench/check_autograd.py --runs 3
RAYON_NUM_THREADS=1 python bench/autograd_transforms.py --cpu 6 --runs 7
```

Rust 412 项通过，关闭功能检查和 Clippy 通过。Release Python 2442 项通过，其中 12 项为已加入工作区的 M3.1 嵌套测试，零跳过，PyTorch 有一条弃用警告。

## M3

`aaab79b` 增加两端的种子规格、树路径诊断与下列双端测试。复用 M2 的限定命令，Rust 库和集成测试 423 项通过，关闭功能检查与 Clippy 通过。Release Python 使用 JAX CPU 环境，2457 项全部通过，零跳过，PyTorch 发出一条弃用警告。测试名加 `autograd_` 前缀，Python 再加 `test_`。

- 3.1 的 direct_nested 用即时冻结和一般程序两种入口，各穷举 1 至 6 阶共 126 种前反组合。x⁴ 在 2 处每阶分别得到 32、48、48、24、0、0。exp 在 0.5 处的纯前、纯反、混合九阶均与解析解相符。三次函数在输入 2、方向或种子 5 处对两者求梯度得到 (60,12)，单独及联合扰动得到 84、180、264。
- 3.2 的 argument_contract 和 seed_paths 验证乱序参数 (3,0,4)、关键字与默认配置、重复位置、辅助输出、空树、注册树、整数索引和符号切向。形状错误定位到 weights 的第二项。相同句柄更正种子后执行成功。
- 3.3 的 derivative_blocks 对 (Ab)² 验证非方形 Jacobian 和全部 Hessian 块，分块 1、4、32，预算少 1 B 时拒绝。65,537×2 输入的矩阵自由乘积不展开稠密基，basis_rows 为 0。
- 3.4 的 differentiable_update 逐叶核对一次可微更新后的初始权重、共享偏置、学习率和闭包目标。2×6 Jacobian、梯度和 16 个 Hessian 块与独立解析值、JAX x64 一致。
