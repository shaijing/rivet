# 直接线性化验收记录

起点为路线图提交 `4fe9c85`。暂停前的原生编译改动已隔离在 `d6a3474`。同机 Release 复测（CPU 6、Rayon 单线程、64×128 F32、七轮），未追踪、建图、一阶、二阶与混合中位耗时依次为 46.569、46.208、109.316、186.728、198.800 µs。decoded CIFAR-10 的 4 worker 稳态为 1,295,351 img/s。这些数值只用于后续回归对照。

## M1

### 1.1 · 共享解析样例

`f90dfa4` 中的 [JSON](../../crates/rivet-core/tests/fixtures/direct_ad.json) 由 Rust 与 Python 共同读取。对 z = x + b，方向是 dx + db，损失方向是 2 Σ z dz。种子 2 下 x 收到 4z，b 收到按行求和的 4z。直接用标量算术和 NumPy 分别核对 30、22、44，再检查张量结果、重复形参、无贡献输入、种子错误、已有非零梯度和改变偏置后的旧句柄。两轮训练使用两次独立前向。此处只冻结期望值，后续需检查执行路径和残差签名。

```bash
cargo test -j 12 -p rivet-core --features autograd --test autograd_direct
.venv/bin/python -m pytest -q tests/autograd/validation/test_autograd_direct.py
```

两端各 3 项通过，零跳过。Rust 使用 autograd feature，Python 使用 maturin develop --release -j 12 构建的扩展。

### 1.2 · 受限线性程序

`0b6e93e` 增加 ValueId、TangentId、ResidualId 和 arena 所属检查。一般程序检查操作数先定义后使用、结果规格和使用计数。受限程序先推断再整体验证，降级成一般程序后再次验证。公开句柄可检查顺序、残差规格和使用位置，实际系数单独绑定。Rust compile_fail 示例验证不能将一般 Program 直接传给 transpose。运行时测试覆盖跨 arena、未定义切向、错误结果规格、非法广播、方向乘方向、仿射偏移和重绑定错误。

```bash
cargo test -j 12 -p rivet-core --features autograd --lib --test autograd_linear_ir
cargo test -j 12 -p rivet-core --features autograd --doc VerifiedLinearProgram
maturin develop -j 12
.venv/bin/python -m pytest -q tests/autograd/linear/test_autograd_linear_ir.py
```

限定 Rust 库与全部 autograd 集成目标共 384 项通过，编译失败测试 1 项通过，Python 自动微分 2348 项通过。Python 测试进程在 sys.path 末尾加上 /home/lingyu/ws/pyWS/rivet-py/.venv/lib/python3.13/site-packages，设置 JAX_PLATFORMS=cpu 运行，零跳过。

### 1.3 · 即时记录和一般程序

`986c5d9` 将 add、broadcast、mul、sum 接入直接线性片段。运行 1.1 命令，两端各 6 项通过。即时冻结和一般程序线性化都得到 broadcast、add、scale、scale、add、sum，一份 F64 [2,2] 残差 z 供位置 2 和 3 共同读取。另验证无活跃用途的中间值不会进入残差签名。相同命令运行 Rust 全部 autograd 与库用例以及 Release Python 自动微分集，分别通过 386 和 2351 项，另补测新增 Rust 失活分支用例。64×128 对照的中位耗时为 47.281、47.136、109.143、186.320、198.701 µs。

### 1.4 · 转置和复用

`899bb1f` 对可调用的线性函数补充结构检查和消费式接口。Rust 用 `cargo test -j 12 -p rivet-core --features autograd --test autograd_direct --test autograd_linear_ir --test autograd_linear_transpose`，Python 用 `.venv/bin/python -m pytest -q tests/autograd/validation/test_autograd_direct.py tests/autograd/linear/test_autograd_linear_ir.py tests/autograd/linear/test_autograd_linear_transpose.py`。验证双转置、重复返回、同一系数两次贡献、未用位置、错误后的重试、一次性调用失败后的全部别名失效。重复调用未再次执行用户函数。库和全部 autograd 集成目标 389 项、Debug Python 2362 项通过。三次函数在 x=2、种子 5 的求值点导数为 60，种子导数为 12。

### 1.5 · 叶子提交和 M1 退出检查

`f07c36b` 按显式输出身份预留，全部梯度准备成功后才消费。新的 [Rust 测试](../../crates/rivet-core/tests/autograd/runtime/autograd_consumption.rs) 和 [Python 测试](../../tests/autograd/runtime/test_autograd_consumption.py) 检查共享前缀、已消费别名、重复多根、错误后重试和并发冲突。此前依赖多次提交的用例显式保留记录，原梯度、异常和并发次数断言继续执行。保留只影响复用，叶子槽默认去图。

```bash
cargo check -j 12 -p rivet-core --lib
cargo test -j 12 -p rivet-core --features autograd --test autograd_direct --test autograd_linear_ir --test autograd_consumption
maturin develop --release -j 12
export PYTHONPATH="$PWD/src:$HOME/ws/pyWS/rivet-py/.venv/lib/python3.13/site-packages"
JAX_PLATFORMS=cpu .venv/bin/python bench/validation/check_direct_ad.py
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/autograd/
RAYON_NUM_THREADS=1 .venv/bin/python bench/autograd/autograd_transforms.py --cpu 6 --runs 7
.venv/bin/python bench/autograd/check_autograd.py --runs 3
```

同机 Rust 1.100.1、CPython 3.13.15、JAX 和 jaxlib 0.11.2、PyTorch 2.14.0+cu130，使用 CPU。上面的参考路径为本机安装位置，实际 pytest 通过 sys.path 末尾追加该目录。Rust 库及 autograd 全部集成目标共 392 项通过，Clippy -D warnings 通过。Release Python 2365 项通过，无跳过。PyTorch 给出一条 torch.jit.script 弃用警告。

[独立脚本](../../bench/validation/check_direct_ad.py) 在 JAX x64、torch.func、Rivet eager 和 SSA 均得到 30、22、44。中心差分步长 1e−5 和 1e−6 的绝对误差为 1.22e−10 和 4.78e−10。PyTorch 两次独立前向与 Rivet 的叶子累加一致。两个 Rivet 入口使用相同线性片段及同一逆序转置表，双转置、种子 2/0/−1、不同求值点交替执行和两轮训练通过。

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
for file in crates/rivet-core/tests/autograd/*/*.rs; do
    targets+=(--test "$(basename "$file" .rs)")
done
cargo check -j 12 -p rivet-core --lib
cargo test -j 12 -p rivet-core --features autograd --lib "${targets[@]}" --no-fail-fast
cargo clippy -j 12 -p rivet-core --features autograd --lib "${targets[@]}" -- -D warnings
source .venv/bin/activate
maturin develop --release -j 12
JAX_PLATFORMS=cpu python -c 'import sys; sys.path.append("/home/lingyu/ws/pyWS/rivet-py/.venv/lib/python3.13/site-packages"); import pytest; sys.exit(pytest.main())' -q -rf tests/autograd/
python bench/autograd/check_autograd.py --runs 3
RAYON_NUM_THREADS=1 python bench/autograd/autograd_transforms.py --cpu 6 --runs 7
```

Rust 412 项通过，关闭功能检查和 Clippy 通过。Release Python 2442 项通过，其中 12 项为已加入工作区的 M3.1 嵌套测试，零跳过，PyTorch 有一条弃用警告。

## M3

`aaab79b` 增加两端的种子规格、树路径诊断与下列双端测试。复用 M2 的限定命令，Rust 库和集成测试 423 项通过，关闭功能检查与 Clippy 通过。Release Python 使用 JAX CPU 环境，2457 项全部通过，零跳过，PyTorch 发出一条弃用警告。测试名加 `autograd_` 前缀，Python 再加 `test_`。

- 3.1 的 direct_nested 用即时冻结和一般程序两种入口，各穷举 1 至 6 阶共 126 种前反组合。x⁴ 在 2 处每阶分别得到 32、48、48、24、0、0。exp 在 0.5 处的纯前、纯反、混合九阶均与解析解相符。三次函数在输入 2、方向或种子 5 处对两者求梯度得到 (60,12)，单独及联合扰动得到 84、180、264。
- 3.2 的 argument_contract 和 seed_paths 验证乱序参数 (3,0,4)、关键字与默认配置、重复位置、辅助输出、空树、注册树、整数索引和符号切向。形状错误定位到 weights 的第二项。相同句柄更正种子后执行成功。
- 3.3 的 derivative_blocks 对 (Ab)² 验证非方形 Jacobian 和全部 Hessian 块，分块 1、4、32，预算少 1 B 时拒绝。65,537×2 输入的矩阵自由乘积不展开稠密基，basis_rows 为 0。
- 3.4 的 differentiable_update 逐叶核对一次可微更新后的初始权重、共享偏置、学习率和闭包目标。2×6 Jacobian、梯度和 16 个 Hessian 块与独立解析值、JAX x64 一致。

## M4 · 已验收范围

本阶段的 CPU 结果按任务记录。未通过的组合和设备保持开放。使用 M2 同样的构建和限定测试命令。Rust 475 项、关闭功能检查和 Clippy 通过。该次运行包含并行开发中的部分 07.1 用例。Python 新增分块测试 12 项通过。合并回归中出现的网格存储和算子清单问题归入 07.1 复测。

### 批量化与自定义规则

- `16bd1ed`、`38b79ab` 和 `3d46172` 的 batch_axes、batch_conv2d、linear_batched、ir_random、custom_vmap 和 linear_index 覆盖首轴与非首轴映射、嵌套、树形轴、未映射输入、空批、卷积、固定索引、重复散射、随机子流和分块复用。静态键在优化后仍可分流，编译缓存不持有运行时样本。自定义批量规则在 0、1、32、1024 四种批长各调用一次。
- `ea2d6e5` 的 branches、scan 覆盖逐样本分支、混合 dtype 选择器、静态扫描和共享系数。新增特征数恰等于批长的回归，防止共享向量被当作逐样本残差。动态循环仅有 eager 执行路径，04.2 尚未涵盖所有 SSA 控制流。
- `16bd1ed` 的 checked_custom 检验结构线性、非法 detach、非零偏移、错误规格和能通过有限数值探测的非线性多项式。整数输入没有浮点方向。自定义 JVP 自动转置通过受检程序，仅提供 VJP 时只有明确声明高阶支持且反向映射可受检转置才能推导前向。与 JAX custom_vjp 的前向限制有差异。用户规则在编译区域内的直接追踪仍有限制。
- `ea2d6e5` 的 implicit 验证一阶隐式微分。非对称二阶线性系统的方向解为 (0.5,1)，转置解为 (1,2/3)，非线性定点的参数导数为 12/13。另验证 65,536 维对角系统、不收敛及异常恢复。二阶隐式导数未支持。

```bash
export PYTHONPATH="$PWD/src:$HOME/ws/pyWS/rivet-py/.venv/lib/python3.13/site-packages"
export JAX_PLATFORMS=cpu RAYON_NUM_THREADS=1
.venv/bin/python bench/validation/check_batch_ad.py
.venv/bin/python bench/autograd/autograd_batched.py --batch 1024 --width 128 --cpu 6 --runs 7
.venv/bin/python bench/autograd/autograd_native.py --cpu 6
```

[48 组批量测量](results/batch_cpu.jsonl)逐项核对显式循环及 JAX x64，F64 每个样本 4 个特征，批长 1、32、1024，五轮。SSA 每组追踪 1 次，执行时用户回调 0 次。普通 eager 逐样本调用，嵌套用例为 2B 次，其余为 B 次。脚本记录 Python 主值算子数和 SSA 解释指令数，未暴露的 eager 与 XLA 内核计数标为 null。RSS 包括解释器与依赖。以下是批长 1024 的中位耗时。

| 用例 | 循环 µs | eager µs | SSA µs | JAX µs | SSA 指令数 | SSA 峰值 KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 嵌套 vmap | 2074.952 | 2242.036 | 18.746 | 20.267 | 3 | 50148 |
| vmap(grad) | 3347.325 | 4471.263 | 25.635 | 40.894 | 10 | 50012 |
| grad(sum(vmap)) | 4233.704 | 2415.129 | 36.338 | 31.410 | 13 | 50008 |
| vmap(hessian) | 15200.826 | 15249.521 | 254.148 | 52.093 | 28 | 50592 |

[双输出 pullback](results/pullback_cpu.txt) 使用 F32，每个方向宽 128，逐次应用需 1391.799 µs，块宽 64 时为 379.514 µs。分块后峰值进程 RSS 为 47,752 KiB。基准逐行对照同一求值点的标量 pullback。

### 编译与重计算

`ea2d6e5`、`5891ef1` 的 scan、dynamic_loops、remat_composition、specialization、donation 与 native、ir、jit 回归共同验证。静态 scan 支持编译和三阶导数。动态 Tensor 上界或谓词的 JAX x64 JIT 对照中，JVP 通过，反向报 ValueError。Rivet 以 max_steps 限制 eager 记录，支持有界反向，未提供 SSA 动态循环。三步扫描的图节点快照合计从 112 B 降为双层 checkpoint 的 8 B，前向调用均为 3 次，两次反向后累计分别为 3 和 15 次，导数均为 79。自定义微分的局部投影允许重放，同源未显式捕获的值仍拒绝。

形状特化以完整规格为键。规则版本与随机键分别变化形成三个特化，旧版本缓存的代码保持原语义，动态输入弱引用在调用后失效。验证 CPU F32/F64 独占输入首地址复用及别名、残差、视图、多输出和外层变换的安全分配。异步事件仍待设备阶段验证。主机 AOT 目标文件通过独立链接执行测试，随机程序的独立导出和动态分支的原生 lowering 未支持。

[原生编译测量](results/native_cpu.jsonl) 以 128 特征、F64、CPU 6、七轮每轮 20 次计时。最大绝对误差不超过 7.11e−15。批长 1024 时 JIT 稳态约为 JAX 的 6.7 倍耗时，每次约 478 次进程次要缺页，仍需改进。下表所有时间以 µs 计。

| 批长 | 解释稳态 | 原生编译 | 缓存命中 | JIT 调用稳态 | JAX 调用稳态 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.035 | 35425.972 | 0.201 | 0.727 | 4.850 |
| 32 | 4.551 | 33729.128 | 0.219 | 3.134 | 10.598 |
| 1024 | 532.006 | 33819.427 | 0.231 | 367.416 | 55.165 |

## M5 · 07.1 和 07.2

`b9ce480` 完成[差距表](operator_matrix.md)和[数学边界说明](primitives.md#数学算子与差距表)。当时 300 个设备操作中 CPU F64 声明 282 个前向、243 个反向。另有 30 个 SSA 样例在 F32 和 F64 下逐项通过 JAX CPU 比较，涵盖直接线性化、双转置、批量与一至三阶方向导数。表中空白不推断为缺失或已通过。CI 工作流已接入，本地执行了对应检查，尚未观察远端 CI。

M2 所列的限定 Rust 与 Python 回归命令分别通过 484 和 2698 项，关闭功能检查和 Clippy 通过，Python 无跳过，PyTorch 有一条弃用警告。另加的 operator_catalog 用例 Rust 2 项和 Python 3 项通过。新测试 binary_math、cast、coordinate_grids、nan 和 rank_updates 覆盖两个操作数、标量形式、非连续视图、空维、非有限值、符号零和三角形选择。迭代开发时发现网格独立存储和能力清单遗漏，均已修复并复测。decoded CIFAR-10 四 worker 稳态 1,329,232 img/s，对照本轮起点 1,295,351 img/s。

```bash
cargo test -j 8 -p rivet-core --features autograd --test autograd_operator_catalog
.venv/bin/python -m pytest -q tests/autograd/validation/test_autograd_operator_catalog.py
PYTHONPATH="$PWD/src:$HOME/ws/pyWS/rivet-py/.venv/lib/python3.13/site-packages" JAX_PLATFORMS=cpu .venv/bin/python bench/validation/check_autograd_matrix.py --check
.venv/bin/python bench/compare_cifar10_torchvision_rivet_decoded.py --offline --batch 128 --workers 4 --epochs 3
```

<a id="release-recheck"></a>
## 2026-12-12 复验

以 `964b0a9` 为起点，使用 Rust 1.100.1、Python 3.13.15 和 Release 扩展。张量使用 mimalloc，矩阵后端使用 BLAS 和 LAPACKE。CPU 参考为 JAX 和 jaxlib 0.11.2、PyTorch 2.14.0+cu130。下列结果对应实际执行过的签名和平台。早期各节保留当时的测量口径。

### 公共复现命令

在装有 NumPy、SciPy、JAX、PyTorch 和 pytest 的环境中执行。Rust 侧仅选择库和自动微分集成测试。单独启用 CUDA 后再执行设备用例。

```bash
source .venv/bin/activate
export CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_DEV_DEBUG=0
cargo check -j 6 -p rivet-core --lib
targets=()
for path in crates/rivet-core/tests/autograd/*/*.rs; do
    targets+=(--test "$(basename "$path" .rs)")
done
cargo test -j 6 -p rivet-core --features autograd --lib "${targets[@]}" --no-fail-fast
cargo clippy -j 6 -p rivet-core --features autograd --lib "${targets[@]}" -- -D warnings
cargo test -j 6 -p rivet-core --features autograd,nvidia-cuda --test autograd_cuda --test cuda_runtime --test tensor_complex -- --test-threads=1
cargo test -j 6 -p rivet-core --features nvidia-cuda --test cuda_runtime
cargo test -j 6 -p rivet-core --features autograd --doc VerifiedLinearProgram
maturin develop --release -j 12 --features nvidia-cuda
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
python -m pytest -q -rs tests/autograd/ tests/tensor/test_tensor_complex.py tests/api/test_random_key.py
python -m pytest -q -rs tests/cuda/test_cuda_mesh.py tests/cuda/test_cuda_runtime.py tests/cuda/test_cuda_program.py
python bench/validation/check_autograd_matrix.py --check
python bench/validation/check_jax_inventory.py --check
python bench/validation/check_cuda_ad.py
```

起点通过 557 次 Rust 测试（包括不同功能组合和编译失败用例）、3,008 项 Python 回归和 38 项单卡 CUDA 测试。Python 没有跳过，PyTorch 发出一条 JIT 弃用警告。以下按测试文件列出定位线索，Rust 和 Python 的测试分别以 autograd_ 和 test_autograd_ 开头。

### 微分能力与执行边界

| 项目 | 实现 | 复验结果与限制 |
| --- | --- | --- |
| 04.2 | `16bd1ed`、`38b79ab`、`e69de43` | batch_axes、batch_conv2d、ir_batch、ir_random、branches、scan 和 loop_regions 通过。覆盖负轴、嵌套轴、广播、索引与碰撞、卷积、显式键拆分与重放、逐样本循环终止。 |
| 05.1 | `38b79ab`、`64ad491` | [自定义规则](custom_acceptance.md)的 checked_custom、staged_custom 通过。树残差、静态参数、符号零与捕获均有实测。单独给出普通 VJP 只保证反向，前向需可验证的转置。 |
| 05.3 | `64ad491`、`6a98fb5` | custom_vmap、remat_composition、staged_custom 通过。用户指定的导数可区别于主值导数，实测并行调用、异常后恢复、回调和引用环释放。 |
| 06.2 | `e69de43`、`6a98fb5` | expr_transforms、jit_structured、remat_composition 通过。检查线性程序与转置的签名、作用域逃逸、动态值拒绝、随机键及重计算区域的效果记录。无法追踪任意 Python 外部写入。 |
| 06.3 | `ea2d6e5`、`e69de43` | branches、scan、dynamic_loops、loop_regions 通过。[逐操作 JVP/VJP 表](control.md#控制流的微分支持)说明有界反向和 JAX 拒绝的条件。 |
| 06.7 | `5891ef1`、`64ad491` | donation、specialization 和 test_cuda_program 通过。覆盖指针复用、重复读取、视图和残差阻止复用、异步拷贝排序、流绑定、静态值和规则版本变化。只授权复用满足条件的独占缓冲区。跨物理卡仍未实测。 |
| 11.1 | `6577856` | [命令式查询](gradients.md)的 query_graph 通过。显式可微查询保留种子和外层依赖，重复查询不消费记录，叶子槽默认脱离记录。无法从保存值重建依赖时明确拒绝。 |
| 11.2 | `6a98fb5` | [Taylor 系数](taylor.md)的 jet 通过，核对阶乘归一化、截断、解析系数和嵌套方向导数。 |
| 11.3 | `6a98fb5` | [曲率与稀疏恢复](curvature.md)的 curvature 通过。[规模记录](results/curvature_cpu.jsonl)中 262,144 维对角 Hessian 恢复误差为零，进程峰值增加 46,088 KiB，稠密结果需 512 GiB。 |
| 11.4 | `bdaac48`、`2be92c1` | [科学计算](scientific.md)通过 Rust 3 项、Python 8 项，记录 9 组容差测量。比较 RK4 展开与离散伴随。隐式岭回归只保证一阶。 |

### 算子与设备

| 项目 | 实现 | 复验结果与限制 |
| --- | --- | --- |
| 07.3 | `e69de43` | dense_solve、cholesky、structured 通过。覆盖向量及矩阵右端、转置、批广播、指定三角和奇异点。 |
| 07.4 | `e69de43`、`964b0a9` | decomposition、sparse_solve 通过。[实数矩阵说明](real_math.md)列出秩、重根、符号选择和简单实谱要求。 |
| 07.5 | `e69de43` | special 通过。[特殊函数](real_math.md#特殊函数)按实际可微参数验收，betainc 的形状参数和 zeta 的指数固定。 |
| 07.6 | `bf17655` | [边界回归](boundaries.md)通过 Rust 3 项、Python 14 项。修复零底数正指数和饱和激活的导数，区分 NaN、无穷、下溢、空轴及低精度舍入。 |
| 08.1、08.2 | `d5b59ea`、`0e0fe0c` | tensor_complex、autograd_complex 通过。核对 FFT、Hermitian 转置、实内积、分量分解、高阶与逐坐标全纯检查。[复数契约](complex_precision.md)说明 JAX 与 PyTorch 余切向转换。 |
| 08.3 | `d5b59ea` | precision_inputs、mixed_precision、scaler 通过。涵盖半精度叶子、主参数、累加类型、非有限值跳步及双精度保持。 |
| 09.1、09.2 | `64ad491` | [CUDA 运行时](cuda_runtime.md)和[编译程序](cuda_program.md)在 RTX 4070 Ti 通过。实测显式传输边、事件、矩阵、卷积、FFT、批量、重计算与高阶。设备程序只支持已实现的内核。 |
| 09.3 | `64ad491`、`997a63b` | **未验证多卡**。test_cuda_mesh 在同卡两条流上验证分片还原、共享梯度、all-gather 和 reduce-scatter 互为伴随。主机只有一张卡，仍需在至少两张物理卡上重跑。 |

### 数值、执行成本与发布范围

| 项目 | 实现 | 复验结果与限制 |
| --- | --- | --- |
| 10.1 | `64ad491`、`78bbcf2` | [JAX 公开清单](jax_inventory.md)固定 189 个原语和 51 个变换。原语按受测签名统计，44 个等价、93 个部分支持、52 个缺失。见[环境快照](results/jax_inventory_cpu.json)。 |
| 10.2 | `78bbcf2`、`3bde443` | [CI](../../.github/workflows/autograd-matrix.yml)检查[CPU 能力矩阵](operator_matrix.md)。331 个注册项中，274 个可微签名在两种精度下测正反向、批量、二三阶和错误种子，另 57 项覆盖主值或离散边界。41 个 SSA 签名分别与 JAX 比较。未覆盖的 SSA 单元格留空。 |
| 10.3 | `bdaac48`、`076b757` | [数值验收](workloads.md)通过 192 项，最坏误差占预算 20.82%，对应条件数 16 的 F64 求解和较大差分步长。 |
| 10.4 | `2be92c1`、`723f11e`、`a1c7d92` | [公开接口检查](contract.md#公开接口检查)对照 107 个导出、类型声明和双端共享样例。关闭 autograd 的库测试通过 29 项，开启后不追踪的四个小操作与关闭时分配数一致。 |
| 10.5 | `076b757` | [七类工作负载](workloads.md)共 28 次独立测量，最大绝对差 7.11e−15。长序列重计算把快照降到 8 B，稳态耗时约为 JAX 的 3.77 倍。 |
| 10.6 | `a1c7d92` | [规模与开销](scaling.md)记录冷启动、预热、中位数、峰值和残差。批长 1,024、四阶、八方向时 Rivet 耗时为 JAX JIT 的 7.85 倍。五轮完整 decoded CIFAR-10 四 worker 均值 1,407,907 img/s，另完成两条流水线的 worker 扫描。 |

补充命令如下。重建参考快照时使用 `--record --profile release`，日常验证使用 `--check`。各工作负载的运行选项见表内链接。

```bash
cargo test -j 6 -p rivet-core --lib
python bench/validation/check_derivative_error.py --check
python bench/validation/check_autograd_boundaries.py
python bench/autograd/check_ad_workloads.py --cpu 8 --runs 5 --calls 3
python bench/autograd/check_ad_scaling.py --cpu 6 --runs 15
```

### 10.7 · 发布结论

在 `2a543b9` 的干净工作区记录 Release 环境，按上述范围复测。Rust 共 569 次通过、零失败、零忽略，另有关闭 autograd 的 29 项库测试。Clippy 通过。Python 3,044 项和单卡 CUDA 38 项通过，无跳过。唯一警告来自 PyTorch 的 JIT 弃用提示。CI 的测试命令已在本机复核，未触发远端工作流。

- **微分能力**　[有序组合](jax_inventory.md#有序组合)覆盖 23 个可按标量函数适配的入口。529 对中 522 对与 JAX 和独立解析式一致，另有 15 个三层组合通过。JAX 拒绝 custom_vjp 和 custom_gradient 分别接 jacfwd、jvp、linearize。Rivet 拒绝动态 cond 接原生 JIT。七种拒绝均核对异常类型与诊断。
- **算子覆盖**　CPU 表记录每个受测签名及限制。标量组合不能证明其他变换、任意形状、所有 SSA 路径或多卡执行通过。单卡机器开启 [RIVET_REQUIRE_MULTI_GPU](cuda_program.md#多卡验收) 后，两端均如期拒绝以双流替代两张卡。09.3 保留未验证。
- **执行性能**　[七类端到端测量](workloads.md)和[规模对照](scaling.md)显示高阶大批次、长序列重计算仍有明显差距。性能数据仅适用于此处列出的软硬件配置。保留 M4、M5 的逐项结论，不作全平台通过声明。
