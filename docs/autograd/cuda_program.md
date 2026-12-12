# CUDA 程序与网格

[设备和流](cuda_runtime.md) · [接口契约](contract.md)

Rust 启用 rivet-core 的 autograd 和 cuda。Python wheel 按需加载 CUDA 驱动、NVRTC、cuBLAS 和 cuFFT。程序使用主机上的静态规格检查数值类型与形状，编译时绑定具体设备和流。显式指定设备避免改变 CPU 默认行为。

```python
from rivet import Tensor, CudaDevice
from rivet.autograd import make_ir

d = CudaDevice(0)
x = Tensor([2., 3.])
p = make_ir(lambda a: a.square().sum(), x)
dx = d.upload(x)
y = p.compile_cuda(d)(dx)
pair = p.linearize_cuda(d)
value, push = pair(dx, remat=True)
tangent = push(d.upload(x.ones_like()))
gradient, = push.transpose()(d.upload(Tensor(1.)))
assert y.to_cpu().item() == value.to_cpu().item() == 13
assert tangent.to_cpu().item() == 10
assert gradient.to_cpu().numpy().tolist() == [4, 6]
```

Rust 的 Program::compile_cuda 返回 CudaProgram，run 接受 CudaTensor 切片。Program::linearize_cuda 编译主值、已验证的线性程序与复验后的转置。CudaLinearizedProgram::run 接受输入切片和 remat，返回主值列表和 CudaLinearMap。映射可反复 apply 和 transpose。captured_bytes 统计各捕获槽的字节总和，别名可能多次计入。remat 为真时保留求值点输入，在每次应用时重算系数。普通模式只保存系数。

静态常量和索引表在编译时上传。动态输入必须在执行器绑定的流上，其他流需显式 copy_to。CPU 输入必须显式 upload。CUDA 程序的输出始终为 CUDA 张量。若外层 CPU 变换调用上传、CUDA 程序、下载这条路径，跨边界的种子和梯度也会发生相应传输。直接使用设备端 push 和 pull 可消除这部分传输。缓存中的导数程序仅依赖签名与活动位置，每次应用保留独立求值点。

- 内核覆盖 F32/F64、基本逐元素运算、广播、视图、归约、矩阵乘法、固定索引和加法散射。常规矩阵与等批前缀使用 cuBLAS，其他广播和向量提升使用生成的 CUDA 内核。分组卷积沿用 SSA 中的矩阵分解。重复散射按源顺序归约。部分特殊函数、随机抽样、动态分支和循环检查暂不支持 CUDA lowering，显式编译会报错。
- Python 可将一个输入叶包装为 CudaDonationBuffer 再调 run_donated。Rust 使用 run_donated(inputs, donor)。返回结果及实际复用标记。仅独占存储、单输出单步逐元素程序、同一流、同一规格、无活动微分时允许复用。驱动事件使覆盖写排在先前异步读取之后。若同一存储仍由别名或残差持有，正常分配。有效移交请求一经消费不能再次使用。
- CudaMesh 按给定设备流的顺序建立一维网格。shard 要求轴长可整除，gather 拼回根设备，replicate 复制到各流。sum 在根设备归约。all_reduce_sum、all_gather、reduce_scatter_sum 按 rank 返回列表，可通过显式传输和算术的转置规则微分。compile 为各流编译一次局部 Program，Python 执行时传入每个 rank 的位置参数元组，Rust 的 CudaMeshProgram::run 接受逐 rank 的输入向量。采用根设备归约和转发，未使用 NCCL。单卡多流验证不能替代物理多卡验证。

replicate 遵循调用时的梯度记录状态。源所在的 rank 可以共享存储。在 no_grad 作用域内，所有副本都脱离原记录，原张量的梯度历史保持不变。退出作用域后把这些副本相加也不会恢复原依赖。

跨流拷贝在提交前申请完成事件，提交后由源流等待目标流的读取结束。正常路径无需主机同步。如果事件记录或等待失败，运行时会先同步目标流并返回错误。如果同步也失败，运行时保留源分配直到进程结束，避免后续操作复用可能仍被读取的地址。

## 复现

```bash
cargo test -j 8 -p rivet-core --features autograd,nvidia-cuda --lib --test autograd_cuda --test cuda_runtime -- --test-threads=1
maturin develop --release -j 12 --features nvidia-cuda
.venv/bin/python -m pytest -q tests/cuda/test_cuda_program.py tests/cuda/test_cuda_runtime.py tests/cuda/test_cuda_mesh.py
.venv/bin/python bench/validation/check_cuda_ad.py
```

## 多卡验收

[Rust](../../crates/rivet-core/tests/autograd/cuda/autograd_cuda.rs) 将分片计算的损失、输入梯度和共享权重梯度与完整的单设备 CUDA 程序对照。[Python](../../tests/cuda/test_cuda_mesh.py) 还从非根 rank 上传 F32 和 F64 输入，沿末轴分片，对照单设备主值、JVP 和同一反向映射在两个不同种子上的 VJP。两端都检查在各 rank 上禁用梯度记录时的复制行为。

常规 mesh 测试在可见卡数不足时使用同卡双流。正式验证跨卡通信时，用下面的开关要求至少两张可见的 CUDA 卡。Rust 和 Python 都会核对两个 rank 的设备序号。单卡环境已验证两端均会在此模式下报错。

```bash
RIVET_REQUIRE_MULTI_GPU=1 cargo test -j 6 -p rivet-core --features autograd,nvidia-cuda --test autograd_cuda shard_reassemble
RIVET_REQUIRE_MULTI_GPU=1 .venv/bin/python -m pytest -q tests/cuda/test_cuda_mesh.py
```

[单卡测量](results/cuda_ad.jsonl)在 RTX 4070 Ti 上执行四组独立进程，每组同步计时 15 次。F32 和 F64 的驻留计算均未上传或下载。F64 重计算使捕获量由 131,080 B 降到 98,304 B，内核调用数由 31 增至 55，稳态中位耗时由 2,529 µs 增至 2,755 µs。两种模式下张量峰值均为 376,864 B。未计入第三方库自行管理的池外空间。
