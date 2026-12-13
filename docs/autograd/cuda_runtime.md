# CUDA 存储、流和复数 FFT

普通 [Tensor](../tensor/backends.md#cuda-tensors) 支持通过 `Device::cuda(0)` 或 `device="cuda:0"` 直接创建设备张量。下文介绍底层流、显式传输和复数 FFT。驱动和 CUDA 数学库按需加载，导入模块时不初始化 CUDA。当前绑定选择 CUDA 13。没有驱动、缺少所需库或设备序号无效时显式报错。

## 选择 NVIDIA 主机运行时

Rust 和 Python 可在构建时开启 `nvidia-cuda`。默认构建仅包含 CPU 后端。构建机需要 CUDA 13 Toolkit 头文件和 libclang。使用非标准安装目录时，设置 `CUDA_TOOLKIT_PATH` 或 `CUDA_HOME`。详见 [NVIDIA cuda-bindings](https://github.com/NVIDIA/cuda-rust/tree/main/cuda-bindings)。

```bash
cargo test -j 12 -p rivet-core --features nvidia-cuda,autograd --test cuda_runtime --test autograd_cuda
maturin develop -j 12 --features nvidia-cuda
.venv/bin/python -m pytest -q tests/cuda/
```

启用后，NVIDIA `cuda-core` 管理主上下文、流、事件、显存、传输和内存池查询。九种存储类型共用 `DeviceBuffer<T>`，其中半精度类型使用 `half::f16` 和 `half::bf16`。普通张量算子和自动微分程序都通过 `cuda-core` 加载 PTX、查找函数并在所属流上启动内核。

Rivet 直接使用 `cudarc` 的地方限于三个库。NVRTC 将 CUDA 源码编译为 PTX。cuBLAS 和 cuFFT 直接使用 `cuda-core` 持有的流和设备地址。`cudarc` 的 `cublas` 和 `cufft` 特性仍会间接启用其 `driver` 特性。

静态 eager 内核使用 `#[cuda_module]` 和 `#[kernel]` 编写。CUDA 构建前，先从内核 crate 根目录生成 SM 7.5 PTX。

```bash
cd crates/rivet-kernels
cargo +1.99.1 oxide build --features oxide --arch sm_75 --no-fmad
```

生成文件位于工作区的 `target/cuda-oxide/rivet_kernels.ptx`。随后在工作区根目录用常规工具链构建 Rust 或 Python CUDA 目标。CPU 构建无需生成 PTX。内核 crate 的三个 cuda-oxide 依赖固定到 NVIDIA GitHub 仓库的同一提交。运行时由 `rivet-core` 加载模块，Autograd IR 动态内核仍使用 NVRTC。

## cuDNN 卷积

开启 `nvidia-cuda` 后，Rivet 会从动态库搜索路径尝试加载 cuDNN 9。普通卷积的前向、输入梯度和权重梯度分别查询并缓存 cuDNN 算法。每条流缓存最多 256 个签名，并复用该流的卷积工作区。库不可用、形状不受支持或没有符合工作区上限的算法时，使用现有 CUDA GEMM 实现。

卷积支持 NCHW 和 NHWC、分组、步幅和膨胀。兼容的转置卷积通过 cuDNN backward-data 运行。F16 和 BF16 输入使用 F32 累加。启用 Rivet autocast 时，低精度前向结果转换回 F32，参数和梯度仍为 F32。JVP 和高阶求导使用卷积及其伴随规则。

`rivet-nn` 的 `Conv3d` 和 `ConvTranspose3d` 沿深度轴组合可微的 2D 卷积。各平面的卷积可以使用 cuDNN，深度轴在 Rivet 中展开或累加。

以下环境变量在进程首次使用 cuDNN 时读取。

| 环境变量 | 用途 |
| --- | --- |
| `RIVET_CUDNN=0` | 强制使用 GEMM 路径，便于进行同二进制 A/B 测试 |
| `RIVET_CUDNN_WORKSPACE_MIB` | 每条流的 cuDNN 卷积工作区上限，默认 64 MiB |
| `RIVET_CUDNN_DETERMINISTIC=1` | 只选择 cuDNN 标记为确定性的算法 |
| `RIVET_CUDNN_BENCHMARK=1` | 首次遇到一个签名时预热并计时最多三个启发式候选，再缓存最快算法 |
| `RIVET_CUDNN_ALLOW_TF32=1` | 允许 cuDNN 对 F32 卷积采用 TF32，默认使用 FMA 模式 |

如果 cuDNN 由 Python 的 `nvidia-cudnn` 包提供，可将该包的 `nvidia/cudnn/lib` 目录加入 `LD_LIBRARY_PATH` 后运行 Rust 示例。若系统中安装了多个 CUDA 运行时，将同一套 CUDA Toolkit 的库目录放在前面，使 cuBLAS 和 cuBLASLt 加载匹配的版本。Rivet 的张量显存计数不含 cuDNN 工作区，可使用驱动池计数观察这部分分配。

## 生命周期

`CudaDevice::new(ordinal)` 或 `CudaDevice(ordinal)` 持有主上下文和独立非阻塞流。count() 查询设备数量。fork() 在同一设备创建流并等待父流已有的工作。record_event() 在当前流中插入事件，另一流的 wait(event) 只提交依赖。事件的 is_complete() 查询完成状态，事件和设备句柄的 synchronize() 会等待当前事件或当前流。

同一设备上的 Rivet 句柄共享 primary context、eager module 和函数缓存。每条流分别缓存绑定到该流的 cuBLAS handle。克隆句柄共享流和它的 handle，新建或派生流拥有独立的 handle。独立构造的设备句柄仍各自统计分配和传输。

`CudaDevice.upload` 和 `CudaDevice.zeros` 支持 CPU 的全部九种存储类型，包括 U8、U32、I16、I32、I64、BF16、F16、F32 和 F64。上传时按视图的逻辑次序读取。连续视图保留主机存储，非连续视图保留打包后的数据。两者都由 `cuda_core::completion` 持有至复制完成，无需调用者保留源张量。零初始化在设备上创建连续数组。普通 CUDA Tensor 的 Rust `to_dtype` 和 Python `astype` 在设备上完成类型转换。通用算术与自动微分仍使用 F32/F64。

CudaTensor 的 Rust clone 和 Python 别名共享不可变显存，copy_to 创建目标流持有的新分配。跨流复制时，目标流先等待源数据就绪，复制完成后源流再通过事件依赖安全地释放或复用源缓冲区。to_cpu 把结果下载到独立的连续 CPU 张量。跨设备拷贝使用驱动的 peer copy 调用。本轮只有一张 GPU，尚未验证物理设备间的复制。has_async_alloc 表示驱动是否支持流有序显存分配。支持时，Rivet 使用 `DeviceAllocation` 在所属流上提交异步分配和释放，允许后续分配复用空间。无此能力时使用 `DeviceBuffer::zeroed` 的同步分配路径。

```python
from rivet import CudaDevice, Tensor

device = CudaDevice(0)
other = device.fork()
x = device.upload(Tensor([1.0, 2.0, 3.0]))
y = x.copy_to(other)
del x
event = other.record_event()
device.wait(event)
event.synchronize()
assert y.to_cpu().numpy().tolist() == [1.0, 2.0, 3.0]
```

```rust
use rivet_core::{CudaDevice, DType, Result};

fn copy() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let branch = device.fork()?;
    let x = device.zeros([2, 3], DType::F32)?;
    let y = x.copy_to(&branch)?;
    drop(x);
    device.wait(&branch.record_event()?)?;
    assert_eq!(y.to_cpu()?.dims(), [2, 3]);
    Ok(())
}
```

## 测量口径

stats() 返回当前设备及其派生流共用计数器的快照。独立构造的设备句柄有自己的计数器。建议在测量区间前后分别采样，并在读取耗时前等待事件完成。

| 字段 | 含义 |
| --- | --- |
| upload_bytes、download_bytes、copy_bytes | 显式上传、下载和设备复制字节。静态索引表计入上传。FFT 对输入的设备端复制计入 copy_bytes。 |
| allocations、live_bytes、peak_bytes | 创建的设备张量分配数、仍有句柄持有的字节和该值的历史峰值。别名不重复计数。排队等待释放的缓冲、驱动池保留空间、静态索引表和库内部工作区另计。 |
| kernels | Rivet 提交的计算内核和数学库执行调用数，库内部多次启动不会单独计数。 |
| synchronizations | 显式流同步、显式事件同步及下载次数。该数字不包括驱动或数学库内部同步。 |

使用 pool_bytes() 查询设备默认 CUDA 内存池报告的 (使用字节数, 历史峰值字节数)。该数值由设备池共享，包含其他流使用的同一池中的内存。查询不会重置峰值，也不会等待待处理的工作。读取完成后的占用前，应先同步相关流。驱动不支持异步分配时明确报错。CUDA 库自行管理的池外分配不在该值内。

## 微分和 FFT

启用 autograd 时，上传、跨流拷贝和下载保留恒等微分边。异步上传仅为复制保留主机数据，微分规则本身无需保存输入值。detach 和 no_grad 可显式关闭历史。对主机输入构造的损失使用正常的主机 autograd 接口，导数的输出也位于主机。

upload_complex 接受 ComplexTensor。CudaComplexTensor 使用末维为 2 的 F32/F64 交错存储。fft、ifft 的 dim 指逻辑复数轴，允许负轴。n 控制截断和零填充，必须为正。cuFFT 在设备上执行一维批量变换，cuBLAS 在需要时应用归一化。

| norm | 正向缩放 | 逆向缩放 |
| --- | --- | --- |
| backward | 1 | 1/n |
| forward | 1/n | 1 |
| ortho | 1/√n | 1/√n |

等长 FFT 的显式设备端切向使用相同变换，余切使用 fft_adjoint，inverse 标记原变换方向。该路径保持种子和结果在 GPU 上。若函数显式地上传输入、执行 FFT、下载结果，主机微分解释器记录 CudaFftRule。每次 JVP 或 VJP 各上传一次方向或种子、调用 cuFFT 并下载一次对应的导数。反向先在正向实际使用的 FFT 长度上计算伴随，再在设备上裁剪或补零恢复原始输入长度。线性 FFT 的高阶混合导数复用相同规则，无需保留输入样本。

## 传输流基准

使用 Release Python 扩展运行以下两条命令，对比单流上传和独立传输流预取。双流模式将上传的数据复制到计算流，通过现有的事件依赖保护源张量。两种模式都限制在途批次数，并报告吞吐、每批耗时和显存峰值。

```bash
.venv/bin/python bench/compare_cuda_streams.py --size 2048
.venv/bin/python bench/compare_cuda_streams.py --size 2048 --transfer-stream
```

在 RTX 4070 Ti 上的一次共享 GPU 测量中，1024 阶矩阵的单流和双流吞吐分别为 452.2 和 469.8 批/秒。2048 阶分别为 352.9 和 346.3 批/秒。两种模式在对应规模下的内存池峰值均为 16 MiB 和 64 MiB。Nsight Systems 在双流测试中观察到 H2D 与 GEMM 重叠。双流模式还需要一次设备内复制，因此默认保持单流。

## 复验

下列为需要 CUDA 硬件的测试。用例包含并发流、提前释放源句柄、零长度批次、转置输入、非末轴复数变换、三种归一化、长度变化、内积恒等式和传输的混合偏导。

并发测试用 4 条流各复制一份 1 MiB 张量，释放源后在源流上分配同样大小的临时数组。一次单线程单测进程在同步后记录到 5,242,880 B 活跃张量，CUDA 池的使用量和峰值也均为 5,242,880 B。多线程并行运行其他测试时共享池的峰值可能更高。

```bash
cargo test -j 8 -p rivet-core --features nvidia-cuda --test cuda_runtime
cargo test -j 8 -p rivet-core --features nvidia-cuda,autograd --test cuda_runtime
.venv/bin/python -m pytest -q tests/cuda/test_cuda_runtime.py
```
