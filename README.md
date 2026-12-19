<div align="center">

  <img src="docs/static/img/logo.png" alt="Rivet logo" width="240">

  <h1>Rivet</h1>

  <p>
    <strong>Rust and Python image data pipeline</strong>
  </p>

</div>

Rivet is a Rust and Python image data pipeline for loading, transforming, and
batching datasets. It provides zero-copy tensor views where possible, bounded
multi-worker loading, deterministic sampling, and Arrow IPC dataset support.

The Rust [pipeline IR](docs/pipeline-ir.md) supports executable DAGs with shared
inputs and image branch joins, while retaining the CPU linear fast path.

## Python package

The Python distribution is named `rivetml`. It provides the
`rivet` import and the `rivet` command.

## Downloading datasets

`rivet.download_dataset()` returns a local `Path` for a Hugging Face dataset
repository, Git checkout, HTTP(S) file or archive, torchvision dataset root,
local directory URL, or S3 prefix.

```python
import rivet

snapshot = rivet.download_dataset("hf:ylecun/mnist")
checkout = rivet.download_dataset("git:owner/dataset", revision="v1")
archive = rivet.download_dataset("https://example.org/dataset.tar.gz")
train = rivet.load_dataset("https://example.org/images.parquet", split="train")
```

`git:owner/repo` and `github:owner/repo` resolve to GitHub. Use
`git:https://host/owner/repo.git` or `git:ssh://git@host/owner/repo.git` for
other hosts. Git downloads require the `git` executable. Hugging Face uses
the Hub token from `HF_TOKEN` or the saved Hugging Face token file.
Pass `revision` for a Git or Hugging Face branch, tag, or commit.

Set `HTTP_PROXY`, `HTTPS_PROXY`, or `ALL_PROXY` in the process environment
to route dataset transfers through a proxy. Use `NO_PROXY` for hosts that
should connect directly. These settings apply to HTTP(S), Hugging Face/Xet,
S3, and Git over HTTP(S), from Rust, Python, or the CLI.

~~~bash
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1
~~~

Hugging Face file downloads use OpenDAL by default. OpenDAL supports Xet and
respects `HF_HUB_DISABLE_XET` for HTTP-only downloads. Set
`RIVET_HF_BACKEND=http` to use Rivet's HTTP downloader with cross-process
resume. Both backends use the same commit-pinned snapshot cache and LFS
integrity checks.

For a small image dataset, use memory storage to load Arrow IPC or Parquet
directly from HTTP(S), Hugging Face, or S3. The loader reads only the selected
split and creates neither download nor prepared cache files.

```python
train = rivet.load_dataset(
    "s3://datasets/vision/",
    split="train",
    storage="memory",
    memory_limit_bytes=128 * 1024 * 1024,
)
```

The default byte budget is 1 GiB. It accounts for input bytes and retained
Arrow batches. Decoders can temporarily allocate memory before batch sizes
are checked. Hugging Face uses HTTP in this mode to avoid Xet's disk cache.
Omit `storage` to use the disk cache and offline loading.

Use a `file://` URL to cache a snapshot of a local directory or an
`s3://bucket/prefix/` URL to cache the files under an S3 prefix.

```python
from pathlib import Path

local = rivet.download_dataset(Path("/data/vision/train").as_uri())
train = rivet.load_dataset("s3://datasets/vision/", split="train")
```

For an S3-compatible server such as MinIO, set `AWS_ENDPOINT_URL_S3` to the
server URL, for example `http://localhost:9000`. OpenDAL uses path-style requests
and the AWS credential chain, including `AWS_ACCESS_KEY_ID`,
`AWS_SECRET_ACCESS_KEY`, and `AWS_SESSION_TOKEN` when applicable. Set
`AWS_REGION` or `AWS_DEFAULT_REGION` if the bucket uses a region other than
`us-east-1`. Rivet also reads these S3 settings from the nearest `.env` in the
current working directory or its parents. Exported settings take precedence,
and Rivet uses a credential pair from `.env` only when no S3 credential
variables are exported. Keep the endpoint and region settings for offline
cache lookups.

Both URL types cache the whole directory or prefix before preparation.
`data_files` selects which cached files to prepare. Keep the cache outside a
local source directory when using `file://`. A plain path passed to
`load_dataset()` reads from the local source directly or prepares it locally
as needed.

Upload a local file or directory to an S3 prefix with `rivet.upload_dataset`.
The destination bucket must already exist.

```python
keys = rivet.upload_dataset("data/cifar10", "s3://datasets/cifar10/")
```

The upload preserves relative paths and returns the keys relative to the
prefix. Existing keys are protected by default. Pass `overwrite=True` to
replace them. If an upload fails partway through a directory, files already
uploaded remain at the destination. Rust callers can use
`rivet_data::dataset::upload_dataset(source, destination, overwrite)`.

To prepare local tabular files or an image directory for Hugging Face, call
`rivet.prepare_hub_dataset(source, output)`. It writes Zstandard-compressed
Parquet shards under `output/data/`, targeting 500 MB of estimated
uncompressed Arrow data per shard by default, matching Hugging Face
`datasets`. Automatic shard counts use `floor(estimated_bytes / target) + 1`
and are capped at the number of rows for nonempty splits. Both preparation
and upload accept `num_shards` for an exact file count per split or `max_shard_size`
to change the byte target. Use `num_shards=1` for a single file per split.
Shards preserve row order and have balanced row counts. Compressed file sizes
can vary. Use `data_files` to select files or name the splits explicitly.
Tabular inputs with image or audio columns should already contain the media bytes.

For an image directory, use `root/class/image.jpg` for one training split or
`root/train/class/image.jpg` and `root/val/class/image.jpg` for separate splits.
Rivet publishes `val` as `validation`, embeds the original image bytes, and
assigns labels from the sorted union of class names across splits. Directories
of images without class subdirectories produce an unlabeled `image` column.

```python
commit_url = rivet.push_to_hub(
    "data/cifar10",
    "your-org/cifar10",
    private=True,
    data_files={"train": "train*.parquet", "test": "test*.parquet"},
    num_shards=4,
)
```

`push_to_hub` requires a Hugging Face write token, such as an exported
`HF_TOKEN`. It creates a missing repository with the requested visibility,
uploads the Parquet files through Xet, and registers them together in a
single commit on `main`. Re-publishing a split replaces its shards and
removes obsolete shard names in the same commit. Other splits and repository
files are preserved. The Rust publishing API lives in
`rivet_data::dataset::publish`, including `HubSharding`,
`prepare_hub_dataset_with_sharding`, and `HubPublishOptions`.

Use `rivet.publish_to_s3("data/cifar10", "s3://datasets/cifar10-parquet/")`
to prepare the same Parquet layout and upload it to S3. It shares the image
folder support, split selection, and sharding options of `push_to_hub`.
It returns object keys relative to the S3 prefix. Use a new prefix when
re-sharding would leave older files alongside the new shards. S3 writes each
object independently. Rust callers can use `publish_to_s3` with
`S3PublishOptions`.

Rust callers can pass a populated OpenDAL `Memory` operator to
`rivet_data::dataset::download_memory_dataset(name, &operator, &options)`.
Rivet snapshots its files into the same disk cache and can prepare the snapshot
as Arrow IPC. Use a distinct name for each dataset within a cache and set
`refresh` to capture changes under an existing name.

Original downloads go to `$XDG_CACHE_HOME/rivet/downloads`, and prepared
datasets go to `$XDG_CACHE_HOME/rivet/datasets`. The default XDG cache root is
`~/.cache`. With `cache_dir`, originals go to `<cache_dir>/downloads` and
prepared bundles to `<cache_dir>/<dataset>/<cache-key>`. Use `offline=True` to
use only cached files. A cache hit checks the cached paths and recorded file
sizes. Rivet can rebuild damaged entries online. Use `refresh=True` to resolve
a Git or Hugging Face revision again, redownload an HTTP source, or rescan and
copy a storage directory. Rivet
publishes a changed source as a new version and keeps previously downloaded
commits available offline. Prepared bundles are keyed by the saved input
version and conversion options.

Direct HTTP(S) downloads use OpenDAL’s streaming HTTP transport. Rivet tracks
partial files, validates byte ranges, and publishes completed downloads to the
cache.

Rivet retains the original HTTP archive and extracts it by default. Pass
`extract=False` to get the original archive. Both options reuse the cached
response, and conversions reuse extracted data. Pass `sha256="..."` to verify
an expected SHA-256 against the original HTTP response, or `verify=True` to
recompute the digest of a cached HTTP download and compare it to its recorded
digest. Managed download entries require `download.json`. Dataset bundles use
`dataset.json` with `format_version: 2` and `uri` for split locations.

For a Hugging Face dataset, pass `data_files` with a prepared format to
download only the matching files. A raw request still returns a complete
snapshot and can reuse selected files already cached for the same commit.

Interrupted HTTP and Hugging Face transfers can resume across processes when
the response is at least 1 MiB and the server supplies a strong ETag and a
matching byte-range response. Inactive partials expire after 24 hours and are
removed during later downloads.

Hugging Face snapshots also reuse verified LFS objects across commits within
one repository, including renamed files. On filesystems that support
reflinks, snapshots share the underlying data blocks while keeping independent
paths.

By default `download_dataset()` only populates the original cache.
`rivet.load_dataset("hf:uoft-cs/cifar10", split="train")` prepares the downloaded
data as Arrow IPC File, then opens the prepared image split with mmap. A local
path returned by a Rivet download can trigger the same preparation. Prepared
bundles are cached under `datasets/<dataset>/<cache-key>` and reused on later
loads.
Source readers accept Parquet, Arrow IPC File or Stream, CSV, TSV, JSON and JSONL.
Rivet also supports ZIP
and TAR downloads plus standalone compressed tabular files. Supported torchvision sources also prepare Arrow IPC File.
Use `data_files` for ambiguous downloads or to select a subset of files.
To prepare a tabular dataset without opening it as an image dataset, call
`download_dataset(source, format="arrow")`. Text readers can open its split
files with `rivet.text.TextDataset.from_arrow()`. The preparation formats are
`arrow-ipc-file` (`arrow` is an alias) and `arrow-ipc-stream`.
Each format has its own cache key in the same dataset directory.

### Download from Rust

Use `rivet_data::dataset::download_dataset` with `DownloadOptions` for the
same cache, archive extraction, and optional format conversion.

```rust
use rivet_data::dataset::{DownloadFormat, DownloadOptions, download_dataset};

let dataset = download_dataset(
    "hf:SetFit/sst5",
    &DownloadOptions {
        format: DownloadFormat::Arrow,
        ..DownloadOptions::default()
    },
)?;
```

For `torch:` sources, `download_dataset_with_torch` accepts a
`TorchDatasetProvider` for cache misses. The Python binding supplies
torchvision as that provider.

Use `rivet_vision::api::load_dataset` to open a local or remote image dataset.
`LoadDatasetOptions::format` defaults to `PreparedFormat::ArrowIpcFile`.
Select `PreparedFormat::ArrowIpcStream` for a stream. Rivet caches each conversion.
Python accepts `format="arrow-ipc-file"`, `format="arrow"` and `format="arrow-ipc-stream"`.
The result is `DatasetLoadResult::Single` for a physical dataset or a selected
split, and `DatasetLoadResult::Bundle` for a collection of named splits.

```rust
use rivet_vision::api::{LoadDatasetOptions, PreparedFormat, load_dataset};

let train = load_dataset(
    "./images",
    &LoadDatasetOptions {
        format: PreparedFormat::ArrowIpcStream,
        split: Some("train".into()),
        ..LoadDatasetOptions::default()
    },
)?;
```

Local conversion bundles live under the same dataset cache directory. Their
v2 manifests record `"extensions": {"rivet.origin": "local"}`, which lets
Rivet identify local datasets regardless of their physical storage format.

### List cached datasets

`rivet.list_datasets()` inventories completed downloads, prepared bundles,
and local Arrow datasets under the XDG cache. Pass `cache_dir`
to scan a different root. The scan reads cache metadata and works offline.

```python
import rivet

for item in rivet.list_datasets():
    print(item["name"], item["kind"], item["path"], item["splits"])
```

Each cached variant has its own entry. New downloads include their source and
the resolved commit when available. Older entries can also get source and
revision information from an import manifest.

### Use the command line

Install the [native dependencies](#native-build-requirements), then build the standalone Rust CLI from the repository root.

```bash
cargo install --path crates/rivet-cli --locked -j 12
```

The Python wheel also
installs a `rivet` entry point that uses the same Rust commands and provides
the torchvision bridge for downloading or converting uncached `torch:`
datasets. The standalone binary can reuse completed `torch:` cache entries.

```bash
rivet list
rivet list --json
rivet download hf:SetFit/sst5 --format arrow
rivet download torch:CIFAR10 --format arrow --offline
```

Use the global `--color auto|always|never` option to control color in tables,
dataset details, help, and diagnostics. The default `auto` uses color for terminal output and
respects `NO_COLOR`. Path and JSON output are plain text in every mode.

`rivet list` shows the original format, all prepared formats for the selected
original download, and the union of their splits in one row per dataset name.
Use `--all` to show separate original download variants. With `--json`,
`prepared_variants` lists all preparations in a row and `prepared` gives the
preferred preparation.
Both commands accept `--cache-dir`. Run `rivet download --help` for
revision, refresh, HTTP checksum verification, archive extraction, and split selection options.

Use `rivet path` with the exact name shown by `rivet list` to look up a
dataset already in the local cache. By default it prints the preferred
prepared path, or the original path if no preparation exists. With
`--format`, it prints each matching path on its own line.

```bash
rivet path cifar10
rivet path cifar10 --format raw
rivet path cifar10 --format arrow-ipc-file
rivet path cifar10 --format arrow --split train --unique
rivet info cifar10
```

`--split` resolves the local file or directory for a prepared split. With
`--unique`, Rivet checks all matching variants and succeeds only when there is
one distinct path. Use `rivet info` to see available source and revision metadata
and the local paths of each cached variant and split.

Delete a dataset using the exact name shown by `rivet list`. By default this
removes all matching original downloads and preparations. To remove one
prepared format, pass `--format`. Use `--dry-run` to print each cache entry
that would be removed. The Python API is
`rivet.delete_dataset(name, cache_dir=None, format=None)` and returns the
number of cache entries removed.

```bash
rivet delete cifar10 --format arrow --dry-run
rivet delete cifar10 --format arrow
rivet delete uoft-cs/cifar10
```

### Download torchvision datasets

With torchvision installed, use `torch:<class-name>` to download original
dataset files. For supported image classification datasets such as CIFAR-10,
Rivet prepares those files as Arrow IPC File splits on first load.

```python
import rivet

train = rivet.load_dataset("torch:CIFAR10", split="train")
bundle = rivet.download_dataset("torch:CIFAR10", format="arrow", offline=True)
```

Rivet retains raw files under `$XDG_CACHE_HOME/rivet/downloads/torch` and
writes prepared splits under `datasets/<dataset>/<cache-key>` in the same cache.
Rust losslessly encodes the pixels and preserves the original class IDs,
class names when available, and sample order. `offline=True` reuses a
completed conversion or converts an existing raw download. The default
`format="raw"` returns the original files when needed. Names are
case-insensitive and query options select constructor arguments, for
example `torch:CIFAR10?split=test`. Classes with a boolean `train`
argument use both splits unless a split is specified.

### Convert downloads to Arrow IPC

Pass `format="arrow"` to prepare tabular files with the Rust extension.

```python
import rivet

root = rivet.download_dataset("hf:SetFit/sst5", format="arrow")

root = rivet.download_dataset(
    "git:clinc/oos-eval",
    revision="828f8093932c8fe6ca7936c3d2e52903b1c523de",
    format="arrow",
    data_files="data/data_full.json",
    json_columns=("text", "label"),
)
```

Conversion supports Parquet, Arrow IPC, CSV, TSV, JSON Lines, and JSON
record arrays. It infers common split names from filenames or directory
names. Pass `data_files="relative/file.json"` to select a single file,
including a JSON object whose keys are splits and whose values are record
arrays. For repositories with multiple variants, pass a mapping such as
`data_files={"train": "data/variant/train-*.parquet", "test": "data/variant/test-*.parquet"}`.
Files selected for the same split are combined. Use `json_columns` to name
the fields of positional JSON records.

The returned directory contains `dataset.json` and one `<split>.arrow` file per split.
Image tables with encoded image bytes and an integer
class label can be opened through `rivet.load_dataset()` with the
appropriate column names. A single split returns a `rivet.Dataset`. A bundle
returns a `rivet.DatasetDict` keyed by split name.

Raw downloads stay in the provider directories. Converted datasets are
stored under `datasets/<dataset>/<cache-key>` in the same XDG cache
and reused for the same source, revision, and conversion options.
With `offline=True`, Rivet can open a completed conversion or build one
from a cached raw download.

## Image result compatibility

Rust image kernels follow torchvision's **PIL/RGB uint8** path for resize,
color adjustments, crops, padding and geometric transforms. Gaussian blur and
elastic transforms follow torchvision's Tensor path, including reflection
padding and float rounding. Execution stays in Rust, without Python callbacks
or a PyTorch runtime dependency.

See [compatibility and migration notes](docs/torchvision-compatibility.md) for
source references, tested tolerances, parameter changes and remaining limits.
The [torchvision coverage inventory](docs/torchvision-coverage.md) lists native
operators, migrated augmentation policies and remaining interface gaps.

## Workspace crates

- `rivet-core` — tensor storage, layouts, and operations.
- `rivet-data` — dataset abstractions, sampling, caching, and runtime primitives.
- `rivet-vision` — image datasets, transforms, batching, and data loaders.
- `rivet-python` — Python bindings built with PyO3.

## Rust

### Native build requirements

`rivet-core` requires `rivet-blas-sys` 0.1.5 and dynamically links LP64
OpenBLAS with LAPACKE support. This applies to Rust, CLI and Python source builds even with
`--no-default-features`. Remove `blas` from existing Cargo feature lists
and build commands. Prebuilt Python wheels bundle the runtime libraries.

- On Debian or Ubuntu, install `pkg-config`, `libopenblas-dev` and `liblapacke-dev`.
  Check discovery with `pkg-config --libs openblas`.
- On macOS, run `brew install openblas pkgconf` and set
  `export PKG_CONFIG_PATH="$(brew --prefix openblas)/lib/pkgconfig:${PKG_CONFIG_PATH:-}"`.
- On Windows x64 with MSVC, set `VCPKG_ROOT` to your vcpkg installation and
  run `./.github/scripts/install-openblas.ps1` in PowerShell to enable LAPACKE. For local Python builds, register
  the vcpkg `installed/x64-windows/bin` directory with `os.add_dll_directory()`
  before importing Rivet and keep the returned handle open.

Rivet initializes the linked OpenBLAS runtime with one thread. This setting
is shared by other users of the same OpenBLAS library in the process.
Initialize Rivet before starting concurrent BLAS work. The Python extension
does so on import. Rust initializes on first use. Check the library model
and configured count with `rivet_core::openblas_info()` or
`rivet.linalg.openblas_info()`. Rayon and PJRT have separate thread budgets.

Rust `gemm` handles CPU F32/F64 matrix multiplication, including offset,
transposed, and padded views. A single output column (including `mv`)
uses `sgemv`/`dgemv` when the layout permits it. F32/F64
`dot` and `norm` use native vector reductions for supported layouts: `dot`
accepts positive-stride vectors, while `norm` also accepts contiguous tensors
of any rank. F32 `dot` uses `dsdot` to retain double-precision accumulation.
Other dtypes, zero-stride broadcasts, and general strided norms use the
existing kernels. BLAS reductions can differ in rounding; `nrm2` also avoids
some overflow/underflow cases of a direct sum of squares.

```bash
cargo build -j 12 -p rivet-core --lib
cargo build -j 12 -p rivet-vision --lib
maturin develop --release -j 12
maturin build --release -j 12
```

`rivet-core` requires Rust 1.100 or newer for the standard `Allocator` trait.
Its `TensorAllocator` uses the application's Rust global allocator by default.
The optional `rivet-core/mimalloc` feature selects mimalloc for the aligned CPU
tensor buffers. To enable it in Python, build with
`maturin develop --release -j 12 --features mimalloc`. Call
`rivet.tensor_allocator()` to check the selected backend.

Compare vector reductions and matrix-vector multiplication in release mode:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 cargo bench -j 12 -p rivet-core \
  --bench blas_ops
```

Compare the Rust GEMM kernel and the BLAS kernel side by side in one
process, including identical checks and aligned output allocation:

```bash
RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  cargo bench -j 12 -p rivet-core --bench matmul_backends --features bench-internals
```

The benchmark checks matching results before timing square, rectangular, and
matrix-vector shapes. `gemm` uses Rayon. The command fixes
Rayon and BLAS to one thread. Increase `RAYON_NUM_THREADS` to benchmark
parallel Rust GEMM with single-threaded OpenBLAS. Inputs are
allocated once; every measured call allocates a fresh output. Criterion's
elements/s here represents FLOP/s using the conventional `2*m*k*n` count.

### Matmul across devices

Compare the same eager f32 `Tensor::matmul` operation on native CPU,
CubeCL CUDA, XLA CPU and XLA CUDA. The full run requires CUDA 13 and
the [PJRT plugin setup](crates/rivet-xla/README.md).

```bash
source crates/rivet-xla/cuda-env.sh
RAYON_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  cargo bench -j 12 -p rivet-core --bench matmul_devices \
  --features cuda,xla-cuda-13 -- --noplot
```

Each case uses resident inputs and verifies every output element against
native CPU before timing. Shapes are `MxKxN` for `[M,K] @ [K,N]`.
`latency` synchronizes after every product. `queued` submits 16 independent
products before synchronizing. Both report time per product and FLOP/s
(Criterion elements/s, counting `2*M*K*N`). Timing includes dispatch,
allocation and synchronization. Upload, compilation and readback are
outside the timed region. Append a Criterion filter such as
`latency/.*1024x1024x1024` to run one shape across all four backends.

For the Python frontend, `bench/compare_matmul.py` compares the four
Rivet backends above with PyTorch and JAX on CPU and CUDA. Install the
`torch` and `jax` dependency groups and build the release extension.

```bash
source .venv/bin/activate
source crates/rivet-xla/cuda-env.sh
maturin develop --release -j 12 --features cuda,xla-cuda-13
python bench/compare_matmul.py --csv matmul.csv
```

The benchmark runs each backend in a fresh process and checks all output
elements against NumPy before measuring `a @ b`. The default report gives
the median time per product and TFLOP/s over five samples for both modes.
Use `--shapes 1024 128x768x3072 --modes latency` to select cases, or
`--backends rivet_native_cpu rivet_xla_cpu torch_cpu jax_cpu` for CPU only.
The optional `--threads` setting controls BLAS, OpenMP, Rayon and PyTorch
(default 12). XLA manages its own worker pools. PyTorch and JAX allow TF32
on CUDA. Rivet uses its backend defaults. Inputs are exactly representable
in TF32, but the frameworks may choose different internal precision.

### MLP forward and backward

Use the same release build and Python environment as the matmul benchmark.
The following command runs all CPU and CUDA cases in separate processes.

```bash
python bench/compare_mlp.py --shape 256x512x1024x128 --csv mlp.csv
```

The dimensions specify batch size, input width, hidden width and output
width. Each step evaluates two affine layers with a tanh hidden activation
and mean squared error. It returns the loss and gradients of both weights
and both biases. Inputs and parameters stay on the device with no optimizer
updates. A NumPy float64 analytical backward pass checks each result with a
relative L2 tolerance of 0.005.

For a CUDA comparison, pass `--backends rivet_xla_cuda rivet_jit_cuda
torch_cuda torch_compile_cuda jax_cuda`. Rivet JIT and JAX JIT compile the
loss and reverse pass together. PyTorch uses `torch.func.grad_and_value`
in eager and full-graph compiled modes. The first synchronized call includes
any lazy compilation. The steady-state report uses the median of five
samples of 30 synchronized steps after five warmups. Override these counts
with `--repeats`, `--iters` and `--warmup`.

### Experimental CUDA backend

The optional `cuda` feature uses CubeCL 0.10 and CubeK on NVIDIA GPUs.
Install the native CPU prerequisites above, a compatible NVIDIA driver and
the CUDA toolkit including NVRTC. Default builds keep CUDA disabled.

```sh
cargo test --locked -j 12 -p rivet-core --features cuda --test cuda
maturin develop --locked -j 12 --features cuda
```

CPU and CUDA use the same `Tensor` API and layout rules. Pass
`Device::Cuda(index)` in Rust or `device="cuda:0"` in Python to select the
GPU. Use `cuda(index)` to upload an existing tensor and `cpu()` to copy
logical values back to the host. Transfers to the same device share storage,
while `copy_to` always allocates an independent copy.

```rust
use rivet_core::{Device, Result, Tensor, cuda_device_count};

fn example() -> Result<()> {
    if cuda_device_count() > 0 {
        let gpu = Device::Cuda(0);
        let a = Tensor::from_slice(&[1f32, 2., 3., 4.], (2, 2), &gpu)?;
        let y = a.matmul(&a.t()?)?.add(&a)?;
        assert_eq!(y.device(), &gpu);
        assert_eq!(y.cpu()?.to_vec::<f32>()?, [6., 13., 14., 29.]);
    }
    Ok(())
}
```

```python
from rivet import Tensor, cuda

if cuda.is_available():
    a = Tensor([[1, 2], [3, 4]], dtype="float32", device="cuda:0")
    bias = Tensor.ones((2,), device="cuda")
    y = (a @ a.t()) + bias
    assert y.device == "cuda:0"
    print(y.cpu().numpy())
```

CUDA storage supports all nine Rivet dtypes. Transfers, zeros, ones,
views, copies and on-device casts preserve the requested dtype. Use
`x.to_dtype(DType::F16)?` in Rust or `x.astype("float16")` in Python.
Conversion to integers follows CPU saturation and maps NaN to zero.

| CUDA operations | Supported dtypes |
| --- | --- |
| Storage, casts, concatenation, stacking, comparisons, min/max, selection, addition, subtraction, multiplication, affine, ReLU, sign, absolute value, negation | All nine |
| Sum, product, extrema and their indices, cumulative sum and cumulative product | All nine |
| Division, powers, elementary math, activations, softmax, log-softmax and masked softmax | BF16, F16, F32, F64 |
| Mean, variance, standard deviation, joint statistics and log-sum-exp | BF16, F16, F32, F64 |
| Matrix and broadcast matrix products, matrix-vector products, dot, outer, Gram matrices, L1 and L2 norms | BF16, F16, F32, F64 |
| Bitwise AND, OR, XOR and NOT | U8, U32, I16, I32, I64 |
| Logical operations, any, all and mask operands | U8 |

For the complete list of direct kernels, call `x.kernel_definitions()` on
a CUDA tensor. Operations missing a CUDA implementation report an error.
Tensor results stay on the device. A host boolean such as `contains_nan()`
requires reading the reduced result.

Binary operands must have matching dtypes. Strided GPU views share storage. Kernels
materialize dense inputs on the GPU when required. Use
`Tensor.op_info("matmul", device="cuda")` or `Device::supports` to check
capabilities. Use `synchronize()` to wait for queued work.

Each allocation must be smaller than 4 GiB. Cross-GPU copies, exclusive
mutation and CUDA DLPack export are unavailable. Transfer tensors to CPU
before NumPy conversion or CPU-only operations such as LAPACK.
The default Python build reports `cuda.is_available() == False`.

### Dense LAPACK operations

Rust and Python provide the same methods on CPU F32/F64 tensors. Python also
exposes them as functions in `rivet.linalg`. Inputs can be strided and are
preserved. Each call operates on one matrix, with no batch dimensions.

| Tensor method | Result |
| --- | --- |
| `a.solve(b)` | Solution of AX = B, with the same shape as B, either (n,) or (n, nrhs). Both inputs must have the same dtype. |
| `a.inv()` | Inverse of a square matrix. |
| `a.det()` | Scalar determinant, zero for a singular matrix and one for a 0 × 0 matrix. |
| `a.cholesky()` | Lower triangular L for a symmetric positive definite matrix A = LLᵀ. |
| `a.qr()` | Reduced Q (m, k) and R (k, n). |
| `a.svd()` | Reduced U (m, k), descending singular values (k,) and Vᵀ (k, n). |
| `a.eigh()` | Ascending eigenvalues and corresponding eigenvectors as columns for a real symmetric matrix. |

For an m × n matrix, k = min(m, n). Cholesky and eigh read the lower
triangle. Solve and inverse report a zero pivot as an error.

```rust
let x = a.solve(&b)?;
let (u, s, vt) = a.svd()?;
```

```python
import numpy as np
from rivet import linalg

a = np.array([[3., 1.], [1., 2.]])
x = linalg.solve(a, np.array([9., 8.]))  # [2., 3.]
u, s, vt = linalg.svd(a)
np.testing.assert_allclose((u * s) @ vt, a)
```

### CPU linear algebra

Fused and structured operations support matching CPU F32/F64 inputs.
`matmul` and `broadcast_matmul` also support F16 and BF16. F16 uses the
half GEMM kernel for inner depths up to 512, where the sums fit one FP32
accumulation panel. Deeper F16 and all BF16 products accumulate through FP32
GEMM and round to the input dtype after the product.

CPU F32/F64 matrix products use the Rust `gemm` crate by default, including
batched products and in-place updates. Single-column products use CBLAS GEMV
when the layout permits it and otherwise use Rust `gemm`. A scalar fallback
handles strides outside the kernel range. Regular batches of small independent GEMM
products can parallelize across batch entries. Wide RHS triangular solves use
GEMM updates between diagonal panels when native triangular solve is unavailable.

Python exposes these operations through `rivet.linalg` for NumPy arrays:

```python
from rivet import linalg

product = linalg.matmul(a, b)
updated = linalg.addmm(c, a, b, alpha=2.0, beta=0.5)
solution = linalg.triangular_solve(lower, rhs)
```

Use `rivet.Tensor` to keep intermediate results in Rust-owned CPU storage:

```python
from rivet import Tensor

a = Tensor([[1, 2], [3, 4]], dtype="float32")
b = Tensor.ones((2, 2))
c = a.transpose(0, 1) @ b
array = c.numpy()
```

NumPy inputs are copied into aligned storage. `tensor.numpy()` returns a
read-only zero-copy view, and the tensor itself implements the NumPy and
DLPack protocols. `rivet.linalg` returns a Tensor when any input is a Tensor.

Use `x[:, 1::2]` for a shared view and `x.view((-1,))` to flatten only
when the strides allow it. See [slicing and ownership](docs/tensor-views.md),
[padding, masks and backend capabilities](docs/tensor-backends.md) and
[Rust and Python tensor examples](docs/tensor-parity.md).

For data preparation, use [mask selection and one-hot labels](docs/tensor-masks.md)
with [multi-axis statistics](docs/tensor-reductions.md). Rivet also supports
[padded sequences and category counts](docs/tensor-data.md), [reproducible
sampling](docs/tensor-sampling.md), [advanced indexing](docs/tensor-advanced.md),
[Top-K selection](docs/tensor-ordering.md) and [softmax](docs/tensor-numerics.md).

Tensor operations also cover [linear algebra](docs/tensor-linear.md),
[contractions and feature normalization](docs/tensor-contractions.md),
[pooling, resampling and convolution](docs/tensor-spatial.md),
[FFT and STFT](docs/tensor-spectral.md) and
[quantized caches and file interchange](docs/tensor-optional.md).

```python
from rivet import Tensor

x = Tensor([[1., 2., 3.], [4., 5., 6.]], dtype="float32")
selected = x.mask_select(x > 3)
std, mean = x.std_mean(-1, keepdim=True)
assert selected.numpy().tolist() == [4., 5., 6.]
assert mean.numpy().tolist() == [[2.], [5.]]
```

Shapes are strict; `addmm`, `addmv`, and
`addr` do not broadcast their addend. Coefficients are converted to the tensor
dtype, and zero coefficients ignore the corresponding operand values.

| Method | Operation | BLAS path |
| --- | --- | --- |
| `c.addmm(&a, &b, alpha, beta)` | `beta*C + alpha*A*B` | GEMM |
| `y.addmv(&a, &x, alpha, beta)` | `beta*y + alpha*A*x` | GEMV |
| `x.outer(&y)` | `x*y^T` | GER |
| `a.addr(&x, &y, alpha, beta)` | `beta*A + alpha*x*y^T` | GER |
| `x.norm_l1()` | Sum of absolute values | ASUM |
| `a.gram(true)` / `a.gram(false)` | `A^T*A` / `A*A^T` | SYRK, then mirror triangle |
| `a.symmetric_matmul(&b, upper)` | Symmetric `A*B` using one triangle | SYMM |
| `a.symmetric_mv(&x, upper)` | Symmetric `A*x` using one triangle | SYMV |
| `a.triangular_solve(&b, upper, unit_diagonal)` | Solve `A*X=B`, vector or matrix RHS | TRSM |

`upper=true` selects the upper triangle; the other triangle is ignored. A unit
diagonal ignores stored diagonal values. Otherwise triangular solve reports an
exactly zero diagonal as `SingularMatrix`. Gram returns a full symmetric matrix.
BLAS reductions may round differently from the Rust fallback kernels.

Immutable tensors retain their shared-storage semantics. In-place
updates require exclusive contiguous CPU storage and support offset views:

```rust
let mut owned = tensor.try_into_exclusive().unwrap();
owned.axpy(0.5, &x)?; // owned += 0.5 * x; AXPY when available
owned.scale(2.0)?;   // owned *= 2; SCAL when available
let tensor = owned.into_tensor(); // reuse storage without copying data
```

`axpy` requires exact shape/dtype/device matching. Non-contiguous sources use
a typed fallback. A zero `scale` clears the view, including NaNs; values outside
the view are preserved. Shared tensors must release aliases before exclusive
transfer succeeds. CPU `broadcast_matmul` retains broadcast views and writes
every batch directly into one final allocation.

Compare fused vs. composed operations and direct vs. legacy batch output:

```bash
RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  cargo bench -j 12 -p rivet-core --bench linalg_ops
```

### Additional CPU BLAS operations

The following APIs use native BLAS for supported CPU F32/F64 layouts and
fall back to Rust kernels for other layouts.

| API | Formula or purpose | Native path |
| --- | --- | --- |
| `c.baddbmm(&a, &b, alpha, beta)` | `beta*C + alpha*A_i*B_i` per broadcast batch | GEMM/GEMV |
| `c.addbmm(&a, &b, alpha, beta)` | `beta*C + alpha*sum(A_i*B_i)` across batch axes | Accumulate GEMM/GEMV into one matrix |
| `c.symmetric_rank1_update(&x, alpha, beta, upper)` | `beta*C + alpha*x*x^T` | SYR |
| `c.symmetric_rank2_update(&x, &y, alpha, beta, upper)` | `beta*C + alpha*(x*y^T + y*x^T)` | SYR2 |
| `c.gram_update(&a, transpose, alpha, beta, upper)` | Update Gram with a matrix addend | SYRK |
| `c.symmetric_rank2k_update(&a, &b, transpose, alpha, beta, upper)` | Symmetric cross-product update | SYR2K |
| `a.symmetric_matmul_with_side(&b, upper, side)` | `A*B` or `B*A` | SYMM |
| `a.triangular_matmul(&b, upper, unit_diagonal)` | Triangular `A*B` | TRMM |
| `a.triangular_mv(&x, upper, unit_diagonal)` | Triangular `A*x` | TRMV |
| `a.matrix_copy(transpose, alpha)` | Independent contiguous scaled copy | COPY / OMATCOPY |
| `x.argmax_abs()` | Flattened logical index of the largest absolute element | IAMAX |

Symmetric updates read only the chosen triangle of the addend and return a
full symmetric tensor. `transpose=true` selects `A^T*A` for Gram and
`A^T*B+B^T*A` for rank-2k; otherwise these compute `A*A^T` and `A*B^T+B*A^T`.
Batch operands broadcast their leading dimensions; addends require the exact
output shape. `addbmm` reduces all leading batch axes, including empty batches,
without allocating intermediate batch products.

`ExclusiveTensor` also provides `baddbmm`, `addbmm`, `gram_update`, and all three
`symmetric_rank*_update` methods with the same coefficients and triangle options.
`owned.gram(&a, transpose)` overwrites the destination with a Gram matrix.
These methods return `Result<()>` and reuse the existing contiguous F32/F64
allocation, including offset views. The destination must already have the exact
result shape; values outside its view are preserved. Shapes, dtypes, and output
layout are checked before writing. Source tensors may share storage with each
other; destination aliases prevent `try_into_exclusive` from succeeding.

Compare fresh output allocations with a destination reused across calls:

```bash
RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  cargo bench -j 12 -p rivet-core --bench exclusive_linalg \
  -- --save-baseline exclusive-blas
```

The benchmark checks results before timing and reports Rust allocations,
excluding native BLAS workspaces.

### Batched vectors and triangular solves

These CPU F32/F64 APIs broadcast leading batch axes while preserving strided
input views. The matrix and vector RHS methods are explicit, so a two-dimensional
RHS is never guessed to be either a batch of vectors or one matrix.

| API | Shapes and operation |
| --- | --- |
| `a.batch_mv(&x, transpose)` | `op(A)*x`: `op(A)=[...,M,K]`, `x=[...,K]`, output `[...,M]` |
| `y.batch_addmv(&a, &x, alpha, beta, transpose)` | `beta*y+alpha*op(A)*x`; y has the exact result shape |
| `a.batch_triangular_solve(&b, options)` | `A=[...,N,N]`; Left solves `op(A)*X=B` with `B=[...,N,R]`; Right solves `X*op(A)=B` with `B=[...,R,N]` |
| `a.batch_triangular_solve_vector(&b, options)` | Vector `B=[...,N]`; output `[...,N]`, interpreted as row vectors on the right |

GEMV's `transpose` swaps A's last two axes before shape matching. Triangular
options select the stored triangle before transpose and ignore stored diagonal
values when `unit_diagonal=true`. A zero non-unit diagonal returns
`BatchedSingularMatrix { batch, index }`, where batch is the flattened logical
broadcast batch index. All diagonals are checked before in-place writes.
An empty batch reads no matrix elements; a matrix RHS with zero columns still
validates the coefficient diagonals, as with the non-batched solve.

`ExclusiveTensor::batch_addmv` reuses an exact-shape contiguous output.
`owned.batch_triangular_solve(&a, options)` and its `_vector` counterpart treat
owned storage as the RHS and overwrite it with the solution. A may broadcast to
that existing shape; an in-place destination cannot expand. Offset views are
supported, and singular/shape/layout errors preserve the original RHS.

Regular GEMV batches reuse GEMV or the typed fallback. Solves write directly
into one final allocation through standard TRSV/TRSM or typed substitution.
A shared A matrix can combine right-side RHS rows or left-side vector RHS
into one TRSM without packing. Unsupported native layouts retain per-matrix
fallback traversal. No vendor-specific batch symbol is required.

```bash
RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  cargo bench -j 12 -p rivet-core --bench batch_vector_solve \
  -- --save-baseline batch-vector-blas
```

This compares loop-and-stack with batched output and reused RHS storage.
The reused solve benchmark includes resetting RHS data inside the timed loop.

`TriangularOptions` adds side and transpose controls to
`triangular_matmul_with_options` and `triangular_solve_with_options`:

```rust
use rivet_core::{MatrixSide, TriangularOptions};
let options = TriangularOptions {
    upper: true,
    unit_diagonal: false,
    transpose: true,
    side: MatrixSide::Right,
};
let product = a.triangular_matmul_with_options(&b, options)?; // B*A^T
let solution = a.triangular_solve_with_options(&b, options)?; // X*A^T=B
```

Triangle selection refers to `A` before transposition. Unit diagonal ignores
stored diagonal values. Non-unit solves reject exactly zero diagonals.
Left-side vector solves use TRSV; matrix solves use TRSM. Tensor views remain
borrowed on supported native paths, and general layouts use typed fallbacks.

`ExclusiveTensor` additionally supports `addmm`, `addmv`, `addr`, `axpby`,
`copy_from`, `rotate`, and `swap`, with contiguous CPU destinations and exact
peer shapes. Matrix update shape/dtype/device validation finishes before any
write. GEMM/GEMV apply `alpha/beta` directly to the existing destination.
`axpy`, `axpby` and `copy_from` also accept positive-stride vector sources.
`rotate` and `swap` require two separate exclusive storages; values outside an
offset view are preserved. Zero coefficients ignore their operands for
updates and scaled copies; zero rotation coefficients likewise skip terms.

`argmax_abs` returns a `usize`, chooses the first tie or first NaN, and rejects
empty tensors. `givens_rotation(a, b)` returns `Some((c, s, r))` for finite F64
inputs, with `c*a+s*b=r` and `c*b-s*a=0`; nonfinite inputs return `None`.
Scaling avoids intermediate overflow, although an unrepresentable `r` may
still be infinite. AXPBY and OMATCOPY use OpenBLAS extensions for
supported layouts. General layouts retain Rust paths.

The `linalg_extensions` group in the `linalg_ops` benchmark compares fused
batch operations with compositions, and allocated `addmm` with exclusive
updates. The exclusive benchmark excludes destination setup from timing.

Run the focused test suites with:

```bash
cargo test -j 8 -p rivet-core --lib
cargo test -j 8 -p rivet-data --lib
cargo test -j 8 -p rivet-vision --lib
```

The aligned-buffer microbenchmarks compare `Vec` construction and access
paths against the exact-size builder and validated Rivet kernels at five
scales from 3 KiB to 12 MiB:

```bash
cargo bench -j 12 -p rivet-core --bench aligned_buffer --features bench-internals
```

The Phase-0 pipeline baseline records first-batch latency and steady-state
throughput for decode, augmentation, normalization, CHW conversion, CIFAR,
and ImageNet-style workloads across worker and prefetch settings:

```bash
cargo run -j 12 -p rivet-vision --release \
  --example pipeline_baseline_bench
```

The image pipeline can be assembled from a dataset and compiled into a loader:

```rust
use rivet_vision::datasets::ImageFolderDatasetCore;
use rivet_vision::pipeline::ImagePipeline;
use std::sync::Arc;

let dataset = Arc::new(ImageFolderDatasetCore::new("data/images".into())?);
let mut loader = ImagePipeline::new(dataset)
    .decode_image()
    .resize(224, 224)
    .batch(32, false)
    .workers(4)
    .compile()?;

while let Some(batch) = loader.next_batch()? {
    println!("{} images", batch.images.dims()[0]);
}
# Ok::<(), Box<dyn std::error::Error>>(())
```

More complete examples are available in `crates/rivet-vision/examples`.

The fixed operator decomposition benchmark uses the local CIFAR-10 Arrow
cache with `batch=128` and `workers=4`:

```bash
RIVET_OPERATOR_BENCH_ITERS=100 \
  cargo run -j 12 -p rivet-vision --release --example operator_bench
```

Set `RIVET_OPERATOR_BENCH_ARROW` to select another CIFAR-10 Arrow file. The
benchmark reports latency, images/sec, allocation counts/bytes, and estimated
bytes copied for operations where the data movement is explicit.

The dtype stage benchmark compares per-sample conversion with the batch-stage
candidate:

```bash
RIVET_DTYPE_BENCH_ITERS=20 \
  cargo run -j 12 -p rivet-vision --release --example dtype_bench
```

Rust namespace migration:

- Use `rivet_vision::datasets`, `rivet_vision::transforms`, and
  `rivet_vision::pipeline` for the image implementation APIs.
- `rivet_vision::api` is the supported cross-module facade for integrations
  such as PyO3.
- Arrow storage types are scoped to
  `rivet_data::dataset::arrow::{ArrowRow, MmapArrowTable}`; they are not
  re-exported from the `rivet-data` crate root.

## Python

Install the [native dependencies](#native-build-requirements), then run Maturin in a virtual environment.

```bash
python -m pip install maturin
maturin develop -j 8
```

Example:

```python
from rivet import vision

loader = (
    vision.scan_image_folder("data/images")
    .decode_image()
    .resize(224, 224)
    .batch(32)
    .workers(4)
    .execute()
)

for batch in loader:
    images = batch["images"]
    labels = batch["labels"]
    print(images.shape, labels.shape)

# Explicit zero-copy framework handoff:
dlpack_batch = loader.next_dlpack()
# Or, when torch is installed:
torch_batch = loader.next_torch()
```

Python batches expose read-only NumPy views by default. The views borrow the
Rust CPU allocation without copying and keep their owner alive through the
array base object. Use `DataLoader.next_dlpack()` for repeatable shared
DLPack producers or `DataLoader.next_torch()` for Torch tensors. A standard
`__dlpack__()` export is shared and repeatable; its versioned `READ_ONLY` flag
describes Rivet's immutable contract, but cannot prevent a consumer such as
Torch from attempting an in-place write. Each capsule is one-shot.

`into_dlpack()` is the explicit mutable ownership-transfer path: it succeeds
only when the Tensor handle and backing storage are both uniquely owned and
the backend is transferable. On success Rivet retains no Tensor alias, so the
consumer may mutate the allocation. Aliased views and read-only backends fail
with `BufferError` instead of silently copying. Rivet currently exports CPU
tensors only; unsupported dtype/device conversions fail explicitly instead of
silently copying.

Use `rivet.vision.pad_image_batch(images, labels, pad_to_multiple_of=8)` to
collate decoded images of different sizes. It pads the bottom and right
and returns an NHW `valid_mask` with 1 for original pixels. Pass
`layout="CHW"` for channel-first inputs.

Text loaders expose the same `next_dlpack()` and `next_torch()` methods.
Use `pipeline.dtypes(input_ids="int32", attention_mask="uint8")` to choose
compact model inputs. Model fields default to int64, and integer values
that do not fit the requested dtype raise an error.

`rivet` keeps the same names as a compatibility root during the migration;
new image code should use `rivet.vision`. No placeholder namespace is added
for modalities that do not yet have a public implementation.

For multi-view evaluation, use `.five_crop(width, height)` or
`.ten_crop(width, height, vertical_flip=False)` after decoding and before
batching. Both are also available on `vision.Transform` for composition.
`batch(8)` produces 40 or 80 images with repeated labels; each source's views
remain consecutive. `batch["views_per_sample"]` and
`batch["source_batch_size"]` describe the groups. Subsequent transforms run
per view; `drop_last` counts source samples. Put `skip`/`take`/`shuffle` before
the crop. See the [multi-view guide](docs/torchvision-coverage.md#multi-view-pipelines)
for crop order, layouts, random streams and grouping examples.

## License

Licensed under either of:

- Apache License, Version 2.0
- MIT License

at your option.
