"""Compare torchvision's native CIFAR-10 loader with Rivet decoded cache.

The two backends use the same standard CIFAR-10 training transform:

    RandomCrop(32, padding=4)
    RandomHorizontalFlip()
    ToTensor()
    Normalize(mean, std)

Torch uses ``torchvision.datasets.CIFAR10`` and its regular ``DataLoader``.
Rivet materializes the training split with ``cache("decoded")`` once, then
runs the random transforms and normalization without a decode operation.
Use ``--worker-sweep`` to compare both Rivet normalization orders across
worker counts using the same decoded cache.
Use --tensor-ir to compare jit(vmap(preprocess)) with both worker pipelines.
Use --device cuda:0 for CUDA. Workers transfer completed batches, while
the JIT path transfers raw NHWC bytes and runs augmentation on the GPU.
CPU and CUDA keep four batches in flight and prefetch two raw batches for JIT.
CPU also prefetches two batches for worker pipelines.
Use --device-prefetch 0 --in-flight 1 for synchronous execution.
The torchvision baseline always runs on CPU.
The timed JIT loop includes raw NHWC batching, stream derivation, random draws
and synchronization. The first epoch includes compilation for the tail batch.

Example:

    .venv/bin/python bench/compare_cifar10_torchvision_rivet_decoded.py \
        --batch 128 --workers 4 --epochs 3

Use ``--s3`` for the R2 CIFAR-10 fixture or pass a custom ``s3://bucket/prefix/``
to ``--dataset``. Rivet reads S3 settings from the environment or the nearest
``.env``. Torchvision continues to use its native CIFAR-10 files.
Use ``--s3 --storage memory`` to read the training split directly into memory.
"""

from __future__ import annotations

import argparse
import os
import time
from collections import deque
from collections.abc import Sequence
from itertools import islice
from pathlib import Path
from typing import Any

import rivet

if __package__:
    from .cifar10_benchmark.common import (
        CIFAR10_SOURCE,
        add_dataset_args,
        detect_encoding,
        load_train_dataset,
    )
else:
    from cifar10_benchmark.common import (
        CIFAR10_SOURCE,
        add_dataset_args,
        detect_encoding,
        load_train_dataset,
    )

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
DEFAULT_WORKER_SWEEP = (0, 1, 2, 4, 8, 16)
CIFAR10_S3_SOURCE = "s3://datasets/cifar10/"


def _build_torch_transform(crop_size: int, padding: int) -> Any:
    try:
        from torchvision import transforms
    except ImportError as error:
        raise SystemExit(
            "Torch benchmark requires torch and torchvision to be installed"
        ) from error

    return transforms.Compose(
        [
            transforms.RandomCrop(crop_size, padding=padding),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )


def _check_torch_batch(batch: Any, crop_size: int) -> int:
    import torch

    assert isinstance(batch, (list, tuple)) and len(batch) == 2
    images, labels = batch
    assert isinstance(images, torch.Tensor)
    assert isinstance(labels, torch.Tensor)
    assert images.shape[1:] == (3, crop_size, crop_size)
    assert images.dtype == torch.float32
    return int(images.shape[0])


def _wait_batches(pending: deque, keep: int = 0) -> None:
    while len(pending) > keep:
        images, labels = pending.popleft()
        images.block_until_ready()
        labels.block_until_ready()


def _check_rivet_batch(
    batch: dict[str, Any],
    crop_size: int,
    device: str | None,
    pending: deque,
    in_flight: int,
) -> int:
    import numpy as np

    images = batch["images"]
    if device is not None:
        labels = batch["labels"]
        assert images.device == labels.device == device
        assert images.shape[1:] == (3, crop_size, crop_size)
        assert images.dtype == "float32"
        if device != "host":
            pending.append((images, labels))
            _wait_batches(pending, in_flight - 1)
        return images.shape[0]
    assert isinstance(images, np.ndarray)
    assert images.shape[1:] == (3, crop_size, crop_size)
    assert images.dtype == np.float32
    return len(images)


def _summarize(epoch_seconds: list[float], epoch_rows: list[int]) -> dict[str, float]:
    later_seconds = epoch_seconds[1:]
    later_rows = epoch_rows[1:]
    return {
        "first_epoch_seconds": epoch_seconds[0] if epoch_seconds else 0.0,
        "first_epoch_images_per_second": (
            epoch_rows[0] / epoch_seconds[0]
            if epoch_seconds and epoch_seconds[0]
            else 0.0
        ),
        "steady_epoch_seconds": (
            sum(later_seconds) / len(later_seconds) if later_seconds else 0.0
        ),
        "steady_images_per_second": (
            sum(later_rows) / sum(later_seconds)
            if later_seconds and sum(later_seconds)
            else 0.0
        ),
    }


def bench_torchvision(
    root: Path,
    batch_size: int,
    workers: int,
    epochs: int,
    crop_size: int,
    padding: int,
    batches: int,
    download: bool,
) -> dict[str, Any]:
    try:
        from torch.utils.data import DataLoader
        from torchvision.datasets import CIFAR10
    except ImportError as error:
        raise SystemExit(
            "Torch benchmark requires torch and torchvision to be installed"
        ) from error

    transform = _build_torch_transform(crop_size, padding)
    prepare_start = time.perf_counter()
    dataset = CIFAR10(
        root=str(root),
        train=True,
        transform=transform,
        download=download,
    )
    prepare_seconds = time.perf_counter() - prepare_start

    epoch_seconds: list[float] = []
    epoch_rows: list[int] = []
    for _ in range(epochs):
        loader_options: dict[str, Any] = {
            "batch_size": batch_size,
            "num_workers": workers,
            "shuffle": False,
            "drop_last": False,
        }
        if workers:
            loader_options["prefetch_factor"] = 2
        loader = DataLoader(dataset, **loader_options)

        rows = 0
        start = time.perf_counter()
        for index, output in enumerate(loader):
            if batches and index >= batches:
                break
            rows += _check_torch_batch(output, crop_size)
        epoch_seconds.append(time.perf_counter() - start)
        epoch_rows.append(rows)

    result = _summarize(epoch_seconds, epoch_rows)
    result["load_seconds"] = prepare_seconds
    result["rows"] = float(epoch_rows[0] if epoch_rows else 0)
    return result


def _load_decoded_cache(
    source: str | Path,
    cache_chunk: int,
    max_bytes: int | None,
    *,
    offline: bool,
    storage: str = "disk",
) -> tuple[rivet.vision.Dataset, dict[str, Any]]:
    start = time.perf_counter()
    if storage == "memory":
        dataset = rivet.vision.load_dataset(source, split="train", storage="memory")
    else:
        dataset = load_train_dataset(source, offline=offline)
    encoding = detect_encoding(dataset)
    load_seconds = time.perf_counter() - start
    start = time.perf_counter()
    cached = dataset.cache("decoded", chunk_size=cache_chunk, max_bytes=max_bytes)
    return cached, {
        "load_seconds": load_seconds,
        "cache_seconds": time.perf_counter() - start,
        "encoding": encoding,
    }


def _bench_cached_rivet(
    cached: rivet.vision.Dataset,
    batch_size: int,
    workers: int,
    epochs: int,
    crop_size: int,
    padding: int,
    batches: int,
    *,
    to_tensor_first: bool = False,
    device: str | None = None,
    device_prefetch: int = 0,
    in_flight: int = 1,
) -> dict[str, float]:
    epoch_seconds: list[float] = []
    epoch_rows: list[int] = []
    mean, std = list(CIFAR10_MEAN), list(CIFAR10_STD)
    for _ in range(epochs):
        pipeline = (
            cached.pipeline()
            .random_crop(crop_size, crop_size, padding)
            .random_horizontal_flip(0.5)
        )
        if to_tensor_first:
            pipeline = pipeline.to_tensor().normalize(mean, std)
        else:
            pipeline = pipeline.normalize(mean, std).hwc_to_chw()
        pipeline = pipeline.workers(workers).prefetch_batches(2).batch(batch_size)

        rows = 0
        start = time.perf_counter()
        pending = deque()
        loader = pipeline.execute(device=device, device_prefetch=device_prefetch)
        for output in islice(loader, batches or None):
            rows += _check_rivet_batch(output, crop_size, device, pending, in_flight)
        _wait_batches(pending)
        del loader
        epoch_seconds.append(time.perf_counter() - start)
        epoch_rows.append(rows)

    result = _summarize(epoch_seconds, epoch_rows)
    result["rows"] = float(epoch_rows[0])
    return result


def bench_rivet_decoded(
    source: str | Path,
    batch_size: int,
    workers: int,
    epochs: int,
    crop_size: int,
    padding: int,
    batches: int,
    cache_chunk: int,
    max_bytes: int | None,
    *,
    offline: bool = False,
    storage: str = "disk",
    device: str | None = None,
    device_prefetch: int = 0,
    in_flight: int = 1,
) -> dict[str, Any]:
    cached, preparation = _load_decoded_cache(
        source,
        cache_chunk,
        max_bytes,
        offline=offline,
        storage=storage,
    )
    return {
        **preparation,
        **_bench_cached_rivet(
            cached,
            batch_size,
            workers,
            epochs,
            crop_size,
            padding,
            batches,
            device=device,
            device_prefetch=device_prefetch,
            in_flight=in_flight,
        ),
    }


def _run_worker_sweep(args: argparse.Namespace, workers_to_test: Sequence[int]) -> None:
    cached, preparation = _load_decoded_cache(
        args.dataset,
        args.cache_chunk,
        args.max_bytes,
        offline=args.offline,
        storage=args.storage,
    )
    print(
        f"rivet dataset: {args.dataset} "
        f"({preparation['encoding']}, storage={args.storage})"
    )
    print(
        f"load={preparation['load_seconds']:.3f}s cache={preparation['cache_seconds']:.3f}s "
        f"batch={args.batch} epochs={args.epochs} crop={args.crop_size} "
        f"padding={args.padding} batches={args.batches or 'all'} prefetch=2"
    )
    print(
        f"Steady throughput uses epochs 2–{args.epochs}; speedup uses {workers_to_test[0]} worker(s) as baseline."
    )
    print(
        f"{'pipeline':<24} {'workers':>7} {'first s':>10} {'steady img/s':>14} {'speedup':>8}"
    )
    for name, to_tensor_first in (
        ("Normalize → CHW", False),
        ("ToTensor → Normalize", True),
    ):
        baseline = None
        for workers in workers_to_test:
            result = _bench_cached_rivet(
                cached,
                args.batch,
                workers,
                args.epochs,
                args.crop_size,
                args.padding,
                args.batches,
                to_tensor_first=to_tensor_first,
                device=args.device,
                device_prefetch=args.device_prefetch,
                in_flight=args.in_flight,
            )
            steady = result["steady_images_per_second"]
            if baseline is None:
                baseline = steady
            print(
                f"{name:<24} {workers:>7} {result['first_epoch_seconds']:>10.3f} "
                f"{steady:>14.0f} {steady / baseline:>7.2f}x"
            )


def _run_tensor_ir(args: argparse.Namespace) -> None:
    cached, preparation = _load_decoded_cache(
        args.dataset,
        args.cache_chunk,
        args.max_bytes,
        offline=args.offline,
        storage=args.storage,
    )
    print(
        f"{args.device} batch={args.batch} workers={args.workers} epochs={args.epochs} "
        f"crop={args.crop_size} padding={args.padding} cache={preparation['cache_seconds']:.3f}s"
    )
    print(
        "pipeline                     rows   first s   steady s   steady img/s   IR/worker"
    )
    for name, to_tensor_first in [
        ("Normalize → CHW", False),
        ("ToTensor → Normalize", True),
    ]:
        worker = _bench_cached_rivet(
            cached,
            args.batch,
            args.workers,
            args.epochs,
            args.crop_size,
            args.padding,
            args.batches,
            to_tensor_first=to_tensor_first,
            device=args.device,
            device_prefetch=args.device_prefetch,
            in_flight=args.in_flight,
        )
        ir = _bench_tensor_ir(cached, args, to_tensor_first)
        assert ir["rows"] == worker["rows"]
        for kind, result in [("worker", worker), ("JIT", ir)]:
            rate = result["steady_images_per_second"]
            ratio = (
                f"{rate / worker['steady_images_per_second']:.3f}x"
                if kind == "JIT"
                else "-"
            )
            print(
                f"{kind:<6} {name:<20} {result['rows']:5.0f} "
                f"{result['first_epoch_seconds']:9.3f} {result['steady_epoch_seconds']:10.3f} "
                f"{rate:14.0f} {ratio:>11}"
            )


def _compile_tensor_ir(args: argparse.Namespace, to_tensor_first: bool):
    size = (args.crop_size, args.crop_size)

    def preprocess(image, crop_state, flip_state):
        x, _ = image.image_random_crop(crop_state, size, padding=args.padding)
        x, _ = x.image_random_horizontal_flip(flip_state)
        if to_tensor_first:
            return x.image_to_tensor().image_normalize(
                CIFAR10_MEAN, CIFAR10_STD, layout="chw"
            )
        return x.image_normalize(CIFAR10_MEAN, CIFAR10_STD).image_layout("hwc", "chw")

    mapped = rivet.vmap(preprocess)

    @rivet.jit
    def compiled(images, crops, flips, offset):
        size = (images.shape[0],)
        return mapped(
            images, crops.dynamic_slice(offset, size), flips.dynamic_slice(offset, size)
        )

    return compiled


def _bench_tensor_ir(
    cached: rivet.vision.Dataset, args: argparse.Namespace, to_tensor_first: bool
) -> dict[str, float]:
    compiled = _compile_tensor_ir(args, to_tensor_first)
    epoch_seconds = []
    epoch_rows = []
    for epoch in range(args.epochs):
        pipeline = (
            cached.pipeline()
            .workers(args.workers)
            .prefetch_batches(2)
            .batch(args.batch)
        )
        rows = 0
        start = time.perf_counter()
        # The decoded reader is sequential. Derive streams for its logical
        # row IDs once per epoch. Keep the offset dynamic across batches.
        count = len(cached)
        if args.batches:
            count = min(count, args.batches * args.batch)
        ids = rivet.Tensor.arange(0, count, dtype="int64", device=args.device)
        context = rivet.RandomContext(42, epoch)
        crops, flips = context.batch_states_many(
            ids, ["RandomCrop", "RandomHorizontalFlip"]
        )
        pending = deque()
        loader = pipeline.execute(device=args.device, device_prefetch=args.ir_prefetch)
        for output in islice(loader, args.batches or None):
            images = output["images"]
            offset = rivet.Tensor([rows], dtype="int64", device=args.device)
            output["images"] = compiled(images, crops, flips, offset)
            rows += _check_rivet_batch(
                output, args.crop_size, args.device, pending, args.in_flight
            )
        _wait_batches(pending)
        del loader
        epoch_seconds.append(time.perf_counter() - start)
        epoch_rows.append(rows)
    return {**_summarize(epoch_seconds, epoch_rows), "rows": float(epoch_rows[0])}


def _output_device(value: str) -> str:
    if value in ("host", "cpu"):
        return value
    if value == "cuda":
        return "cuda:0"
    kind, _, index = value.partition(":")
    if kind == "cuda" and index.isascii() and index.isdecimal():
        return f"cuda:{int(index)}"
    raise argparse.ArgumentTypeError("expected host, cpu, cuda or cuda:N")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=("Compare torchvision CIFAR-10 loading with Rivet decoded cache")
    )
    parser.add_argument(
        "--torch-root",
        type=Path,
        default=os.environ.get("TORCHVISION_CIFAR10_ROOT"),
        help="torchvision dataset root (default: the Rivet-managed raw CIFAR-10 cache)",
    )
    add_dataset_args(parser, "--rivet-root")
    parser.add_argument(
        "--device-prefetch",
        type=int,
        help="Background upload depth (CPU and CUDA JIT 2, otherwise 0)",
    )
    parser.add_argument(
        "--in-flight",
        type=int,
        help="Submitted batches before waiting for the oldest (CPU and CUDA 4, otherwise 1)",
    )
    parser.add_argument(
        "--device",
        type=_output_device,
        metavar="{host,cpu,cuda,cuda:N}",
        help="Return Rivet tensors and wait for device batches (default: NumPy)",
    )
    parser.add_argument(
        "--s3",
        dest="dataset",
        action="store_const",
        const=CIFAR10_S3_SOURCE,
        help=f"use the R2 CIFAR-10 fixture ({CIFAR10_S3_SOURCE})",
    )
    parser.add_argument(
        "--storage",
        choices=("disk", "memory"),
        default="disk",
        help="Rivet storage for the source dataset (default: %(default)s)",
    )
    parser.add_argument(
        "--tensor-ir",
        action="store_true",
        help="compare worker and JIT transforms on CPU (default) or CUDA",
    )
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--worker-sweep",
        type=int,
        nargs="*",
        metavar="N",
        help="run both Rivet pipelines for these worker counts (default: 0 1 2 4 8 16)",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batches", type=int, default=0, help="0 = drain all")
    parser.add_argument("--crop-size", type=int, default=32)
    parser.add_argument("--padding", type=int, default=4)
    parser.add_argument("--cache-chunk", type=int, default=4096)
    parser.add_argument("--max-bytes", type=int, default=None)
    parser.add_argument(
        "--download",
        action="store_true",
        help="allow torchvision to download CIFAR-10 if absent",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.batch <= 0 or args.workers < 0 or args.epochs <= 0:
        raise SystemExit(
            "batch and epochs must be positive; workers must be non-negative"
        )
    if args.batches < 0 or args.crop_size <= 0 or args.padding < 0:
        raise SystemExit(
            "batches/crop-size must be non-negative/positive and padding non-negative"
        )
    if args.cache_chunk <= 0 or (args.max_bytes is not None and args.max_bytes < 0):
        raise SystemExit(
            "cache-chunk must be positive and max-bytes must be non-negative"
        )

    if args.offline and args.download:
        raise SystemExit("--offline cannot be combined with --download")
    if args.offline and args.storage == "memory":
        raise SystemExit("--offline cannot be combined with --storage memory")
    if args.tensor_ir and args.device is None:
        args.device = "cpu"
    cuda = (args.device or "").startswith("cuda:")
    cpu = args.device == "cpu"
    args.ir_prefetch = args.device_prefetch
    if args.device_prefetch is None:
        args.device_prefetch = 2 if cpu else 0
        args.ir_prefetch = 2 if cpu or cuda else 0
    if args.in_flight is None:
        args.in_flight = 4 if cpu or cuda else 1
    if args.device_prefetch < 0 or args.in_flight < 1:
        raise SystemExit(
            "--device-prefetch must be nonnegative and --in-flight positive"
        )
    if args.device_prefetch and not (args.device or args.tensor_ir):
        raise SystemExit("--device-prefetch requires --device or --tensor-ir")
    if cpu or cuda:
        print(
            f"worker_prefetch={args.device_prefetch} in_flight={args.in_flight}"
            + (f" jit_prefetch={args.ir_prefetch}" if args.tensor_ir else "")
        )
    if args.tensor_ir:
        if args.device == "host" or args.worker_sweep is not None or args.epochs < 2:
            raise SystemExit(
                "--tensor-ir requires CPU or CUDA, a single worker count and at least two epochs"
            )
        _run_tensor_ir(args)
        return
    if args.device:
        print(f"Rivet output device: {args.device}")
    if args.worker_sweep is not None:
        workers_to_test = args.worker_sweep or DEFAULT_WORKER_SWEEP
        if min(workers_to_test) < 0 or args.epochs < 2:
            raise SystemExit(
                "--worker-sweep requires non-negative worker counts and at least two epochs"
            )
        _run_worker_sweep(args, workers_to_test)
        return

    torch_root = args.torch_root
    if torch_root is None:
        torch_root = rivet.vision.download_dataset(CIFAR10_SOURCE, offline=args.offline)
    torch_result = bench_torchvision(
        torch_root,
        args.batch,
        args.workers,
        args.epochs,
        args.crop_size,
        args.padding,
        args.batches,
        args.download,
    )
    rivet_result = bench_rivet_decoded(
        args.dataset,
        args.batch,
        args.workers,
        args.epochs,
        args.crop_size,
        args.padding,
        args.batches,
        args.cache_chunk,
        args.max_bytes,
        offline=args.offline,
        storage=args.storage,
        device=args.device,
        device_prefetch=args.device_prefetch,
        in_flight=args.in_flight,
    )

    print(f"torchvision root        : {torch_root}")
    print(f"rivet dataset           : {args.dataset}")
    print(f"rivet encoding          : {rivet_result['encoding']}")
    print(f"rivet storage           : {args.storage}")
    print(
        f"batch={args.batch} workers={args.workers} epochs={args.epochs} "
        f"crop={args.crop_size} padding={args.padding} "
        f"batches={args.batches or 'all'}"
    )
    print()
    print(
        f"{'backend':<14} {'load s':>9} {'cache s':>10} {'first s':>11} "
        f"{'steady s':>11} {'steady img/s':>15} {'speedup':>9}"
    )
    torch_rate = torch_result["steady_images_per_second"]
    rivet_rate = rivet_result["steady_images_per_second"]
    print(
        f"{'torchvision':<14} {torch_result['load_seconds']:>9.3f} "
        f"{'-':>10} "
        f"{torch_result['first_epoch_seconds']:>11.3f} "
        f"{torch_result['steady_epoch_seconds']:>11.3f} "
        f"{torch_rate:>15.0f} {'1.00x':>9}"
    )
    print(
        f"{'rivet decoded':<14} {rivet_result['load_seconds']:>9.3f} "
        f"{rivet_result['cache_seconds']:>10.3f} "
        f"{rivet_result['first_epoch_seconds']:>11.3f} "
        f"{rivet_result['steady_epoch_seconds']:>11.3f} "
        f"{rivet_rate:>15.0f} "
        f"{rivet_rate / torch_rate if torch_rate else float('nan'):>8.2f}x"
    )
    print(
        "load s = dataset/source initialization; cache s = one-time Rivet "
        "decoded-cache materialization"
    )


if __name__ == "__main__":
    main()
