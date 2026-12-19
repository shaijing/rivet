"""Audit CPU batch latency for the decoded CIFAR Tensor IR benchmark.

Run each dispatch mode in a fresh release process. Report medians of per-epoch
means in microseconds per batch. Submit includes the Python JIT call and any
inline execution. Wait includes unfinished computation. Neither measures
only PJRT overhead. The clock covers the final drain and the short batch.
By default replay warmed epoch keys to compare depths without giving one
depth all the RNG compilation misses. Use --fresh-epochs for new keys.
"""

from __future__ import annotations

import argparse
import statistics
from collections import deque
from time import perf_counter_ns as clock

import rivet as rv

if __package__:
    from . import compare_cifar10_torchvision_rivet_decoded as cifar
else:
    import compare_cifar10_torchvision_rivet_decoded as cifar


def measure(cached, compiled, args, epoch, depth, offsets):
    pipeline = (
        cached.pipeline().workers(args.workers).prefetch_batches(2).batch(args.batch)
    )
    pending = deque()
    rows = batches = ready = 0
    fetch = offset = submit = images_wait = labels_wait = 0
    cache_before = rv.XlaClient.primitive_cache_info()
    execute_before = rv.XlaClient.thread_execute_count()
    start = clock()
    ids = rv.Tensor.arange(0, len(cached), dtype="int64", device="cpu")
    context = rv.RandomContext(42, epoch)
    crops, flips = context.batch_states_many(
        ids, ["RandomCrop", "RandomHorizontalFlip"]
    )
    rng = clock() - start
    rng_misses = rv.XlaClient.primitive_cache_info().misses - cache_before.misses
    rng_executes = rv.XlaClient.thread_execute_count() - execute_before
    start = clock()
    loader = pipeline.execute(device="cpu", device_prefetch=args.device_prefetch)
    setup = clock() - start
    pool = rv.XlaClient.cpu_pool_info()
    before = rv.XlaClient.thread_execute_count()
    loop_start = clock()
    for start_row in range(0, len(cached), args.batch):
        t0 = clock()
        output = next(loader)
        t1 = clock()
        index = (
            rv.Tensor([rows], dtype="int64", device="cpu")
            if offsets is None
            else offsets[batches]
        )
        t2 = clock()
        images = compiled(output["images"], crops, flips, index)
        t3 = clock()
        fetch += t1 - t0
        offset += t2 - t1
        submit += t3 - t2
        assert images.shape[1:] == (3, args.crop_size, args.crop_size)
        assert (
            images.dtype == "float32"
            and images.device == output["labels"].device == "cpu"
        )
        assert rows == start_row and images.shape[0] == output["labels"].shape[0]
        rows += images.shape[0]
        batches += 1
        pending.append((images, output["labels"]))
        if len(pending) >= depth:
            old, labels = pending.popleft()
            ready += old.is_ready()
            t0 = clock()
            old.block_until_ready()
            t1 = clock()
            labels.block_until_ready()
            images_wait += t1 - t0
            labels_wait += clock() - t1
            del old, labels
    drain_start = clock()
    cifar._wait_batches(pending)
    drain = clock() - drain_start
    if rows != len(cached) or next(loader, None) is not None:
        raise RuntimeError("unexpected row count or additional batches")
    del loader
    total = clock() - loop_start + setup + rng
    executes = rv.XlaClient.thread_execute_count() - before
    stats = rv.XlaClient.cpu_pool_info()
    hits = stats["hits"] - pool["hits"]
    misses = stats["misses"] - pool["misses"]
    phases = [rng, setup, fetch, offset, submit, images_wait, labels_wait, drain]
    phases.extend([total - sum(phases), total])
    return [
        *(ns / (batches * 1000) for ns in phases),
        100 * ready / (batches - depth + 1),
        executes / batches,
        rng_executes,
        rng_misses,
        hits,
        misses,
        rows * 1e9 / total,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cifar.add_dataset_args(parser, "--rivet-root")
    parser.add_argument("--dispatch", choices=["async", "sync"], default="async")
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--device-prefetch", type=int, default=2)
    parser.add_argument(
        "--reuse-offsets",
        action="store_true",
        help="Build one CPU index tensor per batch before timing",
    )
    parser.add_argument(
        "--fresh-epochs",
        action="store_true",
        help="Use a new RNG epoch key on every pass instead of replaying warm keys",
    )
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.set_defaults(crop_size=32, padding=4)
    args = parser.parse_args()
    if (
        min(args.batch, args.epochs, args.warmup, *args.depths) < 1
        or min(args.workers, args.device_prefetch) < 0
    ):
        parser.error("expected positive counts and nonnegative workers and prefetch")
    rv.XlaClient.set_cpu_async_dispatch(args.dispatch == "async")
    cached, _ = cifar._load_decoded_cache(
        args.dataset, 4096, None, offline=args.offline
    )
    if (
        not len(cached)
        or max(args.depths) > (len(cached) + args.batch - 1) // args.batch
    ):
        parser.error("each depth must fit in one epoch")
    offsets = None
    if args.reuse_offsets:
        offsets = [
            rv.Tensor([row], dtype="int64", device="cpu")
            for row in range(0, len(cached), args.batch)
        ]
    print(
        f"# rows={len(cached)} batch={args.batch} workers={args.workers}"
        f" device_prefetch={args.device_prefetch} warmup={args.warmup} epochs={args.epochs}"
        f" fresh_epochs={args.fresh_epochs} reuse_offsets={args.reuse_offsets}"
    )
    print(
        "dispatch pipeline depth rng setup fetch offset submit image_wait label_wait "
        "drain other total ready_pct executes_per_batch rng_executes rng_misses hits misses img_per_s"
    )
    unique_epoch = 0
    for name, to_tensor in [("normalize", False), ("to_tensor", True)]:
        compiled = cifar._compile_tensor_ir(args, to_tensor)
        samples = {depth: [] for depth in args.depths}
        for epoch in range(args.warmup + args.epochs):
            for depth in args.depths if epoch % 2 == 0 else reversed(args.depths):
                key = unique_epoch if args.fresh_epochs else epoch % args.warmup
                unique_epoch += 1
                result = measure(cached, compiled, args, key, depth, offsets)
                if epoch >= args.warmup:
                    samples[depth].append(result)
        for depth, runs in samples.items():
            values = [statistics.median(col) for col in zip(*runs, strict=True)]
            print(
                args.dispatch, name, depth, *(round(x, 3) for x in values), flush=True
            )


if __name__ == "__main__":
    main()
