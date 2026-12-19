"""Audit the decoded CIFAR Vision pipeline on PJRT CPU.

Run each dispatch mode in a fresh release process. Timings are medians of
per-epoch means in microseconds per batch. Fetch includes any inline
preprocessing and waiting for the producer. Image and label waits cover
outstanding computation. The total includes the short batch and final drain.
Use --fresh-epochs for a different RNG epoch key on every pass.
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


def measure(cached, pipeline, args, epoch, depth):
    pending = deque()
    rows = batches = ready = 0
    fetch = images_wait = labels_wait = 0
    pool = rv.XlaClient.cpu_pool_info()
    start = clock()
    loader = pipeline.epoch(epoch).execute(
        device="cpu", device_prefetch=args.device_prefetch
    )
    setup = clock() - start
    for start_row in range(0, len(cached), args.batch):
        t0 = clock()
        output = next(loader)
        t1 = clock()
        fetch += t1 - t0
        images = output["images"]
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
    total = clock() - start
    stats = rv.XlaClient.cpu_pool_info()
    hits = stats["hits"] - pool["hits"]
    misses = stats["misses"] - pool["misses"]
    phases = [setup, fetch, images_wait, labels_wait, drain]
    phases.extend([total - sum(phases), total])
    return [
        *(ns / (batches * 1000) for ns in phases),
        100 * ready / (batches - depth + 1),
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
    print(
        f"# rows={len(cached)} batch={args.batch} workers={args.workers}"
        f" device_prefetch={args.device_prefetch} warmup={args.warmup} epochs={args.epochs}"
        f" fresh_epochs={args.fresh_epochs}"
    )
    print(
        "dispatch pipeline depth setup fetch image_wait label_wait "
        "drain other total ready_pct pool_hits pool_misses img_per_s"
    )
    unique_epoch = 0
    for name, to_tensor in [("normalize", False), ("to_tensor", True)]:
        pipeline = cifar._image_pipeline(
            cached, args.batch, args.workers, args.crop_size, args.padding, to_tensor
        )
        samples = {depth: [] for depth in args.depths}
        for epoch in range(args.warmup + args.epochs):
            for depth in args.depths if epoch % 2 == 0 else reversed(args.depths):
                key = unique_epoch if args.fresh_epochs else epoch % args.warmup
                unique_epoch += 1
                result = measure(cached, pipeline, args, key, depth)
                if epoch >= args.warmup:
                    samples[depth].append(result)
        for depth, runs in samples.items():
            values = [statistics.median(col) for col in zip(*runs, strict=True)]
            print(
                args.dispatch, name, depth, *(round(x, 3) for x in values), flush=True
            )


if __name__ == "__main__":
    main()
