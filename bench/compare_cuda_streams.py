"""Compare ordered uploads with prefetch on an explicit CUDA transfer stream."""

import argparse
import statistics
import time
from collections import deque

from rivet import CudaDevice, Tensor
from rivet.autograd import TensorSpec, make_ir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer-stream", action="store_true")
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--batches", type=int, default=48)
    parser.add_argument("--inflight", type=int, default=4)
    args = parser.parse_args()
    if min(args.size, args.batches, args.inflight) < 1:
        parser.error("size, batches and inflight must be positive")

    compute = CudaDevice()
    transfer = compute.fork() if args.transfer_stream else compute
    shape = (args.size, args.size)
    host = Tensor.ones(shape)
    weights = compute.upload(host)
    program = make_ir(
        lambda x, w: x @ w,
        TensorSpec(shape, dtype="float32"),
        TensorSpec(shape, dtype="float32"),
    ).compile_cuda(compute)

    def process_batches(count):
        completed = deque()
        for _ in range(count):
            if len(completed) == args.inflight:
                completed.popleft().synchronize()
            batch = transfer.upload(host)
            if args.transfer_stream:
                # copy_to orders the read and the source allocation's reuse.
                batch = batch.copy_to(compute)
            result = program(batch, weights)
            completed.append(compute.record_event())
        compute.synchronize()
        return result

    result = process_batches(args.inflight)
    assert result.to_cpu()[0, 0].item() == args.size
    del result
    durations = []
    for _ in range(5):
        start = time.perf_counter()
        process_batches(args.batches)
        durations.append(time.perf_counter() - start)
    seconds = statistics.median(durations)
    stats = compute.stats()
    print(f"mode={'transfer + compute' if args.transfer_stream else 'single'}")
    print(f"{args.size} x {args.size}, {args.inflight} batches in flight")
    print(f"{args.batches / seconds:.1f} batches/s")
    print(f"{seconds * 1000 / args.batches:.3f} ms/batch")
    print(f"peak live tensor storage: {stats.peak_bytes / 2**20:.1f} MiB")
    if compute.has_async_alloc:
        _, peak = compute.pool_bytes()
        print(f"peak device pool use: {peak / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
