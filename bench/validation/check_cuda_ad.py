"""Synchronized CUDA AD and transfer checks in independent processes."""

import argparse
import json
import multiprocessing as mp
import platform
import statistics
from time import perf_counter_ns


def measure(case):
    import numpy as np

    import rivet
    from rivet import CudaDevice, Tensor
    from rivet.autograd import make_ir

    dtype, remat, runs = case
    d = CudaDevice(0)
    rng = np.random.default_rng(2702)
    a, w, v, u = (
        rng.normal(size=s).astype(dtype) / 8
        for s in [(64, 128), (128, 32), (64, 128), (128, 32)]
    )
    xs = [Tensor.from_numpy(x) for x in (a, w)]
    p = make_ir(lambda x, b: (x @ b).tanh().square().mean(), *xs)
    d.synchronize()
    start = perf_counter_ns()
    pair = p.linearize_cuda(d)
    d.synchronize()
    compilation = (perf_counter_ns() - start) / 1e6
    x, y = map(d.upload, xs)
    dx, dy = [d.upload(Tensor.from_numpy(t)) for t in (v, u)]
    seed = d.upload(Tensor(1, dtype=dtype))
    d.synchronize()

    def run():
        val, linear = pair(x, y, remat=remat)
        tangent = linear(dx, dy)
        ga, gw = linear.transpose()(seed)
        return val, tangent, ga, gw, linear.captured_bytes

    before = d.stats()
    start = perf_counter_ns()
    out = run()
    after = d.stats()
    d.synchronize()
    cold = (perf_counter_ns() - start) / 1e3
    assert after.synchronizations == before.synchronizations
    assert after.download_bytes == before.download_bytes
    assert after.upload_bytes == before.upload_bytes
    captured = out[-1]
    del out
    for _ in range(2):
        run()
    d.synchronize()
    samples = []
    for _ in range(runs):
        start = perf_counter_ns()
        out = run()
        d.synchronize()
        samples.append((perf_counter_ns() - start) / 1e3)
        del out
    assert d.stats().live_bytes == before.live_bytes
    assert d.stats().download_bytes == before.download_bytes
    assert d.stats().upload_bytes == before.upload_bytes
    peak = d.stats().peak_bytes
    pool_peak = d.pool_bytes()[1] if d.has_async_alloc else None
    out = run()
    a, w, v, u = [t.astype(np.float64) for t in (a, w, v, u)]
    z = np.tanh(a @ w)
    g = 2 * z * (1 - z * z) / z.size
    expected = [np.mean(z * z), np.sum(g * (v @ w + a @ u)), g @ w.T, a.T @ g]
    error = 0.0
    tol = 2e-6 if dtype == "float32" else 2e-12
    for actual, reference in zip(out[:4], expected, strict=True):
        got = actual.to_cpu().numpy()
        np.testing.assert_allclose(got, reference, atol=tol, rtol=tol)
        error = max(error, float(np.max(np.abs(got - reference))))
    return {
        "device": d.name,
        "devices": CudaDevice.count(),
        "python": platform.python_version(),
        "allocator": rivet.tensor_allocator(),
        "dtype": dtype,
        "remat": remat,
        "runs": runs,
        "seed": 2702,
        "compile_ms": round(compilation, 3),
        "first_us": round(cold, 3),
        "median_us": round(statistics.median(samples), 3),
        "uploads": after.upload_bytes - before.upload_bytes,
        "downloads": after.download_bytes - before.download_bytes,
        "kernel_dispatches": after.kernels - before.kernels,
        "captured_bytes": captured,
        "peak_tensor_bytes": peak,
        "peak_pool_bytes": pool_peak,
        "max_abs": error,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=15)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    with mp.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        for dtype in ("float32", "float64"):
            for remat in (False, True):
                print(
                    json.dumps(pool.apply(measure, ((dtype, remat, args.runs),))),
                    flush=True,
                )
