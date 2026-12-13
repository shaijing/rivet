"""Compare no_grad, untracked and tracked 4x4 CPU paths in fresh processes."""

import argparse
import json
import os
import re
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build():
    result = subprocess.run(
        [
            "cargo",
            "bench",
            "-j",
            "12",
            "-p",
            "rivet-core-bench",
            "--bench",
            "autograd_baseline",
            "--features",
            "bench-internals",
            "--no-run",
            "--message-format=json",
        ],
        check=True,
        text=True,
        cwd=ROOT,
        stdout=subprocess.PIPE,
    )
    for line in result.stdout.splitlines():
        item = json.loads(line)
        if item.get("executable") and item["target"]["name"] == "autograd_baseline":
            return item["executable"]
    raise RuntimeError("Missing autograd_baseline executable")


def run(exe, mode, chain=False):
    env = {**os.environ, "RAYON_NUM_THREADS": "1"}
    for key, active in (
        ("RIVET_BENCH_TRACK", mode == "tracked"),
        ("RIVET_BENCH_NO_GRAD", mode == "no_grad"),
        ("RIVET_BENCH_CHAIN", chain),
    ):
        env.pop(key, None)
        if active:
            env[key] = "1"
    return subprocess.run(
        [exe, "--bench", "--noplot"],
        env=env,
        cwd=ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--cpu", type=int, help="Pin measurements to this Linux CPU")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    exe = build()
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    configs = ("no_grad", "untracked", "tracked")
    times = {key: [] for key in configs}
    counts = {}
    for name in configs:
        chain = run(exe, name, True)
        print(
            name,
            *[
                line
                for line in chain.splitlines()
                if "Vm" in line or "Tensor handle=" in line
            ],
            sep="\n",
        )
    for _ in range(args.runs):
        for name in configs:
            output = run(exe, name)
            calls = re.findall(
                r"^(\w+) allocations=(\d+).* tensors=(\d+) global=(\d+)",
                output,
                re.MULTILINE,
            )
            samples = re.findall(r"time:\s*\[\S+ ns (\S+) ns", output)
            if len(samples) != 4 or [op for op, *_ in calls] != [
                "add",
                "mul",
                "transpose",
                "narrow",
            ]:
                raise RuntimeError(f"Unexpected Criterion output\n{output}")
            for op, total, tensors, rust in calls:
                if int(total) != int(tensors) + int(rust) or int(tensors) != int(
                    op in ("add", "mul")
                ):
                    raise RuntimeError(
                        f"Unexpected allocation breakdown in {name}: {calls}"
                    )
            if counts.setdefault(name, calls) != calls:
                raise RuntimeError(f"Unstable allocation count in {name}")
            times[name].append(list(map(float, samples)))
    print("mode         operation     allocs tensors global      median ns")
    for name, rows in times.items():
        for (op, count, tensors, rust), samples in zip(
            counts[name], zip(*rows, strict=True), strict=True
        ):
            print(
                f"{name:<13}{op:<14}{count:>5}{tensors:>8}{rust:>7} {statistics.median(samples):>14.3f}"
            )
    if counts["no_grad"] != counts["untracked"]:
        raise SystemExit(
            "Untracked tensor allocations differ from the no_grad baseline"
        )


if __name__ == "__main__":
    main()
