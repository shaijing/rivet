"""Compare feature-off, untracked and tracked 4x4 CPU paths in fresh processes."""

import argparse
import json
import os
import re
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build(features):
    result = subprocess.run(
        [
            "cargo",
            "bench",
            "-j",
            "12",
            "-p",
            "rivet-core",
            "--bench",
            "autograd_baseline",
            "--features",
            features,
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


def run(exe, track, chain=False):
    env = {**os.environ, "RAYON_NUM_THREADS": "1"}
    for key, active in (("RIVET_BENCH_TRACK", track), ("RIVET_BENCH_CHAIN", chain)):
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
    off = build("bench-internals")
    on = build("bench-internals,autograd")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    configs = {"off": off, "untracked": on, "tracked": on}
    times = {key: [] for key in configs}
    counts = {}
    for name, exe in configs.items():
        chain = run(exe, name == "tracked", True)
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
        for name, exe in configs.items():
            output = run(exe, name == "tracked")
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
    if counts["off"] != counts["untracked"]:
        raise SystemExit(
            "Untracked tensor allocations differ from the feature-off baseline"
        )


if __name__ == "__main__":
    main()
