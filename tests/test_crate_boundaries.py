"""Check the dependency boundaries between data, execution and storage crates."""

import json
import subprocess
from pathlib import Path


def test_host_and_kernel_dependencies():
    root = Path(__file__).resolve().parents[1]
    metadata = subprocess.check_output(
        ["cargo", "metadata", "--offline", "--no-deps", "--format-version=1"],
        cwd=root,
    )
    packages = {p["name"]: p for p in json.loads(metadata)["packages"]}
    native_math = {"gemm", "rivet-blas-sys", "lapack", "cblas"}
    compiler = {"pliron", "stablehlo", "ryft-pjrt", "ryft-xla-sys", "cudarc", "pyo3"}
    for name, allowed in (("rivet-host", set()), ("rivet-kernels", {"rivet-host"})):
        deps = packages[name]["dependencies"]
        local = {d["name"] for d in deps if "path" in d or d["name"] in packages}
        assert local == allowed, name
        names = {d["name"] for d in deps}
        assert not names & compiler, (name, names & compiler)
        if name == "rivet-host":
            assert not names & native_math, names & native_math
    pjrt = {d["name"] for d in packages["rivet-pjrt"]["dependencies"]}
    assert not pjrt & packages.keys(), pjrt & packages.keys()
    core = {d["name"] for d in packages["rivet-core"]["dependencies"]}
    assert not core & native_math, core & native_math
    text = {d["name"] for d in packages["rivet-text"]["dependencies"]}
    assert "rivet-plan" not in text
    # Shared stage metadata must not pull a pipeline or executor into consumers.
    metadata_deps = {d["name"] for d in packages["rivet-plan"]["dependencies"]}
    assert not metadata_deps & packages.keys()
