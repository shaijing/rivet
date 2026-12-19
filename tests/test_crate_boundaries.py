"""Check the dependency boundaries between data, execution and storage crates."""

import json
import re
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
    assert not {"rivet-plan", "rivet-exec", "rivet-diagnostics"} & packages.keys()


def test_rust_import_paths_and_groups():
    """Keep file imports in std, third-party, workspace, crate order."""
    root = Path(__file__).resolve().parents[1]
    relative = re.compile(r"^\s*(?:pub(?:\([^)]+\))? )?use (?:self|super)::", re.M)
    # Treat attributes, comments and re-exports as independent block boundaries.
    imports = re.compile(r"^use (\w+)\b[^;]*;", re.M)

    def group(name):
        if name in {"std", "core", "alloc"}:
            return 0
        if name.startswith("rivet_"):
            return 2
        if name == "crate":
            return 3
        return 1

    for path in (root / "crates").rglob("*.rs"):
        source = path.read_text(encoding="utf-8")
        assert not relative.search(source), f"{path}: use crate:: for local imports"
        previous = None
        for current in imports.finditer(source):
            if previous is not None:
                gap = source[previous.end() : current.start()]
                if not gap.strip():
                    before, after = group(previous[1]), group(current[1])
                    assert before <= after and (before == after or "\n\n" in gap), (
                        f"{path}: check import groups for {previous[1]} and {current[1]}"
                    )
            previous = current
