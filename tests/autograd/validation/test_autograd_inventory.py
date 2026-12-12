"""Check actual PyO3 slots (including generated ones) and public typing surfaces."""

import ast
from pathlib import Path

from rivet import Tensor, linalg

ROOT = Path(__file__).resolve().parents[3]
PLAN = ROOT / "crates/rivet-core/tests/fixtures/autograd_inventory.txt"


def planned(*surfaces: str) -> set[str]:
    names = set()
    for line in PLAN.read_text().splitlines():
        fields = line.partition("#")[0].split()
        if fields and fields[0] in surfaces:
            for name in fields[2:]:
                assert name not in names, f"Duplicate routing plan for {name}"
                names.add(name)
    return names


def declarations(stub: str, owner: str | None = None) -> set[str]:
    body = ast.parse((ROOT / "src/rivet" / stub).read_text()).body
    if owner:
        body = next(
            c.body for c in body if isinstance(c, ast.ClassDef) and c.name == owner
        )
    return {
        "__new__" if n.name == "__init__" else n.name
        for n in body
        if isinstance(n, ast.FunctionDef)
    }


def test_autograd_routes_cover_tensor_slots_and_stubs():
    slots = set(vars(Tensor)) - {"__module__", "__doc__"}
    if Tensor.__hash__ is None:
        slots.discard("__hash__")
    assert slots == planned("both", "python")
    assert declarations("_tensor.pyi", "Tensor") <= slots


def test_autograd_routes_cover_linalg_exports():
    names = planned("linalg")
    assert set(linalg.__all__) == names
    assert declarations("linalg.pyi") == names
    assert {
        k for k, v in vars(linalg).items() if not k.startswith("_") and callable(v)
    } == names
