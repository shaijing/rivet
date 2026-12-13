"""Generate or check the staged primitive catalogue from the Rust registry."""

import argparse
from pathlib import Path

from rivet.autograd import PrimitiveRegistry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    docs = Path(__file__).resolve().parents[2] / "docs/autograd"
    registry = PrimitiveRegistry()
    for name, content in (
        ("primitive-rules.md", registry.matrix_markdown()),
        ("operation-catalog.md", registry.operation_matrix_markdown()),
    ):
        path = docs / name
        if args.check:
            if not path.exists() or path.read_text() != content:
                raise SystemExit(
                    f"{name} is stale. Regenerate with python bench/validation/check_primitive_rules.py"
                )
        else:
            path.write_text(content)


if __name__ == "__main__":
    main()
