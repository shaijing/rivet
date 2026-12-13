"""Generate or check the staged primitive catalogue from the Rust registry."""

import argparse
from pathlib import Path

from rivet.autograd import PrimitiveRegistry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[2] / "docs/autograd/primitive-rules.md"
    content = PrimitiveRegistry().matrix_markdown()
    if args.check:
        if not path.exists() or path.read_text() != content:
            raise SystemExit(
                "Regenerate with python bench/validation/check_primitive_rules.py"
            )
    else:
        path.write_text(content)


if __name__ == "__main__":
    main()
