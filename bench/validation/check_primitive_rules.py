"""Generate or check registry documentation and Python transform names."""

import argparse
from pathlib import Path

from rivet.autograd import PrimitiveRegistry


def generated_files(root: Path):
    registry = PrimitiveRegistry()
    docs = root / "docs/autograd"
    stub = root / "src/rivet/autograd.pyi"
    text = stub.read_text()
    marker = "type _PrimitiveTransform = Literal[\n"
    start = text.index(marker) + len(marker)
    end = text.index("]", start)
    if not text[start:end].endswith("\n") or "[" in text[start:end]:
        raise ValueError("Unexpected _PrimitiveTransform declaration")
    names = "\n".join(f'    "{name}",' for name in registry.transform_descriptions())
    yield stub, text[:start] + names + "\n" + text[end:]
    yield docs / "primitive-rules.md", registry.matrix_markdown()
    yield docs / "operation-catalog.md", registry.operation_matrix_markdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    stale = []
    for path, content in generated_files(root):
        if path.exists() and path.read_text() == content:
            continue
        if args.check:
            stale.append(str(path.relative_to(root)))
        else:
            path.write_text(content)
    if stale:
        raise SystemExit(
            f"Stale registry files: {', '.join(stale)}. "
            "Regenerate with python bench/validation/check_primitive_rules.py"
        )


if __name__ == "__main__":
    main()
