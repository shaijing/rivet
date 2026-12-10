"""Python package entry point for the Rust dataset CLI."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from ._rivet import _run_cli


def main(argv: Sequence[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        status, output, error = _run_cli(["rivet", *args], sys.stdout.isatty(), sys.stderr.isatty())
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, TypeError, RuntimeError, ImportError) as exc:
        print(f"rivet: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(output)
    sys.stderr.write(error)
    return status


if __name__ == "__main__":
    sys.exit(main())
