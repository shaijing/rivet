from typing import Literal

class AutogradError(RuntimeError):
    kind: Literal[
        "NoGraph",
        "InvalidLeaf",
        "SeedMismatch",
        "BackwardUnsupported",
        "HigherOrderUnsupported",
        "LockPoisoned",
    ]
    op: str
    dtype: str
    reason: str
