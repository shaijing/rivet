from contextlib import AbstractContextManager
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

def is_grad_enabled() -> bool: ...
def no_grad() -> AbstractContextManager[None]: ...
def enable_grad() -> AbstractContextManager[None]: ...
