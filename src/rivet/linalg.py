"""CPU matrix products and triangular solves backed by rivet-core."""

from ._rivet import addmm, batched_addmm, matmul, triangular_solve

__all__ = ["addmm", "batched_addmm", "matmul", "triangular_solve"]
