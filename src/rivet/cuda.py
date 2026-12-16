"""Experimental CubeCL support. Use Tensor.cuda() to upload tensors."""

from . import _rivet

device_count = _rivet.cuda_device_count


def is_available() -> bool:
    """Whether this build can see at least one CUDA device."""
    return device_count() > 0
