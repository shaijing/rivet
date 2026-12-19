"""Rivet tensor operations, automatic differentiation and domain modules.

Use rivet.vision for image datasets, transforms and pipelines.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._download import (
    prepare_hub_dataset,
    publish_to_s3,
    push_to_hub,
    upload_dataset,
)
from ._rivet import tensor_allocator
from ._spectrogram import SpectrogramSample

if TYPE_CHECKING:
    from ._tensor import (
        BufferMut,
        BufferRef,
        ExclusiveTensor,
        FrozenProgram,
        Generator,
        HostBuffer,
        JetSpec,
        LinearMap,
        NestedRegion,
        Primitive,
        Program,
        Pullback,
        RandomContext,
        RegionCapture,
        RegionSignature,
        Tensor,
        TransformContext,
        TransformFrame,
        cond,
        fori_loop,
        grad,
        hessian,
        jacfwd,
        jacrev,
        jet,
        jet_indexed,
        jvp,
        linearize,
        make_ir,
        scan,
        trace_jit,
        value_and_grad,
        vjp,
        vmap,
        while_loop,
    )
else:
    from ._rivet import (
        BufferMut,
        BufferRef,
        ExclusiveTensor,
        FrozenProgram,
        Generator,
        HostBuffer,
        JetSpec,
        LinearMap,
        NestedRegion,
        Primitive,
        Program,
        Pullback,
        RandomContext,
        RegionCapture,
        RegionSignature,
        Tensor,
        TransformContext,
        TransformFrame,
        cond,
        fori_loop,
        grad,
        hessian,
        jacfwd,
        jacrev,
        jet,
        jet_indexed,
        jvp,
        linearize,
        make_ir,
        scan,
        trace_jit,
        value_and_grad,
        vjp,
        vmap,
        while_loop,
    )

__all__ = [
    "BufferMut",
    "BufferRef",
    "ExclusiveTensor",
    "FrozenProgram",
    "Generator",
    "HostBuffer",
    "JetSpec",
    "LinearMap",
    "NestedRegion",
    "Primitive",
    "Program",
    "Pullback",
    "RandomContext",
    "RegionCapture",
    "RegionSignature",
    "SpectrogramSample",
    "Tensor",
    "TransformContext",
    "TransformFrame",
    "cond",
    "cuda",
    "fori_loop",
    "grad",
    "hessian",
    "jacfwd",
    "jacrev",
    "jet",
    "jet_indexed",
    "jvp",
    "linalg",
    "linearize",
    "make_ir",
    "prepare_hub_dataset",
    "publish_to_s3",
    "push_to_hub",
    "scan",
    "tensor_allocator",
    "text",
    "trace_jit",
    "upload_dataset",
    "value_and_grad",
    "vision",
    "vjp",
    "vmap",
    "while_loop",
]


if TYPE_CHECKING:
    from ._tensor import (
        CacheInfo,
        Jit,
        XlaBuffer,
        XlaClient,
        XlaExecutable,
        block_until_ready,
        jit,
    )
else:
    from ._rivet import (
        CacheInfo,
        Jit,
        XlaBuffer,
        XlaClient,
        XlaExecutable,
        block_until_ready,
        jit,
    )

__all__ += [
    "CacheInfo",
    "Jit",
    "XlaBuffer",
    "XlaClient",
    "XlaExecutable",
    "block_until_ready",
    "jit",
]


def __getattr__(name: str) -> Any:
    if name in {"cuda", "linalg", "text", "vision"}:
        import importlib

        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
