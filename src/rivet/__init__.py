"""Rivet's backwards-compatible root namespace.

The canonical image API is available from :mod:`rivet.vision`. The root
exports remain during the namespace migration so existing applications can
upgrade without changing every import at once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._datasets import (
    ArrowDataset,
    Dataset,
    DatasetDict,
    ImageFolder,
    scan_arrow,
    scan_hf,
    scan_image_folder,
)
from ._download import (
    delete_dataset,
    download_dataset,
    list_datasets,
    prepare_hub_dataset,
    publish_to_s3,
    push_to_hub,
    upload_dataset,
)
from ._io import (
    hf_arrow_files,
    load_hf_arrow_files,
    load_hf_image_batch,
    read_hf_image_batch,
    read_image_batch,
)
from ._loader import DataLoader
from ._pipeline import Pipeline
from ._rivet import load_dataset, tensor_allocator
from ._spectrogram import SpectrogramSample
from ._structured import (
    AnnotatedSample,
    CutMix,
    MixUp,
    StructuredDataLoader,
    StructuredPipeline,
    UniformTemporalSubsample,
    VideoSample,
    uniform_temporal_subsample,
)
from ._transforms import Compose, Transform
from ._volume import VolumeSample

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
    "AnnotatedSample",
    "ArrowDataset",
    "BufferMut",
    "BufferRef",
    "Compose",
    "CutMix",
    "DataLoader",
    "Dataset",
    "DatasetDict",
    "ExclusiveTensor",
    "FrozenProgram",
    "Generator",
    "HostBuffer",
    "ImageFolder",
    "JetSpec",
    "LinearMap",
    "MixUp",
    "NestedRegion",
    "Pipeline",
    "Primitive",
    "Program",
    "Pullback",
    "RandomContext",
    "RegionCapture",
    "RegionSignature",
    "SpectrogramSample",
    "StructuredDataLoader",
    "StructuredPipeline",
    "Tensor",
    "Transform",
    "TransformContext",
    "TransformFrame",
    "UniformTemporalSubsample",
    "VideoSample",
    "VolumeSample",
    "cond",
    "cuda",
    "delete_dataset",
    "download_dataset",
    "fori_loop",
    "grad",
    "hessian",
    "hf_arrow_files",
    "jacfwd",
    "jacrev",
    "jet",
    "jet_indexed",
    "jvp",
    "linalg",
    "linearize",
    "list_datasets",
    "load_dataset",
    "load_hf_arrow_files",
    "load_hf_image_batch",
    "make_ir",
    "prepare_hub_dataset",
    "publish_to_s3",
    "push_to_hub",
    "read_hf_image_batch",
    "read_image_batch",
    "scan",
    "scan_arrow",
    "scan_hf",
    "scan_image_folder",
    "tensor_allocator",
    "text",
    "trace_jit",
    "uniform_temporal_subsample",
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
