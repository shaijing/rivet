"""Rivet's backwards-compatible root namespace.

The canonical image API is available from :mod:`rivet.vision`. The root
exports remain during the namespace migration so existing applications can
upgrade without changing every import at once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import _rivet as _native
from ._data.datasets import (
    ArrowDataset,
    DatasetDict,
    ImageFolder,
    LanceDataset,
    convert_imagefolder_lance,
    dataset,
    scan_arrow,
    scan_hf,
    scan_image_folder,
    scan_lance,
)
from ._data.download import (
    delete_dataset,
    download_dataset,
    list_datasets,
    prepare_hub_dataset,
    publish_to_s3,
    push_to_hub,
    upload_dataset,
)
from ._data.io import (
    hf_arrow_files,
    load_hf_arrow_files,
    load_hf_image_batch,
    read_hf_image_batch,
    read_image_batch,
)
from ._data.loader import DataLoader
from ._rivet import load_dataset, tensor_allocator
from ._vision.pipeline import Pipeline
from ._vision.spectrogram import SpectrogramSample
from ._vision.structured import (
    AnnotatedSample,
    CutMix,
    MixUp,
    StructuredDataLoader,
    StructuredPipeline,
    UniformTemporalSubsample,
    VideoSample,
    uniform_temporal_subsample,
)
from ._vision.transforms import Compose, Transform
from ._vision.volume import VolumeSample

if TYPE_CHECKING:
    from . import autograd as autograd
    from . import ops as ops
    from ._complex import ComplexTensor
    from ._cuda import CudaComplexTensor, CudaDevice, CudaEvent, CudaStats, CudaTensor
    from ._tensor import Generator, RandomContext, RandomKey, Tensor
else:
    from ._rivet import (
        ComplexTensor,
        Generator,
        RandomContext,
        RandomKey,
        Tensor,
    )

__all__ = [
    "AnnotatedSample",
    "ArrowDataset",
    "ComplexTensor",
    "Compose",
    "CutMix",
    "DataLoader",
    "DatasetDict",
    "Generator",
    "ImageFolder",
    "LanceDataset",
    "MixUp",
    "Pipeline",
    "RandomContext",
    "RandomKey",
    "SpectrogramSample",
    "StructuredDataLoader",
    "StructuredPipeline",
    "Tensor",
    "Transform",
    "UniformTemporalSubsample",
    "VideoSample",
    "VolumeSample",
    "autograd",
    "convert_imagefolder_lance",
    "dataset",
    "delete_dataset",
    "download_dataset",
    "hf_arrow_files",
    "linalg",
    "list_datasets",
    "load_dataset",
    "load_hf_arrow_files",
    "load_hf_image_batch",
    "ops",
    "prepare_hub_dataset",
    "publish_to_s3",
    "push_to_hub",
    "read_hf_image_batch",
    "read_image_batch",
    "scan_arrow",
    "scan_hf",
    "scan_image_folder",
    "scan_lance",
    "tensor_allocator",
    "text",
    "uniform_temporal_subsample",
    "upload_dataset",
    "vision",
]

if not TYPE_CHECKING and hasattr(_native, "CudaDevice"):
    CudaComplexTensor = _native.CudaComplexTensor
    CudaDevice = _native.CudaDevice
    CudaEvent = _native.CudaEvent
    CudaStats = _native.CudaStats
    CudaTensor = _native.CudaTensor
    __all__.extend(
        [
            "CudaComplexTensor",
            "CudaDevice",
            "CudaEvent",
            "CudaStats",
            "CudaTensor",
        ]
    )


def __getattr__(name: str) -> Any:
    if name in {"autograd", "linalg", "ops", "text", "vision"}:
        import importlib

        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
