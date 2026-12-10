"""Rivet's backwards-compatible root namespace.

The canonical image API is available from :mod:`rivet.vision`. The root
exports remain during the namespace migration so existing applications can
upgrade without changing every import at once.
"""

from __future__ import annotations

from typing import Any

from ._datasets import (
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
from ._rivet import Tensor, load_dataset, tensor_allocator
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

__all__ = [
    "AnnotatedSample",
    "ArrowDataset",
    "Compose",
    "CutMix",
    "DataLoader",
    "DatasetDict",
    "ImageFolder",
    "LanceDataset",
    "MixUp",
    "Pipeline",
    "SpectrogramSample",
    "StructuredDataLoader",
    "StructuredPipeline",
    "Transform",
    "Tensor",
    "tensor_allocator",
    "UniformTemporalSubsample",
    "VideoSample",
    "VolumeSample",
    "convert_imagefolder_lance",
    "dataset",
    "delete_dataset",
    "download_dataset",
    "prepare_hub_dataset",
    "publish_to_s3",
    "push_to_hub",
    "upload_dataset",
    "hf_arrow_files",
    "list_datasets",
    "load_dataset",
    "load_hf_arrow_files",
    "load_hf_image_batch",
    "read_hf_image_batch",
    "read_image_batch",
    "scan_arrow",
    "scan_hf",
    "scan_image_folder",
    "scan_lance",
    "text",
    "uniform_temporal_subsample",
    "vision",
    "linalg",
]


def __getattr__(name: str) -> Any:
    if name in {"linalg", "text", "vision"}:
        import importlib

        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
