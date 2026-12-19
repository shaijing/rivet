"""Canonical image namespace for Rivet.

Includes image pipelines, structured detection/segmentation samples and
decoded video temporal sampling. Pixel processing runs in the native runtime;
Python owns configuration and framework handoff.
"""

from ._datasets import (
    ArrowDataset,
    Dataset,
    DatasetDict,
    ImageFolder,
    scan_arrow,
    scan_hf,
    scan_image_folder,
)
from ._download import delete_dataset, download_dataset, list_datasets
from ._io import (
    hf_arrow_files,
    load_hf_arrow_files,
    load_hf_image_batch,
    read_hf_image_batch,
    read_image_batch,
)
from ._loader import DataLoader
from ._pipeline import Pipeline
from ._rivet import ImageOptimizationOptions, load_dataset, pad_image_batch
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
from ._transforms import Transform
from ._volume import VolumeSample

__all__ = [
    "AnnotatedSample",
    "ArrowDataset",
    "CutMix",
    "DataLoader",
    "Dataset",
    "DatasetDict",
    "ImageFolder",
    "ImageOptimizationOptions",
    "MixUp",
    "Pipeline",
    "StructuredDataLoader",
    "StructuredPipeline",
    "Transform",
    "UniformTemporalSubsample",
    "VideoSample",
    "VolumeSample",
    "delete_dataset",
    "download_dataset",
    "hf_arrow_files",
    "list_datasets",
    "load_dataset",
    "load_hf_arrow_files",
    "load_hf_image_batch",
    "pad_image_batch",
    "read_hf_image_batch",
    "read_image_batch",
    "scan_arrow",
    "scan_hf",
    "scan_image_folder",
    "uniform_temporal_subsample",
]
