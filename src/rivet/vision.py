"""Canonical image namespace for Rivet.

Includes image pipelines, structured detection/segmentation samples and
decoded video temporal sampling. Pixel processing runs in the native runtime;
Python owns configuration and framework handoff.
"""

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
from ._data.download import delete_dataset, download_dataset, list_datasets
from ._data.io import (
    hf_arrow_files,
    load_hf_arrow_files,
    load_hf_image_batch,
    read_hf_image_batch,
    read_image_batch,
)
from ._data.loader import DataLoader
from ._rivet import load_dataset, pad_image_batch
from ._vision.pipeline import Pipeline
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
    "StructuredDataLoader",
    "StructuredPipeline",
    "Transform",
    "UniformTemporalSubsample",
    "VideoSample",
    "VolumeSample",
    "convert_imagefolder_lance",
    "dataset",
    "delete_dataset",
    "download_dataset",
    "hf_arrow_files",
    "list_datasets",
    "load_dataset",
    "pad_image_batch",
    "load_hf_arrow_files",
    "load_hf_image_batch",
    "read_hf_image_batch",
    "read_image_batch",
    "scan_arrow",
    "scan_hf",
    "scan_image_folder",
    "scan_lance",
    "uniform_temporal_subsample",
]
