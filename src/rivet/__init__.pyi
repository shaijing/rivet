from collections.abc import Sequence
from typing import overload

from . import autograd as autograd
from . import linalg as linalg
from . import ops as ops
from . import text as text
from . import vision as vision
from ._complex import ComplexTensor as ComplexTensor
from ._cuda import CudaComplexTensor as CudaComplexTensor
from ._cuda import CudaDevice as CudaDevice
from ._cuda import CudaEvent as CudaEvent
from ._cuda import CudaStats as CudaStats
from ._cuda import CudaTensor as CudaTensor
from ._data.datasets import ArrowDataset as ArrowDataset
from ._data.datasets import DatasetDict as DatasetDict
from ._data.datasets import ImageFolder as ImageFolder
from ._data.datasets import LanceDataset as LanceDataset
from ._data.datasets import convert_imagefolder_lance as convert_imagefolder_lance
from ._data.datasets import dataset as dataset
from ._data.datasets import scan_arrow as scan_arrow
from ._data.datasets import scan_hf as scan_hf
from ._data.datasets import scan_image_folder as scan_image_folder
from ._data.datasets import scan_lance as scan_lance
from ._data.download import _DataFiles, _Path
from ._data.download import delete_dataset as delete_dataset
from ._data.download import download_dataset as download_dataset
from ._data.download import list_datasets as list_datasets
from ._data.download import prepare_hub_dataset as prepare_hub_dataset
from ._data.download import publish_to_s3 as publish_to_s3
from ._data.download import push_to_hub as push_to_hub
from ._data.download import upload_dataset as upload_dataset
from ._data.io import hf_arrow_files as hf_arrow_files
from ._data.io import load_hf_arrow_files as load_hf_arrow_files
from ._data.io import load_hf_image_batch as load_hf_image_batch
from ._data.io import read_hf_image_batch as read_hf_image_batch
from ._data.io import read_image_batch as read_image_batch
from ._data.loader import DataLoader as DataLoader
from ._tensor import Generator as Generator
from ._tensor import RandomContext as RandomContext
from ._tensor import RandomKey as RandomKey
from ._tensor import Tensor as Tensor
from ._vision.pipeline import Pipeline as Pipeline
from ._vision.spectrogram import SpectrogramSample as SpectrogramSample
from ._vision.structured import AnnotatedSample as AnnotatedSample
from ._vision.structured import CutMix as CutMix
from ._vision.structured import MixUp as MixUp
from ._vision.structured import StructuredDataLoader as StructuredDataLoader
from ._vision.structured import StructuredPipeline as StructuredPipeline
from ._vision.structured import UniformTemporalSubsample as UniformTemporalSubsample
from ._vision.structured import VideoSample as VideoSample
from ._vision.structured import uniform_temporal_subsample as uniform_temporal_subsample
from ._vision.transforms import Compose as Compose
from ._vision.transforms import Transform as Transform
from ._vision.volume import VolumeSample as VolumeSample

def tensor_allocator() -> str: ...
@overload
def load_dataset(
    path: _Path,
    *,
    split: str,
    revision: str | None = None,
    cache_dir: _Path | None = None,
    offline: bool = False,
    image_column: str = "image",
    label_column: str = "label",
    data_files: _DataFiles | None = None,
    json_columns: Sequence[str] | None = None,
    format: str = "arrow-ipc-file",
    storage: str = "disk",
    memory_limit_bytes: int | None = None,
) -> LanceDataset: ...
@overload
def load_dataset(
    path: _Path,
    *,
    split: str | None = None,
    revision: str | None = None,
    cache_dir: _Path | None = None,
    offline: bool = False,
    image_column: str = "image",
    label_column: str = "label",
    data_files: _DataFiles | None = None,
    json_columns: Sequence[str] | None = None,
    format: str = "arrow-ipc-file",
    storage: str = "disk",
    memory_limit_bytes: int | None = None,
) -> LanceDataset | DatasetDict: ...
