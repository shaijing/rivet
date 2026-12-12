from collections.abc import Sequence
from typing import overload

from . import autograd as autograd
from . import linalg as linalg
from . import text as text
from . import vision as vision
from ._complex import ComplexTensor as ComplexTensor
from ._cuda import CudaComplexTensor as CudaComplexTensor
from ._cuda import CudaDevice as CudaDevice
from ._cuda import CudaEvent as CudaEvent
from ._cuda import CudaStats as CudaStats
from ._cuda import CudaTensor as CudaTensor
from ._datasets import ArrowDataset as ArrowDataset
from ._datasets import DatasetDict as DatasetDict
from ._datasets import ImageFolder as ImageFolder
from ._datasets import LanceDataset as LanceDataset
from ._datasets import convert_imagefolder_lance as convert_imagefolder_lance
from ._datasets import dataset as dataset
from ._datasets import scan_arrow as scan_arrow
from ._datasets import scan_hf as scan_hf
from ._datasets import scan_image_folder as scan_image_folder
from ._datasets import scan_lance as scan_lance
from ._download import _DataFiles, _Path
from ._download import delete_dataset as delete_dataset
from ._download import download_dataset as download_dataset
from ._download import list_datasets as list_datasets
from ._download import prepare_hub_dataset as prepare_hub_dataset
from ._download import publish_to_s3 as publish_to_s3
from ._download import push_to_hub as push_to_hub
from ._download import upload_dataset as upload_dataset
from ._io import hf_arrow_files as hf_arrow_files
from ._io import load_hf_arrow_files as load_hf_arrow_files
from ._io import load_hf_image_batch as load_hf_image_batch
from ._io import read_hf_image_batch as read_hf_image_batch
from ._io import read_image_batch as read_image_batch
from ._loader import DataLoader as DataLoader
from ._pipeline import Pipeline as Pipeline
from ._spectrogram import SpectrogramSample as SpectrogramSample
from ._structured import AnnotatedSample as AnnotatedSample
from ._structured import CutMix as CutMix
from ._structured import MixUp as MixUp
from ._structured import StructuredDataLoader as StructuredDataLoader
from ._structured import StructuredPipeline as StructuredPipeline
from ._structured import UniformTemporalSubsample as UniformTemporalSubsample
from ._structured import VideoSample as VideoSample
from ._structured import uniform_temporal_subsample as uniform_temporal_subsample
from ._tensor import Generator as Generator
from ._tensor import RandomContext as RandomContext
from ._tensor import RandomKey as RandomKey
from ._tensor import Tensor as Tensor
from ._transforms import Compose as Compose
from ._transforms import Transform as Transform
from ._volume import VolumeSample as VolumeSample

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
