from collections.abc import Sequence
from typing import Any

from numpy.typing import ArrayLike

from . import load_dataset as load_dataset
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
from ._data.download import delete_dataset as delete_dataset
from ._data.download import download_dataset as download_dataset
from ._data.download import list_datasets as list_datasets
from ._data.io import hf_arrow_files as hf_arrow_files
from ._data.io import load_hf_arrow_files as load_hf_arrow_files
from ._data.io import load_hf_image_batch as load_hf_image_batch
from ._data.io import read_hf_image_batch as read_hf_image_batch
from ._data.io import read_image_batch as read_image_batch
from ._data.loader import DataLoader as DataLoader
from ._vision.pipeline import Pipeline as Pipeline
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

def pad_image_batch(
    images: Sequence[ArrayLike],
    labels: Sequence[int],
    *,
    layout: str = "HWC",
    pad_to_multiple_of: int = 1,
    fill: float | None = None,
) -> dict[str, Any]: ...
