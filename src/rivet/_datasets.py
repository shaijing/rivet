"""Dataset wrappers and scan entry points."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ._io import hf_arrow_files
from ._pipeline import Pipeline
from ._rivet import (
    _ArrowDataset,
    _Dataset,
    _ImageFolderDataset,
)
from ._utils import _maybe_numpy_batch, _normalize_arrow_files, _validate_hf_dataset


class ArrowDataset:
    """Arrow-backed encoded image dataset."""

    def __init__(
        self,
        files: Iterable[str | Path],
        *,
        image_column: str = "img",
        label_column: str = "label",
    ) -> None:
        self._inner = _ArrowDataset(
            _normalize_arrow_files(files),
            image_column,
            label_column,
        )

    @classmethod
    def from_huggingface(
        cls,
        dataset: Any,
        *,
        image_column: str = "img",
        label_column: str = "label",
    ) -> ArrowDataset:
        """Build an ArrowDataset from a loaded Hugging Face dataset split."""
        _validate_hf_dataset(dataset)
        return cls(
            hf_arrow_files(dataset),
            image_column=image_column,
            label_column=label_column,
        )

    def __len__(self) -> int:
        return len(self._inner)

    def get_encoded(self, index: int) -> dict[str, Any]:
        return self._inner.get_encoded(index)

    def get_decoded(self, index: int, *, as_numpy: bool = True) -> dict[str, Any]:
        return _maybe_numpy_batch(self._inner.get_decoded(index), as_numpy)

    def pipeline(self) -> Pipeline:
        return Pipeline(self._inner.pipeline())


class ImageFolder:
    """Directory-backed encoded image dataset."""

    def __init__(self, root: str | Path) -> None:
        self._inner = _ImageFolderDataset(str(Path(root)))

    def __len__(self) -> int:
        return len(self._inner)

    @property
    def classes(self) -> list[str]:
        return self._inner.classes

    @property
    def class_to_idx(self) -> dict[str, int]:
        return self._inner.class_to_idx

    @property
    def samples(self) -> list[dict[str, Any]]:
        return self._inner.samples

    def get_encoded(self, index: int) -> dict[str, Any]:
        return self._inner.get_encoded(index)

    def get_decoded(self, index: int, *, as_numpy: bool = True) -> dict[str, Any]:
        return _maybe_numpy_batch(self._inner.get_decoded(index), as_numpy)

    def pipeline(self) -> Pipeline:
        return Pipeline(self._inner.pipeline())


class DatasetDict:
    """Lightweight collection of named dataset splits."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __len__(self) -> int:
        return len(self._inner)

    def __getitem__(self, split: str) -> Dataset:
        return Dataset(self._inner[split])

    def __contains__(self, split: object) -> bool:
        return isinstance(split, str) and split in self._inner

    def keys(self) -> list[str]:
        return self._inner.keys()

    def values(self) -> list[Dataset]:
        return [self[split] for split in self.keys()]

    def items(self) -> list[tuple[str, Dataset]]:
        return [(split, self[split]) for split in self.keys()]

    def __iter__(self):
        return iter(self.keys())

    def __repr__(self) -> str:
        entries = ", ".join(
            f"{split}: Dataset(num_rows={len(dataset)})"
            for split, dataset in self.items()
        )
        return f"DatasetDict({{{entries}}})"


class Dataset:
    """An image dataset returned by load_dataset or selected from a DatasetDict.

    Access is lazy by default. Use cache() to materialize encoded or decoded
    images in memory.
    """

    def __init__(self, inner: _Dataset) -> None:
        self._inner = inner

    def __len__(self) -> int:
        return len(self._inner)

    @property
    def path(self) -> Path | None:
        """Local source path, retained after caching, if the dataset has one."""
        return self._inner.path

    def get_encoded(self, index: int) -> dict[str, Any]:
        return self._inner.get_encoded(index)

    def get_decoded(self, index: int, *, as_numpy: bool = True) -> dict[str, Any]:
        return _maybe_numpy_batch(self._inner.get_decoded(index), as_numpy)

    def cache(
        self,
        level: str = "encoded",
        *,
        chunk_size: int = 4096,
        max_bytes: int | None = None,
    ) -> Dataset:
        """Return a new dataset materialized at the requested cache level.

        ``encoded`` stores compressed image bytes and still decodes in the
        pipeline. ``decoded`` stores shared uint8 HWC pixels, so the pipeline
        starts after decoding and should omit ``decode_image()``. The original
        dataset is unchanged. ``max_bytes`` applies to decoded caching.
        """
        if level not in {"encoded", "decoded"}:
            raise ValueError("cache level must be 'encoded' or 'decoded'")
        if chunk_size <= 0:
            raise ValueError("cache chunk_size must be greater than 0")
        if max_bytes is not None and max_bytes < 0:
            raise ValueError("cache max_bytes must not be negative")
        return Dataset(self._inner.cache(level, chunk_size, max_bytes))

    def pipeline(self) -> Pipeline:
        return Pipeline(self._inner.pipeline())


def scan_arrow(
    files: Iterable[str | Path],
    *,
    image_column: str = "img",
    label_column: str = "label",
) -> Pipeline:
    dataset = ArrowDataset(
        files,
        image_column=image_column,
        label_column=label_column,
    )
    return dataset.pipeline()


def scan_hf(
    dataset: Any,
    *,
    image_column: str = "img",
    label_column: str = "label",
) -> Pipeline:
    _validate_hf_dataset(dataset)
    return ArrowDataset.from_huggingface(
        dataset,
        image_column=image_column,
        label_column=label_column,
    ).pipeline()


def scan_image_folder(root: str | Path) -> Pipeline:
    return ImageFolder(root).pipeline()
