"""Dataset transfer bindings and cache discovery."""

from pathlib import Path

from .._rivet import (
    _dataset_cache,
    _list_datasets,
    delete_dataset,
    download_dataset,
    prepare_hub_dataset,
    publish_to_s3,
    push_to_hub,
    upload_dataset,
)

__all__ = [
    "delete_dataset",
    "download_dataset",
    "list_datasets",
    "prepare_hub_dataset",
    "publish_to_s3",
    "push_to_hub",
    "upload_dataset",
]


def list_datasets(cache_dir: str | Path | None = None) -> list[dict]:
    """List downloaded, prepared, and local datasets in the cache."""
    root = _dataset_cache() if cache_dir is None else Path(cache_dir).expanduser()
    return _list_datasets(root)
