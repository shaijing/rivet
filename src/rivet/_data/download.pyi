from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any

type _Path = str | PathLike[str]
type _DataFiles = str | Mapping[str, str | Sequence[str]]

def list_datasets(cache_dir: _Path | None = None) -> list[dict[str, Any]]: ...
def delete_dataset(
    name: str, *, cache_dir: _Path | None = None, format: str | None = None
) -> int: ...
def download_dataset(
    source: str,
    *,
    revision: str | None = None,
    cache_dir: _Path | None = None,
    offline: bool = False,
    extract: bool = True,
    format: str = "raw",
    data_files: _DataFiles | None = None,
    json_columns: Sequence[str] | None = None,
    refresh: bool = False,
    sha256: str | None = None,
    verify: bool = False,
) -> Path: ...
def prepare_hub_dataset(
    source: _Path,
    output: _Path,
    *,
    data_files: _DataFiles | None = None,
    num_shards: int | None = None,
    max_shard_size: int | None = None,
) -> list[Path]: ...
def publish_to_s3(
    source: _Path,
    destination: str,
    *,
    overwrite: bool = False,
    data_files: _DataFiles | None = None,
    num_shards: int | None = None,
    max_shard_size: int | None = None,
) -> list[str]: ...
def push_to_hub(
    source: _Path,
    repo_id: str,
    *,
    private: bool = True,
    data_files: _DataFiles | None = None,
    commit_message: str | None = None,
    num_shards: int | None = None,
    max_shard_size: int | None = None,
) -> str: ...
def upload_dataset(
    source: _Path, destination: str, *, overwrite: bool = False
) -> list[str]: ...
