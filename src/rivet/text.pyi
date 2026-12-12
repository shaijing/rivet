from collections.abc import Sequence
from os import PathLike
from typing import Any, Literal, Protocol, TypedDict

import numpy as np

type _Path = str | PathLike[str]
type _Paths = _Path | Sequence[_Path]

class _Encoding(TypedDict):
    input_ids: list[int]
    attention_mask: list[int]
    token_type_ids: list[int]

class _Batch[T](TypedDict):
    input_ids: T
    attention_mask: T
    token_type_ids: T
    position_ids: T
    labels: T | None
    lengths: list[int]
    source_indices: list[int]

class _DLPack(Protocol):
    def __dlpack_device__(self) -> tuple[int, int]: ...
    def __dlpack__(self, stream: int | None = None, **kwargs: Any) -> object: ...

class TextDataset:
    @staticmethod
    def from_files(
        paths: _Paths,
        *,
        sample_by: str = "line",
        encoding: str = "utf-8",
        errors: str = "strict",
        keep_linebreaks: bool = False,
    ) -> TextDataset: ...
    @staticmethod
    def from_records(
        paths: _Paths,
        *,
        text_column: str = "text",
        text_pair_column: str | None = None,
        label_column: str | None = None,
        sheet: str | None = None,
        sample_by: str = "line",
        encoding: str = "utf-8",
        errors: str = "strict",
        keep_linebreaks: bool = False,
    ) -> TextDataset: ...
    @staticmethod
    def from_arrow(
        path: _Path,
        *,
        text_column: str = "text",
        text_pair_column: str | None = None,
        label_column: str | None = None,
    ) -> TextDataset: ...
    def __len__(self, /) -> int: ...
    def __getitem__(self, key: int, /) -> tuple[str, str | None, int | None]: ...

class TextTokenizer:
    @staticmethod
    def from_file(path: _Path) -> TextTokenizer: ...
    @staticmethod
    def from_json(json: str) -> TextTokenizer: ...
    def token_to_id(self, /, token: str) -> int | None: ...
    def encode(
        self,
        /,
        text: str,
        text_pair: str | None = None,
        *,
        add_special_tokens: bool = True,
    ) -> _Encoding: ...
    def decode(
        self, /, ids: Sequence[int], *, skip_special_tokens: bool = True
    ) -> str: ...

class TextPipeline:
    def __init__(self, dataset: TextDataset, tokenizer: TextTokenizer) -> None: ...
    def batch(self, /, size: int, *, drop_last: bool = False) -> TextPipeline: ...
    def truncate(self, /, max_length: int) -> TextPipeline: ...
    def add_special_tokens(self, /, enabled: bool) -> TextPipeline: ...
    def no_truncation(self, /) -> TextPipeline: ...
    def padding(
        self,
        /,
        pad_id: int,
        *,
        pad_token: str = "[PAD]",
        length: int | None = None,
        side: str = "right",
        pad_to_multiple_of: int | None = None,
    ) -> TextPipeline: ...
    def no_padding(self, /) -> TextPipeline: ...
    def indices(self, /, indices: Sequence[int]) -> TextPipeline: ...
    def shuffle(self, /, seed: int) -> TextPipeline: ...
    def epoch(self, /, epoch: int) -> TextPipeline: ...
    def labels(
        self,
        /,
        mode: Literal["sample", "none", "causal_lm"],
        *,
        ignore_index: int = -100,
    ) -> TextPipeline: ...
    def dtypes(
        self,
        /,
        *,
        input_ids: str = "int64",
        attention_mask: str = "int64",
        token_type_ids: str = "int64",
        position_ids: str = "int64",
        labels: str = "int64",
    ) -> TextPipeline: ...
    def compile(self, /) -> TextDataLoader: ...
    def __iter__(self, /) -> TextDataLoader: ...

class TextDataLoader:
    def __iter__(self, /) -> TextDataLoader: ...
    def __next__(self, /) -> _Batch[np.ndarray]: ...
    def next_dlpack(self, /) -> _Batch[_DLPack]: ...
    def next_torch(self, /) -> _Batch[Any]: ...
