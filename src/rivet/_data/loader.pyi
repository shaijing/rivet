from typing import Any

from .._vision.pipeline import Pipeline
from .datasets import ArrowDataset, ImageFolder, LanceDataset

class DataLoader:
    as_numpy: bool
    def __init__(
        self,
        source: ArrowDataset | LanceDataset | ImageFolder | Pipeline,
        *,
        batch_size: int | None = None,
        as_numpy: bool = True,
    ) -> None: ...
    def __iter__(self) -> DataLoader: ...
    def __next__(self) -> dict[str, Any]: ...
    def next_dlpack(self) -> dict[str, Any]: ...
    def next_torch(self) -> dict[str, Any]: ...
