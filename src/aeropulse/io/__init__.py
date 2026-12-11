"""Public C-MAPSS I/O helpers."""

from importlib import import_module

from .download import download_cmapss
from .loaders import load_all_data, load_rul_truth, load_test_data, load_train_data
from .validate import validate_cmapss

_MULTI_DATASET_EXPORTS = {
    "MultiDatasetLoader",
    "CrossDatasetEvaluator",
    "DATASET_CONFIGS",
    "get_dataset_difficulty_ranking",
    "suggest_training_strategy",
}

__all__ = [
    "download_cmapss", "load_all_data", "load_rul_truth", "load_test_data",
    "load_train_data", "validate_cmapss", *sorted(_MULTI_DATASET_EXPORTS),
]


def __getattr__(name: str):
    if name in _MULTI_DATASET_EXPORTS:
        return getattr(import_module(".multi_dataset", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
