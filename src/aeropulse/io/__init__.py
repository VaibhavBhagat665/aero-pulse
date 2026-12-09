"""Data I/O module for AERO-PULSE."""

from .download import download_cmapss
from .loaders import load_cmapss_train, load_cmapss_test
from .validate import validate_cmapss_data
from .multi_dataset import (
    MultiDatasetLoader,
    CrossDatasetEvaluator,
    DATASET_CONFIGS,
    get_dataset_difficulty_ranking,
    suggest_training_strategy
)

__all__ = [
    'download_cmapss',
    'load_cmapss_train',
    'load_cmapss_test',
    'validate_cmapss_data',
    'MultiDatasetLoader',
    'CrossDatasetEvaluator',
    'DATASET_CONFIGS',
    'get_dataset_difficulty_ranking',
    'suggest_training_strategy'
]
