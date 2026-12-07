"""Utility functions for AERO-PULSE."""

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import structlog
import torch

logger = structlog.get_logger()


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility.

    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_hash(*objects: Any) -> str:
    """Compute SHA256 hash of objects.

    Args:
        *objects: Objects to hash (must be JSON-serializable)

    Returns:
        First 16 characters of hex digest
    """
    combined = json.dumps([obj for obj in objects], sort_keys=True, default=str)
    return hashlib.sha256(combined.encode()).hexdigest()[:16]


def compute_file_hash(*file_paths: Path) -> str:
    """Compute SHA256 hash of files.

    Args:
        *file_paths: Paths to files

    Returns:
        First 16 characters of hex digest
    """
    hasher = hashlib.sha256()
    for path in file_paths:
        if path.exists():
            with open(path, "rb") as f:
                hasher.update(f.read())
    return hasher.hexdigest()[:16]


def ensure_dir(path: Path) -> Path:
    """Ensure directory exists.

    Args:
        path: Directory path

    Returns:
        The path (for chaining)
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_json(path: Path) -> Dict[str, Any]:
    """Load JSON file.

    Args:
        path: Path to JSON file

    Returns:
        Parsed JSON object
    """
    with open(path) as f:
        return json.load(f)


def save_json(obj: Any, path: Path, indent: int = 2) -> None:
    """Save object as JSON.

    Args:
        obj: Object to save
        path: Output path
        indent: JSON indentation
    """
    ensure_dir(path.parent)
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent, default=str)


def setup_logging(log_level: str = "INFO") -> None:
    """Setup structured logging.

    Args:
        log_level: Logging level
    """
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_device() -> torch.device:
    """Get PyTorch device (GPU if available, else CPU).

    Returns:
        torch.device
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info("Using GPU", device=torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        logger.info("Using CPU")
    return device
