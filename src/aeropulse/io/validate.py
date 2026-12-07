"""Data validation module for NASA C-MAPSS dataset."""

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import structlog

logger = structlog.get_logger()

# Expected dataset statistics (ground truth from NASA)
EXPECTED_COUNTS = {
    "FD001": {
        "train_rows": 20631,
        "test_rows": 13096,
        "train_engines": 100,
        "test_engines": 100,
    },
    "FD002": {
        "train_rows": 53759,
        "test_rows": 33991,
        "train_engines": 260,
        "test_engines": 259,
    },
    "FD003": {
        "train_rows": 24720,
        "test_rows": 16596,
        "train_engines": 100,
        "test_engines": 100,
    },
    "FD004": {
        "train_rows": 61249,
        "test_rows": 41214,
        "train_engines": 249,
        "test_engines": 248,
    },
}

EXPECTED_COLUMNS = 26  # unit, cycle, op1-3, s1-21


def validate_file(
    file_path: Path,
    expected_rows: int,
    expected_engines: int,
    file_type: str,
) -> Tuple[bool, List[str]]:
    """Validate a single C-MAPSS file.

    Args:
        file_path: Path to file
        expected_rows: Expected number of rows
        expected_engines: Expected number of unique engines
        file_type: "train", "test", or "rul"

    Returns:
        Tuple of (is_valid, list of error messages)
    """
    errors = []

    if not file_path.exists():
        errors.append(f"File not found: {file_path}")
        return False, errors

    try:
        if file_type == "rul":
            # RUL files are single column
            df = pd.read_csv(file_path, sep=r"\s+", header=None, names=["RUL"])
            
            if len(df) != expected_engines:
                errors.append(
                    f"RUL line count mismatch: expected {expected_engines}, got {len(df)}"
                )
        else:
            # Train/test files have 26 columns
            column_names = ["unit", "cycle"] + \
                          [f"op{i}" for i in range(1, 4)] + \
                          [f"s{i}" for i in range(1, 22)]
            
            df = pd.read_csv(file_path, sep=r"\s+", header=None, names=column_names)
            
            # Validate row count
            if len(df) != expected_rows:
                errors.append(
                    f"Row count mismatch: expected {expected_rows}, got {len(df)}"
                )
            
            # Validate column count
            if len(df.columns) != EXPECTED_COLUMNS:
                errors.append(
                    f"Column count mismatch: expected {EXPECTED_COLUMNS}, got {len(df.columns)}"
                )
            
            # Validate engine count
            n_engines = df["unit"].nunique()
            if n_engines != expected_engines:
                errors.append(
                    f"Engine count mismatch: expected {expected_engines}, got {n_engines}"
                )
            
            # Validate monotonicity of cycles per engine
            for unit_id in df["unit"].unique():
                unit_df = df[df["unit"] == unit_id]
                if not unit_df["cycle"].is_monotonic_increasing:
                    errors.append(f"Cycles not monotonic for unit {unit_id}")
                    break
            
            # Validate no missing values in core columns
            if df[["unit", "cycle"]].isnull().any().any():
                errors.append("Missing values in unit or cycle columns")

    except Exception as e:
        errors.append(f"Error reading file: {str(e)}")
        return False, errors

    return len(errors) == 0, errors


def validate_cmapss(data_dir: Path) -> Dict[str, bool]:
    """Validate entire C-MAPSS dataset.

    Args:
        data_dir: Directory containing raw data files

    Returns:
        Dict mapping subset name to validation status

    Raises:
        AssertionError: If any validation check fails (hard assertion per MASTER_PROMPT)
    """
    data_dir = Path(data_dir)
    logger.info("Validating C-MAPSS dataset", data_dir=str(data_dir))

    results = {}
    all_valid = True

    for subset, counts in EXPECTED_COUNTS.items():
        logger.info(f"Validating {subset}...")
        subset_valid = True
        
        # Validate train file
        train_path = data_dir / f"train_{subset}.txt"
        is_valid, errors = validate_file(
            train_path,
            counts["train_rows"],
            counts["train_engines"],
            "train",
        )
        
        if not is_valid:
            logger.error(f"{subset} train validation failed", errors=errors)
            subset_valid = False
            all_valid = False
        
        # Validate test file
        test_path = data_dir / f"test_{subset}.txt"
        is_valid, errors = validate_file(
            test_path,
            counts["test_rows"],
            counts["test_engines"],
            "test",
        )
        
        if not is_valid:
            logger.error(f"{subset} test validation failed", errors=errors)
            subset_valid = False
            all_valid = False
        
        # Validate RUL file
        rul_path = data_dir / f"RUL_{subset}.txt"
        is_valid, errors = validate_file(
            rul_path,
            counts["test_engines"],
            counts["test_engines"],
            "rul",
        )
        
        if not is_valid:
            logger.error(f"{subset} RUL validation failed", errors=errors)
            subset_valid = False
            all_valid = False
        
        results[subset] = subset_valid
        
        if subset_valid:
            logger.info(f"✓ {subset} validation passed")
        else:
            logger.error(f"✗ {subset} validation failed")

    # Hard assertion per MASTER_PROMPT
    assert all_valid, (
        "C-MAPSS validation failed! Check logs for details. "
        "Never silently substitute synthetic data."
    )

    logger.info("All C-MAPSS validation checks passed!")
    return results
