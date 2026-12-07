"""Feature store module for saving and loading features."""

import hashlib
from pathlib import Path
from typing import Dict, Optional, Tuple

import polars as pl
import structlog

from aeropulse.schemas import Subset
from aeropulse.utils import compute_file_hash, ensure_dir

logger = structlog.get_logger()


class FeatureStore:
    """Manage feature storage with data versioning."""

    def __init__(self, base_dir: Path):
        """Initialize feature store.

        Args:
            base_dir: Base directory for feature storage
        """
        self.base_dir = Path(base_dir)
        ensure_dir(self.base_dir)
        self.metadata: Dict[str, Dict] = {}

    def _compute_data_hash(
        self,
        raw_files: list[Path],
        config: dict,
    ) -> str:
        """Compute hash of raw data files and config.

        Args:
            raw_files: List of raw data file paths
            config: Configuration dictionary

        Returns:
            Hash string
        """
        # Hash raw files
        file_hash = compute_file_hash(*raw_files)
        
        # Hash config
        config_str = str(sorted(config.items()))
        config_hash = hashlib.sha256(config_str.encode()).hexdigest()[:16]
        
        combined = f"{file_hash}_{config_hash}"
        return hashlib.sha256(combined.encode()).hexdigest()[:16]

    def save_features(
        self,
        df: pl.DataFrame,
        subset: Subset,
        split: str,  # "train" or "test"
        data_hash: str,
        metadata: Optional[Dict] = None,
    ) -> Path:
        """Save features to Parquet with versioning.

        Args:
            df: Feature DataFrame
            subset: Dataset subset
            split: "train" or "test"
            data_hash: Data version hash
            metadata: Optional metadata dict

        Returns:
            Path to saved file
        """
        filename = f"{subset.value}_{split}_{data_hash}.parquet"
        output_path = self.base_dir / filename
        
        logger.info(
            "Saving features",
            subset=subset.value,
            split=split,
            rows=len(df),
            cols=len(df.columns),
            path=str(output_path),
        )
        
        # Save to Parquet
        df.write_parquet(output_path, compression="snappy")
        
        # Store metadata
        self.metadata[filename] = {
            "subset": subset.value,
            "split": split,
            "data_hash": data_hash,
            "rows": len(df),
            "columns": len(df.columns),
            "path": str(output_path),
            **(metadata or {}),
        }
        
        logger.info(f"Features saved: {output_path}")
        return output_path

    def load_features(
        self,
        subset: Subset,
        split: str,
        data_hash: Optional[str] = None,
    ) -> Optional[pl.DataFrame]:
        """Load features from Parquet.

        Args:
            subset: Dataset subset
            split: "train" or "test"
            data_hash: Optional data version hash (uses latest if None)

        Returns:
            Feature DataFrame or None if not found
        """
        if data_hash:
            filename = f"{subset.value}_{split}_{data_hash}.parquet"
            file_path = self.base_dir / filename
            
            if file_path.exists():
                logger.info(f"Loading features from {file_path}")
                return pl.read_parquet(file_path)
            else:
                logger.warning(f"Features not found: {file_path}")
                return None
        else:
            # Find latest version
            pattern = f"{subset.value}_{split}_*.parquet"
            files = list(self.base_dir.glob(pattern))
            
            if not files:
                logger.warning(f"No features found for {subset.value} {split}")
                return None
            
            # Sort by modification time, get latest
            latest_file = max(files, key=lambda p: p.stat().st_mtime)
            logger.info(f"Loading latest features from {latest_file}")
            return pl.read_parquet(latest_file)

    def exists(
        self,
        subset: Subset,
        split: str,
        data_hash: str,
    ) -> bool:
        """Check if features exist for given parameters.

        Args:
            subset: Dataset subset
            split: "train" or "test"
            data_hash: Data version hash

        Returns:
            True if features exist
        """
        filename = f"{subset.value}_{split}_{data_hash}.parquet"
        return (self.base_dir / filename).exists()

    def list_versions(self, subset: Subset, split: str) -> list[Tuple[str, Path]]:
        """List all feature versions for a subset and split.

        Args:
            subset: Dataset subset
            split: "train" or "test"

        Returns:
            List of (data_hash, file_path) tuples
        """
        pattern = f"{subset.value}_{split}_*.parquet"
        files = list(self.base_dir.glob(pattern))
        
        versions = []
        for file_path in files:
            # Extract hash from filename
            parts = file_path.stem.split("_")
            if len(parts) >= 3:
                data_hash = parts[2]
                versions.append((data_hash, file_path))
        
        return sorted(versions, key=lambda x: x[1].stat().st_mtime, reverse=True)
