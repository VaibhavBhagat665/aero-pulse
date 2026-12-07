"""Data download module for NASA C-MAPSS dataset."""

import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Optional

import structlog
from tqdm import tqdm

logger = structlog.get_logger()

# Data sources (try in order)
DATA_SOURCES = [
    "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip",
    "https://ti.arc.nasa.gov/c/6/",  # NASA PCoE backup (may require manual download)
]


class DownloadProgressBar(tqdm):
    """Progress bar for urllib downloads."""

    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_url(url: str, output_path: Path) -> bool:
    """Download file from URL with progress bar.

    Args:
        url: URL to download
        output_path: Output file path

    Returns:
        True if successful, False otherwise
    """
    try:
        logger.info("Attempting download", url=url, output=str(output_path))
        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=output_path.name) as t:
            urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)
        logger.info("Download successful", url=url)
        return True
    except Exception as e:
        logger.warning("Download failed", url=url, error=str(e))
        return False


def extract_zip(zip_path: Path, extract_to: Path) -> bool:
    """Extract ZIP file.

    Args:
        zip_path: Path to ZIP file
        extract_to: Directory to extract to

    Returns:
        True if successful, False otherwise
    """
    try:
        logger.info("Extracting ZIP", zip_path=str(zip_path))
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        logger.info("Extraction successful")
        return True
    except Exception as e:
        logger.error("Extraction failed", error=str(e))
        return False


def find_cmapss_files(directory: Path) -> List[Path]:
    """Find C-MAPSS data files in directory (handle nested ZIPs).

    Args:
        directory: Directory to search

    Returns:
        List of paths to train/test/RUL files
    """
    files = []
    
    # Look for nested CMAPSSData.zip
    nested_zip = directory / "CMAPSSData.zip"
    if nested_zip.exists():
        logger.info("Found nested CMAPSSData.zip, extracting...")
        extract_zip(nested_zip, directory)
    
    # Find all relevant files
    for pattern in ["train_FD*.txt", "test_FD*.txt", "RUL_FD*.txt"]:
        files.extend(directory.rglob(pattern))
    
    return files


def download_cmapss(output_dir: Path, force: bool = False) -> None:
    """Download C-MAPSS dataset with multi-source fallback.

    Args:
        output_dir: Directory to save raw data
        force: Force re-download even if files exist

    Raises:
        RuntimeError: If all download sources fail
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check if already downloaded
    expected_files = [
        "train_FD001.txt", "train_FD002.txt", "train_FD003.txt", "train_FD004.txt",
        "test_FD001.txt", "test_FD002.txt", "test_FD003.txt", "test_FD004.txt",
        "RUL_FD001.txt", "RUL_FD002.txt", "RUL_FD003.txt", "RUL_FD004.txt",
    ]
    
    if not force and all((output_dir / f).exists() for f in expected_files):
        logger.info("C-MAPSS data already exists", output_dir=str(output_dir))
        return

    logger.info("Starting C-MAPSS download", output_dir=str(output_dir))
    
    # Try each data source
    for source_url in DATA_SOURCES:
        logger.info("Trying data source", url=source_url)
        
        zip_path = output_dir / "cmapss_dataset.zip"
        
        if download_url(source_url, zip_path):
            # Extract the ZIP
            if extract_zip(zip_path, output_dir):
                # Find the actual data files (may be nested)
                cmapss_files = find_cmapss_files(output_dir)
                
                if cmapss_files:
                    logger.info(f"Found {len(cmapss_files)} C-MAPSS files")
                    
                    # Move files to output_dir root if nested
                    for file_path in cmapss_files:
                        dest = output_dir / file_path.name
                        if file_path != dest:
                            shutil.copy2(file_path, dest)
                            logger.info(f"Moved {file_path.name} to output_dir")
                    
                    # Cleanup ZIP and temp dirs
                    zip_path.unlink()
                    
                    # Verify all expected files
                    if all((output_dir / f).exists() for f in expected_files):
                        logger.info("C-MAPSS download complete!")
                        return
                    else:
                        missing = [f for f in expected_files if not (output_dir / f).exists()]
                        logger.warning(f"Download incomplete, missing files: {missing}")
                else:
                    logger.warning("No C-MAPSS files found in extracted archive")
            
            # Cleanup failed attempt
            if zip_path.exists():
                zip_path.unlink()
    
    # All sources failed
    error_msg = (
        "All download sources failed. Please manually download C-MAPSS dataset:\n"
        "1. Visit: https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6\n"
        "2. Or search: 'NASA C-MAPSS Turbofan Engine Degradation Simulation'\n"
        f"3. Extract all files to: {output_dir}\n"
        "4. Expected files: train_FD001.txt through RUL_FD004.txt (12 files total)"
    )
    logger.error(error_msg)
    raise RuntimeError(error_msg)
