"""Shared pytest setup: put the repo root on sys.path and provide cached real-data loaders."""
import functools
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

HAVE_DATA = all((REPO / "Datasets" / f"Dataset {d}").is_dir() for d in (1, 2, 3, 4))
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="raw datasets not present")


@functools.lru_cache(maxsize=4)
def load(dataset):
    from defect_iv.io import load_dataset
    return load_dataset(dataset)


@pytest.fixture(scope="session")
def scans():
    """scans(d) -> cached list of Scan objects for dataset d."""
    return load
