"""Data loading utilities for SEC EDGAR corporate filings and market trade logs."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional, Union

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEC_PATH = PROJECT_ROOT / "data" / "raw" / "EdgarSample2023Q1.csv"
FALLBACK_SEC_PATH = PROJECT_ROOT / "data" / "EdgarSample2023Q1.csv"


def resolve_sec_filepath(filepath: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the SEC EDGAR CSV path, preferring data/raw/ with fallback to data/."""
    if filepath is not None:
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"SEC filing dataset not found at: {path}")
        return path

    if DEFAULT_SEC_PATH.exists():
        return DEFAULT_SEC_PATH
    if FALLBACK_SEC_PATH.exists():
        return FALLBACK_SEC_PATH
    raise FileNotFoundError(
        f"SEC filing dataset not found at {DEFAULT_SEC_PATH} or {FALLBACK_SEC_PATH}."
    )


def load_sec_filings(
    filepath: Optional[Union[str, Path]] = None,
    chunksize: Optional[int] = None,
    return_iterator: bool = False,
) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
    """Load SEC EDGAR filing index data from CSV with optional chunked reading.

    Parameters
    ----------
    filepath : str or Path, optional
        Path to the SEC EDGAR CSV file. Defaults to ``data/raw/EdgarSample2023Q1.csv``.
    chunksize : int, optional
        Number of rows per chunk for memory-efficient loading of large files.
    return_iterator : bool, default False
        When True and ``chunksize`` is provided, return the ``TextFileReader`` iterator
        instead of concatenating chunks into a single DataFrame.
    """
    path = resolve_sec_filepath(filepath)
    read_kwargs = {
        "dtype": {"CIK": "string", "Company Name": "string", "Form Type": "string", "Filename": "string"},
        "keep_default_na": True,
    }

    if chunksize is not None:
        reader = pd.read_csv(path, chunksize=chunksize, **read_kwargs)
        if return_iterator:
            return reader
        return pd.concat(reader, ignore_index=True)

    return pd.read_csv(path, **read_kwargs)


def load_trade_data(
    filepath: Union[str, Path],
    chunksize: Optional[int] = None,
    return_iterator: bool = False,
) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
    """Load financial market trade / HFT transaction logs from CSV.

    In Phase 1 (Option B), no market trade CSV was provided in ``data/``.
    This loader is ready for Phase 2 trade-log integration and supports
    chunked reading for high-frequency trade files.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Trade dataset not found at {path}. "
            "Market trade logs are scheduled for Phase 2 integration."
        )

    if chunksize is not None:
        reader = pd.read_csv(path, chunksize=chunksize)
        if return_iterator:
            return reader
        return pd.concat(reader, ignore_index=True)

    return pd.read_csv(path)


def summarize_dataset(df: pd.DataFrame, name: str = "Dataset", n_samples: int = 5) -> dict:
    """Return structured dimensions, column metadata, and sample records for a DataFrame."""
    col_info = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(df[c].dtype) for c in df.columns],
            "non_null": [int(df[c].notna().sum()) for c in df.columns],
            "missing": [int(df[c].isna().sum()) for c in df.columns],
            "unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
        }
    )
    memory_mb = float(df.memory_usage(deep=True).sum()) / (1024 * 1024)
    return {
        "name": name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "memory_mb": round(memory_mb, 4),
        "column_info": col_info,
        "sample_records": df.head(n_samples).copy(),
    }
