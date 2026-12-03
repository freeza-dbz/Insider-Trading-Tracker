"""Data quality assessment and non-destructive preprocessing for SEC EDGAR filings."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd


def analyze_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-column missing-value counts, percentages, and data types."""
    total = len(df)
    missing_counts = df.isna().sum()
    return pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(df[c].dtype) for c in df.columns],
            "missing_count": [int(missing_counts[c]) for c in df.columns],
            "missing_pct": [round(float(missing_counts[c]) / total * 100, 4) if total else 0.0 for c in df.columns],
        }
    )


def detect_duplicates(df: pd.DataFrame) -> Dict[str, int]:
    """Check exact full-row duplicates and entity-date-form duplicates without deleting them."""
    exact_dups = int(df.duplicated().sum())
    entity_date_dups = (
        int(df.duplicated(subset=["CIK", "Date Filed"]).sum())
        if {"CIK", "Date Filed"}.issubset(df.columns)
        else 0
    )
    entity_date_form_dups = (
        int(df.duplicated(subset=["CIK", "Date Filed", "Form Type"]).sum())
        if {"CIK", "Date Filed", "Form Type"}.issubset(df.columns)
        else 0
    )
    return {
        "exact_row_duplicates": exact_dups,
        "same_cik_same_date_rows": entity_date_dups,
        "same_cik_date_form_rows": entity_date_form_dups,
    }


def inspect_categorical_columns(
    df: pd.DataFrame, columns: Optional[List[str]] = None, top_n: int = 10
) -> Dict[str, pd.DataFrame]:
    """Inspect unique cardinalities and top category frequencies."""
    if columns is None:
        columns = [
            c
            for c in df.columns
            if pd.api.types.is_string_dtype(df[c]) or pd.api.types.is_object_dtype(df[c]) or isinstance(df[c].dtype, pd.CategoricalDtype)
        ]

    summary: Dict[str, pd.DataFrame] = {}
    for col in columns:
        vc = df[col].value_counts(dropna=False).head(top_n)
        summary[col] = pd.DataFrame(
            {
                "value": vc.index.astype(str),
                "count": vc.values,
                "pct": np.round(vc.values / max(len(df), 1) * 100, 2),
            }
        )
    return summary


def validate_numerical_columns(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """Compute descriptive validation metrics for numerical columns."""
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()

    rows = []
    for col in columns:
        series = pd.to_numeric(df[col], errors="coerce")
        rows.append(
            {
                "column": col,
                "non_numeric_count": int(series.isna().sum() - df[col].isna().sum()),
                "min": float(series.min()) if series.notna().any() else np.nan,
                "median": float(series.median()) if series.notna().any() else np.nan,
                "mean": float(series.mean()) if series.notna().any() else np.nan,
                "max": float(series.max()) if series.notna().any() else np.nan,
                "std": float(series.std()) if series.notna().any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def analyze_outliers_iqr(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Identify IQR-based outliers without removing them (preserves anomaly signals)."""
    rows = []
    for col in columns:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask = (series < lower) | (series > upper)
        rows.append(
            {
                "column": col,
                "q1": round(q1, 4),
                "q3": round(q3, 4),
                "iqr": round(iqr, 4),
                "lower_fence": round(lower, 4),
                "upper_fence": round(upper, 4),
                "outlier_count": int(outlier_mask.sum()),
                "outlier_pct": round(float(outlier_mask.mean()) * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def clean_sec_filings(
    df: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Clean and standardize SEC EDGAR filing metadata without discarding anomalies.

    Transformations performed:
    - Strip leading/trailing whitespace on string columns.
    - Parse ``Date Filed`` as datetime64[ns] (``date_filed``) and keep ISO string.
    - Standardize ``CIK`` as clean string plus 10-digit zero-padded ``cik_padded``.
    - Validate ``xbrl data exists`` as integer flag ``xbrl_exists`` (0/1).
    - Parse ``accession_number`` and ``submitter_cik`` from ``Filename``.
    - Derive ``base_form`` and ``is_amended`` (True for ``/A`` amended filings).
    - Flag CIKs associated with multiple company names (``cik_multi_name_flag``).
    """
    cleaned = df.copy()

    for col in ["CIK", "Company Name", "Form Type", "Date Filed", "Filename"]:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype("string").str.strip()

    cleaned["date_filed"] = pd.to_datetime(cleaned["Date Filed"], format="%Y-%m-%d", errors="coerce")
    cleaned["cik_clean"] = cleaned["CIK"].str.replace(r"\D", "", regex=True)
    cleaned["cik_padded"] = cleaned["cik_clean"].str.zfill(10)
    cleaned["xbrl_exists"] = pd.to_numeric(cleaned["xbrl data exists"], errors="coerce").astype("Int64")

    # Extract accession number from EDGAR path: edgar/data/<cik>/<accession>.txt
    extracted = cleaned["Filename"].str.extract(r"edgar/data/(?P<path_cik>\d+)/(?P<accession>[^/]+)\.txt")
    cleaned["path_cik"] = extracted["path_cik"]
    cleaned["accession_number"] = extracted["accession"]

    cleaned["is_amended"] = cleaned["Form Type"].str.endswith("/A", na=False).astype(int)
    cleaned["is_transition"] = cleaned["Form Type"].str.endswith("T", na=False).astype(int)
    cleaned["base_form"] = cleaned["Form Type"].str.replace("/A", "", regex=False)

    # Detect CIKs mapped to >1 company name within the quarter (e.g., corporate rename)
    name_counts_per_cik = cleaned.groupby("cik_clean")["Company Name"].transform("nunique")
    cleaned["cik_multi_name_flag"] = (name_counts_per_cik > 1).astype(int)

    # Sort chronologically and by CIK for deterministic downstream calculations
    cleaned = cleaned.sort_values(["date_filed", "cik_clean", "accession_number"]).reset_index(drop=True)

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(out_path, index=False)

    return cleaned
