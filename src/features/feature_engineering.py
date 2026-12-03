"""Feature engineering grounded strictly in observed SEC EDGAR Q1 2023 columns."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import pandas as pd

MODEL_FEATURE_COLUMNS: List[str] = [
    "entity_filing_count_q1",
    "entity_same_day_filings",
    "entity_amendment_count",
    "entity_amendment_ratio",
    "entity_filing_intensity_ratio",
    "is_amended",
    "is_annual_form",
    "is_transition",
    "xbrl_missing_flag",
    "cik_multi_name_flag",
    "cik_path_mismatch_flag",
    "daily_market_filing_count",
    "daily_filing_zscore",
    "entity_share_of_day_filings",
    "filing_day_of_week",
    "is_friday_filing",
    "day_of_quarter",
    "days_since_prev_filing",
]


def engineer_sec_features(
    cleaned_df: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Compute filing-frequency, amendment, XBRL, and temporal features per filing record.

    All features are derived deterministically from the actual columns present in
    ``EdgarSample2023Q1.csv`` without fabricating market trade fields.
    """
    df = cleaned_df.copy()
    df["date_filed"] = pd.to_datetime(df["date_filed"], errors="coerce")
    df = df.sort_values(["cik_clean", "date_filed", "accession_number"]).reset_index(drop=True)

    # 1. Entity-level filing volume and amendment behavior across Q1 2023
    df["entity_filing_count_q1"] = df.groupby("cik_clean")["accession_number"].transform("count").astype(int)
    df["entity_same_day_filings"] = (
        df.groupby(["cik_clean", "date_filed"])["accession_number"].transform("count").astype(int)
    )
    df["entity_amendment_count"] = df.groupby("cik_clean")["is_amended"].transform("sum").astype(int)
    df["entity_amendment_ratio"] = np.where(
        df["entity_filing_count_q1"] > 0,
        df["entity_amendment_count"] / df["entity_filing_count_q1"],
        0.0,
    )

    mean_entity_filings = float(df.groupby("cik_clean")["accession_number"].count().mean())
    df["entity_filing_intensity_ratio"] = (
        df["entity_filing_count_q1"] / mean_entity_filings if mean_entity_filings > 0 else 1.0
    )

    # 2. Form and disclosure quality indicators
    df["is_annual_form"] = df["base_form"].isin(["10-K", "10-KT"]).astype(int)
    df["xbrl_missing_flag"] = (df["xbrl_exists"].fillna(0).astype(int) == 0).astype(int)

    # Compare entity CIK against submitter CIK encoded in Filename path
    df["cik_path_mismatch_flag"] = (
        df["cik_clean"].astype(str).str.lstrip("0")
        != df["path_cik"].fillna("").astype(str).str.lstrip("0")
    ).astype(int)

    # 3. Market-wide daily filing volume & z-score relative to Q1 baseline
    df["daily_market_filing_count"] = (
        df.groupby("date_filed")["accession_number"].transform("count").astype(int)
    )
    daily_counts = df.groupby("date_filed")["accession_number"].count()
    daily_mean = float(daily_counts.mean())
    daily_std = float(daily_counts.std(ddof=1)) if len(daily_counts) > 1 else 0.0
    df["daily_filing_zscore"] = (
        (df["daily_market_filing_count"] - daily_mean) / daily_std if daily_std > 0 else 0.0
    )
    df["entity_share_of_day_filings"] = np.where(
        df["daily_market_filing_count"] > 0,
        df["entity_same_day_filings"] / df["daily_market_filing_count"],
        0.0,
    )

    # 4. Temporal features
    df["filing_day_of_week"] = df["date_filed"].dt.dayofweek.astype(int)
    df["is_friday_filing"] = (df["filing_day_of_week"] == 4).astype(int)
    quarter_start = pd.Timestamp("2023-01-01")
    df["day_of_quarter"] = (df["date_filed"] - quarter_start).dt.days.astype(int)

    # Calendar gap between consecutive filings of the same CIK in Q1 2023
    # Remains NaN on an entity's first filing in the quarter (handled transparently by imputer)
    df["days_since_prev_filing"] = df.groupby("cik_clean")["date_filed"].diff().dt.days.astype(float)
    df["has_prior_q1_filing"] = df["days_since_prev_filing"].notna().astype(int)

    # Restore chronological order for display and downstream reporting
    df = df.sort_values(["date_filed", "cik_clean", "accession_number"]).reset_index(drop=True)

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    return df
