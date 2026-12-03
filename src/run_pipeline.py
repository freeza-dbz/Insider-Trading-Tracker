"""End-to-end Phase 1 pipeline runner for SEC EDGAR Q1 2023 anomaly detection."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mpl_cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.data_loader import load_sec_filings, summarize_dataset
from src.features.feature_engineering import MODEL_FEATURE_COLUMNS, engineer_sec_features
from src.models.anomaly_detector import save_model_artifact, train_and_score_isolation_forest
from src.preprocessing.cleaner import (
    analyze_missing_values,
    analyze_outliers_iqr,
    clean_sec_filings,
    detect_duplicates,
)
from src.visualization.plots import (
    plot_anomaly_score_distribution,
    plot_correlation_heatmap,
    plot_daily_filing_activity,
    plot_entity_filing_distribution,
    plot_form_and_xbrl_distribution,
    plot_missing_values,
    plot_normal_vs_high_activity,
    plot_weekday_frequency,
)


def run_phase1_pipeline(contamination: float = 0.05, random_state: int = 42) -> dict:
    """Execute loading, cleaning, feature engineering, EDA plotting, and Isolation Forest scoring."""
    raw_df = load_sec_filings()
    raw_summary = summarize_dataset(raw_df, name="EdgarSample2023Q1")
    missing_raw = analyze_missing_values(raw_df)
    dup_summary = detect_duplicates(raw_df)

    cleaned_path = PROJECT_ROOT / "data" / "processed" / "edgar_2023q1_cleaned.csv"
    cleaned_df = clean_sec_filings(raw_df, save_path=cleaned_path)

    features_path = PROJECT_ROOT / "data" / "processed" / "edgar_2023q1_features.csv"
    features_df = engineer_sec_features(cleaned_df, save_path=features_path)

    outlier_summary = analyze_outliers_iqr(
        features_df,
        ["entity_filing_count_q1", "entity_same_day_filings", "daily_market_filing_count", "days_since_prev_filing"],
    )

    scored_df, pipeline, model_summary = train_and_score_isolation_forest(
        features_df,
        feature_columns=MODEL_FEATURE_COLUMNS,
        contamination=contamination,
        random_state=random_state,
    )
    scored_path = PROJECT_ROOT / "data" / "processed" / "edgar_2023q1_scored.csv"
    scored_df.to_csv(scored_path, index=False)

    model_path = PROJECT_ROOT / "models" / "isolation_forest_sec_q1.joblib"
    save_model_artifact(pipeline, model_summary, model_path)

    fig_dir = PROJECT_ROOT / "reports" / "figures"
    plot_entity_filing_distribution(scored_df, save_path=fig_dir / "01_entity_filing_distribution.png")
    plot_form_and_xbrl_distribution(scored_df, save_path=fig_dir / "02_form_and_xbrl_distribution.png")
    plot_daily_filing_activity(scored_df, save_path=fig_dir / "03_daily_filing_activity.png")
    plot_weekday_frequency(scored_df, save_path=fig_dir / "04_weekday_frequency.png")
    plot_missing_values(features_df, title="Missing Value Check (Engineered Features)", save_path=fig_dir / "05_missing_values.png")
    plot_correlation_heatmap(scored_df, columns=MODEL_FEATURE_COLUMNS, save_path=fig_dir / "06_correlation_heatmap.png")
    plot_normal_vs_high_activity(scored_df, save_path=fig_dir / "07_normal_vs_high_activity.png")
    plot_anomaly_score_distribution(scored_df, save_path=fig_dir / "08_anomaly_score_distribution.png")
    plt.close("all")

    return {
        "raw_rows": raw_summary["rows"],
        "raw_cols": raw_summary["columns"],
        "missing_raw": missing_raw,
        "dup_summary": dup_summary,
        "outlier_summary": outlier_summary,
        "model_summary": model_summary,
        "cleaned_path": str(cleaned_path),
        "features_path": str(features_path),
        "scored_path": str(scored_path),
        "model_path": str(model_path),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 1 SEC EDGAR anomaly detection pipeline.")
    parser.add_argument("--contamination", type=float, default=0.05, help="Isolation Forest contamination fraction.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    result = run_phase1_pipeline(contamination=args.contamination, random_state=args.random_state)
    print("Phase 1 Pipeline Completed Successfully")
    print(f"Raw records: {result['raw_rows']} x {result['raw_cols']}")
    print(f"Duplicates: {result['dup_summary']}")
    print(f"Model summary: {result['model_summary']}")
    print(f"Saved model: {result['model_path']}")
    print(f"Saved scored data: {result['scored_path']}")
