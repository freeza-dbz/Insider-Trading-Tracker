"""Reusable Matplotlib and Seaborn plotting functions for Phase 1 EDA and anomaly evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")

XBRL_PALETTE = {
    "XBRL Present (1)": "#2e8b57",
    "XBRL Missing (0)": "#c44e52",
}


def _maybe_save(fig: plt.Figure, save_path: Optional[Union[str, Path]]) -> plt.Figure:
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig


def _empty_figure(
    title: str,
    message: str = "No records match the current selection.",
    figsize: tuple[float, float] = (9.0, 4.2),
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=figsize)
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=11, color="#555555", transform=ax.transAxes)
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    return _maybe_save(fig, save_path)


def plot_entity_filing_distribution(
    df: pd.DataFrame, save_path: Optional[Union[str, Path]] = None
) -> plt.Figure:
    """Plot distribution of Q1 2023 filing counts per entity (CIK)."""
    title = "Distribution of Q1 2023 Filings per Entity (CIK) — Log Scale"
    if df.empty:
        return _empty_figure(title, figsize=(9, 4.8), save_path=save_path)

    entity_counts = df.groupby("cik_clean")["accession_number"].count()
    vc = entity_counts.value_counts().sort_index()
    if vc.empty:
        return _empty_figure(title, figsize=(9, 4.8), save_path=save_path)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(vc.index.astype(str), vc.values, color="#2b5c8f", edgecolor="white")
    if (vc.values > 0).all() and len(vc) > 1:
        ax.set_yscale("log")
        ax.set_ylabel("Number of Unique Entities (Log Scale)")
    else:
        ax.set_ylabel("Number of Unique Entities")
    ax.set_title(title, fontsize=13, pad=10)
    ax.set_xlabel("Number of Filings Submitted in Q1 2023")
    for idx, val in enumerate(vc.values):
        ax.text(idx, val * 1.05, str(val), ha="center", va="bottom", fontsize=8)
    plt.xticks(rotation=0)
    fig.tight_layout()
    return _maybe_save(fig, save_path)


def plot_form_and_xbrl_distribution(
    df: pd.DataFrame, save_path: Optional[Union[str, Path]] = None
) -> plt.Figure:
    """Plot SEC Form Type frequencies and XBRL attachment coverage."""
    if df.empty:
        return _empty_figure("SEC Form Type & XBRL Coverage", figsize=(12, 4.6), save_path=save_path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    form_counts = df["Form Type"].value_counts()
    sns.barplot(x=form_counts.index, y=form_counts.values, ax=axes[0], color="#3274a1")
    axes[0].set_title("SEC Form Type Distribution (Q1 2023)", fontsize=12)
    axes[0].set_xlabel("Form Type")
    axes[0].set_ylabel("Filing Count")
    for p in axes[0].patches:
        axes[0].annotate(
            f"{int(p.get_height()):,}",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    xbrl_counts = df["xbrl_exists"].map({1: "XBRL Present (1)", 0: "XBRL Missing (0)"}).value_counts()
    sns.barplot(
        x=xbrl_counts.index,
        y=xbrl_counts.values,
        ax=axes[1],
        palette=XBRL_PALETTE,
        hue=xbrl_counts.index,
        legend=False,
    )
    axes[1].set_title("Structured XBRL Availability Across Filings", fontsize=12)
    axes[1].set_xlabel("XBRL Status")
    axes[1].set_ylabel("Filing Count")
    for p in axes[1].patches:
        axes[1].annotate(
            f"{int(p.get_height()):,}",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    return _maybe_save(fig, save_path)


def plot_daily_filing_activity(
    df: pd.DataFrame, save_path: Optional[Union[str, Path]] = None
) -> plt.Figure:
    """Plot daily SEC filing volume over Q1 2023 with 5-day rolling baseline."""
    title = "Daily SEC EDGAR Filing Activity Over Time (Q1 2023)"
    if df.empty:
        return _empty_figure(title, figsize=(11, 4.8), save_path=save_path)

    daily = df.groupby("date_filed")["accession_number"].count().sort_index()
    rolling = daily.rolling(window=5, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(daily.index, daily.values, marker="o", markersize=4, linewidth=1.6, label="Daily Filings", color="#1f77b4")
    ax.plot(rolling.index, rolling.values, linestyle="--", linewidth=2, label="5-Day Rolling Mean", color="#d62728")
    ax.set_title(title, fontsize=13, pad=10)
    ax.set_xlabel("Date Filed")
    ax.set_ylabel("Number of Filings")
    ax.legend()
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    return _maybe_save(fig, save_path)


def plot_weekday_frequency(
    df: pd.DataFrame, save_path: Optional[Union[str, Path]] = None
) -> plt.Figure:
    """Plot filing frequency by day of week (Monday-Friday)."""
    title = "Filing Frequency by Day of Week (Friday Highlighted)"
    if df.empty:
        return _empty_figure(title, figsize=(8, 4.4), save_path=save_path)

    day_names = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
    counts = pd.to_datetime(df["date_filed"]).dt.dayofweek.value_counts().sort_index()
    if counts.empty:
        return _empty_figure(title, figsize=(8, 4.4), save_path=save_path)

    labels = [day_names.get(int(i), str(i)) for i in counts.index]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    colors = ["#c44e52" if lbl == "Fri" else "#4c72b0" for lbl in labels]
    ax.bar(labels, counts.values, color=colors)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Total Filings")
    offset = max(0.5, float(counts.values.max()) * 0.02)
    for idx, val in enumerate(counts.values):
        ax.text(idx, val + offset, f"{val:,}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, float(counts.values.max()) * 1.12)
    fig.tight_layout()
    return _maybe_save(fig, save_path)


def plot_missing_values(
    df: pd.DataFrame, title: str = "Missing Value Completeness Check", save_path: Optional[Union[str, Path]] = None
) -> plt.Figure:
    """Visualize per-column missing-value counts and percentages."""
    if df.empty:
        return _empty_figure(title, figsize=(9, 4.0), save_path=save_path)

    missing_pct = (df.isna().mean() * 100).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, max(3.8, 0.32 * len(missing_pct))))
    ax.barh(missing_pct.index, missing_pct.values, color="#dd8452")
    ax.set_xlim(0, max(5.0, float(missing_pct.max()) * 1.15))
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Missing Values (%)")
    ax.set_ylabel("Column")
    for idx, val in enumerate(missing_pct.values):
        ax.text(val + 0.1, idx, f"{val:.2f}%", va="center", fontsize=8)
    fig.tight_layout()
    return _maybe_save(fig, save_path)


def plot_correlation_heatmap(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot Pearson correlation heatmap across numerical engineered features."""
    title = "Correlation Heatmap of Engineered SEC Filing Features"
    if df.empty:
        return _empty_figure(title, figsize=(11, 5.0), save_path=save_path)

    num_df = df[columns] if columns is not None else df.select_dtypes(include=[np.number])
    non_const = [c for c in num_df.columns if num_df[c].nunique(dropna=True) > 1]
    if len(non_const) < 2:
        return _empty_figure(title, message="Insufficient non-constant numeric columns for correlation.", figsize=(11, 5.0), save_path=save_path)

    corr = num_df[non_const].corr()
    fig, ax = plt.subplots(figsize=(11, 8.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5, ax=ax, annot_kws={"size": 7.5})
    ax.set_title(title, fontsize=13, pad=12)
    fig.tight_layout()
    return _maybe_save(fig, save_path)


def plot_normal_vs_high_activity(
    df: pd.DataFrame, save_path: Optional[Union[str, Path]] = None
) -> plt.Figure:
    """Compare single-filing entities against multi-filing (high-activity) entities."""
    title = "Normal vs. High-Activity Entities: Regulatory Risk Indicators"
    if df.empty:
        return _empty_figure(title, figsize=(9.5, 4.8), save_path=save_path)

    df_plot = df.copy()
    df_plot["activity_tier"] = np.where(
        df_plot["entity_filing_count_q1"] >= 3,
        "High Activity (>=3 Q1 Filings)",
        "Normal Activity (1-2 Q1 Filings)",
    )
    summary = (
        df_plot.groupby("activity_tier")[["is_amended", "xbrl_missing_flag", "is_friday_filing"]]
        .mean()
        .mul(100)
        .reset_index()
        .melt(id_vars="activity_tier", var_name="metric", value_name="percentage")
    )
    metric_labels = {
        "is_amended": "Amended (/A) Rate (%)",
        "xbrl_missing_flag": "Missing XBRL Rate (%)",
        "is_friday_filing": "Friday Filing Rate (%)",
    }
    summary["metric"] = summary["metric"].map(metric_labels)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sns.barplot(data=summary, x="metric", y="percentage", hue="activity_tier", ax=ax)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Indicator")
    ax.set_ylabel("Share of Filings (%)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(title="Entity Filing Tier")
    fig.tight_layout()
    return _maybe_save(fig, save_path)


def plot_anomaly_score_distribution(
    df: pd.DataFrame, save_path: Optional[Union[str, Path]] = None
) -> plt.Figure:
    """Plot Isolation Forest anomaly risk score distribution with flagged threshold."""
    title = "Isolation Forest Anomaly Risk Score Distribution"
    if df.empty:
        return _empty_figure(title, figsize=(9.5, 4.8), save_path=save_path)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    normal = df[df["is_anomaly"] == 0]["anomaly_risk_score"]
    flagged = df[df["is_anomaly"] == 1]["anomaly_risk_score"]

    if len(normal) > 0:
        ax.hist(normal, bins=min(40, max(5, len(normal))), alpha=0.75, label=f"Normal ({len(normal):,})", color="#4c72b0")
    if len(flagged) > 0:
        ax.hist(flagged, bins=min(25, max(5, len(flagged))), alpha=0.85, label=f"Potential Anomaly ({len(flagged):,})", color="#c44e52")
        threshold = float(flagged.min())
        ax.axvline(threshold, color="#8b0000", linestyle="--", linewidth=1.6, label=f"Flag Threshold ({threshold:.4f})")

    ax.set_title(title, fontsize=13, pad=10)
    ax.set_xlabel("Anomaly Risk Score (-decision_function; Higher = More Unusual)")
    ax.set_ylabel("Number of Filings")
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    fig.tight_layout()
    return _maybe_save(fig, save_path)
