"""Streamlit Prototype Dashboard for Regulatory Filing Anomaly Surveillance."""

from __future__ import annotations

import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mpl_cache"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.models.anomaly_detector import load_model_artifact, train_and_score_isolation_forest
from src.preprocessing.cleaner import analyze_missing_values, detect_duplicates
from src.visualization.plots import (
    plot_anomaly_score_distribution,
    plot_daily_filing_activity,
    plot_entity_filing_distribution,
    plot_form_and_xbrl_distribution,
    plot_normal_vs_high_activity,
)

SCORED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "edgar_2023q1_scored.csv"
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "EdgarSample2023Q1.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "isolation_forest_sec_q1.joblib"


st.set_page_config(
    page_title="SEC EDGAR Regulatory Anomaly Surveillance (Phase 1)",
    layout="wide",
)


@st.cache_data
def load_processed_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date_filed"] = pd.to_datetime(df["date_filed"], errors="coerce")
    return df


@st.cache_data
def load_raw_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"CIK": "string"})


@st.cache_resource
def load_trained_artifact(path: Path) -> dict:
    return load_model_artifact(path)


def main() -> None:
    st.title("Regulatory Compliance Anomaly Surveillance — Prototype")
    # st.caption()

    if not SCORED_DATA_PATH.exists() or not MODEL_PATH.exists():
        st.error(
            "Processed dataset or trained model artifact not found. "
            "Run `python src/run_pipeline.py` or execute the notebooks first."
        )
        st.stop()

    raw_df = load_raw_data(RAW_DATA_PATH)
    scored_df = load_processed_data(SCORED_DATA_PATH)
    artifact = load_trained_artifact(MODEL_PATH)
    metadata = artifact["metadata"]

    # Sidebar controls
    st.sidebar.header("Model & Filter Controls")
    st.sidebar.info(
        f"Loaded Joblib Model:\n"
        f"- Algorithm: Isolation Forest\n"
        f"- Estimators: {metadata.get('n_estimators')}\n"
        f"- Saved Contamination: {metadata.get('contamination'):.2%}\n"
        f"- Random State: {metadata.get('random_state')}"
    )

    use_custom_contamination = st.sidebar.checkbox("Re-score with custom contamination", value=False)
    active_df = scored_df.copy()
    if use_custom_contamination:
        custom_contam = st.sidebar.slider("Contamination (flag rate)", min_value=0.01, max_value=0.20, value=0.05, step=0.01)
        active_df, _, active_summary = train_and_score_isolation_forest(
            active_df,
            feature_columns=metadata["feature_columns"],
            contamination=custom_contam,
            n_estimators=metadata.get("n_estimators", 200),
            random_state=metadata.get("random_state", 42),
        )
    else:
        total_n = len(active_df)
        anom_n = int(active_df["is_anomaly"].sum())
        active_summary = {
            "total_records": total_n,
            "anomaly_count": anom_n,
            "anomaly_percentage": round(anom_n / total_n * 100, 2) if total_n else 0.0,
        }

    # Interactive filters
    form_options = sorted(active_df["Form Type"].dropna().unique().tolist())
    selected_forms = st.sidebar.multiselect("Filter by Form Type", options=form_options, default=form_options)

    xbrl_filter = st.sidebar.selectbox("XBRL Attachment Status", options=["All", "Present (1)", "Missing (0)"])
    min_date = active_df["date_filed"].min().date()
    max_date = active_df["date_filed"].max().date()
    date_range = st.sidebar.date_input("Date Filed Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    company_query = st.sidebar.text_input("Search Company Name or CIK", value="").strip()
    show_only_flagged = st.sidebar.checkbox("Show only flagged anomalies in table", value=True)

    filtered_df = active_df[active_df["Form Type"].isin(selected_forms)].copy()
    if xbrl_filter == "Present (1)":
        filtered_df = filtered_df[filtered_df["xbrl_exists"] == 1]
    elif xbrl_filter == "Missing (0)":
        filtered_df = filtered_df[filtered_df["xbrl_exists"] == 0]

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        filtered_df = filtered_df[(filtered_df["date_filed"] >= start_d) & (filtered_df["date_filed"] <= end_d)]

    if company_query:
        mask = (
            filtered_df["Company Name"].astype(str).str.contains(company_query, case=False, na=False)
            | filtered_df["cik_clean"].astype(str).str.contains(company_query, case=False, na=False)
        )
        filtered_df = filtered_df[mask]

    # 1. Project Overview
    st.header("1. Project Overview")
    st.markdown(
        """
        This prototype demonstrates an unsupervised **Isolation Forest** surveillance pipeline applied to
        real **SEC EDGAR Q1 2023 corporate filing metadata**.

        - **Compliance Disclaimer:** Flagged records represent **statistical outliers / potential risk indicators**
          (e.g., unusual filing bursts per CIK, repeated `/A` amendments, missing XBRL tags, or atypical filing timing)
          requiring analyst review—**not** confirmed insider trading or regulatory violations.
        - **Phase 1 Scope Note:** Market trade logs (prices, volumes, intraday ticks) were not present in the supplied
          dataset and are scheduled for Phase 2 linkage via `CIK`-to-`Ticker` mapping.
        """
    )

    # 2. Dataset Information
    st.header("2. Dataset Information")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Filings Analyzed", f"{active_summary['total_records']:,}")
    col2.metric("Unique Entities (CIK)", f"{active_df['cik_clean'].nunique():,}")
    col3.metric("Total Potential Anomalies", f"{active_summary['anomaly_count']:,}")
    col4.metric("Anomaly Percentage", f"{active_summary['anomaly_percentage']:.2f}%")

    # 3. Data Quality Summary
    st.header("3. Data Quality Summary")
    dq_col1, dq_col2 = st.columns([2, 1])
    with dq_col1:
        st.subheader("Missing Values (Raw Input)")
        st.dataframe(analyze_missing_values(raw_df), width="stretch", hide_index=True)
    with dq_col2:
        st.subheader("Duplicate & Entity Checks")
        dups = detect_duplicates(raw_df)
        st.write(f"- Exact full-row duplicates: **{dups['exact_row_duplicates']}**")
        st.write(f"- Same CIK + Date rows: **{dups['same_cik_same_date_rows']}**")
        st.write(f"- Same CIK + Date + Form rows: **{dups['same_cik_date_form_rows']}**")
        multi_name_ciks = active_df[active_df["cik_multi_name_flag"] == 1]["cik_clean"].nunique()
        st.write(f"- CIKs with >1 Company Name: **{multi_name_ciks}** (preserved, flagged)")

    # 4. Filing Activity Analysis (Adapted to Available SEC Dataset)
    st.header("4. Filing & Disclosure Activity Analysis")
    if filtered_df.empty:
        st.warning("No filings match the selected sidebar filters. Adjust filters to inspect activity charts and records.")
    else:
        tab1, tab2, tab3, tab4 = st.tabs(
            ["Daily Activity", "Entity Filing Distribution", "Form & XBRL Breakdown", "Normal vs. High Activity"]
        )
        with tab1:
            fig = plot_daily_filing_activity(filtered_df)
            st.pyplot(fig)
            plt.close(fig)
        with tab2:
            fig = plot_entity_filing_distribution(filtered_df)
            st.pyplot(fig)
            plt.close(fig)
        with tab3:
            fig = plot_form_and_xbrl_distribution(filtered_df)
            st.pyplot(fig)
            plt.close(fig)
        with tab4:
            fig = plot_normal_vs_high_activity(filtered_df)
            st.pyplot(fig)
            plt.close(fig)

    # 5. Anomaly Detection Results
    st.header("5. Anomaly Detection Results (Isolation Forest)")
    res_col1, res_col2 = st.columns([2, 1])
    with res_col1:
        fig = plot_anomaly_score_distribution(filtered_df)
        st.pyplot(fig)
        plt.close(fig)
    with res_col2:
        st.subheader("Filtered Subset Summary")
        filt_total = len(filtered_df)
        filt_anom = int(filtered_df["is_anomaly"].sum())
        filt_pct = round(filt_anom / filt_total * 100, 2) if filt_total else 0.0
        st.metric("Filtered Filings", f"{filt_total:,}")
        st.metric("Flagged in Selection", f"{filt_anom:,}")
        st.metric("Flagged Share in Selection", f"{filt_pct:.2f}%")

        st.markdown("**Feature Drivers (Mean: Flagged vs. Normal)**")
        driver_cols = [
            "entity_filing_count_q1",
            "entity_same_day_filings",
            "is_amended",
            "xbrl_missing_flag",
            "is_friday_filing",
        ]
        if filt_anom > 0 and (filt_total - filt_anom) > 0:
            comp = filtered_df.groupby("is_anomaly")[driver_cols].mean().T
            comp.columns = ["Normal (0)", "Flagged (1)"]
            st.dataframe(comp.round(3), width="stretch")

    # 6. Suspicious / Flagged Records Table
    st.header("6. Flagged Filings for Compliance Review")
    table_df = filtered_df[filtered_df["is_anomaly"] == 1] if show_only_flagged else filtered_df
    display_cols = [
        "cik_clean",
        "Company Name",
        "Form Type",
        "Date Filed",
        "xbrl_exists",
        "entity_filing_count_q1",
        "entity_same_day_filings",
        "entity_amendment_ratio",
        "is_friday_filing",
        "anomaly_risk_score",
        "is_anomaly",
        "Filename",
    ]
    table_df = table_df[display_cols].sort_values("anomaly_risk_score", ascending=False)
    st.dataframe(table_df, width="stretch", hide_index=True)

    csv_bytes = table_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Flagged Filings (CSV)",
        data=csv_bytes,
        file_name="sec_edgar_q1_2023_flagged_filings.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
