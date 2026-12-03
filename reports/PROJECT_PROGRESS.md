# Project Progress Report (`reports/PROJECT_PROGRESS.md`)

**Project Title:** Identify Insider Trading Anomalies in Market Trades for Regulatory Compliance  
**Report Date:** 2026-12-02  
**Current Phase:** Phase 1 Complete (SEC EDGAR Filing Index Scope — Option B)

---

## 1. Completed Tasks

1. **Workspace & Dataset Inspection ([DATASET_ANALYSIS.md](file:///D:/Anmol/Project/ML_Lab/DATASET_ANALYSIS.md)):**
   - Inspected `data/EdgarSample2023Q1.csv` (`7,142` rows × `6` columns) and `data/sec-edgar-10-x-10-q-etc-data-q1-2023-w-xbrl.zip` (verified byte-for-byte identical via SHA-256).
   - Identified exact schema, missing values (`0`), exact duplicate rows (`0`), date range (`2023-01-03` to `2023-03-31`), and dataset limitations.
2. **Modular Project Architecture & Environment:**
   - Built structured folders (`data/raw/`, `data/processed/`, `notebooks/`, `src/`, `models/`, `reports/`, `dashboard/`), preserving original raw files untouched.
   - Created `requirements.txt` and isolated `.venv` environment with Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, Jupyter, and Streamlit.
3. **Reusable Data Loading & Preprocessing ([data_loader.py](file:///D:/Anmol/Project/ML_Lab/src/data/data_loader.py), [cleaner.py](file:///D:/Anmol/Project/ML_Lab/src/preprocessing/cleaner.py)):**
   - Implemented SEC CSV loader with optional `chunksize` streaming and a Phase-2-ready `load_trade_data()` stub.
   - Implemented missing-value audit, exact/entity-date duplicate diagnostics, categorical/numerical validation, IQR outlier diagnostics (retaining outliers rather than discarding them), and cleaned output saved to `data/processed/edgar_2023q1_cleaned.csv`.
4. **Exploratory Data Analysis & Feature Engineering ([plots.py](file:///D:/Anmol/Project/ML_Lab/src/visualization/plots.py), [feature_engineering.py](file:///D:/Anmol/Project/ML_Lab/src/features/feature_engineering.py)):**
   - Engineered 18 quantitative/temporal/disclosure features documented in [FEATURE_DOCUMENTATION.md](file:///D:/Anmol/Project/ML_Lab/reports/FEATURE_DOCUMENTATION.md).
   - Generated 8 labeled figures saved under `reports/figures/`.
5. **Unsupervised Baseline Model ([anomaly_detector.py](file:///D:/Anmol/Project/ML_Lab/src/models/anomaly_detector.py)):**
   - Built reproducible `SimpleImputer(median) → StandardScaler → IsolationForest(n_estimators=200, random_state=42)` pipeline with configurable `contamination`.
   - Trained on `7,142` filings (`contamination=0.05`) and saved model bundle to `models/isolation_forest_sec_q1.joblib` and scored dataset to `data/processed/edgar_2023q1_scored.csv`.
6. **Executable Jupyter Notebooks (`notebooks/`):**
   - Created and executed `01_dataset_exploration.ipynb`, `02_data_preprocessing.ipynb`, `03_exploratory_data_analysis.ipynb`, and `04_initial_anomaly_detection.ipynb` end-to-end via `jupyter nbconvert --execute`.
7. **Interactive Streamlit Prototype ([app.py](file:///D:/Anmol/Project/ML_Lab/dashboard/app.py)):**
   - Built multi-section compliance surveillance dashboard backed by real processed CSV data and the persisted Joblib model, supporting interactive filters, live re-scoring by contamination rate, and CSV export.

---

## 2. Initial Empirical Findings

- **Dataset Completeness & Entity Cardinality:** `0` missing values and `0` exact duplicate rows in raw input; `6,662` unique CIKs across `6,663` unique Company Names (`CIK 1673504` appeared under two entity names in Q1 2023).
- **Daily & Weekly Filing Cadence:** Daily filings ranged from `5` to `699` (mean `115.19`), peaking near statutory `10-K` deadlines in late February/March; Friday had the highest weekday count (`1,996` filings, `27.95%`).
- **Isolation Forest Results (`contamination=0.05`):**
  - Total records analyzed: **7,142**
  - Flagged potential anomalies: **358** (**5.01%**)
  - Normal vs. Flagged mean comparison:
    - Mean Q1 filings per entity: **1.077** (normal) vs. **6.779** (flagged)
    - Mean same-day filings per entity: **1.007** (normal) vs. **5.006** (flagged)
    - Amended (`/A`) filing share: **1.3%** (normal) vs. **51.1%** (flagged)
    - Missing XBRL share: **12.0%** (normal) vs. **27.4%** (flagged)
    - Friday filing share: **26.8%** (normal) vs. **50.6%** (flagged)
  - Example high-risk flagged records include repeated same-day `10-Q/A` filings (`CIK 1874495`, `9` Q1 filings, risk score `0.152946`) and high-burst `10-K` securitization filings lacking XBRL (`CIK 1383094`, `26` same-day filings on `2023-03-31`, risk score `0.141798`).

---

## 3. Problems Encountered & Resolutions

1. **Missing Market Trade Dataset in Initial Workspace:**
   - *Issue:* Only SEC EDGAR Q1 2023 `10-K`/`10-Q` index metadata was provided; no Kaggle market trade or HFT tick logs were present.
   - *Resolution:* Confirmed Option B scope with the user, documented the gap transparently in `DATASET_ANALYSIS.md`, and built Phase 1 strictly on observed SEC columns without fabricating trade records.
2. **Windows Multiprocessing & Matplotlib Cache Warnings:**
   - *Issue:* `n_jobs=-1` in `IsolationForest` and default user-profile matplotlib cache paths caused slow/blocked startup in restricted environments.
   - *Resolution:* Configured `n_jobs=1` (completes 7,142 rows in <1 second cleanly) and set `MPLCONFIGDIR` inside the workspace `.mpl_cache` directory.

---

## 4. Next Development Milestones (Phase 2+)

1. **Acquire & Link Real Market Trade Data:** Add Kaggle equity/HFT trade logs covering Q1 2023 and link them to `CIK` via SEC `company_tickers.json`.
2. **Trade-Level & Event-Window Features:** Compute abnormal trading volume ratios, intraday/daily return volatility, trade frequency bursts, and pre-disclosure event-window proximity (`trade_date - Date Filed`).
3. **Expand SEC Disclosures:** Incorporate Form 4 (insider buy/sell filings) and Form 8-K (material corporate events) alongside `10-K`/`10-Q`.
4. **Model Comparison & Evaluation:** Benchmark Isolation Forest against Local Outlier Factor (LOF) / One-Class SVM and evaluate precision on documented historical regulatory enforcement case studies.
