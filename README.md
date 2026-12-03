# Insider Trading & Regulatory Filing Anomaly Detection (Phase 1 Prototype)

**Academic Project Title:** *Identify Insider Trading Anomalies in Market Trades for Regulatory Compliance*  
**Current Milestone:** Phase 1 — Modular Pipeline, Unsupervised Baseline Model, Executed Notebooks & Streamlit Prototype

---

## 1. Project Introduction & Problem Statement

Financial regulators and compliance teams monitor corporate disclosures and market activity to identify irregular patterns that may warrant further investigation. While insider trading surveillance ultimately correlates corporate disclosures (SEC EDGAR filings) with high-frequency market trade logs, building a trustworthy ML surveillance system requires incremental validation on real, inspected datasets.

### Phase 1 Data Scope (Option B)
Inspection of the provided `data/` directory (`EdgarSample2023Q1.csv` and `sec-edgar-10-x-10-q-etc-data-q1-2023-w-xbrl.zip`) revealed **7,142 SEC EDGAR Q1 2023 filing index records** (`2023-01-03` to `2023-03-31`) and **no market trade/HFT log file**. Per strict academic integrity rules (no fabricated columns or synthetic trade records), Phase 1 implements the complete end-to-end unsupervised anomaly detection pipeline on the real SEC EDGAR filing metadata—identifying statistical filing anomalies such as unusual filing bursts per CIK, repeated `/A` amendments, missing XBRL tags, and atypical filing timing—while keeping market trade data loaders ready for Phase 2 integration.

> **Important Compliance Disclaimer:** Anomaly predictions from this system represent **potential statistical risk indicators** for human compliance analysts—not confirmed insider trading or regulatory violations.

---

## 2. Objectives

### Phase 1 Implemented Objectives
1. Inspect and document raw SEC EDGAR dataset quality, schema, and limitations (`DATASET_ANALYSIS.md`).
2. Build modular Python components for data loading (with chunking support), non-destructive preprocessing, EDA plotting, feature engineering, and Isolation Forest modeling.
3. Train and persist a reproducible unsupervised **Isolation Forest** pipeline using `joblib`.
4. Provide four executable Jupyter notebooks covering exploration, preprocessing, EDA, and modeling.
5. Deliver an interactive **Streamlit** prototype dashboard backed by real processed data and the trained model.

### Future Phase 2+ Objectives
- Integrate real financial market trade / HFT logs linked via `CIK`-to-`Ticker` mapping.
- Analyze abnormal trading volume, price movements, and pre-disclosure event windows (`trade_date - Date Filed`).
- Incorporate SEC Form 4 / 8-K disclosures and filing text NLP in later phases.

---

## 3. Technology Stack

- **Python 3** (tested on Python 3.14.5 via `.venv`)
- **Pandas & NumPy** — data loading, cleaning, and feature computation
- **Matplotlib & Seaborn** — exploratory visualizations and anomaly plots
- **Scikit-learn** — `SimpleImputer`, `StandardScaler`, `IsolationForest` pipeline
- **Joblib** — model persistence (`models/isolation_forest_sec_q1.joblib`)
- **Jupyter Notebook / nbconvert** — reproducible analysis notebooks
- **Streamlit** — interactive regulatory compliance dashboard

---

## 4. Project Structure

```text
ML_Lab/
├── data/
│   ├── EdgarSample2023Q1.csv                                # Original raw file (unchanged)
│   ├── sec-edgar-10-x-10-q-etc-data-q1-2023-w-xbrl.zip      # Original raw archive (unchanged)
│   ├── raw/
│   │   └── EdgarSample2023Q1.csv                            # Working raw copy
│   └── processed/
│       ├── edgar_2023q1_cleaned.csv                         # Standardized filings
│       ├── edgar_2023q1_features.csv                        # Engineered feature matrix
│       └── edgar_2023q1_scored.csv                          # Model predictions & risk scores
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   └── 04_initial_anomaly_detection.ipynb
├── src/
│   ├── data/data_loader.py
│   ├── preprocessing/cleaner.py
│   ├── features/feature_engineering.py
│   ├── models/anomaly_detector.py
│   ├── visualization/plots.py
│   └── run_pipeline.py
├── models/
│   └── isolation_forest_sec_q1.joblib
├── reports/
│   ├── figures/
│   ├── FEATURE_DOCUMENTATION.md
│   └── PROJECT_PROGRESS.md
├── dashboard/
│   └── app.py
├── requirements.txt
├── DATASET_ANALYSIS.md
└── README.md
```

---

## 5. Installation Instructions

From the project root (`D:\Anmol\Project\ML_Lab`):

```powershell
# Create and activate virtual environment (if not already present)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

---

## 6. Execution Instructions

### Option 1: Run the End-to-End Python Pipeline
```powershell
.\.venv\Scripts\python.exe src\run_pipeline.py --contamination 0.05 --random-state 42
```

### Option 2: Execute the Jupyter Notebooks
```powershell
.\.venv\Scripts\python.exe -m notebook
```
*(Avoid calling `jupyter.exe notebook` without activating `.venv`, as `jupyter.exe` may pick up a global Anaconda `jupyter-notebook` on `PATH`.)*
Run `01_dataset_exploration.ipynb` → `02_data_preprocessing.ipynb` → `03_exploratory_data_analysis.ipynb` → `04_initial_anomaly_detection.ipynb` sequentially.

### Option 3: Launch the Streamlit Prototype Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run dashboard\app.py
```
Then open the local URL printed in the terminal (typically `http://localhost:8501`).
