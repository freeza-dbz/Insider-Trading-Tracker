# Dataset Analysis (`DATASET_ANALYSIS.md`)

**Project:** Identify Insider Trading Anomalies in Market Trades for Regulatory Compliance  
**Inspection Date:** 2026-12-02  
**Inspected Directory:** `D:\Anmol\Project\ML_Lab\data`

---

## 1. Available Dataset Files & Formats

| File Path | Format | Size (Bytes) | Notes |
| --- | --- | --- | --- |
| `data/EdgarSample2023Q1.csv` | CSV (UTF-8) | 685,690 | SEC EDGAR Q1 2023 filing index metadata (`7,142` data rows, `6` columns). |
| `data/sec-edgar-10-x-10-q-etc-data-q1-2023-w-xbrl.zip` | ZIP archive | 171,890 | Contains one file: `EdgarSample2023Q1.csv` (`685,690` bytes uncompressed), verified via SHA-256 to be byte-for-byte identical to `data/EdgarSample2023Q1.csv`. |

> **Important Finding:** No market trade dataset or high-frequency trading (HFT) log file is currently present in `data/`. Only the SEC EDGAR Q1 2023 filing index metadata above was found.

---

## 2. Schema, Column Meanings & Data Types (`EdgarSample2023Q1.csv`)

Total records: **7,142 rows** (`7,143` lines including header).

| Column Name | Observed Type / Format | Meaning | Missing Values | Unique Values | Sample Values |
| --- | --- | --- | --- | --- | --- |
| `CIK` | Numeric string (identifier) | SEC Central Index Key uniquely identifying the filing entity (stored without zero-padding). | 0 (0.00%) | 6,662 | `1000045`, `1000209`, `1000228` |
| `Company Name` | Text / Categorical | Registered entity name associated with the filing. | 0 (0.00%) | 6,663 | `NICHOLAS FINANCIAL INC`, `MEDALLION FINANCIAL CORP`, `HENRY SCHEIN INC` |
| `Form Type` | Categorical | SEC periodic/amended/transition report form classification. | 0 (0.00%) | 6 | `10-K`, `10-Q`, `10-K/A`, `10-Q/A`, `10-KT`, `10-QT` |
| `Date Filed` | Date string (`YYYY-MM-DD`) | Calendar date the filing was submitted to SEC EDGAR. | 0 (0.00%) | 62 | `2023-01-03` to `2023-03-31` |
| `Filename` | Text (path/identifier) | Relative SEC EDGAR archive path containing CIK and accession number. | 0 (0.00%) | 7,142 | `edgar/data/1000045/0000950170-23-002704.txt` |
| `xbrl data exists` | Binary integer (`0` / `1`) | Indicator showing whether structured XBRL financial data is attached (`1`) or absent (`0`). | 0 (0.00%) | 2 | `1`, `0` |

### Column Breakdown by Role
- **Date / Timestamp Columns:**
  - `Date Filed`: Daily granularity (`YYYY-MM-DD`) covering **2023-01-03** through **2023-03-31** (62 distinct filing dates in Q1 2023). No intraday timestamps (`HH:MM:SS`) are present.
- **Numerical Columns:**
  - `CIK`: Numeric-encoded entity identifier (all 7,142 values parse as numbers, but it is a nominal ID rather than a quantitative metric).
  - `xbrl data exists`: Binary indicator (`1`: 6,227 records [87.19%]; `0`: 915 records [12.81%]).
  - **Continuous trading/financial metrics:** None present (no price, volume, share count, or dollar value columns).
- **Categorical / Identifier Columns:**
  - `Form Type`:
    - `10-K` (Annual report): **5,731**
    - `10-Q` (Quarterly report): **1,130**
    - `10-K/A` (Amended annual report): **167**
    - `10-Q/A` (Amended quarterly report): **106**
    - `10-KT` (Transition annual report): **7**
    - `10-QT` (Transition quarterly report): **1**
  - `Company Name`: 6,663 unique strings.
  - `Filename`: 7,142 unique filing archive paths.

---

## 3. Data Quality Findings

1. **Missing Values:** `0` missing or null values across all 6 columns (`0.00%`).
2. **Duplicate Records:** `0` exact duplicate rows (`Filename` is unique for every record).
3. **Entity Name / CIK Cardinality Mismatch:** There are `6,662` unique `CIK` values but `6,663` unique `Company Name` values. Specifically, `CIK = 1673504` appears under two distinct names in Q1 2023:
   - `Atlantis Glory Inc.`
   - `Shengshi Elevator International Holding Group Inc.`
   *(Consistent with a corporate name change during the quarter; `CIK` should be used as the canonical entity key rather than `Company Name`.)*
4. **Multiple Filings per Entity:** Several CIKs filed multiple times within Q1 2023 (top counts: `CIK 1383094` with 26 filings, `CIK 894556` with 20 filings, `CIK 1083199` with 16 filings, `CIK 1260125` with 11 filings), reflecting multiple periodic reports, amendments (`/A`), or co-registrant filings.

---

## 4. Dataset Linkage & Compatibility Assessment

### Can Existing Data Be Linked to Market Trades?
- **Potential Join Keys:** `CIK` and `Company Name` can be linked to U.S. equity trade datasets covering **Q1 2023 (2023-01-03 to 2023-03-31)** — *provided* a market trade dataset is added together with a `CIK`-to-`Ticker` mapping (since `EdgarSample2023Q1.csv` does not include stock ticker symbols).
- **Temporal Linkage:** `Date Filed` provides filing dates at daily resolution, which enables pre-/post-filing event-window analysis (`trade_date - Date Filed`) once a trade dataset containing Q1 2023 dates is available.

---

## 5. Key Dataset Limitations (Critical for Phase 1 Scope)

1. **Missing Market Trade / HFT Dataset:** No trade transaction data (`price`, `volume`, `timestamp`, `ticker`, `side`, `trade_value`, etc.) is currently in `data/`. Therefore, trade-volume anomalies, abnormal price movements, transaction frequency, and trade-level Isolation Forest scoring cannot yet be computed from real data without adding a trade dataset.
2. **No Ticker Symbols in SEC File:** Linking `EdgarSample2023Q1.csv` to ticker-indexed market trade data requires a `CIK`-to-`Ticker` lookup table (e.g., SEC's public `company_tickers.json`).
3. **Filing Scope Limited to 10-K / 10-Q Metadata:** `EdgarSample2023Q1.csv` only contains index metadata for `10-K`, `10-Q`, amendments (`/A`), and transition reports (`10-KT`/`10-QT`). It does **not** include:
   - **Form 4** (direct insider buy/sell disclosures),
   - **Form 8-K** (material unscheduled corporate event disclosures), or
   - Actual filing document text (only the relative EDGAR `.txt` path in `Filename`).
4. **Single-Quarter Coverage:** Only Q1 2023 (`2023-01-03` to `2023-03-31`) is covered, which limits multi-quarter historical baselines unless additional quarters or historical trade windows are included.
