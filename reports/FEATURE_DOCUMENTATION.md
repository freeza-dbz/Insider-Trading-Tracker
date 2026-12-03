# Feature Documentation (`reports/FEATURE_DOCUMENTATION.md`)

**Project:** Identify Insider Trading Anomalies in Market Trades for Regulatory Compliance (Phase 1)  
**Source Dataset:** `data/raw/EdgarSample2023Q1.csv` (`7,142` SEC EDGAR filings, Q1 2023)  
**Implementation File:** [feature_engineering.py](file:///D:/Anmol/Project/ML_Lab/src/features/feature_engineering.py)

---

## Design Principle

Every engineered feature in Phase 1 is derived strictly from the **6 observed columns** in `EdgarSample2023Q1.csv` (`CIK`, `Company Name`, `Form Type`, `Date Filed`, `Filename`, `xbrl data exists`). Market-trade features (trading volume, trade price, intraday transaction frequency, and pre-disclosure trade timing) are intentionally omitted until real trade data is supplied in Phase 2.

---

## Feature Catalog (18 Model Input Features)

| # | Feature Name | Calculation Methodology | Rationale for Anomaly Detection |
| --- | --- | --- | --- |
| 1 | `entity_filing_count_q1` | Count of rows grouped by `cik_clean` across Q1 2023. | Identifies entities filing unusually often within a single quarter (most entities file 1–2 periodic reports; outliers file up to 26). |
| 2 | `entity_same_day_filings` | Count of rows grouped by `(cik_clean, date_filed)`. | Flags multiple simultaneous filings by the same entity on a single day (e.g., clustered amendments or multi-report drops). |
| 3 | `entity_amendment_count` | Sum of `is_amended` grouped by `cik_clean`. | Tracks entities repeatedly correcting or restating disclosures during Q1 2023. |
| 4 | `entity_amendment_ratio` | `entity_amendment_count / entity_filing_count_q1`. | Measures the share of an entity's filings that are amendments rather than original filings. |
| 5 | `entity_filing_intensity_ratio` | `entity_filing_count_q1 / mean(entity_filing_count_q1 across CIKs)`. | Normalizes entity filing activity relative to the Q1 cross-sectional baseline. |
| 6 | `is_amended` | `1` if `Form Type` ends with `/A` (`10-K/A`, `10-Q/A`), else `0`. | Amendments reflect restatements or corrections to prior public disclosures, carrying higher compliance scrutiny. |
| 7 | `is_annual_form` | `1` if base form is `10-K` or `10-KT`, else `0`. | Distinguishes annual comprehensive disclosures from quarterly (`10-Q`) reports. |
| 8 | `is_transition` | `1` if `Form Type` ends with `T` (`10-KT`, `10-QT`), else `0`. | Transition reports indicate fiscal-year changes, which are rare and structurally distinct. |
| 9 | `xbrl_missing_flag` | `1` if `xbrl data exists == 0`, else `0`. | Highlights filings lacking structured machine-readable XBRL financial tags (`915` records in Q1 2023). |
| 10 | `cik_multi_name_flag` | `1` if a `cik_clean` maps to `>1` distinct `Company Name` in Q1 2023, else `0`. | Captures corporate name changes or entity-metadata inconsistencies (`CIK 1673504`). |
| 11 | `cik_path_mismatch_flag` | `1` if `cik_clean` differs from the CIK directory in `Filename`, else `0`. | Detects filings submitted under a different path/agent CIK than the primary entity CIK. |
| 12 | `daily_market_filing_count` | Total number of filings across all entities on `date_filed`. | Captures market-wide filing congestion vs. quiet off-peak filing dates. |
| 13 | `daily_filing_zscore` | `(daily_market_filing_count - mean_daily) / std_daily`. | Standardized measure of how unusual a filing date's total market volume is relative to the Q1 daily average. |
| 14 | `entity_share_of_day_filings` | `entity_same_day_filings / daily_market_filing_count`. | Measures an entity's concentration on low-volume vs. peak-volume days. |
| 15 | `filing_day_of_week` | Integer weekday from `date_filed` (`0 = Monday` … `4 = Friday`). | Encodes weekly disclosure cadence. |
| 16 | `is_friday_filing` | `1` if `filing_day_of_week == 4`, else `0`. | End-of-week filings are a standard governance/compliance monitoring signal. |
| 17 | `day_of_quarter` | Calendar days elapsed from `2023-01-01` to `date_filed`. | Captures timing relative to statutory Q1 filing windows and quarter-end deadlines. |
| 18 | `days_since_prev_filing` | `date_filed.diff().dt.days` within each `cik_clean` (`NaN` on first Q1 filing). | Identifies rapid consecutive filings (e.g., `0–5` days apart). Median-imputed inside the Scikit-learn pipeline so first-time filers are not distorted. |

### Auxiliary Non-Model Diagnostic Column
- `has_prior_q1_filing` (`0`/`1`): Indicates whether `days_since_prev_filing` was observed (`1`) or `NaN` (`0`, entity's first Q1 filing). Retained in `edgar_2023q1_features.csv` for audit transparency.
