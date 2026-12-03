"""Isolation Forest training, scoring, and persistence using Scikit-learn and Joblib."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.feature_engineering import MODEL_FEATURE_COLUMNS


def build_isolation_forest_pipeline(
    contamination: float = 0.05,
    n_estimators: int = 200,
    random_state: int = 42,
) -> Pipeline:
    """Create a reproducible Scikit-learn Pipeline: median imputation -> scaling -> Isolation Forest."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=n_estimators,
                    contamination=contamination,
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ]
    )


def train_and_score_isolation_forest(
    df: pd.DataFrame,
    feature_columns: Optional[List[str]] = None,
    contamination: float = 0.05,
    n_estimators: int = 200,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Pipeline, Dict[str, Any]]:
    """Train an Isolation Forest model on engineered features and score all records.

    Returns
    -------
    scored_df : pd.DataFrame
        Input DataFrame augmented with ``anomaly_label`` (1 normal, -1 anomaly),
        ``is_anomaly`` (0/1), ``decision_score`` (higher = more normal), and
        ``anomaly_risk_score`` (``-decision_score``, higher = more unusual).
    pipeline : sklearn.pipeline.Pipeline
        Fitted imputer + scaler + IsolationForest pipeline.
    summary : dict
        Summary metrics including total records, flagged count, and percentage.
    """
    cols = feature_columns or MODEL_FEATURE_COLUMNS
    missing_cols = [c for c in cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required model feature columns: {missing_cols}")

    if not 0.0 < contamination <= 0.5:
        raise ValueError("contamination must be in (0.0, 0.5].")

    X = df[cols].astype(float)
    pipeline = build_isolation_forest_pipeline(
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=random_state,
    )
    pipeline.fit(X)

    # Pipeline.predict / decision_function runs imputer + scaler automatically
    preds = pipeline.predict(X)
    decision_scores = pipeline.decision_function(X)

    scored_df = df.copy()
    scored_df["anomaly_label"] = preds.astype(int)
    scored_df["is_anomaly"] = (preds == -1).astype(int)
    scored_df["decision_score"] = np.round(decision_scores, 6)
    scored_df["anomaly_risk_score"] = np.round(-decision_scores, 6)

    total = int(len(scored_df))
    flagged = int(scored_df["is_anomaly"].sum())
    summary = {
        "total_records": total,
        "anomaly_count": flagged,
        "normal_count": total - flagged,
        "anomaly_percentage": round(flagged / total * 100, 2) if total else 0.0,
        "contamination": contamination,
        "n_estimators": n_estimators,
        "random_state": random_state,
        "feature_columns": cols,
    }
    return scored_df, pipeline, summary


def save_model_artifact(
    pipeline: Pipeline,
    summary: Dict[str, Any],
    model_path: Union[str, Path],
) -> Path:
    """Persist fitted pipeline and training metadata using Joblib."""
    out = Path(model_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": pipeline,
        "metadata": summary,
    }
    joblib.dump(artifact, out)
    return out


def load_model_artifact(model_path: Union[str, Path]) -> Dict[str, Any]:
    """Load a persisted Joblib model artifact."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at: {path}")
    return joblib.load(path)
