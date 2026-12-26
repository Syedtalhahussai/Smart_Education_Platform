from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split


def run_eda_and_train(csv_path: Path) -> tuple[dict[str, Any], LinearRegression, RandomForestClassifier]:
    """Loads student CSV, performs basic EDA/cleaning, and trains regression + risk models."""
    df = pd.read_csv(csv_path)
    initial_rows = len(df)

    df = df.drop_duplicates().copy()
    required_cols = ["study_hours", "attendance", "assignments", "exam_score"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column in students.csv: {col}")
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required_cols).copy()
    if len(df) < 4:
        raise ValueError("Not enough valid rows in students.csv to train ML models.")

    df["at_risk"] = (df["exam_score"] < 50).astype(int)

    X = df[["study_hours", "attendance", "assignments"]]
    y_score = df["exam_score"]
    y_risk = df["at_risk"]

    test_size = 0.25 if len(df) >= 8 else 0.2
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_score, test_size=test_size, random_state=42
    )
    reg = LinearRegression()
    reg.fit(X_train, y_train)
    r2 = round(float(r2_score(y_test, reg.predict(X_test))), 3) if len(X_test) > 1 else 0.0

    stratify = y_risk if y_risk.nunique() > 1 and len(df) >= 8 else None
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        X, y_risk, test_size=test_size, random_state=42, stratify=stratify
    )
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(Xc_train, yc_train)
    acc = round(float(accuracy_score(yc_test, clf.predict(Xc_test))), 3) if len(Xc_test) > 1 else 0.0

    eda_summary = {
        "initial_rows": initial_rows,
        "clean_rows": len(df),
        "duplicates_removed": initial_rows - len(df),
        "mean_score": round(float(df["exam_score"].mean()), 2),
        "mean_attendance": round(float(df["attendance"].mean()), 2),
        "at_risk_count": int(df["at_risk"].sum()),
        "reg_r2": r2,
        "clf_accuracy": acc,
        "correlations": {
            k: round(float(v), 3)
            for k, v in df[required_cols].corr()["exam_score"].to_dict().items()
        },
        "note": f"Trained on {len(df)} records (numpy {np.__version__}).",
    }

    return eda_summary, reg, clf