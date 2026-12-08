"""Train the Lab 04 Adult baseline and save a Lab 08 milestone bundle."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "lab08" / "results"
NUMERIC = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL = ["workclass", "education", "marital-status", "occupation", "relationship", "race", "sex", "native-country"]
SEED = 42


def load_adult() -> tuple[pd.DataFrame, pd.Series]:
    frame = fetch_openml(name="adult", version=2, as_frame=True, parser="auto").frame.copy()
    target = "income" if "income" in frame.columns else "class"
    labels = frame.pop(target).astype(str).str.strip().isin([">50K", ">50K."]).astype("int8")
    return frame, labels


def fit_cleaning(train: pd.DataFrame) -> dict:
    plan = {"numeric_medians": {}, "numeric_limits": {}, "categorical_modes": {}}
    for column in NUMERIC:
        values = pd.to_numeric(train[column], errors="coerce")
        plan["numeric_medians"][column] = float(values.median())
        plan["numeric_limits"][column] = [float(values.quantile(.01)), float(values.quantile(.99))]
    for column in CATEGORICAL:
        values = train[column].astype(str).str.strip().replace("?", np.nan).dropna()
        plan["categorical_modes"][column] = str(values.mode().iloc[0])
    return plan


def clean(frame: pd.DataFrame, plan: dict) -> pd.DataFrame:
    cleaned = frame.copy()
    for column, mode in plan["categorical_modes"].items():
        cleaned[column] = cleaned[column].astype(str).str.strip().replace("?", np.nan).fillna(mode)
    for column, median in plan["numeric_medians"].items():
        low, high = plan["numeric_limits"][column]
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce").fillna(median).clip(low, high)
    cleaned["capital_net"] = cleaned["capital-gain"] - cleaned["capital-loss"]
    cleaned["hours_per_age"] = cleaned["hours-per-week"] / (cleaned["age"] - 16).clip(lower=1)
    return cleaned


def matrices(frame: pd.DataFrame, encoder: OneHotEncoder, scaler: StandardScaler) -> np.ndarray:
    numeric = scaler.transform(frame[NUMERIC + ["capital_net", "hours_per_age"]])
    categorical = encoder.transform(frame[CATEGORICAL])
    return np.hstack((numeric, categorical))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    features, labels = load_adult()
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=.30, random_state=SEED, stratify=labels
    )
    train_rows = pd.concat((x_train, y_train.rename("income")), axis=1).drop_duplicates()
    y_train = train_rows.pop("income")
    x_train = train_rows

    cleaning = fit_cleaning(x_train)
    train_frame, test_frame = clean(x_train, cleaning), clean(x_test, cleaning)
    scaler = StandardScaler().fit(train_frame[NUMERIC + ["capital_net", "hours_per_age"]])
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train_frame[CATEGORICAL])
    model = LogisticRegression(max_iter=1000, random_state=SEED).fit(
        matrices(train_frame, encoder, scaler), y_train
    )
    prediction = model.predict(matrices(test_frame, encoder, scaler))
    scores = {"accuracy": float(accuracy_score(y_test, prediction)),
              "f1": float(f1_score(y_test, prediction)),
              "precision": float(precision_score(y_test, prediction)),
              "recall": float(recall_score(y_test, prediction))}
    bundle_path = OUT / "adult_baseline_bundle.joblib"
    joblib.dump({"cleaning": cleaning, "encoder": encoder, "scaler": scaler,
                 "classifier": model, "seed": SEED, "feature_columns": NUMERIC + ["capital_net", "hours_per_age"] + CATEGORICAL},
                bundle_path)
    metrics = {"milestone": "Lab 04 Adult Census data pipeline and trained baseline",
               "dataset": "OpenML Adult, version 2", "source_rows": int(len(features)),
               "train_rows_after_duplicate_removal": int(len(x_train)), "test_rows": int(len(x_test)),
               "split": {"test_fraction": .30, "stratified": True, "random_state": SEED},
               "baseline": "LogisticRegression with capital_net and hours_per_age",
               "test_metrics": scores, "trained_artifact": "adult_baseline_bundle.joblib",
               "Lab04_pipeline_context": ["../lab04/src/transformation.py", "../lab04/results/preprocessor.joblib",
                                          "../lab04/results/baseline_metrics.json"]}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
