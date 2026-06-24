"""Data layer: download, clean, feature-engineer, and split the uplift dataset.

The treatment/control assignment here is *randomized* (it comes from the original
experiment), which is what makes unbiased uplift estimation possible. We are careful
NOT to leak the outcome or post-treatment information into the features.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split


def sanitize_columns(cols) -> list[str]:
    """LightGBM rejects feature names with JSON-special chars. Reduce every name to
    [0-9a-zA-Z_]. Shared by training and serving so the schemas match exactly."""
    out = []
    for c in cols:
        s = re.sub(r"[^0-9a-zA-Z]+", "_", str(c)).strip("_")
        out.append(s or "f")
    return out


# Features known *before* the intervention. Anything measured after (visit/conversion/
# spend) is an outcome, never a feature — that would be target leakage.
CATEGORICAL_FEATURES = ["history_segment", "zip_code", "channel"]
NUMERIC_FEATURES = ["recency", "history", "mens", "womens", "newbie"]


@dataclass
class UpliftData:
    """Train/test arrays plus the columns needed for uplift evaluation."""
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    t_train: np.ndarray   # treatment indicator (1 = received e-mail)
    t_test: np.ndarray
    y_train: np.ndarray   # outcome (e.g. visit)
    y_test: np.ndarray
    feature_names: list[str]


def download_hillstrom(url: str, raw_path: str) -> str:
    """Download the raw CSV once; cache on disk."""
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    if os.path.exists(raw_path):
        return raw_path
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    with open(raw_path, "wb") as f:
        f.write(resp.content)
    return raw_path


def load_and_clean(raw_path: str, treatment_col: str, outcome_col: str) -> pd.DataFrame:
    """Read raw Hillstrom CSV -> tidy frame with a binary `treatment` column.

    Original `segment` is one of {Womens E-Mail, Mens E-Mail, No E-Mail}. We collapse
    the two e-mail arms into a single treatment (the choice of *which* creative to send
    is a separate problem). 'No E-Mail' is the randomized control.
    """
    df = pd.read_csv(raw_path)
    df[treatment_col] = (df["segment"] != "No E-Mail").astype(int)
    # Defensive: outcome must be 0/1 (visit, conversion) — spend handled separately upstream.
    df[outcome_col] = df[outcome_col].astype(float)
    df = df.drop(columns=["segment"])
    return df


def featurize(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """One-hot the categoricals, keep numerics. Returns (X, feature_names)."""
    X = pd.get_dummies(
        df[CATEGORICAL_FEATURES + NUMERIC_FEATURES],
        columns=CATEGORICAL_FEATURES,
        drop_first=False,
    )
    X.columns = sanitize_columns(X.columns)
    return X, list(X.columns)


def build_dataset(cfg: dict) -> UpliftData:
    """End-to-end: download -> clean -> featurize -> stratified split."""
    ds, prob, sp = cfg["dataset"], cfg["problem"], cfg["split"]
    if ds["name"] != "hillstrom":
        raise NotImplementedError(
            f"dataset '{ds['name']}' not wired yet — add a loader and keep the same "
            "(X, treatment, outcome) contract so the rest of the pipeline is unchanged."
        )

    raw = download_hillstrom(ds["hillstrom_url"], ds["raw_path"])
    df = load_and_clean(raw, prob["treatment_col"], prob["outcome_col"])
    X, feature_names = featurize(df)
    t = df[prob["treatment_col"]].to_numpy()
    y = df[prob["outcome_col"]].to_numpy()

    # Stratify on the (treatment, outcome) pair so both arms keep base rates in each split.
    strat = pd.Series(t).astype(str) + "_" + pd.Series(y).astype(str) if sp["stratify"] else None
    X_tr, X_te, t_tr, t_te, y_tr, y_te = train_test_split(
        X, t, y, test_size=sp["test_size"], random_state=cfg["seed"], stratify=strat,
    )
    return UpliftData(X_tr, X_te, t_tr, t_te, y_tr, y_te, feature_names)
