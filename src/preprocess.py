"""
Preprocessing pipeline for the lead-scoring project.
====================================================

This module turns the raw leads CSV into model-ready features WITHOUT data leakage.

THE GOLDEN RULE (why this file exists)
--------------------------------------
Split the data FIRST, then fit every transform on the TRAINING data only, and
apply those frozen transforms to the test data. If you fit a scaler/encoder on the
full dataset before splitting, the test set "leaks" into training and your scores
become optimistic lies.

We express the transforms as a scikit-learn `ColumnTransformer`. Downstream
(Milestones 4-5) we drop it into a `Pipeline` together with the model, so during
cross-validation the transforms are automatically re-fit on each fold's training
slice -- leakage-proof by construction.

DESIGN
------
* DROP      : lead_id            (identifier; no signal, would explode one-hot)
* NUMERIC   : scaled with StandardScaler (mean 0, sd 1)
* CATEGORICAL: one-hot encoded (handle_unknown='ignore' so unseen levels in test
              don't crash)
* BOOLEAN   : passed through as 0/1
* DECOYS kept on purpose (browser, screen_resolution, campaign_id) so later we can
  prove the model learns to ignore them.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Feature groups (single source of truth for the whole project)
# ---------------------------------------------------------------------------
TARGET = "converted"
DROP_COLS = ["lead_id"]

NUMERIC_FEATURES = [
    "time_on_site_sec",
    "pages_viewed",
    "form_fields_completed",
    "submit_hour",      # treated as numeric for now; cyclical (sin/cos) is a later refinement
    "campaign_id",      # DECOY kept intentionally
]

CATEGORICAL_FEATURES = [
    "traffic_source",
    "device",
    "region",
    "practice_specialty",
    "submit_day",
    "browser",            # DECOY
    "screen_resolution",  # DECOY
]

BOOLEAN_FEATURES = [
    "requested_callback",
    "returning_visitor",
]


def build_preprocessor() -> ColumnTransformer:
    """Return an *unfitted* ColumnTransformer. Fit it on TRAIN data only.

    StandardScaler -> numeric; OneHotEncoder -> categorical; passthrough -> boolean.
    Anything not listed (e.g. lead_id) is dropped by `remainder='drop'`.
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("bool", "passthrough", BOOLEAN_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,  # cleaner output names for interpretation later
    )


def load_data(csv_path: str | Path = "data/raw/leads.csv") -> pd.DataFrame:
    """Load the raw leads CSV into a DataFrame."""
    return pd.read_csv(csv_path)


def split_data(df: pd.DataFrame, test_size: float = 0.20, seed: int = 42):
    """Stratified train/test split.

    `stratify=y` preserves the ~10% conversion rate in BOTH sets so evaluation is
    stable. Returns X_train, X_test, y_train, y_test.
    """
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=seed,
        stratify=y,   # <- the key argument for imbalanced data
    )


def main():
    """Demonstrate the leakage-safe flow and save the raw splits for reuse."""
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    print("Split sizes:")
    print(f"  train: {len(X_train):,} rows  |  conversion rate {y_train.mean():.2%}")
    print(f"  test : {len(X_test):,} rows  |  conversion rate {y_test.mean():.2%}")
    print("  (rates match -> stratification worked)\n")

    # Fit the preprocessor on TRAIN ONLY, then transform both sets.
    pre = build_preprocessor()
    X_train_enc = pre.fit_transform(X_train)   # <- .fit_transform on train
    X_test_enc = pre.transform(X_test)         # <- .transform (NOT fit) on test

    feature_names = pre.get_feature_names_out()
    print(f"Encoded feature matrix: {X_train_enc.shape[1]} columns "
          f"(from {len(NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES)} raw features)")
    print("First 12 encoded feature names:")
    print("  " + ", ".join(feature_names[:12]) + " ...\n")

    # Save the RAW (un-encoded) splits so Milestone 4 can rebuild pipelines cleanly.
    out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)
    X_train.assign(**{TARGET: y_train}).to_csv(out / "train.csv", index=False)
    X_test.assign(**{TARGET: y_test}).to_csv(out / "test.csv", index=False)
    print(f"Saved raw splits to {out}/train.csv and {out}/test.csv")
    print("(We save RAW splits, not encoded arrays, so the model pipeline re-fits "
          "transforms per CV fold -> still leakage-free.)")


if __name__ == "__main__":
    main()
