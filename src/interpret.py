"""
Model interpretation with SHAP (Milestone 6).
=============================================

A gradient-boosting model has no readable coefficients. SHAP (SHapley Additive
exPlanations) fixes that: borrowing from cooperative game theory, it fairly
attributes each prediction to its features -- answering "how many log-odds did each
feature add to or subtract from THIS lead's score?"

SHAP works at two levels:
  * GLOBAL  -> which features matter overall, and in which direction (beeswarm/bar).
  * LOCAL   -> why an individual lead scored high/low (waterfall, `reasons_for`).

We use `TreeExplainer`, which computes exact SHAP values fast for tree ensembles.
SHAP values here are in LOG-ODDS (margin) space for the positive ("converted") class.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import shap

# Columns we deliberately seeded with NO signal; the model should give them ~0 SHAP.
DECOY_PREFIXES = ("browser_", "screen_resolution_")
DECOY_EXACT = ("campaign_id",)


def load_model(path: str = "models/lead_scoring_model.pkl"):
    """Load the saved pipeline (preprocessor + gradient-boosting classifier)."""
    return joblib.load(path)


def encode(pipe, X: pd.DataFrame) -> pd.DataFrame:
    """Run the raw features through the pipeline's preprocessor, keeping names."""
    pre = pipe.named_steps["pre"]
    names = pre.get_feature_names_out()
    return pd.DataFrame(pre.transform(X), columns=names, index=X.index)


def explain(pipe, X: pd.DataFrame):
    """Return (shap_explanation, encoded_df).

    The Explanation object carries per-lead SHAP values, base value, and feature
    names -- everything the SHAP plotting functions need.
    """
    X_enc = encode(pipe, X)
    explainer = shap.TreeExplainer(pipe.named_steps["clf"])
    shap_values = explainer(X_enc)
    return shap_values, X_enc


def reasons_for(shap_values, position: int, top_n: int = 5) -> list[dict]:
    """Plain-language top drivers for the lead at `position` in the explained set.

    Returns the `top_n` features with the largest absolute SHAP contribution,
    each tagged as pushing the score up or down. Reused by the scoring API.
    """
    vals = shap_values.values[position]
    feats = shap_values.feature_names
    order = np.argsort(np.abs(vals))[::-1][:top_n]
    return [
        {"feature": feats[j], "shap": float(vals[j]),
         "direction": "raises" if vals[j] > 0 else "lowers"}
        for j in order
    ]


def decoy_vs_signal_importance(shap_values) -> tuple[float, float]:
    """Mean |SHAP| for decoy features vs real features (decoys should be ~0)."""
    feats = np.array(shap_values.feature_names)
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    is_decoy = np.array([f.startswith(DECOY_PREFIXES) or f in DECOY_EXACT for f in feats])
    return mean_abs[is_decoy].mean(), mean_abs[~is_decoy].mean()
