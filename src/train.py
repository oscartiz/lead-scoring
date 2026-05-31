"""
Model training & evaluation for the lead-scoring project.
=========================================================

Milestone 4: a logistic-regression baseline plus the RIGHT metrics for imbalanced
data. We compare three strategies for the ~10% class imbalance:

    * "none"     : plain logistic regression (the honest 'before' baseline)
    * "weighted" : class_weight='balanced' (penalize rare-class mistakes more)
    * "smote"    : synthesize minority examples on the TRAINING folds only

WHY A PIPELINE? Each model bundles the leakage-safe preprocessor with the
classifier, so cross-validation re-fits transforms on each fold's training slice.
For SMOTE we use imbalanced-learn's Pipeline, which (crucially) applies resampling
ONLY during `fit`, never when predicting.

METRIC PHILOSOPHY:
    * Accuracy is reported only to show why it's a TRAP (the majority-class model
      scores ~90%).
    * We select models on PR-AUC (average precision) -- the most honest summary
      when positives are rare.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from preprocess import TARGET, build_preprocessor

SEED = 42


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_splits(processed_dir: str | Path = "data/processed"):
    """Load the train/test splits saved in Milestone 3.

    Returns X_train, y_train, X_test, y_test (features still RAW/un-encoded, so the
    pipeline owns all transforms).
    """
    processed_dir = Path(processed_dir)
    train = pd.read_csv(processed_dir / "train.csv")
    test = pd.read_csv(processed_dir / "test.csv")
    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]
    return X_train, y_train, X_test, y_test


# ---------------------------------------------------------------------------
# Model definitions (each gets its OWN fresh preprocessor)
# ---------------------------------------------------------------------------
def build_logreg_models() -> dict[str, Pipeline]:
    """Return the three logistic-regression pipelines to compare."""
    base_lr = dict(max_iter=1000, random_state=SEED)  # 1000 iters -> reliable convergence

    return {
        "none": Pipeline([
            ("pre", build_preprocessor()),
            ("clf", LogisticRegression(**base_lr)),
        ]),
        "weighted": Pipeline([
            ("pre", build_preprocessor()),
            ("clf", LogisticRegression(class_weight="balanced", **base_lr)),
        ]),
        # imblearn Pipeline: SMOTE runs after preprocessing, on fit() only.
        "smote": ImbPipeline([
            ("pre", build_preprocessor()),
            ("smote", SMOTE(random_state=SEED)),
            ("clf", LogisticRegression(**base_lr)),
        ]),
    }


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def evaluate(pipeline, X_test, y_test, threshold: float = 0.5) -> dict:
    """Compute the imbalanced-data metric suite on the held-out test set."""
    proba = pipeline.predict_proba(X_test)[:, 1]      # P(convert) for each lead
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
    }


def cv_pr_auc(pipeline, X_train, y_train, folds: int = 5) -> tuple[float, float]:
    """Mean +/- std PR-AUC across stratified folds (robust model selection)."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="average_precision")
    return scores.mean(), scores.std()


# ---------------------------------------------------------------------------
# Milestone 5: the model zoo (different model FAMILIES, imbalance fixed)
# ---------------------------------------------------------------------------
def build_model_zoo() -> dict[str, Pipeline]:
    """Three model families to compare, all using class_weight='balanced'.

    We hold the imbalance strategy fixed so the only thing varying is the model
    family -- a controlled, apples-to-apples comparison.
    """
    return {
        # Linear baseline (carried over from Milestone 4).
        "logreg": Pipeline([
            ("pre", build_preprocessor()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)),
        ]),
        # Bagged trees: many trees on random subsets, votes averaged.
        "random_forest": Pipeline([
            ("pre", build_preprocessor()),
            ("clf", RandomForestClassifier(
                n_estimators=300, class_weight="balanced",
                n_jobs=-1, random_state=SEED)),
        ]),
        # Boosted trees: built sequentially, each correcting the last's errors.
        "hist_gb": Pipeline([
            ("pre", build_preprocessor()),
            ("clf", HistGradientBoostingClassifier(
                class_weight="balanced", random_state=SEED)),
        ]),
    }


# Light search spaces for the "tune the winner" step (keyed by model name).
PARAM_DISTRIBUTIONS = {
    "random_forest": {
        "clf__n_estimators": [200, 300, 500],
        "clf__max_depth": [None, 6, 10, 16],
        "clf__min_samples_leaf": [1, 5, 10, 20],
        "clf__max_features": ["sqrt", "log2", 0.5],
    },
    "hist_gb": {
        "clf__learning_rate": [0.03, 0.05, 0.1, 0.2],
        "clf__max_leaf_nodes": [15, 31, 63],
        "clf__max_iter": [200, 400, 600],
        "clf__min_samples_leaf": [20, 50, 100],
        "clf__l2_regularization": [0.0, 0.1, 1.0],
    },
    "logreg": {
        "clf__C": [0.01, 0.1, 1.0, 10.0],
    },
}


def run_comparison(models: dict, X_train, y_train, X_test, y_test):
    """Fit each model, score it, and return (table, fitted_dict, proba_dict)."""
    rows, fitted, proba = [], {}, {}
    for name, pipe in models.items():
        cv_mean, _ = cv_pr_auc(pipe, X_train, y_train)   # robust selection metric
        pipe.fit(X_train, y_train)
        metrics = evaluate(pipe, X_test, y_test)
        metrics["cv_pr_auc"] = cv_mean
        rows.append({"model": name, **metrics})
        fitted[name] = pipe
        proba[name] = pipe.predict_proba(X_test)[:, 1]
    table = pd.DataFrame(rows).set_index("model")
    return table, fitted, proba


def tune_winner(name: str, X_train, y_train, n_iter: int = 20):
    """Light RandomizedSearchCV on the winning model family, optimizing PR-AUC.

    Returns the fitted RandomizedSearchCV (use `.best_estimator_` for the model).
    """
    base = build_model_zoo()[name]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(
        base,
        param_distributions=PARAM_DISTRIBUTIONS[name],
        n_iter=n_iter,
        scoring="average_precision",   # = PR-AUC
        cv=cv,
        random_state=SEED,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search


def coefficient_table(fitted_pipeline) -> pd.DataFrame:
    """Pair logistic-regression coefficients with their feature names.

    Numeric features are standardized, so their coefficients are comparable
    'log-odds change per 1 standard deviation'. Positive => pushes toward conversion.
    """
    names = fitted_pipeline.named_steps["pre"].get_feature_names_out()
    coefs = fitted_pipeline.named_steps["clf"].coef_[0]
    return (
        pd.DataFrame({"feature": names, "coef": coefs})
        .sort_values("coef", ascending=False)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Main: run the full comparison
# ---------------------------------------------------------------------------
def main():
    """Full training run: compare model families, tune the winner, save the best."""
    X_train, y_train, X_test, y_test = load_splits()
    metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "cv_pr_auc"]

    # --- 1. Compare model families at sensible defaults (imbalance fixed) ---
    print("MODEL-FAMILY COMPARISON (class_weight='balanced', test set)\n")
    table, fitted, _ = run_comparison(build_model_zoo(), X_train, y_train, X_test, y_test)
    print(table[metric_cols].round(3).to_string())

    # --- 2. Pick the winner by cross-validated PR-AUC (our selection metric) ---
    winner = table["cv_pr_auc"].idxmax()
    print(f"\nWinner by CV PR-AUC: '{winner}' "
          f"(CV PR-AUC {table.loc[winner, 'cv_pr_auc']:.3f})")

    # --- 3. Tune the winner with a light randomized search ---
    print(f"\nTuning '{winner}' with RandomizedSearchCV (optimizing PR-AUC)...")
    search = tune_winner(winner, X_train, y_train)
    tuned = search.best_estimator_
    tuned_metrics = evaluate(tuned, X_test, y_test)
    tuned_metrics["cv_pr_auc"] = search.best_score_

    print(f"  Best params: {search.best_params_}")
    print(f"  Default {winner} -> test PR-AUC {table.loc[winner, 'pr_auc']:.3f} | "
          f"Tuned -> test PR-AUC {tuned_metrics['pr_auc']:.3f}")

    # --- 4. Assemble the final comparison table and save artifacts ---
    final = pd.concat([table, pd.DataFrame([{"model": f"{winner}_tuned", **tuned_metrics}]).set_index("model")])
    Path("docs").mkdir(exist_ok=True)
    final[metric_cols].round(4).to_csv("docs/metrics_models.csv")

    Path("models").mkdir(exist_ok=True)
    best_pipeline = tuned if tuned_metrics["pr_auc"] >= table.loc[winner, "pr_auc"] else fitted[winner]
    joblib.dump(best_pipeline, "models/lead_scoring_model.pkl")
    print("\nSaved metrics -> docs/metrics_models.csv")
    print("Saved best model -> models/lead_scoring_model.pkl")


if __name__ == "__main__":
    main()
