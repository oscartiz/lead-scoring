"""
Synthetic lead-scoring data generator.
=====================================

This module fabricates a realistic, *imbalanced* web-lead dataset so we can build
and validate a lead-scoring model before any real (anonymized) client data exists.

HOW IT WORKS (the important idea)
---------------------------------
Real conversion is driven by many factors plus randomness. We model that the same
way a logistic regression does, but in REVERSE:

    1. For each lead, compute a "log-odds" score = intercept + sum of feature effects.
       (log-odds, aka the "logit", is just log(p / (1 - p)) -- a number from -inf to +inf.)
    2. Convert that score to a probability with the sigmoid function.
    3. Flip a biased coin (Bernoulli draw) at that probability to set `converted`.

Because we DEFINE the true feature effects here, later we can check whether our
trained model recovers them. That makes this a genuine learning exercise, not a
black box.

DOCUMENTED ASSUMPTIONS  (change these freely; they are the "ground truth")
-------------------------------------------------------------------------
* Target conversion rate ~10% (configurable). We calibrate the intercept to hit it.
* "Engagement" is a hidden (latent) trait: a more engaged visitor tends to spend
  more time, view more pages, and complete more form fields simultaneously. This
  creates realistic CORRELATION BETWEEN FEATURES (multicollinearity) -- something
  real data always has, and which we'll discuss when interpreting models.
* Feature effects are expressed in log-odds. Rough intuition:
      +0.69 log-odds  ~  doubles the odds of converting
      -0.69 log-odds  ~  halves the odds
* Three columns (`browser`, `screen_resolution`, `campaign_id`) are pure DECOYS:
  they have zero effect on conversion. A good pipeline should learn to ignore them.
* `lead_id` is an identifier with no predictive value and must be dropped before modeling.
* NON-LINEAR EFFECTS (added so tree models can beat a linear baseline):
    - INTERACTION 1: requesting a callback helps a lot ON DESKTOP, barely on mobile.
    - INTERACTION 2: a returning visitor from PAID SEARCH is a hot retargeted lead;
      the pair matters far more than either feature alone.
    - NON-MONOTONIC: conversion rises with time-on-site, then FALLS for the top 10%
      (extremely long sessions = confused/bot visitors). An inverted-U.
  A main-effects logistic regression cannot represent these; trees and gradient
  boosting can -- which is the whole point of comparing model families.

To swap in real data later: produce a CSV with the SAME column names/types
(see docs/DATA_DICTIONARY.md) and the rest of the pipeline will just work.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. CONFIGURATION: feature levels and their TRUE effect on conversion log-odds
#    (These dicts are the hidden "ground truth" we hope the model rediscovers.)
# ---------------------------------------------------------------------------

# Categorical levels: {value: (sampling_weight, log_odds_effect)}
# sampling_weight controls how common the value is; log_odds_effect controls its
# influence on conversion. Decoys all share effect = 0.0.

TRAFFIC_SOURCE = {
    "paid_search": (0.22, 0.55),   # high-intent searchers -> convert more
    "referral":    (0.12, 0.45),   # word-of-mouth / partner sites -> good
    "organic":     (0.28, 0.20),   # decent intent
    "email":       (0.10, 0.10),   # warm but mixed
    "social":      (0.18, -0.25),  # browsing, lower intent
    "direct":      (0.10, 0.00),   # neutral baseline
}

DEVICE = {
    "desktop": (0.50, 0.30),   # easier to fill long forms -> converts more
    "mobile":  (0.42, -0.10),
    "tablet":  (0.08, -0.05),
}

REGION = {  # weak signal: small regional variation
    "Northeast": (0.20, 0.10),
    "Southeast": (0.22, 0.05),
    "Midwest":   (0.20, 0.00),
    "Southwest": (0.18, -0.05),
    "West":      (0.20, 0.08),
}

PRACTICE_SPECIALTY = {  # mirrors Internet Brands' verticals
    "chiropractic":  (0.30, 0.10),
    "dental":        (0.25, 0.20),
    "dermatology":   (0.15, 0.15),
    "veterinary":    (0.15, 0.05),
    "optometry":     (0.10, 0.00),
    "physical_therapy": (0.05, -0.05),
}

SUBMIT_DAY = {  # weekdays slightly better than weekends
    "Mon": (0.16, 0.08), "Tue": (0.17, 0.10), "Wed": (0.17, 0.10),
    "Thu": (0.16, 0.08), "Fri": (0.14, 0.05),
    "Sat": (0.10, -0.10), "Sun": (0.10, -0.12),
}

# ---- Decoy categoricals (effect = 0.0): realistic clutter the model must ignore ----
BROWSER = {"chrome": (0.55, 0.0), "safari": (0.25, 0.0),
           "firefox": (0.10, 0.0), "edge": (0.10, 0.0)}
SCREEN_RESOLUTION = {"1920x1080": (0.35, 0.0), "1366x768": (0.25, 0.0),
                     "1440x900": (0.15, 0.0), "375x812": (0.15, 0.0),
                     "other": (0.10, 0.0)}

# Numeric feature effects are applied to a STANDARDIZED version of the feature
# (mean 0, sd 1), so the number below is "log-odds change per 1 standard deviation."
NUMERIC_EFFECTS = {
    "time_on_site_sec":     0.30,   # engaged visitors convert (reduced; see non-linear below)
    "pages_viewed":         0.25,
    "form_fields_completed": 0.55,  # still the strongest single MAIN effect
    "submit_hour":          0.0,    # handled specially below (business-hours bump)
}

# Boolean feature effects (applied when the flag is True).
# NOTE: requested_callback's MAIN effect is deliberately small -- most of its value
# is delivered through a NON-LINEAR INTERACTION with device (see generate_leads).
BOOL_EFFECTS = {
    "requested_callback": 0.00,  # ZERO on its own; ALL of its value is the interaction
    "returning_visitor":  0.20,  # small main effect; more value via interaction below
}

# ---- Non-linear effects (interactions + non-monotonic) -------------------
# These cannot be represented by a logistic regression that only sees MAIN effects,
# so they are what lets tree-based models win. All are realistic marketing dynamics.
# They are intentionally LARGE relative to the main effects above.
CALLBACK_X_DESKTOP = 2.40     # a callback request is gold on desktop, ~noise on mobile
RETURNING_X_PAIDSEARCH = 1.40  # a returning paid-search visitor is a hot retargeted lead
LONG_SESSION_PENALTY = -1.60  # extremely long sessions = confused/bot, not a buyer
LONG_SESSION_QUANTILE = 0.90  # "extremely long" = top 10% of time_on_site


# ---------------------------------------------------------------------------
# 2. SMALL HELPERS
# ---------------------------------------------------------------------------

def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Map any real number to a probability in (0, 1). Inverse of the logit."""
    return 1.0 / (1.0 + np.exp(-x))


def _sample_categorical(rng: np.random.Generator, spec: dict, n: int):
    """Draw `n` values from a {value: (weight, effect)} spec.

    Returns (values_array, effect_array) so we can build the data column AND
    accumulate its contribution to the log-odds in one pass.
    """
    values = list(spec.keys())
    weights = np.array([spec[v][0] for v in values], dtype=float)
    weights /= weights.sum()                      # normalize to a probability dist.
    effects = {v: spec[v][1] for v in values}

    drawn = rng.choice(values, size=n, p=weights)
    drawn_effects = np.array([effects[v] for v in drawn])
    return drawn, drawn_effects


def _standardize(x: np.ndarray) -> np.ndarray:
    """Center and scale to mean 0, sd 1 so numeric effects are comparable."""
    return (x - x.mean()) / (x.std() + 1e-9)


def _calibrate_intercept(linpred: np.ndarray, target_rate: float) -> float:
    """Find the intercept b such that mean(sigmoid(linpred + b)) == target_rate.

    We want a specific overall conversion rate (e.g. 10%). The feature effects
    shift individual leads up/down, but the intercept sets the baseline. We solve
    for it numerically with bisection (a simple, robust root-finder).
    """
    lo, hi = -20.0, 20.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        rate = _sigmoid(linpred + mid).mean()
        if rate > target_rate:
            hi = mid          # too many conversions -> lower the intercept
        else:
            lo = mid
    return (lo + hi) / 2.0


# ---------------------------------------------------------------------------
# 3. THE GENERATOR
# ---------------------------------------------------------------------------

def generate_leads(n: int = 20_000, target_rate: float = 0.10, seed: int = 42) -> pd.DataFrame:
    """Generate `n` synthetic leads with a ~`target_rate` conversion probability.

    Returns a pandas DataFrame matching docs/DATA_DICTIONARY.md.
    """
    rng = np.random.default_rng(seed)
    log_odds = np.zeros(n)  # we accumulate each feature's contribution here

    df = pd.DataFrame()
    df["lead_id"] = [f"L{100000 + i}" for i in range(n)]  # identifier, no signal

    # --- Categorical signal features ---
    for col, spec in [
        ("traffic_source", TRAFFIC_SOURCE),
        ("device", DEVICE),
        ("region", REGION),
        ("practice_specialty", PRACTICE_SPECIALTY),
        ("submit_day", SUBMIT_DAY),
    ]:
        values, effects = _sample_categorical(rng, spec, n)
        df[col] = values
        log_odds += effects

    # --- Latent "engagement" trait drives 3 numeric features together ---
    # This is what creates realistic correlation among time/pages/form fields.
    engagement = rng.normal(0, 1, n)

    # time_on_site_sec: lognormal so it's right-skewed (most short, a few very long)
    time_raw = rng.lognormal(mean=4.2, sigma=0.7, size=n) * (1 + 0.5 * np.clip(engagement, -1, 3))
    df["time_on_site_sec"] = np.round(time_raw).astype(int)

    # pages_viewed: Poisson-ish count, nudged up by engagement
    pages = rng.poisson(lam=np.clip(2.5 + 1.2 * engagement, 0.3, None))
    df["pages_viewed"] = np.clip(pages, 1, None)

    # form_fields_completed: 0..8, more engaged -> more fields filled
    fields = np.round(np.clip(2.5 + 1.5 * engagement + rng.normal(0, 1, n), 0, 8))
    df["form_fields_completed"] = fields.astype(int)

    # submit_hour: 0..23, with a "business hours" bump baked into log-odds
    hour = rng.integers(0, 24, n)
    df["submit_hour"] = hour
    business_hours = ((hour >= 8) & (hour <= 18)).astype(float)
    log_odds += 0.15 * business_hours  # small daytime lift

    # Add standardized numeric effects to the log-odds
    log_odds += NUMERIC_EFFECTS["time_on_site_sec"] * _standardize(df["time_on_site_sec"].to_numpy())
    log_odds += NUMERIC_EFFECTS["pages_viewed"] * _standardize(df["pages_viewed"].to_numpy())
    log_odds += NUMERIC_EFFECTS["form_fields_completed"] * _standardize(df["form_fields_completed"].to_numpy())

    # NON-MONOTONIC effect: very long sessions (top 10%) convert LESS, not more.
    # The linear time effect above rises with time; this term bends it back down at
    # the extreme, creating an inverted-U a straight-line model cannot represent.
    very_long_session = df["time_on_site_sec"].to_numpy() > np.quantile(df["time_on_site_sec"], LONG_SESSION_QUANTILE)
    log_odds += LONG_SESSION_PENALTY * very_long_session

    # --- Boolean signal features ---
    df["requested_callback"] = rng.random(n) < 0.18  # ~18% ask for a callback
    df["returning_visitor"] = rng.random(n) < 0.30   # ~30% are returning
    log_odds += BOOL_EFFECTS["requested_callback"] * df["requested_callback"].to_numpy()
    log_odds += BOOL_EFFECTS["returning_visitor"] * df["returning_visitor"].to_numpy()

    # INTERACTION 1: a callback request is gold on desktop but near-worthless on mobile.
    # The effect of `requested_callback` DEPENDS ON `device` -- a product term that a
    # main-effects logistic regression cannot express, but trees can.
    callback_on_desktop = df["requested_callback"].to_numpy() & (df["device"].to_numpy() == "desktop")
    log_odds += CALLBACK_X_DESKTOP * callback_on_desktop

    # INTERACTION 2: a returning visitor who arrived via paid search is a hot
    # retargeted lead -- the two features together mean far more than either alone.
    returning_paid = df["returning_visitor"].to_numpy() & (df["traffic_source"].to_numpy() == "paid_search")
    log_odds += RETURNING_X_PAIDSEARCH * returning_paid

    # --- Decoy features (zero effect; the model must learn to ignore them) ---
    df["browser"], _ = _sample_categorical(rng, BROWSER, n)
    df["screen_resolution"], _ = _sample_categorical(rng, SCREEN_RESOLUTION, n)
    df["campaign_id"] = rng.integers(1000, 1100, n)  # 100 random campaign codes

    # --- Add irreducible noise, then calibrate baseline rate and draw the label ---
    log_odds += rng.normal(0, 0.35, n)              # randomness we can never explain
    intercept = _calibrate_intercept(log_odds, target_rate)
    prob = _sigmoid(log_odds + intercept)
    df["converted"] = (rng.random(n) < prob).astype(int)

    return df


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic lead-scoring data.")
    parser.add_argument("-n", "--rows", type=int, default=20_000, help="number of leads")
    parser.add_argument("--rate", type=float, default=0.10, help="target conversion rate")
    parser.add_argument("--seed", type=int, default=42, help="random seed (reproducibility)")
    parser.add_argument("-o", "--out", type=str, default="data/raw/leads.csv", help="output CSV path")
    args = parser.parse_args()

    df = generate_leads(n=args.rows, target_rate=args.rate, seed=args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    rate = df["converted"].mean()
    print(f"Wrote {len(df):,} leads to {out_path}")
    print(f"Conversion rate: {rate:.2%}  ({df['converted'].sum():,} converted)")


if __name__ == "__main__":
    main()
