"""
Lead scoring function (Milestone 7).
====================================

Turns the trained model into the artifact a sales/marketing team actually uses:
given a lead's attributes, return a **0-100 priority score**, a **tier**
(Hot/Warm/Cold), and a short **plain-language "why"** powered by SHAP.

    from score import LeadScorer
    scorer = LeadScorer()
    scorer.score({"traffic_source": "paid_search", "device": "desktop", ...})
"""

from __future__ import annotations

import pandas as pd
import shap

from interpret import load_model
from preprocess import BOOLEAN_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES

# All raw columns the model expects in an incoming lead.
REQUIRED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES

# Friendly labels so explanations read well for a non-technical audience.
_FRIENDLY = {
    "requested_callback": "Requested a callback",
    "returning_visitor": "Returning visitor",
    "form_fields_completed": "Form fields completed",
    "time_on_site_sec": "Time on site",
    "pages_viewed": "Pages viewed",
    "submit_hour": "Submission hour",
    "campaign_id": "Campaign id",
}
_ONEHOT_COLS = ["traffic_source", "device", "region", "practice_specialty",
                "submit_day", "browser", "screen_resolution"]


def _humanize(feature: str) -> str:
    """Map an encoded feature name to a readable phrase."""
    if feature in _FRIENDLY:
        return _FRIENDLY[feature]
    for col in _ONEHOT_COLS:
        if feature.startswith(col + "_"):
            value = feature[len(col) + 1:]
            return f"{col.replace('_', ' ').title()} = {value}"
    return feature


def _tier(score: int) -> str:
    """Bucket the score for triage. Thresholds are tunable to team capacity."""
    if score >= 60:
        return "Hot"
    if score >= 30:
        return "Warm"
    return "Cold"


class LeadScorer:
    """Loads the trained pipeline once and scores leads with explanations."""

    def __init__(self, model_path: str = "models/lead_scoring_model.pkl"):
        self.pipe = load_model(model_path)
        self.pre = self.pipe.named_steps["pre"]
        self.clf = self.pipe.named_steps["clf"]
        self.feature_names = self.pre.get_feature_names_out()
        self.explainer = shap.TreeExplainer(self.clf)  # built once, reused

    def score(self, lead: dict, top_n: int = 4) -> dict:
        """Score one lead. Returns {score, tier, probability, reasons}."""
        missing = [c for c in REQUIRED_FEATURES if c not in lead]
        if missing:
            raise ValueError(f"Lead is missing required fields: {missing}")

        X = pd.DataFrame([lead])
        probability = float(self.pipe.predict_proba(X)[0, 1])
        score = round(probability * 100)

        # SHAP attribution for this single lead -> top reasons
        X_enc = pd.DataFrame(self.pre.transform(X), columns=self.feature_names)
        contributions = self.explainer(X_enc).values[0]
        order = sorted(range(len(contributions)), key=lambda j: abs(contributions[j]), reverse=True)
        reasons = []
        for j in order[:top_n]:
            reasons.append({
                "factor": _humanize(self.feature_names[j]),
                "effect": "raises" if contributions[j] > 0 else "lowers",
                "weight": round(float(contributions[j]), 3),
            })

        return {"score": score, "tier": _tier(score),
                "probability": round(probability, 4), "reasons": reasons}


# --- A couple of example leads for the CLI demo ------------------------------
EXAMPLE_HOT = {
    "traffic_source": "paid_search", "device": "desktop", "region": "West",
    "practice_specialty": "dental", "submit_day": "Tue", "submit_hour": 14,
    "time_on_site_sec": 420, "pages_viewed": 7, "form_fields_completed": 8,
    "campaign_id": 1042, "requested_callback": True, "returning_visitor": True,
    "browser": "chrome", "screen_resolution": "1920x1080",
}
EXAMPLE_COLD = {
    "traffic_source": "social", "device": "mobile", "region": "Southeast",
    "practice_specialty": "physical_therapy", "submit_day": "Sun", "submit_hour": 2,
    "time_on_site_sec": 25, "pages_viewed": 1, "form_fields_completed": 1,
    "campaign_id": 1099, "requested_callback": False, "returning_visitor": False,
    "browser": "safari", "screen_resolution": "375x812",
}


def main():
    scorer = LeadScorer()
    for label, lead in [("HOT example", EXAMPLE_HOT), ("COLD example", EXAMPLE_COLD)]:
        result = scorer.score(lead)
        print(f"\n{label}: score {result['score']}/100  [{result['tier']}]")
        for r in result["reasons"]:
            arrow = "▲" if r["effect"] == "raises" else "▼"
            print(f"   {arrow} {r['factor']} ({r['weight']:+.2f})")


if __name__ == "__main__":
    main()
