# Lead Scoring Model 🎯

Predict the probability that an inbound web lead converts (books an appointment /
submits a qualified inquiry), and turn it into a **0–100 priority score** — with a
plain-language explanation of *why* — so a sales or marketing team knows who to call
first.

> **Domain:** healthcare & professional-practice websites (chiropractic, dental,
> veterinary, etc.). Practices get more leads than they can follow up; this model
> surfaces the ~10% worth calling now.

![Model comparison](docs/figures/model_comparison.png)

---

## Highlights

- **End-to-end ML pipeline** — synthetic data generation → EDA → leakage-safe
  preprocessing → modeling → SHAP interpretation → scoring API.
- **Final model:** histogram gradient boosting, **PR-AUC 0.38 / ROC-AUC 0.80** on a
  held-out test set (~4× better than random in a 10%-conversion population).
- **Explainable:** every score ships with SHAP-based reasons a non-technical
  stakeholder can read.
- **Honest engineering:** demonstrates the accuracy trap on imbalanced data, why
  PR-AUC is the right metric, when simple models beat complex ones, and that tuning
  isn't always worth it.

📄 **Full write-up with charts and business framing: [`docs/REPORT.md`](docs/REPORT.md)**

---

## What the model produces

```
HOT example:  score 90/100  [Hot]
   ▲ Form fields completed (+0.76)
   ▲ Requested a callback (+0.75)
   ▲ Device = desktop (+0.57)
   ▲ Traffic Source = paid_search (+0.34)

COLD example: score 9/100  [Cold]
   ▼ Form fields completed (-0.50)
   ▼ Device = desktop (-0.23)
```

SHAP even recovers the engineered interactions automatically — e.g. a callback request
adds far more score on **desktop** (red) than off it (blue):

![Callback × device](docs/figures/shap_callback_device.png)

---

## Quickstart

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Generate synthetic data, split, and train the model
python src/generate_data.py     # -> data/raw/leads.csv (20k leads, ~10% convert)
python src/preprocess.py         # -> stratified train/test split
python src/train.py              # compares models, tunes winner, saves best to models/

# 3. Score leads
python src/score.py              # CLI demo on example leads

# 4. (Optional) Run the API
uvicorn src.api:app --reload     # docs at http://127.0.0.1:8000/docs
```

Explore the narrative notebooks in [`notebooks/`](notebooks/) (01 EDA → 04 SHAP).

---

## Repository structure

```
lead-scoring/
├── data/
│   ├── raw/                 # generated synthetic leads (gitignored)
│   └── processed/           # stratified train/test split
├── src/
│   ├── generate_data.py     # synthetic data generator (documented assumptions)
│   ├── preprocess.py        # leakage-safe ColumnTransformer + split
│   ├── train.py             # model zoo, comparison, tuning, model saving
│   ├── interpret.py         # SHAP explanations
│   ├── score.py             # LeadScorer: 0-100 score + tier + reasons
│   └── api.py               # FastAPI scoring endpoint
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_modeling.ipynb        # baseline + metrics for imbalanced data
│   ├── 03_model_comparison.ipynb
│   └── 04_interpretation.ipynb  # SHAP
├── models/                  # saved pipeline (gitignored)
├── docs/
│   ├── REPORT.md            # full project report
│   ├── DATA_DICTIONARY.md   # schema + generation assumptions
│   └── figures/             # all charts
├── requirements.txt
└── README.md
```

---

## Method notes

- **No data leakage:** the train/test split happens *before* any transform is fitted;
  preprocessing lives inside the pipeline and is re-fit per CV fold.
- **Imbalanced metrics:** PR-AUC is the selection metric; accuracy is reported only to
  illustrate why it misleads.
- **Model selection:** logistic regression, random forest, and gradient boosting are
  compared on the same yardstick; gradient boosting wins because the data has
  interactions and non-linearities a linear model can't capture.
- **Reproducible:** all randomness seeded (`seed=42`).

## Using real data

The dataset here is **synthetic** (privacy) but built to mirror real web-lead data.
To use real anonymized data, produce a CSV matching the schema in
[`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) and the pipeline runs unchanged.

## Tech stack

Python · pandas · scikit-learn · imbalanced-learn · SHAP · matplotlib/seaborn · FastAPI

---

*Built as a hands-on portfolio project to demonstrate the full applied-ML lifecycle on
a problem from digital marketing.*
