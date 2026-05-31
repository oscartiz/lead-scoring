# Data Dictionary — Synthetic Lead Data

This documents the schema produced by `src/generate_data.py` **and** the hidden
"ground truth" assumptions used to generate the label. To plug in real
(anonymized) client data later, match these column names and types — the rest of
the pipeline will work unchanged.

## Schema

| Column | Type | Role | Notes / intended relationship to `converted` |
|---|---|---|---|
| `lead_id` | string | identifier | Unique per lead. **No predictive value — dropped before modeling.** |
| `traffic_source` | categorical | signal | paid_search & referral convert highest; social lowest. |
| `device` | categorical | signal | desktop > mobile > tablet. |
| `region` | categorical | weak signal | Small variation across US regions. |
| `practice_specialty` | categorical | signal | dental/derma slightly higher; mirrors IB verticals. |
| `submit_day` | categorical | weak signal | Weekdays slightly better than weekends. |
| `submit_hour` | int (0–23) | weak signal | Business hours (8–18) get a small lift. |
| `time_on_site_sec` | int | strong signal | More time → higher conversion (right-skewed). |
| `pages_viewed` | int | signal | More pages → higher. |
| `form_fields_completed` | int (0–8) | strongest signal | More fields → much higher. |
| `requested_callback` | bool | strong signal | Asking for a callback is a big lift. |
| `returning_visitor` | bool | signal | Modest lift. |
| `browser` | categorical | **DECOY (noise)** | Zero true effect; model should ignore it. |
| `screen_resolution` | categorical | **DECOY (noise)** | Zero true effect. |
| `campaign_id` | int | **DECOY (noise)** | 100 random codes; zero true effect. |
| `converted` | int {0,1} | **LABEL** | 1 = converted. Target rate ~10% (configurable). |

## Generation method (the "why")

The label is produced by a **logistic (log-odds) model**, the same math a
logistic regression uses — but in reverse:

1. Each lead starts with `log_odds = 0`.
2. Every signal feature adds its effect (in log-odds units) to that score.
   - Categorical effects are per-level (see the dicts in `generate_data.py`).
   - Numeric effects are per **standard deviation** of the feature.
   - Boolean effects apply when the flag is `True`.
3. Irreducible random noise is added (the part no model can ever explain).
4. The **intercept** is calibrated by bisection so the overall mean probability
   equals the target rate (e.g. 10%).
5. The final probability is `sigmoid(log_odds + intercept)`, and `converted` is a
   Bernoulli draw at that probability.

Rule of thumb: a log-odds effect of **+0.69 roughly doubles the odds** of
converting; **−0.69 roughly halves** them.

### Realistic wrinkles baked in
- **Correlated features:** a hidden "engagement" trait jointly drives
  `time_on_site_sec`, `pages_viewed`, and `form_fields_completed`
  (multicollinearity, as in real data).
- **Class imbalance:** ~90% of leads do not convert.
- **Decoy columns:** clutter the model must learn to discount.
- **Noise:** ensures the model can never reach perfect accuracy.

### Non-linear effects (why tree models can win)
These are deliberately added so a main-effects logistic regression underperforms
tree-based models:
- **Interaction (`requested_callback` × `device`):** a callback request adds a large
  lift **on desktop** but almost nothing on mobile. The value of one feature depends
  on another — a product term linear models can't express without manual feature
  engineering.
- **Non-monotonic (`time_on_site_sec`):** conversion increases with time, then
  **drops for the top 10% longest sessions** (confused/bot visitors). An inverted-U;
  a straight-line coefficient cannot capture the downturn.

## Reproducibility

`generate_data.py` uses a fixed `--seed` (default 42), so the dataset is
reproducible. Change `-n`, `--rate`, or `--seed` to vary size, imbalance, or draw.
