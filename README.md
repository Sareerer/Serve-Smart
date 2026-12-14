# Meal demand and food waste prediction for the campus mess

CS351 project SE-16. Group: Muhammad Hadi (2024382), Naik Alam (2024515)

The mess currently decides how much to cook from last week's numbers plus a margin, which
leaves a lot of leftover food. We forecast how many students will come to each meal and
cook forecast + a small buffer instead, then compare the waste.

## Setup
```powershell
cd food-demand
py -m pip install -r requirements.txt
```
(`python3` instead of `py` on Mac/Linux.)

## Pipeline
Run from the `food-demand/` folder.

| Step | Command | Output |
|---|---|---|
| 1. Simulate data | `py src/generate_data.py` | `data/raw/simulated_dining.csv`, `calendar.csv`, `menu.csv` |
| 2. Build features | `py src/features.py` | `data/processed/features.csv`, `future_features.csv` |
| 3. Train models | `py src/train.py` | `data/processed/predictions.csv`, `future_predictions.csv`, `model_metrics.csv`, `feature_importance.csv`, `models/best_model.joblib` |
| 4. Waste estimate | `py src/waste.py --pred data/processed/predictions.csv` | printed summary, `data/processed/waste_per_meal.csv` |
| 5. Dashboard | `py -m streamlit run app.py` | http://localhost:8501 |

Steps 1 and 2 are already done (outputs are committed). The seed is fixed, so running
them again gives the same files.

## Demo path (for the live demo)
No internet, login or API key is needed. The trained model and all outputs are in the repo,
so the dashboard works straight after `pip install`.

1. `py -m streamlit run app.py` and open http://localhost:8501.
2. **Input:** next week's calendar and menu (`data/processed/future_features.csv`, 21 meals,
   8 to 14 Dec 2026).
3. **AI step:** the saved XGBoost model (`models/best_model.joblib`) forecasts each meal.
4. **Output:** plates to cook = forecast x 1.08, rounded up to batches of 10.

Expected outputs to check against:

| Where | Input | Expected output |
|---|---|---|
| Next week tab | Tue 8 Dec, dinner | forecast 423 students, cook 460 plates |
| Waste tab, buffer 8% | Fall 2026 test term | staff 4,402 kg wasted vs ours 2,448 kg (-44%); shortage 1.6% vs 0.6% |
| What-if tab | Thu 10 Dec lunch + campus event | forecast goes from 414 to 451 |
| Terminal | `py src/waste.py --demo` | same comparison using the naive forecast, no training needed |

## Data
- 2,748 meals (916 open days x breakfast/lunch/dinner), Sep 2023 to 7 Dec 2026.
- Simulated from the real weekly mess menu and the university calendars. Assumptions are
  listed in `data/ASSUMPTIONS.md`.
- Target: `meals_demanded`, the number of students who wanted the meal.

## Features
51 features (`FEATURE_COLS` in `src/features.py`):
- Calendar: day of week (plus sin/cos), weekend, Friday, month (plus sin/cos), week of
  term, days into term and to term end, exam week (midterm/final), exam-prep weekend,
  days to next exam, holiday, make-up class day, orientation, summer term, term size,
  days since the mess re-opened, first day back, campus event, rain.
- Meal and menu: slot, favourite meal, chicken, rice, favourite on a weekend, menu category.
- History: same meal last week, days since it was last served, mean of its last 4
  servings, same meal last week within the same term, slot mean over the previous week
  and previous 4 weeks. All of these use demand that is at least 7 days old, so there
  is no leakage and next week can be forecast today.

Split by time, no shuffling: train = Fall 2023 to Fall 2025 (2,016 rows), validation =
Spring + Summer 2026 (450), test = Fall 2026 (282).

## Models
`src/train.py` compares two baselines (same meal last week, 4-week moving average),
Ridge, Random Forest, XGBoost and a SARIMAX per meal slot. Hyperparameters are picked on
validation and the best model on validation RMSE is saved. Test results on our machine:

| Model | MAE | RMSE | MAPE % |
|---|---|---|---|
| Naive (last week) | 46.8 | 89.1 | 14.6 |
| Moving avg (4 weeks) | 87.9 | 123.3 | 30.5 |
| Ridge | 30.4 | 39.1 | 11.0 |
| Random Forest | 21.6 | 28.9 | 6.6 |
| **XGBoost** | **20.7** | **27.5** | **6.3** |
| SARIMAX | 26.3 | 33.2 | 9.7 |

Numbers can move slightly with different library versions.

## Waste module
`src/waste.py` turns a forecast into a cooking plan (forecast + 8% buffer, rounded up to
batches of 10 plates) and compares it with what the staff cooked on the same meals:
leftover plates, waste in kg and PKR, and shortages. On the Fall 2026 test term with
XGBoost, waste goes from about 4,400 kg to 2,450 kg (44% less) and the shortage rate
also drops, from 1.6% to 0.6%. `py src/waste.py --demo` runs the same comparison with
the naive forecast, which is useful for checking the module without training.

## Dashboard
`app.py` has four tabs: next week's forecast and cooking plan, waste on the test term
(with a buffer slider), model comparison with feature importance, and a what-if tab
where you switch on exam week, holiday, event or rain for a meal next week.

## Limitations
The data is simulated from our own assumptions, so the accuracy shows that the pipeline
works, not how well it would do on real mess records. Waste per plate (kg and PKR) is
also assumed.
