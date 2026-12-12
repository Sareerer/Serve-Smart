# AI-Based Food Waste and Meal Demand Prediction for Campus Dining

Group: Muhammad Hadi (2024382), Naik Alam (2024515)

## Setup
```powershell
cd food-demand
pip install -r requirements.txt
```

## Pipeline (run from the `food-demand/` folder)
| Step | Command | Output |
|---|---|---|
| 1. Simulate data | `python src/generate_data.py` | `data/raw/simulated_dining.csv`, `calendar.csv`, `menu.csv` |
| 2. Build features | `python src/features.py` | `data/processed/features.csv`, `future_features.csv` |
| 3. Train & evaluate models (Naik) | `python src/train.py` | `data/processed/predictions.csv`, `future_predictions.csv`, `model_metrics.csv`, `feature_importance.csv`, `models/best_model.joblib` |
| 4. Estimate waste | `python src/waste.py --pred data/processed/predictions.csv` | printed summary + `data/processed/waste_per_meal.csv` |
| 5. Launch dashboard (Naik) | `python -m streamlit run app.py` | interactive Streamlit dashboard at `http://localhost:8501` |

## Data and features (Hadi)
- **Data:** 2,748 meals (916 open days x breakfast/lunch/dinner), Sep 2023 to 7 Dec 2026, simulated from the real mess menu and university calendars. All assumptions are in `data/ASSUMPTIONS.md`.
- **Target:** `meals_demanded` (how many students wanted the meal).
- **51 features** (`FEATURE_COLS` in `src/features.py`):
  - *Calendar:* day of week (plus sin/cos), weekend, Friday, month (plus sin/cos), week of term, days into term and to term end, exam week (midterm/final), exam-prep weekend, days to next exam, holiday, make-up class day, orientation, summer term, term size, days since the mess re-opened, first day back, campus event, rain.
  - *Meal and menu:* slot (one-hot), favourite meal, chicken, rice, favourite-on-weekend, menu category (one-hot).
  - *History (at least 7 days old, so no leakage and next week can be forecast today):* same meal last week, days since it was last served, mean of its last 4 servings, same meal last week only within the same term, slot mean over the previous week and previous 4 weeks.
- **Split by time (no shuffling):** train = Fall 2023 to Fall 2025 (2,016 rows), validation = Spring + Summer 2026 (450), test = Fall 2026 (282).

## Waste module (Hadi)
`src/waste.py` turns a demand forecast into a cooking plan (forecast + 8% buffer, rounded up to batches of 10) and compares it with the staff's current practice on the same meals: leftover plates, waste in kg and PKR, shortages, and a buffer trade-off table. With the naive "same meal last week" forecast, the test term shows about 23% less waste but more shortages than staff practice, so the real model needs to beat that baseline.
