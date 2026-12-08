# Handover: data, features and waste module (Hadi -> Naik)

Everything runs with only pandas + numpy. From the `food-demand/` folder:
```
python src/features.py        # makes data/processed/features.csv and future_features.csv
python src/waste.py --demo    # checks the waste module works (naive forecast)
```

## 1. What you train on: `data/processed/features.csv`
- One row per meal (date x meal_slot), 2,748 rows.
- **Target:** `meals_demanded`.
- **Inputs:** use exactly the columns in `FEATURE_COLS`:
  ```python
  import sys; sys.path.append("src")
  from features import FEATURE_COLS, TARGET
  df = pd.read_csv("data/processed/features.csv", parse_dates=["date"])
  tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
  X_tr, y_tr = tr[FEATURE_COLS], tr[TARGET]
  ```
- **Do NOT use as inputs:** `staff_prepared`, `meals_served`, `leftover`, `shortage` (they are outcomes, kept only for the waste comparison), or `date`, `term`, `phase`, `menu_item`, `split`.
- **Split** is already in the `split` column (by time; never shuffle). Use val for tuning, test (Fall 2026) only once for the final numbers.
- Only the first 81 rows (first weeks of Sep 2023) have missing lag values. XGBoost/LightGBM handle NaN; for sklearn models drop those rows or `fillna`.
- All history features use demand at least 7 days old, so a model trained on them can forecast the coming week honestly.

## 2. Baselines to beat (for the report)
- Naive: `lag_same_meal_term` (same meal last week). `waste.naive_forecast(df)` gives it.
- Staff practice: `staff_prepared` (what the kitchen actually cooked).

## 3. Forecasting next week (dashboard): `data/processed/future_features.csv`
- The 21 meals of 8 to 14 Dec 2026, with the same `FEATURE_COLS` filled in and no target. `model.predict(fut[FEATURE_COLS])` gives next week's forecast. Rebuild with `python src/features.py --horizon 7`.

## 4. Waste module: `src/waste.py`
Save your test predictions as a CSV with columns `date, meal_slot, predicted_demand` (other columns are joined from features.csv), then:
```
python src/waste.py --pred data/processed/predictions.csv            # test split, 8% buffer
python src/waste.py --pred data/processed/predictions.csv --buffer 0.05
```
It prints staff vs AI plan (leftover plates, waste kg, cost PKR, shortages, waste reduction %), waste per slot, and a buffer trade-off table, and writes `data/processed/waste_per_meal.csv` (one row per meal) for charts.

In Python (e.g. Streamlit):
```python
from waste import compare, buffer_sweep, by_slot, plan_from_forecast
summary, per_meal = compare(test_df_with_predicted_demand, buffer=0.08)
sweep = buffer_sweep(test_df_with_predicted_demand)   # good for a slider/line chart
plan_from_forecast(next_week_preds)                   # plates to cook next week
```
The kg-per-plate and PKR-per-plate values are assumptions at the top of `waste.py` (also listed in `data/ASSUMPTIONS.md`).

## 5. Demo result to know about
With the naive forecast on Fall 2026, the AI plan cuts waste about 23% (4,403 kg to 3,405 kg) but shortages rise from 1.6% to 7.1%. A good model should keep the waste cut while bringing shortages down; the buffer table helps pick the best buffer.

## Assumptions to mention in the report
The Kaggle dataset is not used (assumed not needed). Waste kg and cost per plate are assumed. All data is simulated (see `data/ASSUMPTIONS.md`).
